// Native AMD RDNA4 (gfx1200 / gfx1201) FP8 Sparse MLA Kernels WITH Learnable Attention Sinks
// for HYV4 Flash FP8 (`512 OCP FP8 NoPE + 64 BF16 RoPE` = 648B E8M0 or 656B FP32 per-128).
//
// Delivers TWO major RDNA4 silicon upgrades over BF16 MLA:
//   1. Prefill (`hy4_mla_fp8_wmma_prefill_kernel`):
//        - Quantizes Q_nope tiles [H_Q, 128] dynamically to OCP FP8 in LDS via HW v_cvt_pk_fp8_f32.
//        - Runs native gfx12 FP8xFP8 WMMA (`~325 TF`, 2x BF16!) for BOTH:
//            * Q_nope_fp8 @ K_nope_fp8^T (exact per-64 E8M0 or per-128 FP32 rescaling)
//            * P_scaled_fp8 @ V_nope_fp8 (folds per-key V scale into P before FP8 quant -> exact!)
//        - Keeps 64-dim RoPE in BF16 WMMA to preserve long-context rotary precision.
//        - Natively folds learnable `attn_sink[h]` into online softmax (unlocking FP8 KV on HYV4 Flash!).
//   2. Decode (`hy4_mono_mla_fp8_decode_persistent_w32_kernel` + Stage-2 LSE Reduce):
//        - Persistent 64-CTA Wave32 Split-KV Decode MonoKernel streaming 648/656-byte FP8 KV rows
//          (~1.76-1.78x lower GDDR6 traffic than 1,152 B BF16) with zero-copy 64-bit 3D strided loads
//          and native HW `fp8x2_e4m3fn_to_f32x2` decode into 2.3 KB LDS shared across 8 query heads.

#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include "hy4_rdna4_common_hip.cuh"
#include "hy4_rdna4_wmma_hip.cuh"

namespace hy4_rdna4 {

__device__ __forceinline__ float hy4_fp8_wave32_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
    return v;
}

__device__ __forceinline__ fp8x8_t load_wmma_b_nn_fp8_gfx12(
    const uint8_t* __restrict__ lds_b_kn, int lds_stride, int lane_id
) {
    const int n_idx = lane_id & 15;
    const int k_base = (lane_id >> 4) * 8;
    uint32_t lo = static_cast<uint32_t>(lds_b_kn[(k_base + 0) * lds_stride + n_idx]) |
                  (static_cast<uint32_t>(lds_b_kn[(k_base + 1) * lds_stride + n_idx]) << 8) |
                  (static_cast<uint32_t>(lds_b_kn[(k_base + 2) * lds_stride + n_idx]) << 16) |
                  (static_cast<uint32_t>(lds_b_kn[(k_base + 3) * lds_stride + n_idx]) << 24);
    uint32_t hi = static_cast<uint32_t>(lds_b_kn[(k_base + 4) * lds_stride + n_idx]) |
                  (static_cast<uint32_t>(lds_b_kn[(k_base + 5) * lds_stride + n_idx]) << 8) |
                  (static_cast<uint32_t>(lds_b_kn[(k_base + 6) * lds_stride + n_idx]) << 16) |
                  (static_cast<uint32_t>(lds_b_kn[(k_base + 7) * lds_stride + n_idx]) << 24);
    fp8x8_t frag;
    frag[0] = static_cast<int>(lo);
    frag[1] = static_cast<int>(hi);
    return frag;
}

// ---------------------------------------------------------------------------
// Kernel 1: Native gfx12 FP8xFP8 WMMA Sparse MLA Prefill WITH Learnable Sinks
// ---------------------------------------------------------------------------
template <int H_Q_PAD, int NUM_THREADS, bool HAS_SINK, int KV_LAYOUT>
__global__ void __launch_bounds__(NUM_THREADS, 1)
hy4_mla_fp8_wmma_prefill_kernel(
    const uint16_t* __restrict__ q_bf16,        // [T, H_Q, 576]
    const uint8_t* __restrict__ kv_u8,          // zero-copy 3D/2D strided 648B or 656B uint8
    const int32_t* __restrict__ ragged_indices, // [indices_len]
    const int32_t* __restrict__ ragged_indptr,  // [T + 1]
    const float* __restrict__ attn_sink,        // [H_Q] (learnable sink!)
    uint16_t* __restrict__ out_bf16,            // [T, H_Q, out_dim] (512 or 576)
    float sm_scale,
    int h_q_actual,
    int out_dim,
    int64_t num_kv_slots,
    int64_t kv_block_size,
    int64_t kv_stride_blk,
    int64_t kv_stride_tok,
    int indices_len,
    int64_t stride_qt,
    int64_t stride_qh,
    int64_t stride_ot,
    int64_t stride_oh
) {
    constexpr int D_CHUNK = 128;
    constexpr int NOPE_CHUNKS = 4;      // 4 x 128 = 512 NoPE
    constexpr int CHUNKS_PER_WAVE = 2;  // w_d in {0, 1} -> 256 NoPE dims/wave
    constexpr int TILES_PER_CHUNK = 8;  // 128 / 16 = 8
    constexpr int BLOCK_N = 32;

    const int64_t t_id = static_cast<int64_t>(blockIdx.x);
    const int tid = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane_id = tid & 31;
    const int w_m = wave_id >> 1;
    const int w_d = wave_id & 1;
    const int my_h_base = w_m * 16;

    __shared__ uint8_t  s_Q_fp8[H_Q_PAD][D_CHUNK];
    __shared__ float    s_Q_scale[H_Q_PAD];
    __shared__ uint8_t  s_K_fp8[BLOCK_N][D_CHUNK];
    __shared__ float    s_K_scale[BLOCK_N][2];   // 2 x 64-dim scales (E8M0) or replicated 128-dim FP32 scale
    __shared__ uint16_t s_Q_rope[H_Q_PAD][HY4_MLA_ROPE_DIM];
    __shared__ uint16_t s_K_rope[BLOCK_N][HY4_MLA_ROPE_DIM];
    __shared__ float    s_QK[H_Q_PAD][BLOCK_N];
    __shared__ float    s_P_f32[H_Q_PAD][BLOCK_N];
    __shared__ uint8_t  s_P_fp8[H_Q_PAD][BLOCK_N];
    __shared__ float    s_P_scale[H_Q_PAD];
    __shared__ uint16_t s_P_bf16[H_Q_PAD][BLOCK_N];
    __shared__ int64_t  s_slots[BLOCK_N];
    __shared__ uint8_t  s_valid[BLOCK_N];
    __shared__ float    s_m_i[H_Q_PAD];
    __shared__ float    s_l_i[H_Q_PAD];
    __shared__ float    s_alpha[H_Q_PAD];

    if (tid < H_Q_PAD) {
        if constexpr (HAS_SINK) {
            s_m_i[tid] = (tid < h_q_actual) ? attn_sink[tid] : -INFINITY;
            s_l_i[tid] = (tid < h_q_actual) ? 1.0f : 0.0f;
        } else {
            s_m_i[tid] = -INFINITY;
            s_l_i[tid] = 0.0f;
        }
        s_alpha[tid] = 0.0f;
    }

    // Load Q_rope [H_Q_PAD, 64] once into LDS for the entire token!
    const uint16_t* q_tok = q_bf16 + t_id * stride_qt;
    for (int i = tid; i < H_Q_PAD * HY4_MLA_ROPE_DIM; i += NUM_THREADS) {
        int h = i / HY4_MLA_ROPE_DIM, d = i % HY4_MLA_ROPE_DIM;
        s_Q_rope[h][d] = (h < h_q_actual) ? q_tok[static_cast<int64_t>(h) * stride_qh + HY4_MLA_NOPE_DIM + d] : 0u;
    }
    __syncthreads();

    f32x8_t out_acc[CHUNKS_PER_WAVE][TILES_PER_CHUNK];
    #pragma unroll
    for (int c = 0; c < CHUNKS_PER_WAVE; ++c)
        #pragma unroll
        for (int nt = 0; nt < TILES_PER_CHUNK; ++nt)
            out_acc[c][nt] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    f32x8_t rope_acc[4];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) rope_acc[nt] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const int seg_start = max(ragged_indptr[t_id], 0);
    const int seg_end = min(ragged_indptr[t_id + 1], indices_len);

    auto load_k_chunk_fp8 = [&](int chunk) {
        const int d_base = chunk * D_CHUNK;
        for (int i = tid * 4; i < BLOCK_N * D_CHUNK; i += NUM_THREADS * 4) {
            int n = i / D_CHUNK, d = i % D_CHUNK;
            uint32_t v = 0u;
            if (s_valid[n]) {
                const uint8_t* row = kv_3d_token_ptr(kv_u8, s_slots[n], kv_block_size, kv_stride_blk, kv_stride_tok);
                v = *reinterpret_cast<const uint32_t*>(row + d_base + d);
            }
            *reinterpret_cast<uint32_t*>(&s_K_fp8[n][d]) = v;
        }
        if (tid < BLOCK_N) {
            if (s_valid[tid]) {
                const uint8_t* row = kv_3d_token_ptr(kv_u8, s_slots[tid], kv_block_size, kv_stride_blk, kv_stride_tok);
                if constexpr (KV_LAYOUT == HY4_FP8_KV_LAYOUT_E8M0_648) {
                    s_K_scale[tid][0] = decode_e8m0_scale(row[640 + chunk * 2 + 0]);
                    s_K_scale[tid][1] = decode_e8m0_scale(row[640 + chunk * 2 + 1]);
                } else {
                    float sc;
                    std::memcpy(&sc, row + 512 + chunk * 4, sizeof(float));
                    s_K_scale[tid][0] = sc;
                    s_K_scale[tid][1] = sc;
                }
            } else {
                s_K_scale[tid][0] = 0.0f;
                s_K_scale[tid][1] = 0.0f;
            }
        }
    };

    for (int pos = seg_start; pos < seg_end; pos += BLOCK_N) {
        if (tid < BLOCK_N) {
            int idx = pos + tid;
            int32_t sl = (idx >= 0 && idx < seg_end) ? ragged_indices[idx] : -1;
            bool ok = (idx >= 0) && (idx < seg_end) && (sl >= 0) && (static_cast<int64_t>(sl) < num_kv_slots);
            s_valid[tid] = ok ? 1u : 0u;
            s_slots[tid] = ok ? static_cast<int64_t>(sl) : 0;
        }
        for (int i = tid; i < H_Q_PAD * BLOCK_N; i += NUM_THREADS) s_QK[i / BLOCK_N][i % BLOCK_N] = 0.0f;
        __syncthreads();

        // 1A. FP8xFP8 WMMA Q_nope @ K_nope^T across 4 x 128 chunks (~325 TF!)
        for (int chunk = 0; chunk < NOPE_CHUNKS; ++chunk) {
            const int d_base = chunk * D_CHUNK;
            // Dynamically quantize Q_nope[h, d_base..+127] to OCP FP8 in LDS
            for (int h = tid; h < H_Q_PAD; h += NUM_THREADS) {
                if (h < h_q_actual) {
                    const uint16_t* qh = q_tok + static_cast<int64_t>(h) * stride_qh + d_base;
                    float amax = 1e-6f;
                    #pragma unroll
                    for (int d = 0; d < D_CHUNK; ++d) amax = fmaxf(amax, fabsf(bf16_to_f32(qh[d])));
                    float qsc = amax * (1.0f / HY4_FP8_E4M3_MAX);
                    float inv_qsc = 1.0f / qsc;
                    s_Q_scale[h] = qsc;
                    #pragma unroll
                    for (int d = 0; d < D_CHUNK; d += 2) {
                        uint16_t pk = f32x2_to_fp8x2_e4m3fn(bf16_to_f32(qh[d]) * inv_qsc,
                                                            bf16_to_f32(qh[d + 1]) * inv_qsc);
                        s_Q_fp8[h][d]     = static_cast<uint8_t>(pk & 0xFFu);
                        s_Q_fp8[h][d + 1] = static_cast<uint8_t>(pk >> 8);
                    }
                } else {
                    s_Q_scale[h] = 0.0f;
                    #pragma unroll
                    for (int d = 0; d < D_CHUNK; ++d) s_Q_fp8[h][d] = 0u;
                }
            }
            load_k_chunk_fp8(chunk);
            __syncthreads();

            const int n_tile_base = w_d * 16;
            const int col = lane_id & 15, rb = (lane_id >> 4) * 8;
            if constexpr (KV_LAYOUT == HY4_FP8_KV_LAYOUT_E8M0_648) {
                // Two exact 64-dim E8M0 halves
                f32x8_t qk0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                f32x8_t qk1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                #pragma unroll
                for (int kt = 0; kt < 4; ++kt) {
                    fp8x8_t af0 = load_wmma_a_fp8_gfx12(&s_Q_fp8[my_h_base][kt * 16], D_CHUNK, lane_id);
                    fp8x8_t bf0 = load_wmma_b_nt_fp8_gfx12(&s_K_fp8[n_tile_base][kt * 16], D_CHUNK, lane_id);
                    qk0 = wmma_f32_16x16x16_fp8_fp8_w32(af0, bf0, qk0);
                    fp8x8_t af1 = load_wmma_a_fp8_gfx12(&s_Q_fp8[my_h_base][(4 + kt) * 16], D_CHUNK, lane_id);
                    fp8x8_t bf1 = load_wmma_b_nt_fp8_gfx12(&s_K_fp8[n_tile_base][(4 + kt) * 16], D_CHUNK, lane_id);
                    qk1 = wmma_f32_16x16x16_fp8_fp8_w32(af1, bf1, qk1);
                }
                const float ks0 = s_K_scale[n_tile_base + col][0];
                const float ks1 = s_K_scale[n_tile_base + col][1];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int h = my_h_base + rb + i;
                    s_QK[h][n_tile_base + col] += s_Q_scale[h] * (qk0[i] * ks0 + qk1[i] * ks1);
                }
            } else {
                // Single 128-dim FP32 scale across all 8 K-tiles
                f32x8_t qk_acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                #pragma unroll
                for (int kt = 0; kt < 8; ++kt) {
                    fp8x8_t af = load_wmma_a_fp8_gfx12(&s_Q_fp8[my_h_base][kt * 16], D_CHUNK, lane_id);
                    fp8x8_t bf = load_wmma_b_nt_fp8_gfx12(&s_K_fp8[n_tile_base][kt * 16], D_CHUNK, lane_id);
                    qk_acc = wmma_f32_16x16x16_fp8_fp8_w32(af, bf, qk_acc);
                }
                const float ks = s_K_scale[n_tile_base + col][0];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int h = my_h_base + rb + i;
                    s_QK[h][n_tile_base + col] += qk_acc[i] * s_Q_scale[h] * ks;
                }
            }
            __syncthreads();
        }

        // 1B. BF16 WMMA Q_rope @ K_rope^T (preserves full 64-dim rotary accuracy!)
        constexpr int ROPE_BYTE_OFF = (KV_LAYOUT == HY4_FP8_KV_LAYOUT_E8M0_648) ? 512 : 528;
        for (int i = tid; i < BLOCK_N * HY4_MLA_ROPE_DIM; i += NUM_THREADS) {
            int n = i / HY4_MLA_ROPE_DIM, d = i % HY4_MLA_ROPE_DIM;
            uint16_t rv = 0u;
            if (s_valid[n]) {
                const uint8_t* row = kv_3d_token_ptr(kv_u8, s_slots[n], kv_block_size, kv_stride_blk, kv_stride_tok);
                rv = reinterpret_cast<const uint16_t*>(row + ROPE_BYTE_OFF)[d];
            }
            s_K_rope[n][d] = rv;
        }
        __syncthreads();

        {
            const int n_tile_base = w_d * 16;
            f32x8_t qk_r = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                bf16x8_t af = load_wmma_a_bf16_gfx12(&s_Q_rope[my_h_base][kt * 16], HY4_MLA_ROPE_DIM, lane_id);
                bf16x8_t bf = load_wmma_b_nt_bf16_gfx12(&s_K_rope[n_tile_base][kt * 16], HY4_MLA_ROPE_DIM, lane_id);
                qk_r = wmma_f32_16x16x16_bf16_w32(af, bf, qk_r);
            }
            const int col = lane_id & 15, rb = (lane_id >> 4) * 8;
            #pragma unroll
            for (int i = 0; i < 8; ++i) s_QK[my_h_base + rb + i][n_tile_base + col] += qk_r[i];
        }
        __syncthreads();

        // 2. Online Softmax with Learnable Attention Sink
        if (tid < h_q_actual) {
            const int h = tid;
            float m_ij = -INFINITY;
            #pragma unroll
            for (int n = 0; n < BLOCK_N; ++n) {
                float v = s_valid[n] ? (s_QK[h][n] * sm_scale) : -INFINITY;
                s_QK[h][n] = v;
                if (v > m_ij) m_ij = v;
            }
            float m_old = s_m_i[h];
            float m_new = fmaxf(m_old, m_ij);
            float safe_m = isinf(m_new) ? 0.0f : m_new;
            float alpha = isinf(m_old) ? 0.0f : expf(m_old - safe_m);
            float l_new = s_l_i[h] * alpha;
            #pragma unroll
            for (int n = 0; n < BLOCK_N; ++n) {
                float pw = s_valid[n] ? expf(s_QK[h][n] - safe_m) : 0.0f;
                l_new += pw;
                s_P_f32[h][n] = pw;
                s_P_bf16[h][n] = f32_to_bf16_rne(pw);
            }
            s_m_i[h] = m_new;
            s_l_i[h] = l_new;
            s_alpha[h] = alpha;
        }
        __syncthreads();

        // 3. Optional RoPE V accumulation (BF16 WMMA, only if out_dim == 576)
        const int rb = (lane_id >> 4) * 8;
        float my_alpha[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) my_alpha[i] = s_alpha[my_h_base + rb + i];

        if (out_dim == HY4_MLA_HEAD_DIM && w_d == 1) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) rope_acc[nt][i] *= my_alpha[i];
                #pragma unroll
                for (int kt = 0; kt < BLOCK_N / 16; ++kt) {
                    bf16x8_t pf = load_wmma_a_bf16_gfx12(&s_P_bf16[my_h_base][kt * 16], BLOCK_N, lane_id);
                    bf16x8_t vf = load_wmma_b_nn_bf16_gfx12(&s_K_rope[kt * 16][nt * 16], HY4_MLA_ROPE_DIM, lane_id);
                    rope_acc[nt] = wmma_f32_16x16x16_bf16_w32(pf, vf, rope_acc[nt]);
                }
            }
        }
        __syncthreads();

        // 4. FP8xFP8 WMMA P_scaled_fp8 @ V_nope_fp8 (~325 TF! Per-key V scale folded into P before FP8 quant!)
        for (int lc = 0; lc < CHUNKS_PER_WAVE; ++lc) {
            for (int pwd = 0; pwd < 2; ++pwd) {
                const int chunk = pwd * CHUNKS_PER_WAVE + lc;
                load_k_chunk_fp8(chunk);
                __syncthreads();

                constexpr int NUM_HALVES = (KV_LAYOUT == HY4_FP8_KV_LAYOUT_E8M0_648) ? 2 : 1;
                constexpr int TILES_PER_HALF = TILES_PER_CHUNK / NUM_HALVES;

                for (int half_idx = 0; half_idx < NUM_HALVES; ++half_idx) {
                    // Fold per-key V scale s_K_scale[n][half_idx] into P[h, n] and quantize to FP8
                    for (int h = tid; h < H_Q_PAD; h += NUM_THREADS) {
                        if (h < h_q_actual) {
                            float amax = 1e-8f;
                            float p_eff[BLOCK_N];
                            #pragma unroll
                            for (int n = 0; n < BLOCK_N; ++n) {
                                float pe = s_P_f32[h][n] * s_K_scale[n][half_idx];
                                p_eff[n] = pe;
                                amax = fmaxf(amax, fabsf(pe));
                            }
                            float psc = amax * (1.0f / HY4_FP8_E5M2_MAX);
                            float inv_psc = 1.0f / psc;
                            s_P_scale[h] = psc;
                            #pragma unroll
                            for (int n = 0; n < BLOCK_N; n += 2) {
                                uint16_t pk = f32x2_to_fp8x2_e5m2(p_eff[n] * inv_psc, p_eff[n + 1] * inv_psc);
                                s_P_fp8[h][n]     = static_cast<uint8_t>(pk & 0xFFu);
                                s_P_fp8[h][n + 1] = static_cast<uint8_t>(pk >> 8);
                            }
                        } else {
                            s_P_scale[h] = 0.0f;
                            #pragma unroll
                            for (int n = 0; n < BLOCK_N; ++n) s_P_fp8[h][n] = 0u;
                        }
                    }
                    __syncthreads();

                    if (w_d == pwd) {
                        const int nt_start = half_idx * TILES_PER_HALF;
                        #pragma unroll
                        for (int t_off = 0; t_off < TILES_PER_HALF; ++t_off) {
                            const int nt = nt_start + t_off;
                            f32x8_t pv_tile = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                            #pragma unroll
                            for (int kt = 0; kt < BLOCK_N / 16; ++kt) {
                                fp8x8_t pf = load_wmma_a_fp8_gfx12(&s_P_fp8[my_h_base][kt * 16], BLOCK_N, lane_id);
                                fp8x8_t vf = load_wmma_b_nn_fp8_gfx12(&s_K_fp8[kt * 16][nt * 16], D_CHUNK, lane_id);
                                pv_tile = wmma_f32_16x16x16_bf8_fp8_w32(pf, vf, pv_tile);
                            }
                            #pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                float psc = s_P_scale[my_h_base + rb + i];
                                out_acc[lc][nt][i] = out_acc[lc][nt][i] * my_alpha[i] + pv_tile[i] * psc;
                            }
                        }
                    }
                    __syncthreads();
                }
            }
        }
    }

    // 5. Normalize & Store BF16 output
    const int col = lane_id & 15, rb = (lane_id >> 4) * 8;
    uint16_t* out_tok = out_bf16 + t_id * stride_ot;
    #pragma unroll
    for (int lc = 0; lc < CHUNKS_PER_WAVE; ++lc) {
        int d_base = (w_d * CHUNKS_PER_WAVE + lc) * D_CHUNK;
        #pragma unroll
        for (int nt = 0; nt < TILES_PER_CHUNK; ++nt) {
            int d_col = d_base + nt * 16 + col;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int h = my_h_base + rb + i;
                if (h < h_q_actual) {
                    float inv_l = (s_l_i[h] > 0.0f) ? (1.0f / s_l_i[h]) : 0.0f;
                    out_tok[static_cast<int64_t>(h) * stride_oh + d_col] = f32_to_bf16_rne(out_acc[lc][nt][i] * inv_l);
                }
            }
        }
    }
    if (out_dim == HY4_MLA_HEAD_DIM && w_d == 1) {
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int d_col = HY4_MLA_NOPE_DIM + nt * 16 + col;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int h = my_h_base + rb + i;
                if (h < h_q_actual) {
                    float inv_l = (s_l_i[h] > 0.0f) ? (1.0f / s_l_i[h]) : 0.0f;
                    out_tok[static_cast<int64_t>(h) * stride_oh + d_col] = f32_to_bf16_rne(rope_acc[nt][i] * inv_l);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 2: Persistent 64-CTA Wave32 FP8 KV Decode MonoKernel WITH Learnable Sinks
//   1.76-1.78x lower GDDR6 KV bandwidth vs BF16, HW fp8x2 decode into 2.3 KB LDS!
// ---------------------------------------------------------------------------
template <bool HAS_SINK, int KV_LAYOUT>
__global__ void __launch_bounds__(256, 2)
hy4_mono_mla_fp8_decode_persistent_w32_kernel(
    const uint16_t* __restrict__ q_bf16,
    const uint8_t* __restrict__ kv_u8,
    const int32_t* __restrict__ ragged_indices,
    const int32_t* __restrict__ ragged_indptr,
    const float* __restrict__ attn_sink,
    float* __restrict__ partial_out_f32,
    float* __restrict__ partial_lse_f32,
    uint16_t* __restrict__ direct_out_bf16,
    float sm_scale,
    int batch_size,
    int h_q,
    int out_dim,
    int num_splits,
    int64_t num_kv_slots,
    int64_t kv_block_size,
    int64_t kv_stride_blk,
    int64_t kv_stride_tok,
    int indices_len,
    int64_t stride_qt,
    int64_t stride_qh,
    int64_t stride_ot,
    int64_t stride_oh
) {
    constexpr int ELEMS_Q = HY4_MLA_HEAD_DIM / 32;    // 18
    constexpr int ELEMS_NOPE = HY4_MLA_NOPE_DIM / 32; // 16
    const int tid = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane_id = tid & 31;

    const int num_h_tiles = (h_q + 7) >> 3;
    const int total_tiles = batch_size * num_splits * num_h_tiles;
    __shared__ float s_kv[HY4_MLA_HEAD_DIM];  // 2.3 KB shared across 8 query heads

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int h_tile = tile % num_h_tiles;
        const int rem = tile / num_h_tiles;
        const int s_id = rem % num_splits;
        const int b = rem / num_splits;
        const int h = h_tile * 8 + wave_id;
        const bool active_head = (h < h_q);

        float q_v[ELEMS_Q];
        if (active_head) {
            const uint16_t* qh = q_bf16 + static_cast<int64_t>(b) * stride_qt + static_cast<int64_t>(h) * stride_qh;
            #pragma unroll
            for (int e = 0; e < ELEMS_Q; ++e) q_v[e] = bf16_to_f32(qh[lane_id + e * 32]);
        } else {
            #pragma unroll
            for (int e = 0; e < ELEMS_Q; ++e) q_v[e] = 0.0f;
        }

        const int seg_start = max(ragged_indptr[b], 0);
        const int seg_end = min(ragged_indptr[b + 1], indices_len);
        const int total_len = max(seg_end - seg_start, 0);
        const int per_split = (total_len + num_splits - 1) / num_splits;
        const int r_start = seg_start + min(s_id * per_split, total_len);
        const int r_end = seg_start + min((s_id + 1) * per_split, total_len);

        float m_i = (HAS_SINK && s_id == 0 && active_head) ? attn_sink[h] : -INFINITY;
        float l_i = (HAS_SINK && s_id == 0 && active_head) ? 1.0f : 0.0f;
        float acc[ELEMS_Q];
        #pragma unroll
        for (int e = 0; e < ELEMS_Q; ++e) acc[e] = 0.0f;

        constexpr int ROPE_BYTE_OFF = (KV_LAYOUT == HY4_FP8_KV_LAYOUT_E8M0_648) ? 512 : 528;
        for (int pos = r_start; pos < r_end; ++pos) {
            const int32_t sl = ragged_indices[pos];
            if (sl < 0 || static_cast<int64_t>(sl) >= num_kv_slots) continue;

            const uint8_t* row_u8 = kv_3d_token_ptr(kv_u8, static_cast<int64_t>(sl), kv_block_size, kv_stride_blk, kv_stride_tok);
            // 256 threads decode 512 FP8 NoPE via packed fp8x2 HW v_cvt (1 pair per thread!)
            {
                const int d2 = tid * 2;
                const uint16_t packed = *reinterpret_cast<const uint16_t*>(row_u8 + d2);
                float f0, f1;
                fp8x2_e4m3fn_to_f32x2(packed, f0, f1);
                float sc;
                if constexpr (KV_LAYOUT == HY4_FP8_KV_LAYOUT_E8M0_648) {
                    sc = decode_e8m0_scale(row_u8[640 + (d2 >> 6)]);
                } else {
                    std::memcpy(&sc, row_u8 + 512 + (d2 >> 7) * 4, sizeof(float));
                }
                s_kv[d2]     = f0 * sc;
                s_kv[d2 + 1] = f1 * sc;
            }
            if (tid < HY4_MLA_ROPE_DIM) {
                const uint16_t* rp = reinterpret_cast<const uint16_t*>(row_u8 + ROPE_BYTE_OFF);
                s_kv[HY4_MLA_NOPE_DIM + tid] = bf16_to_f32(rp[tid]);
            }
            __syncthreads();

            if (active_head) {
                float pdot = 0.0f;
                #pragma unroll
                for (int e = 0; e < ELEMS_Q; ++e) pdot += q_v[e] * s_kv[lane_id + e * 32];
                const float logit = hy4_fp8_wave32_sum(pdot) * sm_scale;
                const float m_new = fmaxf(m_i, logit);
                const float alpha = isinf(m_i) ? 0.0f : expf(m_i - m_new);
                const float pw = expf(logit - m_new);
                l_i = l_i * alpha + pw;
                m_i = m_new;
                #pragma unroll
                for (int e = 0; e < ELEMS_NOPE; ++e) acc[e] = acc[e] * alpha + pw * s_kv[lane_id + e * 32];
                if (out_dim == HY4_MLA_HEAD_DIM) {
                    acc[16] = acc[16] * alpha + pw * s_kv[512 + lane_id];
                    acc[17] = acc[17] * alpha + pw * s_kv[544 + lane_id];
                }
            }
            __syncthreads();
        }

        if (active_head) {
            const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
            const int store_elems = (out_dim == HY4_MLA_HEAD_DIM) ? ELEMS_Q : ELEMS_NOPE;
            if (num_splits == 1) {
                uint16_t* dst = direct_out_bf16 + static_cast<int64_t>(b) * stride_ot + static_cast<int64_t>(h) * stride_oh;
                for (int e = 0; e < store_elems; ++e) dst[lane_id + e * 32] = f32_to_bf16_rne(acc[e] * inv_l);
            } else {
                float* po = partial_out_f32 + ((static_cast<int64_t>(b) * num_splits + s_id) * h_q + h) * out_dim;
                for (int e = 0; e < store_elems; ++e) po[lane_id + e * 32] = acc[e] * inv_l;
                if (lane_id == 0) {
                    partial_lse_f32[(b * num_splits + s_id) * h_q + h] =
                        (l_i > 0.0f) ? (m_i + logf(fmaxf(l_i, 1e-12f))) : -INFINITY;
                }
            }
        }
        __syncthreads();
    }
}

// Reuse Stage-2 split-reduce declared in hy4_mla_bf16_wmma.hip via simple local reducer
__global__ void __launch_bounds__(32, 4)
hy4_mono_mla_fp8_split_reduce_w32_kernel(
    const float* __restrict__ partial_out_f32,
    const float* __restrict__ partial_lse_f32,
    uint16_t* __restrict__ out_bf16,
    int h_q, int out_dim, int num_splits, int64_t stride_ot, int64_t stride_oh
) {
    const int b = blockIdx.x, h = blockIdx.y, lane_id = threadIdx.x;
    const int store_elems = out_dim / 32;
    float m_g = -INFINITY;
    for (int s = 0; s < num_splits; ++s) m_g = fmaxf(m_g, partial_lse_f32[(b * num_splits + s) * h_q + h]);
    const float safe_m = isinf(m_g) ? 0.0f : m_g;
    float denom = 0.0f;
    float acc[18];
    #pragma unroll
    for (int e = 0; e < 18; ++e) acc[e] = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        const float ls = partial_lse_f32[(b * num_splits + s) * h_q + h];
        const float w = isinf(ls) ? 0.0f : expf(ls - safe_m);
        denom += w;
        const float* po = partial_out_f32 + ((static_cast<int64_t>(b) * num_splits + s) * h_q + h) * out_dim;
        for (int e = 0; e < store_elems; ++e) acc[e] += w * po[lane_id + e * 32];
    }
    const float inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    uint16_t* dst = out_bf16 + static_cast<int64_t>(b) * stride_ot + static_cast<int64_t>(h) * stride_oh;
    for (int e = 0; e < store_elems; ++e) dst[lane_id + e * 32] = f32_to_bf16_rne(acc[e] * inv_d);
}

void launch_hy4_mla_fp8_wmma_prefill(
    const uint16_t* q_bf16, const uint8_t* kv_u8,
    const int32_t* ragged_indices, const int32_t* ragged_indptr, const float* attn_sink,
    uint16_t* out_bf16, float sm_scale, int num_tokens, int h_q, int out_dim,
    int64_t num_kv_slots, int64_t kv_bs, int64_t kv_sblk, int64_t kv_stok,
    int kv_layout, int indices_len,
    int64_t stride_qt, int64_t stride_qh, int64_t stride_ot, int64_t stride_oh,
    bool has_sink, hipStream_t stream
) {
    dim3 grid(num_tokens);
    #define LP_FP8(HPAD, NTHR, SINK, LAY) \
        hipLaunchKernelGGL((hy4_mla_fp8_wmma_prefill_kernel<HPAD, NTHR, SINK, LAY>), grid, dim3(NTHR), 0, stream, \
            q_bf16, kv_u8, ragged_indices, ragged_indptr, attn_sink, out_bf16, sm_scale, h_q, out_dim, \
            num_kv_slots, kv_bs, kv_sblk, kv_stok, indices_len, stride_qt, stride_qh, stride_ot, stride_oh)

    #define DISPATCH_SL(HPAD, NTHR) \
        if (has_sink && kv_layout == HY4_FP8_KV_LAYOUT_E8M0_648)       { LP_FP8(HPAD, NTHR, true,  HY4_FP8_KV_LAYOUT_E8M0_648); } \
        else if (!has_sink && kv_layout == HY4_FP8_KV_LAYOUT_E8M0_648) { LP_FP8(HPAD, NTHR, false, HY4_FP8_KV_LAYOUT_E8M0_648); } \
        else if (has_sink)                                             { LP_FP8(HPAD, NTHR, true,  HY4_FP8_KV_LAYOUT_FP32_656); } \
        else                                                           { LP_FP8(HPAD, NTHR, false, HY4_FP8_KV_LAYOUT_FP32_656); }

    if (h_q <= 16)      { DISPATCH_SL(16, 64);  }
    else if (h_q <= 32) { DISPATCH_SL(32, 128); }
    else                { DISPATCH_SL(64, 256); }
    #undef DISPATCH_SL
    #undef LP_FP8
}

void launch_hy4_mono_mla_fp8_decode(
    const uint16_t* q_bf16, const uint8_t* kv_u8,
    const int32_t* ragged_indices, const int32_t* ragged_indptr, const float* attn_sink,
    float* partial_out_f32, float* partial_lse_f32, uint16_t* out_bf16,
    float sm_scale, int batch_size, int h_q, int out_dim, int num_splits,
    int64_t num_kv_slots, int64_t kv_bs, int64_t kv_sblk, int64_t kv_stok,
    int kv_layout, int indices_len,
    int64_t stride_qt, int64_t stride_qh, int64_t stride_ot, int64_t stride_oh,
    bool has_sink, hipStream_t stream
) {
    const int num_h_tiles = (h_q + 7) >> 3;
    const int total_tiles = batch_size * num_splits * num_h_tiles;
    const int grid_x = (total_tiles < HY4_PERSISTENT_CTAS) ? total_tiles : HY4_PERSISTENT_CTAS;

    #define LD_FP8(SINK, LAY) \
        hipLaunchKernelGGL((hy4_mono_mla_fp8_decode_persistent_w32_kernel<SINK, LAY>), \
            dim3(grid_x), dim3(HY4_MONO_THREADS), 0, stream, \
            q_bf16, kv_u8, ragged_indices, ragged_indptr, attn_sink, \
            partial_out_f32, partial_lse_f32, out_bf16, sm_scale, batch_size, h_q, out_dim, num_splits, \
            num_kv_slots, kv_bs, kv_sblk, kv_stok, indices_len, stride_qt, stride_qh, stride_ot, stride_oh)

    if (has_sink && kv_layout == HY4_FP8_KV_LAYOUT_E8M0_648)       { LD_FP8(true,  HY4_FP8_KV_LAYOUT_E8M0_648); }
    else if (!has_sink && kv_layout == HY4_FP8_KV_LAYOUT_E8M0_648) { LD_FP8(false, HY4_FP8_KV_LAYOUT_E8M0_648); }
    else if (has_sink)                                             { LD_FP8(true,  HY4_FP8_KV_LAYOUT_FP32_656); }
    else                                                           { LD_FP8(false, HY4_FP8_KV_LAYOUT_FP32_656); }
    #undef LD_FP8

    if (num_splits > 1) {
        hipLaunchKernelGGL(
            hy4_mono_mla_fp8_split_reduce_w32_kernel,
            dim3(batch_size, h_q), dim3(32), 0, stream,
            partial_out_f32, partial_lse_f32, out_bf16,
            h_q, out_dim, num_splits, stride_ot, stride_oh
        );
    }
}

}  // namespace hy4_rdna4
