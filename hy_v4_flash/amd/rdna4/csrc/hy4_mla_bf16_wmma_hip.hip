// Native AMD RDNA4 (gfx1200 / gfx1201) BF16 Sparse MLA Kernels for HYV4 Flash (`512 NoPE + 64 RoPE = 576`).
//
// Preserves exact vLLM `hy_v4_flash/amd/attention.py` & `rocm_sparse_attn_*` invariants:
//   - BF16 KV storage (`kv_lora_rank = 512`, `qk_rope_head_dim = 64`, `head_dim = 576`).
//   - Zero-copy 64-bit strided access (`kv_base + slot * stride_kv_slot`) on non-contiguous >4 GB slabs.
//   - Native learnable attention sinks (`sinks[h]` folded into online softmax: `m_i = sink[h], l_i = 1.0`).
//   - Writes `out_dim == 512` (NoPE) or `576` (full) automatically based on caller's `output.shape[-1]`.
//   - Two kernels:
//       1. `hy4_mla_bf16_prefill_wmma_kernel`: Native gfx12 BF16 WMMA (`~160 TF`), TP=1/2/4/8 wave tiles.
//       2. `hy4_mono_mla_bf16_decode_persistent_w32_kernel` + Stage-2 LSE Reduce:
//          Persistent 64-CTA Wave32 Split-KV Decode MonoKernel (`576 / 32 = 18` dims/lane -> 36 VGPRs/lane,
//          `2.3 KB` LDS shared across 8 Wave32 query heads!).

#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include "hy4_rdna4_common_hip.cuh"
#include "hy4_rdna4_wmma_hip.cuh"

namespace hy4_rdna4 {

__device__ __forceinline__ float hy4_wave32_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
    return v;
}

// ---------------------------------------------------------------------------
// Kernel 1: Phase 2A Native gfx12 BF16 WMMA Sparse MLA Prefill (512 NoPE + 64 RoPE = 576)
// ---------------------------------------------------------------------------
template <int H_Q_PAD, int NUM_THREADS, bool HAS_SINK>
__global__ void __launch_bounds__(NUM_THREADS, 1)
hy4_mla_bf16_prefill_wmma_kernel(
    const uint16_t* __restrict__ q_bf16,        // [T, H_Q, 576]
    const uint16_t* __restrict__ kv_bf16,       // zero-copy strided [N_slots, (1,) 576]
    const int32_t* __restrict__ ragged_indices, // [indices_len]
    const int32_t* __restrict__ ragged_indptr,  // [T + 1]
    const float* __restrict__ attn_sink,        // [H_Q] (unused if !HAS_SINK)
    uint16_t* __restrict__ out_bf16,            // [T, H_Q, out_dim] (512 or 576)
    float sm_scale,
    int h_q_actual,
    int out_dim,
    int64_t num_kv_slots,
    int indices_len,
    int64_t stride_qt,
    int64_t stride_qh,
    int64_t stride_kv_slot,
    int64_t stride_ot,
    int64_t stride_oh
) {
    constexpr int D_CHUNK = 128;
    constexpr int NOPE_CHUNKS = 4;     // 4 x 128 = 512 NoPE
    constexpr int CHUNKS_PER_WAVE = 2; // w_d in {0, 1} -> 256 NoPE dims/wave
    constexpr int TILES_PER_CHUNK = 8; // 128 / 16 = 8
    constexpr int BLOCK_N = 32;

    const int64_t t_id = static_cast<int64_t>(blockIdx.x);
    const int tid = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane_id = tid & 31;
    const int w_m = wave_id >> 1;
    const int w_d = wave_id & 1;
    const int my_h_base = w_m * 16;

    __shared__ uint16_t s_Q_chunk[H_Q_PAD][D_CHUNK];
    __shared__ uint16_t s_KV_chunk[BLOCK_N][D_CHUNK];
    __shared__ float    s_QK[H_Q_PAD][BLOCK_N];
    __shared__ uint16_t s_P[H_Q_PAD][BLOCK_N];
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
    __syncthreads();

    f32x8_t out_acc[CHUNKS_PER_WAVE][TILES_PER_CHUNK];
    #pragma unroll
    for (int c = 0; c < CHUNKS_PER_WAVE; ++c)
        #pragma unroll
        for (int nt = 0; nt < TILES_PER_CHUNK; ++nt)
            out_acc[c][nt] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    // Optional RoPE output accumulators (only populated if out_dim == 576; w_d == 1 owns RoPE 64 = 4 tiles)
    f32x8_t rope_acc[4];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) rope_acc[nt] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const uint16_t* q_tok = q_bf16 + t_id * stride_qt;
    const int seg_start = max(ragged_indptr[t_id], 0);
    const int seg_end = min(ragged_indptr[t_id + 1], indices_len);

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

        // 1A. Accumulate QK^T over 4 x 128 NoPE chunks
        for (int chunk = 0; chunk < NOPE_CHUNKS; ++chunk) {
            const int d_base = chunk * D_CHUNK;
            for (int i = tid; i < H_Q_PAD * D_CHUNK; i += NUM_THREADS) {
                int h = i / D_CHUNK, d = i % D_CHUNK;
                s_Q_chunk[h][d] = (h < h_q_actual) ? q_tok[static_cast<int64_t>(h) * stride_qh + d_base + d] : 0u;
            }
            for (int i = tid; i < BLOCK_N * D_CHUNK; i += NUM_THREADS) {
                int n = i / D_CHUNK, d = i % D_CHUNK;
                s_KV_chunk[n][d] = s_valid[n] ? kv_bf16[s_slots[n] * stride_kv_slot + d_base + d] : 0u;
            }
            __syncthreads();

            const int n_tile_base = w_d * 16;
            f32x8_t qk_acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int kt = 0; kt < D_CHUNK / 16; ++kt) {
                bf16x8_t af = load_wmma_a_bf16_gfx12(&s_Q_chunk[my_h_base][kt * 16], D_CHUNK, lane_id);
                bf16x8_t bf = load_wmma_b_nt_bf16_gfx12(&s_KV_chunk[n_tile_base][kt * 16], D_CHUNK, lane_id);
                qk_acc = wmma_f32_16x16x16_bf16_w32(af, bf, qk_acc);
            }
            const int col = lane_id & 15, rb = (lane_id >> 4) * 8;
            #pragma unroll
            for (int i = 0; i < 8; ++i) s_QK[my_h_base + rb + i][n_tile_base + col] += qk_acc[i];
            __syncthreads();
        }

        // 1B. Accumulate QK^T over 64-dim RoPE tail [512..575]
        for (int i = tid; i < H_Q_PAD * HY4_MLA_ROPE_DIM; i += NUM_THREADS) {
            int h = i / HY4_MLA_ROPE_DIM, d = i % HY4_MLA_ROPE_DIM;
            s_Q_chunk[h][d] = (h < h_q_actual) ? q_tok[static_cast<int64_t>(h) * stride_qh + HY4_MLA_NOPE_DIM + d] : 0u;
        }
        for (int i = tid; i < BLOCK_N * HY4_MLA_ROPE_DIM; i += NUM_THREADS) {
            int n = i / HY4_MLA_ROPE_DIM, d = i % HY4_MLA_ROPE_DIM;
            s_KV_chunk[n][d] = s_valid[n] ? kv_bf16[s_slots[n] * stride_kv_slot + HY4_MLA_NOPE_DIM + d] : 0u;
        }
        __syncthreads();

        {
            const int n_tile_base = w_d * 16;
            f32x8_t qk_r = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int kt = 0; kt < HY4_MLA_ROPE_DIM / 16; ++kt) {
                bf16x8_t af = load_wmma_a_bf16_gfx12(&s_Q_chunk[my_h_base][kt * 16], D_CHUNK, lane_id);
                bf16x8_t bf = load_wmma_b_nt_bf16_gfx12(&s_KV_chunk[n_tile_base][kt * 16], D_CHUNK, lane_id);
                qk_r = wmma_f32_16x16x16_bf16_w32(af, bf, qk_r);
            }
            const int col = lane_id & 15, rb = (lane_id >> 4) * 8;
            #pragma unroll
            for (int i = 0; i < 8; ++i) s_QK[my_h_base + rb + i][n_tile_base + col] += qk_r[i];
        }
        __syncthreads();

        // 2. Online FlashAttention softmax update (learnable sink already in s_m_i / s_l_i)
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
                s_P[h][n] = f32_to_bf16_rne(pw);
            }
            s_m_i[h] = m_new;
            s_l_i[h] = l_new;
            s_alpha[h] = alpha;
        }
        __syncthreads();

        // 3. Rescale + P * V over 4 x 128 NoPE chunks (plus optional 64 RoPE if out_dim == 576)
        const int rb = (lane_id >> 4) * 8;
        float my_alpha[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) my_alpha[i] = s_alpha[my_h_base + rb + i];

        if (out_dim == HY4_MLA_HEAD_DIM && w_d == 1) {
            // s_KV_chunk still holds the 64 RoPE dims from step 1B!
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) rope_acc[nt][i] *= my_alpha[i];
                #pragma unroll
                for (int kt = 0; kt < BLOCK_N / 16; ++kt) {
                    bf16x8_t pf = load_wmma_a_bf16_gfx12(&s_P[my_h_base][kt * 16], BLOCK_N, lane_id);
                    bf16x8_t vf = load_wmma_b_nn_bf16_gfx12(&s_KV_chunk[kt * 16][nt * 16], D_CHUNK, lane_id);
                    rope_acc[nt] = wmma_f32_16x16x16_bf16_w32(pf, vf, rope_acc[nt]);
                }
            }
        }
        __syncthreads();

        for (int lc = 0; lc < CHUNKS_PER_WAVE; ++lc) {
            for (int pwd = 0; pwd < 2; ++pwd) {
                int chunk = pwd * CHUNKS_PER_WAVE + lc;
                int d_base = chunk * D_CHUNK;
                for (int i = tid; i < BLOCK_N * D_CHUNK; i += NUM_THREADS) {
                    int n = i / D_CHUNK, d = i % D_CHUNK;
                    s_KV_chunk[n][d] = s_valid[n] ? kv_bf16[s_slots[n] * stride_kv_slot + d_base + d] : 0u;
                }
                __syncthreads();

                if (w_d == pwd) {
                    #pragma unroll
                    for (int nt = 0; nt < TILES_PER_CHUNK; ++nt) {
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) out_acc[lc][nt][i] *= my_alpha[i];
                        #pragma unroll
                        for (int kt = 0; kt < BLOCK_N / 16; ++kt) {
                            bf16x8_t pf = load_wmma_a_bf16_gfx12(&s_P[my_h_base][kt * 16], BLOCK_N, lane_id);
                            bf16x8_t vf = load_wmma_b_nn_bf16_gfx12(&s_KV_chunk[kt * 16][nt * 16], D_CHUNK, lane_id);
                            out_acc[lc][nt] = wmma_f32_16x16x16_bf16_w32(pf, vf, out_acc[lc][nt]);
                        }
                    }
                }
                __syncthreads();
            }
        }
    }

    // 4. Normalize & store BF16 output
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
// Kernel 2: Phase 3B Persistent 64-CTA Wave32 BF16 Sparse MLA Decode MonoKernel
//   576 / 32 = 18 dims/lane (36 VGPRs/lane, 2.3 KB LDS shared across 8 heads!)
// ---------------------------------------------------------------------------
template <bool HAS_SINK>
__global__ void __launch_bounds__(256, 2)
hy4_mono_mla_bf16_decode_persistent_w32_kernel(
    const uint16_t* __restrict__ q_bf16,        // [B, H_Q, 576]
    const uint16_t* __restrict__ kv_bf16,       // zero-copy strided [N_slots, (1,) 576]
    const int32_t* __restrict__ ragged_indices,
    const int32_t* __restrict__ ragged_indptr,
    const float* __restrict__ attn_sink,
    float* __restrict__ partial_out_f32,        // [B, num_splits, H_Q, out_dim]
    float* __restrict__ partial_lse_f32,        // [B, num_splits, H_Q]
    uint16_t* __restrict__ direct_out_bf16,     // [B, H_Q, out_dim] (if num_splits == 1)
    float sm_scale,
    int batch_size,
    int h_q,
    int out_dim,
    int num_splits,
    int64_t num_kv_slots,
    int indices_len,
    int64_t stride_qt,
    int64_t stride_qh,
    int64_t stride_kv_slot,
    int64_t stride_ot,
    int64_t stride_oh
) {
    constexpr int ELEMS_Q = HY4_MLA_HEAD_DIM / 32;  // 18 dims/lane (16 NoPE + 2 RoPE)
    constexpr int ELEMS_NOPE = HY4_MLA_NOPE_DIM / 32; // 16 dims/lane
    const int tid = threadIdx.x;
    const int wave_id = tid >> 5;  // 0..7 -> 1 head per wave
    const int lane_id = tid & 31;

    const int num_h_tiles = (h_q + 7) >> 3;
    const int total_tiles = batch_size * num_splits * num_h_tiles;

    __shared__ float s_kv[HY4_MLA_HEAD_DIM];  // 2.3 KB shared across all 8 Wave32 heads!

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

        for (int pos = r_start; pos < r_end; ++pos) {
            const int32_t sl = ragged_indices[pos];
            if (sl < 0 || static_cast<int64_t>(sl) >= num_kv_slots) continue;

            const uint16_t* kv_row = kv_bf16 + static_cast<int64_t>(sl) * stride_kv_slot;
            for (int d = tid; d < HY4_MLA_HEAD_DIM; d += 256) s_kv[d] = bf16_to_f32(kv_row[d]);
            __syncthreads();

            if (active_head) {
                float pdot = 0.0f;
                #pragma unroll
                for (int e = 0; e < ELEMS_Q; ++e) pdot += q_v[e] * s_kv[lane_id + e * 32];
                const float logit = hy4_wave32_sum(pdot) * sm_scale;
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

__global__ void __launch_bounds__(32, 4)
hy4_mono_mla_bf16_split_reduce_w32_kernel(
    const float* __restrict__ partial_out_f32,
    const float* __restrict__ partial_lse_f32,
    uint16_t* __restrict__ out_bf16,
    int h_q,
    int out_dim,
    int num_splits,
    int64_t stride_ot,
    int64_t stride_oh
) {
    const int b = blockIdx.x;
    const int h = blockIdx.y;
    const int lane_id = threadIdx.x;
    const int store_elems = out_dim / 32;  // 16 (512) or 18 (576)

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

void launch_hy4_mla_bf16_prefill_wmma(
    const uint16_t* q_bf16, const uint16_t* kv_bf16,
    const int32_t* ragged_indices, const int32_t* ragged_indptr, const float* attn_sink,
    uint16_t* out_bf16, float sm_scale, int num_tokens, int h_q, int out_dim,
    int64_t num_kv_slots, int indices_len,
    int64_t stride_qt, int64_t stride_qh, int64_t stride_kv_slot,
    int64_t stride_ot, int64_t stride_oh, bool has_sink, hipStream_t stream
) {
    dim3 grid(num_tokens);
    #define LAUNCH_P(HPAD, NTHR, SINK) \
        hipLaunchKernelGGL((hy4_mla_bf16_prefill_wmma_kernel<HPAD, NTHR, SINK>), grid, dim3(NTHR), 0, stream, \
            q_bf16, kv_bf16, ragged_indices, ragged_indptr, attn_sink, out_bf16, sm_scale, h_q, out_dim, \
            num_kv_slots, indices_len, stride_qt, stride_qh, stride_kv_slot, stride_ot, stride_oh)

    if (h_q <= 16)      { if (has_sink) LAUNCH_P(16, 64, true);  else LAUNCH_P(16, 64, false); }
    else if (h_q <= 32) { if (has_sink) LAUNCH_P(32, 128, true); else LAUNCH_P(32, 128, false); }
    else if (h_q <= 64) { if (has_sink) LAUNCH_P(64, 256, true); else LAUNCH_P(64, 256, false); }
    else                { if (has_sink) LAUNCH_P(128, 512, true); else LAUNCH_P(128, 512, false); }
    #undef LAUNCH_P
}

void launch_hy4_mono_mla_bf16_decode(
    const uint16_t* q_bf16, const uint16_t* kv_bf16,
    const int32_t* ragged_indices, const int32_t* ragged_indptr, const float* attn_sink,
    float* partial_out_f32, float* partial_lse_f32, uint16_t* out_bf16,
    float sm_scale, int batch_size, int h_q, int out_dim, int num_splits,
    int64_t num_kv_slots, int indices_len,
    int64_t stride_qt, int64_t stride_qh, int64_t stride_kv_slot,
    int64_t stride_ot, int64_t stride_oh, bool has_sink, hipStream_t stream
) {
    const int num_h_tiles = (h_q + 7) >> 3;
    const int total_tiles = batch_size * num_splits * num_h_tiles;
    const int grid_x = (total_tiles < HY4_PERSISTENT_CTAS) ? total_tiles : HY4_PERSISTENT_CTAS;

    if (has_sink) {
        hipLaunchKernelGGL(
            (hy4_mono_mla_bf16_decode_persistent_w32_kernel<true>),
            dim3(grid_x), dim3(HY4_MONO_THREADS), 0, stream,
            q_bf16, kv_bf16, ragged_indices, ragged_indptr, attn_sink,
            partial_out_f32, partial_lse_f32, out_bf16, sm_scale, batch_size, h_q, out_dim, num_splits,
            num_kv_slots, indices_len, stride_qt, stride_qh, stride_kv_slot, stride_ot, stride_oh
        );
    } else {
        hipLaunchKernelGGL(
            (hy4_mono_mla_bf16_decode_persistent_w32_kernel<false>),
            dim3(grid_x), dim3(HY4_MONO_THREADS), 0, stream,
            q_bf16, kv_bf16, ragged_indices, ragged_indptr, attn_sink,
            partial_out_f32, partial_lse_f32, out_bf16, sm_scale, batch_size, h_q, out_dim, num_splits,
            num_kv_slots, indices_len, stride_qt, stride_qh, stride_kv_slot, stride_ot, stride_oh
        );
    }
    if (num_splits > 1) {
        hipLaunchKernelGGL(
            hy4_mono_mla_bf16_split_reduce_w32_kernel,
            dim3(batch_size, h_q), dim3(32), 0, stream,
            partial_out_f32, partial_lse_f32, out_bf16,
            h_q, out_dim, num_splits, stride_ot, stride_oh
        );
    }
}

}  // namespace hy4_rdna4
