// v0.6.4 Priority 3: Single-Pass LDS + FP8-NoPE Prefill Unified MLA Attention (gfx1200/gfx1201)
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include "dsv41_e8m0_3d_loader.cuh"
#include "dsv41_rdna4_wmma.cuh"

namespace dsv41_rdna4_p2 {

template <
    int H_Q_PAD, int WAVES_M, int WAVES_D, int BLOCK_N,
    bool HAS_EXTRA, bool HAS_SINK, bool SWA_FP8_DS, bool EX_FP8_DS
>
__global__ void __launch_bounds__(WAVES_M * WAVES_D * 32, 1)
dsv41_unified_mla_prefill_wmma_v2_kernel(
    const uint16_t* __restrict__ q_bf16,
    const void* __restrict__ swa_cache, const int32_t* __restrict__ swa_indices, const int32_t* __restrict__ swa_indptr,
    const void* __restrict__ extra_cache, const int32_t* __restrict__ extra_indices, const int32_t* __restrict__ extra_indptr,
    const float* __restrict__ attn_sink, const int64_t* __restrict__ inv_rope_pos, const float* __restrict__ cos_sin_cache,
    uint16_t* __restrict__ out_bf16, float sm_scale, int h_q_actual,
    int64_t num_swa_slots, int64_t swa_block_size, int64_t swa_stride_blk, int64_t swa_stride_tok, int swa_scale_off, bool swa_is_fnuz,
    int64_t num_extra_slots, int64_t extra_block_size, int64_t extra_stride_blk, int64_t extra_stride_tok, int extra_scale_off,
    int swa_indices_len, int extra_indices_len,
    int64_t stride_qt, int64_t stride_qh, int64_t stride_ot, int64_t stride_oh, int inv_rope_mode
) {
    constexpr int NUM_THREADS = WAVES_M * WAVES_D * 32;
    constexpr int D_PER_WAVE = DSV41_HEAD_DIM / WAVES_D;
    constexpr int TILES_PER_WAVE = D_PER_WAVE / 16;
    constexpr int NOPE_PAD = 464, ROPE_PAD = 72, FULL_BF16_PAD = 520;
    constexpr int ANY_FP8 = SWA_FP8_DS || (HAS_EXTRA && EX_FP8_DS);
    constexpr int ANY_BF16 = (!SWA_FP8_DS) || (HAS_EXTRA && !EX_FP8_DS);

    const int64_t t_id = static_cast<int64_t>(blockIdx.x);
    const int h_group_base = static_cast<int>(blockIdx.y) * H_Q_PAD;
    const int h_q_local = min(H_Q_PAD, max(h_q_actual - h_group_base, 0));
    if (h_q_local <= 0) return;
    const int tid = threadIdx.x, wave_id = tid >> 5, lane_id = tid & 31;
    const int w_m = wave_id / WAVES_D, w_d = wave_id % WAVES_D;
    const int my_h_base = w_m * 16, my_d_base = w_d * D_PER_WAVE;

    union SharedBuf {
        struct {
            uint8_t  q_fp8[ANY_FP8 ? H_Q_PAD : 1][ANY_FP8 ? NOPE_PAD : 1];
            float    q_sc[ANY_FP8 ? H_Q_PAD : 1][8];
            uint16_t q_bf16[ANY_BF16 ? H_Q_PAD : 1][ANY_BF16 ? FULL_BF16_PAD : 1];
            uint16_t q_rope[ANY_FP8 ? H_Q_PAD : 1][ANY_FP8 ? ROPE_PAD : 1];
            uint8_t  kv_fp8[ANY_FP8 ? BLOCK_N : 1][ANY_FP8 ? NOPE_PAD : 1];
            float    kv_sc[ANY_FP8 ? BLOCK_N : 1][8];
            uint16_t kv_rope[ANY_FP8 ? BLOCK_N : 1][ANY_FP8 ? ROPE_PAD : 1];
            uint16_t kv_bf16[ANY_BF16 ? BLOCK_N : 1][ANY_BF16 ? FULL_BF16_PAD : 1];
        } main;
        float out_rope[H_Q_PAD][DSV41_ROPE_DIM];
    };

    __shared__ SharedBuf sh;
    __shared__ float    s_QK[H_Q_PAD][BLOCK_N];
    __shared__ uint16_t s_P[H_Q_PAD][BLOCK_N + 8];
    __shared__ int64_t  s_slots[BLOCK_N];
    __shared__ uint8_t  s_valid[BLOCK_N];
    __shared__ float    s_m_i[H_Q_PAD];
    __shared__ float    s_l_i[H_Q_PAD];
    __shared__ float    s_alpha[H_Q_PAD];

    if (tid < H_Q_PAD) {
        if constexpr (HAS_SINK) {
            s_m_i[tid] = (tid < h_q_local) ? attn_sink[h_group_base + tid] : -INFINITY;
            s_l_i[tid] = (tid < h_q_local) ? 1.0f : 0.0f;
        } else {
            s_m_i[tid] = -INFINITY;
            s_l_i[tid] = 0.0f;
        }
        s_alpha[tid] = 0.0f;
    }

    const uint16_t* q_tok = q_bf16 + t_id * stride_qt + static_cast<int64_t>(h_group_base) * stride_qh;
    if constexpr (ANY_BF16) {
        for (int i = tid; i < H_Q_PAD * DSV41_HEAD_DIM; i += NUM_THREADS) {
            const int h = i / DSV41_HEAD_DIM, d = i % DSV41_HEAD_DIM;
            sh.main.q_bf16[h][d] = (h < h_q_local) ? q_tok[static_cast<int64_t>(h) * stride_qh + d] : 0u;
        }
    }
    if constexpr (ANY_FP8) {
        const int total_q_blks = H_Q_PAD * 7;
        for (int qb = wave_id; qb < total_q_blks; qb += (WAVES_M * WAVES_D)) {
            const int h = qb / 7, b = qb % 7, d0 = b * 64 + lane_id * 2;
            float v0 = 0.0f, v1 = 0.0f;
            if (h < h_q_local) {
                v0 = bf16_bits_to_f32(q_tok[static_cast<int64_t>(h) * stride_qh + d0]);
                v1 = bf16_bits_to_f32(q_tok[static_cast<int64_t>(h) * stride_qh + d0 + 1]);
            }
            float amax = fmaxf(fabsf(v0), fabsf(v1));
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
            const float sc = (amax > 1e-12f) ? (amax / DSV41_FP8_E4M3_MAX) : 0.0f;
            const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            uint16_t pk = f32x2_to_fp8x2_e4m3fn(v0 * inv, v1 * inv);
            sh.main.q_fp8[h][d0] = static_cast<uint8_t>(pk & 0xFFu);
            sh.main.q_fp8[h][d0 + 1] = static_cast<uint8_t>(pk >> 8);
            if (lane_id == 0) sh.main.q_sc[h][b] = sc;
        }
        for (int i = tid; i < H_Q_PAD * DSV41_ROPE_DIM; i += NUM_THREADS) {
            const int h = i / DSV41_ROPE_DIM, d = i % DSV41_ROPE_DIM;
            sh.main.q_rope[h][d] = (h < h_q_local) ? q_tok[static_cast<int64_t>(h) * stride_qh + DSV41_NOPE_DIM + d] : 0u;
        }
    }
    __syncthreads();

    f32x8_t out_acc[TILES_PER_WAVE];
    #pragma unroll
    for (int nt = 0; nt < TILES_PER_WAVE; ++nt) out_acc[nt] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const int col = lane_id & 15, rb = (lane_id >> 4) * 8;

    auto process_segment = [&]<bool IS_FP8_DS>(
        const void* cache_ptr, const int32_t* indices_ptr, int seg_start, int seg_end,
        int64_t num_slots, int64_t blk_size, int64_t s_blk, int64_t s_tok, int scale_off, bool is_fnuz
    ) {
        constexpr int N_TILES = BLOCK_N / 16;
        for (int pos = seg_start; pos < seg_end; pos += BLOCK_N) {
            if (tid < BLOCK_N) {
                const int idx = pos + tid;
                const int32_t sl = (idx >= 0 && idx < seg_end) ? indices_ptr[idx] : -1;
                const bool ok = (idx >= 0) && (idx < seg_end) && (sl >= 0) && (static_cast<int64_t>(sl) < num_slots);
                s_valid[tid] = ok ? 1u : 0u;
                s_slots[tid] = ok ? static_cast<int64_t>(sl) : 0;
            }
            __syncthreads();

            if constexpr (IS_FP8_DS) {
                const uint8_t* base_u8 = static_cast<const uint8_t*>(cache_ptr);
                for (int idx = tid; idx < BLOCK_N * (DSV41_NOPE_DIM / 4); idx += NUM_THREADS) {
                    const int n = idx / (DSV41_NOPE_DIM / 4), d4 = (idx % (DSV41_NOPE_DIM / 4)) * 4;
                    uint32_t v = 0u;
                    if (s_valid[n]) {
                        const uint8_t* row = kv_3d_token_ptr(base_u8, s_slots[n], blk_size, s_blk, s_tok);
                        std::memcpy(&v, row + d4, sizeof(uint32_t));
                    }
                    std::memcpy(&sh.main.kv_fp8[n][d4], &v, sizeof(uint32_t));
                }
                for (int idx = tid; idx < BLOCK_N * 7; idx += NUM_THREADS) {
                    const int n = idx / 7, b = idx % 7;
                    float sc = 0.0f;
                    if (s_valid[n]) {
                        const uint8_t* row = kv_3d_token_ptr(base_u8, s_slots[n], blk_size, s_blk, s_tok);
                        sc = decode_e8m0_scale(row[scale_off + b]);
                        if (is_fnuz) sc *= 0.5f;
                    }
                    sh.main.kv_sc[n][b] = sc;
                }
                for (int idx = tid; idx < BLOCK_N * (DSV41_ROPE_DIM / 2); idx += NUM_THREADS) {
                    const int n = idx / (DSV41_ROPE_DIM / 2), d2 = (idx % (DSV41_ROPE_DIM / 2)) * 2;
                    uint32_t v = 0u;
                    if (s_valid[n]) {
                        const uint8_t* row = kv_3d_token_ptr(base_u8, s_slots[n], blk_size, s_blk, s_tok);
                        std::memcpy(&v, row + DSV41_NOPE_DIM + d2 * 2, sizeof(uint32_t));
                    }
                    std::memcpy(&sh.main.kv_rope[n][d2], &v, sizeof(uint32_t));
                }
            } else {
                const uint16_t* base_u16 = static_cast<const uint16_t*>(cache_ptr);
                for (int idx = tid; idx < BLOCK_N * (DSV41_HEAD_DIM / 2); idx += NUM_THREADS) {
                    const int n = idx / (DSV41_HEAD_DIM / 2), d2 = (idx % (DSV41_HEAD_DIM / 2)) * 2;
                    uint32_t v = 0u;
                    if (s_valid[n]) {
                        const uint16_t* row = kv_3d_token_ptr(base_u16, s_slots[n], blk_size, s_blk, s_tok);
                        std::memcpy(&v, row + d2, sizeof(uint32_t));
                    }
                    std::memcpy(&sh.main.kv_bf16[n][d2], &v, sizeof(uint32_t));
                }
            }
            __syncthreads();

            for (int i = tid; i < H_Q_PAD * BLOCK_N; i += NUM_THREADS) s_QK[i / BLOCK_N][i % BLOCK_N] = 0.0f;
            __syncthreads();

            if constexpr (WAVES_D == 4 && N_TILES == 2) {
                const int n_tile_base = (w_d & 1) * 16, half_d = w_d >> 1;
                f32x8_t qk_tot = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                if constexpr (IS_FP8_DS) {
                    const int b_beg = (half_d == 0) ? 0 : 4, b_end = (half_d == 0) ? 4 : 7;
                    for (int b = b_beg; b < b_end; ++b) {
                        f32x8_t b_acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                        #pragma unroll
                        for (int kt = 0; kt < 4; ++kt) {
                            const int d_off = b * 64 + kt * 16;
                            b_acc = wmma_f32_16x16x16_fp8_fp8_w32(
                                load_wmma_a_fp8_gfx12(&sh.main.q_fp8[my_h_base][d_off], NOPE_PAD, lane_id),
                                load_wmma_b_nt_fp8_gfx12(&sh.main.kv_fp8[n_tile_base][d_off], NOPE_PAD, lane_id), b_acc);
                        }
                        const float k_s = sh.main.kv_sc[n_tile_base + col][b];
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) qk_tot[i] = fmaf(b_acc[i], sh.main.q_sc[my_h_base + rb + i][b] * k_s, qk_tot[i]);
                    }
                    if (half_d == 1) {
                        #pragma unroll
                        for (int kt = 0; kt < 4; ++kt) {
                            qk_tot = wmma_f32_16x16x16_bf16_w32(
                                load_wmma_a_bf16_gfx12(&sh.main.q_rope[my_h_base][kt * 16], ROPE_PAD, lane_id),
                                load_wmma_b_nt_bf16_gfx12(&sh.main.kv_rope[n_tile_base][kt * 16], ROPE_PAD, lane_id), qk_tot);
                        }
                    }
                } else {
                    const int kt_beg = (half_d == 0) ? 0 : 16, kt_end = (half_d == 0) ? 16 : 32;
                    for (int kt = kt_beg; kt < kt_end; ++kt) {
                        qk_tot = wmma_f32_16x16x16_bf16_w32(
                            load_wmma_a_bf16_gfx12(&sh.main.q_bf16[my_h_base][kt * 16], FULL_BF16_PAD, lane_id),
                            load_wmma_b_nt_bf16_gfx12(&sh.main.kv_bf16[n_tile_base][kt * 16], FULL_BF16_PAD, lane_id), qk_tot);
                    }
                }
                if (half_d == 0) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) s_QK[my_h_base + rb + i][n_tile_base + col] = qk_tot[i];
                }
                __syncthreads();
                if (half_d == 1) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) s_QK[my_h_base + rb + i][n_tile_base + col] += qk_tot[i];
                }
                __syncthreads();
            } else {
                const int n_tile_base = ((N_TILES == 2) ? w_d : 0) * 16, half_d = (N_TILES == 1) ? w_d : -1;
                f32x8_t qk_tot = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                if constexpr (IS_FP8_DS) {
                    const int b_beg = (half_d == 1) ? 4 : 0, b_end = (half_d == 0) ? 4 : 7;
                    for (int b = b_beg; b < b_end; ++b) {
                        f32x8_t b_acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                        #pragma unroll
                        for (int kt = 0; kt < 4; ++kt) {
                            const int d_off = b * 64 + kt * 16;
                            b_acc = wmma_f32_16x16x16_fp8_fp8_w32(
                                load_wmma_a_fp8_gfx12(&sh.main.q_fp8[my_h_base][d_off], NOPE_PAD, lane_id),
                                load_wmma_b_nt_fp8_gfx12(&sh.main.kv_fp8[n_tile_base][d_off], NOPE_PAD, lane_id), b_acc);
                        }
                        const float k_s = sh.main.kv_sc[n_tile_base + col][b];
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) qk_tot[i] = fmaf(b_acc[i], sh.main.q_sc[my_h_base + rb + i][b] * k_s, qk_tot[i]);
                    }
                    if (half_d != 0) {
                        #pragma unroll
                        for (int kt = 0; kt < 4; ++kt) {
                            qk_tot = wmma_f32_16x16x16_bf16_w32(
                                load_wmma_a_bf16_gfx12(&sh.main.q_rope[my_h_base][kt * 16], ROPE_PAD, lane_id),
                                load_wmma_b_nt_bf16_gfx12(&sh.main.kv_rope[n_tile_base][kt * 16], ROPE_PAD, lane_id), qk_tot);
                        }
                    }
                } else {
                    const int kt_beg = (half_d == 1) ? 16 : 0, kt_end = (half_d == 0) ? 16 : 32;
                    for (int kt = kt_beg; kt < kt_end; ++kt) {
                        qk_tot = wmma_f32_16x16x16_bf16_w32(
                            load_wmma_a_bf16_gfx12(&sh.main.q_bf16[my_h_base][kt * 16], FULL_BF16_PAD, lane_id),
                            load_wmma_b_nt_bf16_gfx12(&sh.main.kv_bf16[n_tile_base][kt * 16], FULL_BF16_PAD, lane_id), qk_tot);
                    }
                }
                if (half_d == -1) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) s_QK[my_h_base + rb + i][n_tile_base + col] = qk_tot[i];
                    __syncthreads();
                } else {
                    if (half_d == 0) {
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) s_QK[my_h_base + rb + i][n_tile_base + col] = qk_tot[i];
                    }
                    __syncthreads();
                    if (half_d == 1) {
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) s_QK[my_h_base + rb + i][n_tile_base + col] += qk_tot[i];
                    }
                    __syncthreads();
                }
            }

            if (tid < h_q_local) {
                const int h = tid;
                float m_ij = -INFINITY;
                #pragma unroll
                for (int n = 0; n < BLOCK_N; ++n) {
                    const float v = s_valid[n] ? (s_QK[h][n] * sm_scale) : -INFINITY;
                    s_QK[h][n] = v;
                    if (v > m_ij) m_ij = v;
                }
                const float m_old = s_m_i[h], m_new = fmaxf(m_old, m_ij);
                const float safe_m = isinf(m_new) ? 0.0f : m_new;
                const float alpha = isinf(m_old) ? 0.0f : expf(m_old - safe_m);
                float l_new = s_l_i[h] * alpha;
                #pragma unroll
                for (int n = 0; n < BLOCK_N; ++n) {
                    const float pw = s_valid[n] ? expf(s_QK[h][n] - safe_m) : 0.0f;
                    l_new += pw;
                    s_P[h][n] = f32_to_bf16_bits_rne(pw);
                }
                s_m_i[h] = m_new; s_l_i[h] = l_new; s_alpha[h] = alpha;
            }
            __syncthreads();

            float my_alpha[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) my_alpha[i] = s_alpha[my_h_base + rb + i];
            #pragma unroll
            for (int nt = 0; nt < TILES_PER_WAVE; ++nt) {
                const int d_col_base = my_d_base + nt * 16;
                #pragma unroll
                for (int i = 0; i < 8; ++i) out_acc[nt][i] *= my_alpha[i];
                #pragma unroll
                for (int kt = 0; kt < N_TILES; ++kt) {
                    bf16x8_t pf = load_wmma_a_bf16_gfx12(&s_P[my_h_base][kt * 16], BLOCK_N + 8, lane_id);
                    bf16x8_t vf;
                    if constexpr (IS_FP8_DS) {
                        if (d_col_base < DSV41_NOPE_DIM) {
                            vf = load_wmma_b_nn_fp8_to_bf16_gfx12(
                                &sh.main.kv_fp8[kt * 16][d_col_base], NOPE_PAD,
                                &sh.main.kv_sc[kt * 16][0], 8, d_col_base >> 6, lane_id);
                        } else {
                            vf = load_wmma_b_nn_bf16_gfx12(&sh.main.kv_rope[kt * 16][d_col_base - DSV41_NOPE_DIM], ROPE_PAD, lane_id);
                        }
                    } else {
                        vf = load_wmma_b_nn_bf16_gfx12(&sh.main.kv_bf16[kt * 16][d_col_base], FULL_BF16_PAD, lane_id);
                    }
                    out_acc[nt] = wmma_f32_16x16x16_bf16_w32(pf, vf, out_acc[nt]);
                }
            }
            __syncthreads();
        }
    };

    const int swa_start = max(swa_indptr[t_id], 0), swa_end = min(swa_indptr[t_id + 1], swa_indices_len);
    process_segment.template operator()<SWA_FP8_DS>(
        swa_cache, swa_indices, swa_start, swa_end,
        num_swa_slots, swa_block_size, swa_stride_blk, swa_stride_tok, swa_scale_off, swa_is_fnuz);
    if constexpr (HAS_EXTRA) {
        const int ex_start = max(extra_indptr[t_id], 0), ex_end = min(extra_indptr[t_id + 1], extra_indices_len);
        process_segment.template operator()<EX_FP8_DS>(
            extra_cache, extra_indices, ex_start, ex_end,
            num_extra_slots, extra_block_size, extra_stride_blk, extra_stride_tok, extra_scale_off, false);
    }

    uint16_t* out_tok = out_bf16 + t_id * stride_ot + static_cast<int64_t>(h_group_base) * stride_oh;
    #pragma unroll
    for (int nt = 0; nt < TILES_PER_WAVE; ++nt) {
        const int d_col = my_d_base + nt * 16 + col;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int h = my_h_base + rb + i;
            if (h < h_q_local) {
                const float inv_l = (s_l_i[h] > 0.0f) ? (1.0f / s_l_i[h]) : 0.0f;
                const float val = out_acc[nt][i] * inv_l;
                if (inv_rope_mode != INV_ROPE_NONE && d_col >= DSV41_NOPE_DIM) sh.out_rope[h][d_col - DSV41_NOPE_DIM] = val;
                else out_tok[static_cast<int64_t>(h) * stride_oh + d_col] = f32_to_bf16_bits_rne(val);
            }
        }
    }
    if (inv_rope_mode != INV_ROPE_NONE) {
        __syncthreads();
        if (tid < h_q_local) {
            const int h = tid;
            const float* cs = cos_sin_cache + inv_rope_pos[t_id] * DSV41_ROPE_DIM;
            float r_buf[DSV41_ROPE_DIM];
            #pragma unroll
            for (int i = 0; i < DSV41_ROPE_DIM; ++i) r_buf[i] = sh.out_rope[h][i];
            apply_inv_rope64_f32(r_buf, cs, inv_rope_mode);
            uint16_t* dst_r = out_tok + static_cast<int64_t>(h) * stride_oh + DSV41_NOPE_DIM;
            #pragma unroll
            for (int i = 0; i < DSV41_ROPE_DIM; ++i) dst_r[i] = f32_to_bf16_bits_rne(r_buf[i]);
        }
    }
}

void launch_dsv41_unified_mla_prefill_wmma(
    const uint16_t* q_bf16,
    const void* swa_cache, const int32_t* swa_indices, const int32_t* swa_indptr,
    const void* extra_cache, const int32_t* extra_indices, const int32_t* extra_indptr,
    const float* attn_sink, const int64_t* inv_rope_pos, const float* cos_sin_cache,
    uint16_t* out_bf16, float sm_scale, int num_tokens, int h_q,
    int64_t num_swa_slots, int64_t swa_bs, int64_t swa_sblk, int64_t swa_stok,
    int swa_scale_off, bool swa_is_fp8_ds, bool swa_is_fnuz,
    int64_t num_ex_slots, int64_t ex_bs, int64_t ex_sblk, int64_t ex_stok,
    int ex_scale_off, bool ex_is_fp8_ds,
    int swa_indices_len, int ex_indices_len,
    int64_t stride_qt, int64_t stride_qh, int64_t stride_ot, int64_t stride_oh,
    bool has_extra, bool has_sink, int inv_rope_mode, hipStream_t stream
) {
    if (num_tokens <= 0 || h_q <= 0) return;
    dim3 grid(num_tokens, (h_q + 15) / 16);
    #define LAUNCH_V2(HPAD, WM, WD, BN, EX, SINK, SFP8, EFP8)         hipLaunchKernelGGL((dsv41_unified_mla_prefill_wmma_v2_kernel<HPAD, WM, WD, BN, EX, SINK, SFP8, EFP8>),             grid, dim3((WM) * (WD) * 32), 0, stream,             q_bf16, swa_cache, swa_indices, swa_indptr, extra_cache, extra_indices, extra_indptr,             attn_sink, inv_rope_pos, cos_sin_cache, out_bf16, sm_scale, h_q,             num_swa_slots, swa_bs, swa_sblk, swa_stok, swa_scale_off, swa_is_fnuz,             num_ex_slots, ex_bs, ex_sblk, ex_stok, ex_scale_off, swa_indices_len, ex_indices_len,             stride_qt, stride_qh, stride_ot, stride_oh, inv_rope_mode)
    #define DISPATCH_V2(HPAD, WM, WD, BN)         if (has_extra && has_sink && swa_is_fp8_ds && ex_is_fp8_ds)        { LAUNCH_V2(HPAD, WM, WD, BN, true,  true,  true,  true);  }         else if (!has_extra && has_sink && swa_is_fp8_ds)                  { LAUNCH_V2(HPAD, WM, WD, BN, false, true,  true,  true);  }         else if (has_extra && !has_sink && swa_is_fp8_ds && ex_is_fp8_ds)  { LAUNCH_V2(HPAD, WM, WD, BN, true,  false, true,  true);  }         else if (!has_extra && !has_sink && swa_is_fp8_ds)                 { LAUNCH_V2(HPAD, WM, WD, BN, false, false, true,  true);  }         else if (has_extra && has_sink && !swa_is_fp8_ds && !ex_is_fp8_ds) { LAUNCH_V2(HPAD, WM, WD, BN, true,  true,  false, false); }         else if (!has_extra && has_sink && !swa_is_fp8_ds)                 { LAUNCH_V2(HPAD, WM, WD, BN, false, true,  false, false); }         else if (has_extra && !has_sink && !swa_is_fp8_ds && !ex_is_fp8_ds){ LAUNCH_V2(HPAD, WM, WD, BN, true,  false, false, false); }         else                                                               { LAUNCH_V2(HPAD, WM, WD, BN, false, false, false, false); }
    // Tile head groups of 16 via grid.y -> <= 34.5 KB LDS (FP8 KV) and <= 53.7 KB LDS (BF16 KV)
    // across ALL TP sizes (TP1/2/4/8), well below gfx1201's 65,536-byte hardware LDS limit!
    DISPATCH_V2(16, 1, 4, 32);
    #undef DISPATCH_V2
    #undef LAUNCH_V2
}

}  // namespace dsv41_rdna4_p2
