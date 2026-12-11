// Phase 3B: Persistent 64-CTA Wave32 Unified Attention Decode MonoKernel for AMD RDNA4
//
// Targets vLLM v0.34 DeepSeek-V4.1-Flash decode (`B in [1, 16]` across TP=1/2/4/8):
//   - Persistent Grid = min(64, B * num_splits * ceil(H_q / 8)) workgroups (256 threads = 8 Wave32 waves).
//   - 1 query head per Wave32 wave -> 512 / 32 = 16 dims/lane (32 VGPRs/lane for Q + acc, zero spill!).
//   - Zero-copy 64-bit 3D strided 584-byte E8M0 `fp8_ds_mla` (or dense BF16) loads shared across
//     all 8 Wave32 heads in LDS (`s_kv[512]` = 2 KB LDS -> max occupancy on R9700!).
//   - Unified online softmax over [SWA ragged, compressed Top-K ragged, attn_sink].
//   - Fused 64-dim Inverse RoPE epilogue (NeoX or Interleaved) on store:
//       * When `num_splits == 1`: single launch writes rotated BF16 output directly!
//       * When `num_splits > 1`: Stage 2 1-wave-per-head LSE reduce applies fused 64-dim Inverse RoPE!

#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include "dsv41_e8m0_3d_loader.cuh"
#include "dsv41_mono_decode_hip.cuh"

namespace dsv41_rdna4_p2 {

__device__ __forceinline__ float dsv41_wave32_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
    return v;
}

template <bool HAS_EXTRA, bool HAS_SINK, bool SWA_FP8_DS, bool EX_FP8_DS>
__global__ void __launch_bounds__(256, 2)
dsv41_mono_attn_decode_persistent_w32_kernel(
    const uint16_t* __restrict__ q_bf16,        // [B, H_Q, 512]
    const void* __restrict__ swa_cache,         // 3D strided 584B uint8 OR BF16
    const int32_t* __restrict__ swa_indices,
    const int32_t* __restrict__ swa_indptr,
    const void* __restrict__ extra_cache,
    const int32_t* __restrict__ extra_indices,
    const int32_t* __restrict__ extra_indptr,
    const float* __restrict__ attn_sink,
    const int64_t* __restrict__ inv_rope_pos,
    const float* __restrict__ cos_sin_cache,
    float* __restrict__ partial_out_f32,        // [B, num_splits, H_Q, 512] (if num_splits > 1)
    float* __restrict__ partial_lse_f32,        // [B, num_splits, H_Q]      (if num_splits > 1)
    uint16_t* __restrict__ direct_out_bf16,     // [B, H_Q, 512]             (if num_splits == 1)
    float sm_scale,
    int batch_size,
    int h_q,
    int num_splits,
    int64_t num_swa_slots,
    int64_t swa_bs,
    int64_t swa_sblk,
    int64_t swa_stok,
    int swa_scale_off,
    bool swa_is_fnuz,
    int64_t num_ex_slots,
    int64_t ex_bs,
    int64_t ex_sblk,
    int64_t ex_stok,
    int ex_scale_off,
    int swa_indices_len,
    int ex_indices_len,
    int64_t stride_qt,
    int64_t stride_qh,
    int64_t stride_ot,
    int64_t stride_oh,
    int inv_rope_mode
) {
    constexpr int ELEMS = DSV41_HEAD_DIM / 32;  // 16 dims/lane
    const int tid = threadIdx.x;
    const int wave_id = tid >> 5;  // 0..7 -> 1 head per wave
    const int lane_id = tid & 31;  // 0..31 -> dims [lane_id + 32*e]

    const int num_h_tiles = (h_q + 7) >> 3;
    const int total_tiles = batch_size * num_splits * num_h_tiles;

    __shared__ float s_kv[DSV41_HEAD_DIM];          // 2 KB: shared across 8 query heads!
    __shared__ float s_rope_scratch[8][DSV41_ROPE_DIM]; // 2 KB: fused inv-RoPE for direct path

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int h_tile = tile % num_h_tiles;
        const int rem = tile / num_h_tiles;
        const int s_id = rem % num_splits;
        const int b = rem / num_splits;

        const int h = h_tile * 8 + wave_id;
        const bool active_head = (h < h_q);

        // 1. Load Q[b, h, :] into Wave32 VGPRs (16 floats/lane)
        float q_v[ELEMS];
        if (active_head) {
            const uint16_t* qh = q_bf16 + static_cast<int64_t>(b) * stride_qt + static_cast<int64_t>(h) * stride_qh;
            #pragma unroll
            for (int e = 0; e < ELEMS; ++e) q_v[e] = bf16_bits_to_f32(qh[lane_id + e * 32]);
        } else {
            #pragma unroll
            for (int e = 0; e < ELEMS; ++e) q_v[e] = 0.0f;
        }

        // 2. Partition [0 .. swa_len + ex_len) across num_splits
        const int swa_start = max(swa_indptr[b], 0);
        const int swa_end = min(swa_indptr[b + 1], swa_indices_len);
        const int swa_len = max(swa_end - swa_start, 0);

        int ex_start = 0, ex_end = 0, ex_len = 0;
        if constexpr (HAS_EXTRA) {
            ex_start = max(extra_indptr[b], 0);
            ex_end = min(extra_indptr[b + 1], ex_indices_len);
            ex_len = max(ex_end - ex_start, 0);
        }
        const int total_len = swa_len + ex_len;
        const int per_split = (total_len + num_splits - 1) / num_splits;
        const int g_lo = s_id * per_split;
        const int g_hi = min(g_lo + per_split, total_len);

        float m_i = (HAS_SINK && s_id == 0 && active_head) ? attn_sink[h] : -INFINITY;
        float l_i = (HAS_SINK && s_id == 0 && active_head) ? 1.0f : 0.0f;
        float acc[ELEMS];
        #pragma unroll
        for (int e = 0; e < ELEMS; ++e) acc[e] = 0.0f;

        auto stream_range = [&]<bool IS_FP8_DS>(
            const void* cache_ptr, const int32_t* idx_arr,
            int r_start, int r_end, int64_t nslots, int64_t bs, int64_t sblk, int64_t stok,
            int sc_off, bool is_fnuz
        ) {
            for (int pos = r_start; pos < r_end; ++pos) {
                const int32_t sl = idx_arr[pos];
                if (sl < 0 || static_cast<int64_t>(sl) >= nslots) continue;

                // All 256 threads cooperatively decode 1 token [512] into LDS (2 dims/thread!)
                if constexpr (IS_FP8_DS) {
                    const uint8_t* row_u8 = kv_3d_token_ptr(
                        static_cast<const uint8_t*>(cache_ptr), static_cast<int64_t>(sl), bs, sblk, stok
                    );
                    #pragma unroll
                    for (int d = tid; d < DSV41_HEAD_DIM; d += 256) {
                        if (d < DSV41_NOPE_DIM) {
                            float xf = is_fnuz ? fp8_e4m3fnuz_to_f32(row_u8[d]) : fp8_e4m3fn_to_f32(row_u8[d]);
                            s_kv[d] = xf * decode_e8m0_scale(row_u8[sc_off + (d >> 6)]);
                        } else {
                            const uint16_t* rp = reinterpret_cast<const uint16_t*>(row_u8 + DSV41_NOPE_DIM);
                            s_kv[d] = bf16_bits_to_f32(rp[d - DSV41_NOPE_DIM]);
                        }
                    }
                } else {
                    const uint16_t* row_u16 = kv_3d_token_ptr(
                        static_cast<const uint16_t*>(cache_ptr), static_cast<int64_t>(sl), bs, sblk, stok
                    );
                    #pragma unroll
                    for (int d = tid; d < DSV41_HEAD_DIM; d += 256) {
                        s_kv[d] = bf16_bits_to_f32(row_u16[d]);
                    }
                }
                __syncthreads();

                if (active_head) {
                    float pdot = 0.0f;
                    #pragma unroll
                    for (int e = 0; e < ELEMS; ++e) pdot += q_v[e] * s_kv[lane_id + e * 32];
                    const float logit = dsv41_wave32_sum(pdot) * sm_scale;
                    const float m_new = fmaxf(m_i, logit);
                    const float alpha = isinf(m_i) ? 0.0f : expf(m_i - m_new);
                    const float pw = expf(logit - m_new);
                    l_i = l_i * alpha + pw;
                    m_i = m_new;
                    #pragma unroll
                    for (int e = 0; e < ELEMS; ++e) acc[e] = acc[e] * alpha + pw * s_kv[lane_id + e * 32];
                }
                __syncthreads();
            }
        };

        if (g_lo < g_hi) {
            int swa_s = swa_start + min(g_lo, swa_len);
            int swa_e = swa_start + min(g_hi, swa_len);
            if (swa_s < swa_e) {
                stream_range.template operator()<SWA_FP8_DS>(
                    swa_cache, swa_indices, swa_s, swa_e,
                    num_swa_slots, swa_bs, swa_sblk, swa_stok, swa_scale_off, swa_is_fnuz
                );
            }
            if constexpr (HAS_EXTRA) {
                int ex_s = ex_start + max(g_lo - swa_len, 0);
                int ex_e = ex_start + max(g_hi - swa_len, 0);
                if (ex_s < ex_e) {
                    stream_range.template operator()<EX_FP8_DS>(
                        extra_cache, extra_indices, ex_s, ex_e,
                        num_ex_slots, ex_bs, ex_sblk, ex_stok, ex_scale_off, false
                    );
                }
            }
        }

        // 3. Store output
        if (active_head) {
            const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
            if (num_splits == 1) {
                uint16_t* dst = direct_out_bf16 + static_cast<int64_t>(b) * stride_ot + static_cast<int64_t>(h) * stride_oh;
                // Dims 0..447 (e = 0..13): pure NoPE direct write
                #pragma unroll
                for (int e = 0; e < 14; ++e) {
                    dst[lane_id + e * 32] = f32_to_bf16_bits_rne(acc[e] * inv_l);
                }
                // Dims 448..511 (e = 14, 15): RoPE tail with optional fused 64-dim Inverse RoPE
                if (inv_rope_mode == INV_ROPE_NONE) {
                    dst[448 + lane_id] = f32_to_bf16_bits_rne(acc[14] * inv_l);
                    dst[480 + lane_id] = f32_to_bf16_bits_rne(acc[15] * inv_l);
                } else {
                    const float* cs = cos_sin_cache + inv_rope_pos[b] * DSV41_ROPE_DIM;
                    const float c_v = cs[lane_id];
                    const float s_v = cs[32 + lane_id];
                    if (inv_rope_mode == INV_ROPE_NEOX) {
                        const float x0 = acc[14] * inv_l;
                        const float x1 = acc[15] * inv_l;
                        dst[448 + lane_id] = f32_to_bf16_bits_rne(x0 * c_v + x1 * s_v);
                        dst[480 + lane_id] = f32_to_bf16_bits_rne(x1 * c_v - x0 * s_v);
                    } else {
                        // Interleaved: stage 64 floats in wave's 256B LDS row to pair (2*i, 2*i+1) cleanly
                        s_rope_scratch[wave_id][lane_id] = acc[14] * inv_l;
                        s_rope_scratch[wave_id][32 + lane_id] = acc[15] * inv_l;
                        __syncwarp();
                        const float x0 = s_rope_scratch[wave_id][2 * lane_id];
                        const float x1 = s_rope_scratch[wave_id][2 * lane_id + 1];
                        dst[448 + 2 * lane_id]     = f32_to_bf16_bits_rne(x0 * c_v + x1 * s_v);
                        dst[448 + 2 * lane_id + 1] = f32_to_bf16_bits_rne(x1 * c_v - x0 * s_v);
                    }
                }
            } else {
                float* po = partial_out_f32 + ((static_cast<int64_t>(b) * num_splits + s_id) * h_q + h) * DSV41_HEAD_DIM;
                #pragma unroll
                for (int e = 0; e < ELEMS; ++e) po[lane_id + e * 32] = acc[e] * inv_l;
                if (lane_id == 0) {
                    partial_lse_f32[(b * num_splits + s_id) * h_q + h] =
                        (l_i > 0.0f) ? (m_i + logf(fmaxf(l_i, 1e-12f))) : -INFINITY;
                }
            }
        }
        __syncthreads();
    }
}

// Stage 2: 1 Wave32 per (b, h) LSE reduction + fused 64-dim Inverse RoPE epilogue
__global__ void __launch_bounds__(32, 4)
dsv41_mono_attn_split_reduce_invrope_w32_kernel(
    const float* __restrict__ partial_out_f32,  // [B, num_splits, H_Q, 512]
    const float* __restrict__ partial_lse_f32,  // [B, num_splits, H_Q]
    const int64_t* __restrict__ inv_rope_pos,
    const float* __restrict__ cos_sin_cache,
    uint16_t* __restrict__ out_bf16,            // [B, H_Q, 512]
    int h_q,
    int num_splits,
    int64_t stride_ot,
    int64_t stride_oh,
    int inv_rope_mode
) {
    constexpr int ELEMS = DSV41_HEAD_DIM / 32;  // 16
    const int b = blockIdx.x;
    const int h = blockIdx.y;
    const int lane_id = threadIdx.x;  // 0..31

    __shared__ float s_rope[DSV41_ROPE_DIM];

    float m_g = -INFINITY;
    for (int s = 0; s < num_splits; ++s) {
        m_g = fmaxf(m_g, partial_lse_f32[(b * num_splits + s) * h_q + h]);
    }
    const float safe_m = isinf(m_g) ? 0.0f : m_g;

    float denom = 0.0f;
    float acc[ELEMS];
    #pragma unroll
    for (int e = 0; e < ELEMS; ++e) acc[e] = 0.0f;

    for (int s = 0; s < num_splits; ++s) {
        const float ls = partial_lse_f32[(b * num_splits + s) * h_q + h];
        const float w = isinf(ls) ? 0.0f : expf(ls - safe_m);
        denom += w;
        const float* po = partial_out_f32 + ((static_cast<int64_t>(b) * num_splits + s) * h_q + h) * DSV41_HEAD_DIM;
        #pragma unroll
        for (int e = 0; e < ELEMS; ++e) acc[e] += w * po[lane_id + e * 32];
    }

    const float inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    uint16_t* dst = out_bf16 + static_cast<int64_t>(b) * stride_ot + static_cast<int64_t>(h) * stride_oh;

    #pragma unroll
    for (int e = 0; e < 14; ++e) dst[lane_id + e * 32] = f32_to_bf16_bits_rne(acc[e] * inv_d);

    if (inv_rope_mode == INV_ROPE_NONE) {
        dst[448 + lane_id] = f32_to_bf16_bits_rne(acc[14] * inv_d);
        dst[480 + lane_id] = f32_to_bf16_bits_rne(acc[15] * inv_d);
    } else {
        const float* cs = cos_sin_cache + inv_rope_pos[b] * DSV41_ROPE_DIM;
        const float c_v = cs[lane_id];
        const float s_v = cs[32 + lane_id];
        if (inv_rope_mode == INV_ROPE_NEOX) {
            const float x0 = acc[14] * inv_d;
            const float x1 = acc[15] * inv_d;
            dst[448 + lane_id] = f32_to_bf16_bits_rne(x0 * c_v + x1 * s_v);
            dst[480 + lane_id] = f32_to_bf16_bits_rne(x1 * c_v - x0 * s_v);
        } else {
            s_rope[lane_id] = acc[14] * inv_d;
            s_rope[32 + lane_id] = acc[15] * inv_d;
            __syncwarp();
            const float x0 = s_rope[2 * lane_id];
            const float x1 = s_rope[2 * lane_id + 1];
            dst[448 + 2 * lane_id]     = f32_to_bf16_bits_rne(x0 * c_v + x1 * s_v);
            dst[448 + 2 * lane_id + 1] = f32_to_bf16_bits_rne(x1 * c_v - x0 * s_v);
        }
    }
}

void launch_dsv41_mono_attn_decode_persistent_w32(
    const uint16_t* q_bf16,
    const void* swa_cache, const int32_t* swa_indices, const int32_t* swa_indptr,
    const void* extra_cache, const int32_t* extra_indices, const int32_t* extra_indptr,
    const float* attn_sink, const int64_t* inv_rope_pos, const float* cos_sin_cache,
    float* partial_out_f32, float* partial_lse_f32, uint16_t* out_bf16,
    float sm_scale, int batch_size, int h_q, int num_splits,
    int64_t num_swa_slots, int64_t swa_bs, int64_t swa_sblk, int64_t swa_stok,
    int swa_scale_off, bool swa_is_fp8_ds, bool swa_is_fnuz,
    int64_t num_ex_slots, int64_t ex_bs, int64_t ex_sblk, int64_t ex_stok,
    int ex_scale_off, bool ex_is_fp8_ds,
    int swa_indices_len, int ex_indices_len,
    int64_t stride_qt, int64_t stride_qh, int64_t stride_ot, int64_t stride_oh,
    bool has_extra, bool has_sink, int inv_rope_mode, hipStream_t stream
) {
    const int num_h_tiles = (h_q + 7) >> 3;
    const int total_tiles = batch_size * num_splits * num_h_tiles;
    const int grid_x = (total_tiles < DSV41_MONO_PERSISTENT_CTAS) ? total_tiles : DSV41_MONO_PERSISTENT_CTAS;

    #define LAUNCH_MONO_A(EX, SINK, SFP8, EFP8) \
        hipLaunchKernelGGL( \
            (dsv41_mono_attn_decode_persistent_w32_kernel<EX, SINK, SFP8, EFP8>), \
            dim3(grid_x), dim3(DSV41_MONO_BLOCK_THREADS), 0, stream, \
            q_bf16, swa_cache, swa_indices, swa_indptr, \
            extra_cache, extra_indices, extra_indptr, attn_sink, inv_rope_pos, cos_sin_cache, \
            partial_out_f32, partial_lse_f32, out_bf16, sm_scale, batch_size, h_q, num_splits, \
            num_swa_slots, swa_bs, swa_sblk, swa_stok, swa_scale_off, swa_is_fnuz, \
            num_ex_slots, ex_bs, ex_sblk, ex_stok, ex_scale_off, \
            swa_indices_len, ex_indices_len, stride_qt, stride_qh, stride_ot, stride_oh, inv_rope_mode \
        )

    if (has_extra && has_sink && swa_is_fp8_ds && ex_is_fp8_ds)        { LAUNCH_MONO_A(true,  true,  true,  true);  }
    else if (!has_extra && has_sink && swa_is_fp8_ds)                  { LAUNCH_MONO_A(false, true,  true,  true);  }
    else if (has_extra && !has_sink && swa_is_fp8_ds && ex_is_fp8_ds)  { LAUNCH_MONO_A(true,  false, true,  true);  }
    else if (!has_extra && !has_sink && swa_is_fp8_ds)                 { LAUNCH_MONO_A(false, false, true,  true);  }
    else if (has_extra && has_sink && !swa_is_fp8_ds && !ex_is_fp8_ds) { LAUNCH_MONO_A(true,  true,  false, false); }
    else if (!has_extra && has_sink && !swa_is_fp8_ds)                 { LAUNCH_MONO_A(false, true,  false, false); }
    else if (has_extra && !has_sink && !swa_is_fp8_ds && !ex_is_fp8_ds){ LAUNCH_MONO_A(true,  false, false, false); }
    else                                                               { LAUNCH_MONO_A(false, false, false, false); }
    #undef LAUNCH_MONO_A

    if (num_splits > 1) {
        hipLaunchKernelGGL(
            dsv41_mono_attn_split_reduce_invrope_w32_kernel,
            dim3(batch_size, h_q), dim3(32), 0, stream,
            partial_out_f32, partial_lse_f32, inv_rope_pos, cos_sin_cache, out_bf16,
            h_q, num_splits, stride_ot, stride_oh, inv_rope_mode
        );
    }
}

}  // namespace dsv41_rdna4_p2
