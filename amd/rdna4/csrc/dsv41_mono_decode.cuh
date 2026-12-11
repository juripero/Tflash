#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "dsv41_e8m0_3d_loader.cuh"
#include "dsv41_radix_top512_w32.cuh"

namespace dsv41_rdna4_p2 {

// Phase 3 Persistent Wave32 MonoKernel hardware constants (Radeon AI PRO R9700 / gfx1201)
constexpr int DSV41_MONO_PERSISTENT_CTAS = 64;   // 64 CUs on R9700
constexpr int DSV41_MONO_BLOCK_THREADS = 256;    // 8 Wave32 waves per CTA
constexpr int DSV41_MONO_MAX_BATCH = 96;         // Concurrency up to 16 x next_n=6 (MTP)
constexpr int DSV41_META_PACK_MAX_ROWS = 128;    // 1-launch meta/topk packer supports M <= 128
constexpr int DSV41_MOE_GROUP_MAX_PICKS = 640;   // Device-side MoE grouping supports P <= 640 (96 * 6 = 576)

// ---------------------------------------------------------------------------
// Host C++17 exact reference for 1-launch Top-K physical slot packing
// Mirrors `compute_global_topk_ragged_indices_and_indptr` in vLLM amd/rocm.py
// ---------------------------------------------------------------------------
inline void host_emulate_topk_pack_1launch(
    const int32_t* topk_indices,      // [num_tokens, topk]
    const int32_t* token_to_req,      // [num_tokens]
    const int32_t* block_table,       // [num_reqs, max_blocks]
    const uint8_t* is_valid_token,    // [num_tokens] bool
    int num_tokens,
    int topk,
    int max_blocks,
    int block_size,
    int32_t* out_ragged,              // [num_tokens * topk]
    int32_t* out_indptr,              // [num_tokens + 1]
    int32_t* out_lens                 // [num_tokens]
) {
    int32_t running = 0;
    out_indptr[0] = 0;
    for (int t = 0; t < num_tokens; ++t) {
        int32_t cnt = 0;
        if (is_valid_token[t]) {
            const int32_t* row = topk_indices + static_cast<int64_t>(t) * topk;
            for (int i = 0; i < topk; ++i) {
                if (row[i] >= 0) cnt += 1;
            }
        }
        out_lens[t] = cnt;
        const int32_t req = token_to_req[t];
        const int32_t* bt = block_table + static_cast<int64_t>(req) * max_blocks;
        const int32_t* row = topk_indices + static_cast<int64_t>(t) * topk;
        int32_t w = running;
        if (is_valid_token[t]) {
            for (int i = 0; i < topk; ++i) {
                int32_t local_idx = row[i];
                if (local_idx >= 0) {
                    int32_t b_idx = local_idx / block_size;
                    int32_t b_off = local_idx % block_size;
                    int32_t phys = (b_idx < max_blocks) ? bt[b_idx] : 0;
                    out_ragged[w++] = phys * block_size + b_off;
                }
            }
        }
        running += cnt;
        out_indptr[t + 1] = running;
    }
}

// ---------------------------------------------------------------------------
// Host C++17 exact reference for 1-launch SWA dense-to-ragged graph-buffer pack
// Mirrors `build_ragged_indices_from_dense` + `_copy_ragged_to_graph_buffers`
// ---------------------------------------------------------------------------
inline void host_emulate_swa_dense_to_ragged_1launch(
    const int32_t* dense_indices,     // [num_tokens, row_width]
    const int32_t* lens,              // [num_tokens]
    int num_tokens,
    int row_width,
    int32_t* out_ragged_buf,          // persistent graph buffer [>= num_tokens * row_width]
    int32_t* out_indptr_buf           // persistent graph buffer [>= num_tokens + 1]
) {
    int32_t running = 0;
    out_indptr_buf[0] = 0;
    for (int t = 0; t < num_tokens; ++t) {
        int32_t l = std::max(0, std::min(lens[t], row_width));
        const int32_t* src = dense_indices + static_cast<int64_t>(t) * row_width;
        for (int i = 0; i < l; ++i) {
            out_ragged_buf[running + i] = src[i];
        }
        running += l;
        out_indptr_buf[t + 1] = running;
    }
}

// ---------------------------------------------------------------------------
// Host C++17 exact reference for Persistent Wave32 Unified Attention Decode MonoKernel
// Zero-copy 64-bit 3D 584-byte E8M0 + Unified [SWA, Extra, Sink] + Fused 64-dim Inv-RoPE
// ---------------------------------------------------------------------------
inline void host_emulate_dsv41_mono_attn_decode(
    const uint16_t* q_bf16,           // [T, H_Q, 512]
    const void* swa_cache,            // 3D strided 584B uint8 OR BF16
    const int32_t* swa_indices,
    const int32_t* swa_indptr,
    const void* extra_cache,
    const int32_t* extra_indices,
    const int32_t* extra_indptr,
    const float* attn_sink,
    const int64_t* inv_rope_pos,
    const float* cos_sin_cache,
    float sm_scale,
    int num_tokens,
    int h_q,
    int64_t num_swa_slots,
    int64_t swa_bs,
    int64_t swa_sblk,
    int64_t swa_stok,
    int swa_scale_off,
    bool swa_is_fp8_ds,
    bool swa_is_fnuz,
    int64_t num_ex_slots,
    int64_t ex_bs,
    int64_t ex_sblk,
    int64_t ex_stok,
    int ex_scale_off,
    bool ex_is_fp8_ds,
    bool has_extra,
    bool has_sink,
    int inv_rope_mode,
    uint16_t* out_bf16                // [T, H_Q, 512]
) {
    std::vector<float> q_row(DSV41_HEAD_DIM);
    std::vector<float> kv_row(DSV41_HEAD_DIM);
    std::vector<float> acc(DSV41_HEAD_DIM);

    auto load_row = [&](const void* cache, int64_t slot, int64_t bs, int64_t sblk, int64_t stok,
                        int scale_off, bool is_fp8_ds, bool is_fnuz) {
        if (is_fp8_ds) {
            const uint8_t* ptr = kv_3d_token_ptr(static_cast<const uint8_t*>(cache), slot, bs, sblk, stok);
            for (int d = 0; d < DSV41_HEAD_DIM; ++d) {
                kv_row[d] = bf16_bits_to_f32(decode_fp8_ds_mla_elem_to_bf16(ptr, d, scale_off, is_fnuz));
            }
        } else {
            const uint16_t* ptr = kv_3d_token_ptr(static_cast<const uint16_t*>(cache), slot, bs, sblk, stok);
            for (int d = 0; d < DSV41_HEAD_DIM; ++d) kv_row[d] = bf16_bits_to_f32(ptr[d]);
        }
    };

    for (int t = 0; t < num_tokens; ++t) {
        for (int h = 0; h < h_q; ++h) {
            const uint16_t* qh = q_bf16 + (static_cast<int64_t>(t) * h_q + h) * DSV41_HEAD_DIM;
            for (int d = 0; d < DSV41_HEAD_DIM; ++d) q_row[d] = bf16_bits_to_f32(qh[d]);

            float m_i = has_sink ? attn_sink[h] : -INFINITY;
            float l_i = has_sink ? 1.0f : 0.0f;
            std::fill(acc.begin(), acc.end(), 0.0f);

            auto visit = [&](const void* cache, const int32_t* idx_arr, int s0, int s1,
                             int64_t nslots, int64_t bs, int64_t sblk, int64_t stok,
                             int sc_off, bool fp8_ds, bool fnuz) {
                for (int p = s0; p < s1; ++p) {
                    int32_t sl = idx_arr[p];
                    if (sl < 0 || static_cast<int64_t>(sl) >= nslots) continue;
                    load_row(cache, sl, bs, sblk, stok, sc_off, fp8_ds, fnuz);
                    float dot = 0.0f;
                    for (int d = 0; d < DSV41_HEAD_DIM; ++d) dot += q_row[d] * kv_row[d];
                    float logit = dot * sm_scale;
                    float m_new = std::fmax(m_i, logit);
                    float alpha = std::isinf(m_i) ? 0.0f : std::exp(m_i - m_new);
                    float pw = std::exp(logit - m_new);
                    l_i = l_i * alpha + pw;
                    m_i = m_new;
                    for (int d = 0; d < DSV41_HEAD_DIM; ++d) acc[d] = acc[d] * alpha + pw * kv_row[d];
                }
            };

            visit(swa_cache, swa_indices, swa_indptr[t], swa_indptr[t + 1],
                  num_swa_slots, swa_bs, swa_sblk, swa_stok, swa_scale_off, swa_is_fp8_ds, swa_is_fnuz);
            if (has_extra) {
                visit(extra_cache, extra_indices, extra_indptr[t], extra_indptr[t + 1],
                      num_ex_slots, ex_bs, ex_sblk, ex_stok, ex_scale_off, ex_is_fp8_ds, false);
            }

            float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
            for (int d = 0; d < DSV41_HEAD_DIM; ++d) acc[d] *= inv_l;

            if (inv_rope_mode != INV_ROPE_NONE && inv_rope_pos != nullptr && cos_sin_cache != nullptr) {
                float r_buf[DSV41_ROPE_DIM];
                for (int i = 0; i < DSV41_ROPE_DIM; ++i) r_buf[i] = acc[DSV41_NOPE_DIM + i];
                apply_inv_rope64_f32(r_buf, cos_sin_cache + inv_rope_pos[t] * DSV41_ROPE_DIM, inv_rope_mode);
                for (int i = 0; i < DSV41_ROPE_DIM; ++i) acc[DSV41_NOPE_DIM + i] = r_buf[i];
            }

            uint16_t* dst = out_bf16 + (static_cast<int64_t>(t) * h_q + h) * DSV41_HEAD_DIM;
            for (int d = 0; d < DSV41_HEAD_DIM; ++d) dst[d] = f32_to_bf16_bits_rne(acc[d]);
        }
    }
}

}  // namespace dsv41_rdna4_p2
