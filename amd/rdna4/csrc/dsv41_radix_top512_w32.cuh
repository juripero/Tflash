#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define DSV41_RADIX2_HD __host__ __device__ __forceinline__
#else
#define DSV41_RADIX2_HD inline
#endif

namespace dsv41_rdna4_p2 {

// Order-preserving full 32-bit IEEE-754 float -> uint32 radix key
DSV41_RADIX2_HD uint32_t f32_to_ordered_u32(float x) {
    if (!std::isfinite(x)) return 0u;
    if (x == 0.0f) x = 0.0f;
    uint32_t u;
    std::memcpy(&u, &x, sizeof(uint32_t));
    uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

// Host exact reference of Zero-(-inf)-Contention Adaptive Exact 32-bit Wave32 Radix Top-K.
// Explicitly skips `!isfinite(v)` BEFORE histogramming so sparse/masked `-inf` entries
// incur ZERO atomic contention.
inline void host_dsv41_radix_topk_row(
    const float* logits,
    const int32_t* tok_id_map,  // optional [num_items]; nullptr -> output raw col index
    int row_valid_len,          // per-row upper bound (<= num_items)
    int k,
    int32_t* out_indices
) {
    uint32_t hist[256];
    uint32_t total_fin = 0u;
    for (int i = 0; i < row_valid_len; ++i) {
        if (std::isfinite(logits[i])) total_fin += 1u;
    }
    if (total_fin == 0u || k <= 0) {
        for (int j = 0; j < k; ++j) out_indices[j] = -1;
        return;
    }
    const uint32_t target_k = (total_fin < static_cast<uint32_t>(k)) ? total_fin : static_cast<uint32_t>(k);

    uint32_t prefix = 0u, pmask = 0u, gt_total = 0u, tie_budget = 0u;
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        for (int b = 0; b < 256; ++b) hist[b] = 0u;
        for (int i = 0; i < row_valid_len; ++i) {
            if (!std::isfinite(logits[i])) continue;
            uint32_t key = f32_to_ordered_u32(logits[i]);
            if ((key & pmask) == prefix) hist[(key >> shift) & 0xFFu] += 1u;
        }
        const uint32_t rem = target_k - gt_total;
        uint32_t cum = 0u, tb = 0u, gt_pass = 0u;
        for (int b = 255; b >= 0; --b) {
            if (cum + hist[b] >= rem) {
                tb = static_cast<uint32_t>(b);
                gt_pass = cum;
                break;
            }
            cum += hist[b];
        }
        gt_total += gt_pass;
        prefix |= (tb << shift);
        pmask |= (0xFFu << shift);
        tie_budget = target_k - gt_total;
        if (hist[tb] <= tie_budget) break;
    }

    int wpos = 0;
    uint32_t ties = 0u;
    for (int i = 0; i < row_valid_len && wpos < static_cast<int>(target_k); ++i) {
        if (!std::isfinite(logits[i])) continue;
        uint32_t mk = f32_to_ordered_u32(logits[i]) & pmask;
        if (mk > prefix) {
            out_indices[wpos++] = tok_id_map ? tok_id_map[i] : i;
        } else if (mk == prefix && ties < tie_budget) {
            out_indices[wpos++] = tok_id_map ? tok_id_map[i] : i;
            ties += 1u;
        }
    }
    while (wpos < k) out_indices[wpos++] = -1;
}

}  // namespace dsv41_rdna4_p2
