// Phase 2B: Zero-(-inf)-Contention Adaptive Exact 32-bit Wave32 LDS Histogram-Radix Top-512
// + Coarse Candidate-Block Selector for Anchor Layer 20 on AMD RDNA4 (gfx1200 / gfx1201).
//
// Why this replaces `torch.ops._C.top_k_per_row_decode` on RDNA4:
//   - vLLM's generic ROCm top_k_per_row bins every `-inf` masked logit into a single
//     LDS histogram bin with atomicAdd, creating massive bank/atomic serialization on
//     128K rows where ~87.5% of entries are `-inf`.
//   - This kernel checks `isfinite(v)` FIRST (skipping `-inf` completely before atomicAdd),
//     uses 256 threads = 8 Wave32 waves (1:1 thread-to-bucket, ~1.5 KB LDS), and supports
//     both dense rows (bounded by `seq_lens[row / next_n]`) and compact candidate rows
//     (remapping compact indices -> logical compressed token IDs via `tok_id_map`).

#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include "dsv41_e8m0_3d_loader.cuh"
#include "dsv41_radix_top512_w32.cuh"

namespace dsv41_rdna4_p2 {

__global__ void __launch_bounds__(256, 4)
dsv41_radix_top512_w32_kernel(
    const float* __restrict__ logits,       // [num_rows, row_stride]
    const int32_t* __restrict__ tok_id_map, // optional [num_rows, num_items] (for compact candidates)
    const int32_t* __restrict__ seq_lens,   // optional [batch_size] (for dense rows; nullptr for compact)
    int32_t* __restrict__ out_indices,      // [num_rows, out_stride]
    int num_rows,
    int next_n,
    int num_items,
    int64_t logits_stride,
    int64_t out_stride,
    int k,
    bool seq_lens_is_2d
) {
    const int row = blockIdx.x;
    if (row >= num_rows) return;

    const int tid = threadIdx.x;  // 0..255
    const int wave_id = tid >> 5;
    const int lane_id = tid & 31;
    const int desc_b = 255 - tid;

    const int row_len = (seq_lens != nullptr)
                            ? min(dsv41_indexer_row_end(seq_lens, row, next_n, seq_lens_is_2d), num_items)
                            : num_items;

    const float* r_logits = logits + static_cast<int64_t>(row) * logits_stride;
    const int32_t* r_map = (tok_id_map != nullptr)
                               ? (tok_id_map + static_cast<int64_t>(row) * num_items)
                               : nullptr;
    int32_t* r_out = out_indices + static_cast<int64_t>(row) * out_stride;

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_wave_totals[8];
    __shared__ uint32_t s_total_fin;
    __shared__ uint32_t s_thresh_b;
    __shared__ uint32_t s_gt_pass;
    __shared__ uint32_t s_bcnt;
    __shared__ uint32_t s_wcur;
    __shared__ uint32_t s_tcur;

    if (tid == 0) {
        s_total_fin = 0u;
        s_wcur = 0u;
        s_tcur = 0u;
    }
    __syncthreads();

    uint32_t lfin = 0u;
    for (int i = tid; i < row_len; i += 256) {
        if (isfinite(r_logits[i])) lfin += 1u;
    }
    if (lfin > 0u) atomicAdd(&s_total_fin, lfin);
    __syncthreads();

    const uint32_t total_fin = s_total_fin;
    if (total_fin == 0u || k <= 0) {
        for (int j = tid; j < k; j += 256) r_out[j] = -1;
        return;
    }
    const uint32_t target_k = (total_fin < static_cast<uint32_t>(k)) ? total_fin : static_cast<uint32_t>(k);

    uint32_t prefix = 0u, pmask = 0u, gt_total = 0u, tie_budget = 0u;
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        s_hist[tid] = 0u;
        if (tid == 0) { s_thresh_b = 0u; s_gt_pass = 0u; s_bcnt = 0u; }
        __syncthreads();

        for (int i = tid; i < row_len; i += 256) {
            float v = r_logits[i];
            // Zero-(-inf)-contention: skip non-finite logits completely before atomicAdd!
            if (isfinite(v)) {
                uint32_t key = f32_to_ordered_u32(v);
                if ((key & pmask) == prefix) atomicAdd(&s_hist[(key >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();

        const uint32_t my_cnt = s_hist[desc_b];
        uint32_t val = my_cnt;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            uint32_t n = __shfl_up(val, off, 32);
            if (lane_id >= off) val += n;
        }
        if (lane_id == 31) s_wave_totals[wave_id] = val;
        __syncthreads();

        if (tid == 0) {
            uint32_t run = 0u;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                uint32_t t = s_wave_totals[w];
                s_wave_totals[w] = run;
                run += t;
            }
        }
        __syncthreads();

        const uint32_t rem = target_k - gt_total;
        const uint32_t incl = val + s_wave_totals[wave_id];
        const uint32_t excl = incl - my_cnt;
        if (excl < rem && incl >= rem) {
            s_thresh_b = static_cast<uint32_t>(desc_b);
            s_gt_pass = excl;
            s_bcnt = my_cnt;
        }
        __syncthreads();

        gt_total += s_gt_pass;
        prefix |= (s_thresh_b << shift);
        pmask |= (0xFFu << shift);
        tie_budget = target_k - gt_total;
        if (s_bcnt <= tie_budget) break;
    }

    for (int i = tid; i < row_len; i += 256) {
        float v = r_logits[i];
        if (!isfinite(v)) continue;
        uint32_t mk = f32_to_ordered_u32(v) & pmask;
        bool take = false;
        if (mk > prefix) {
            take = true;
        } else if (mk == prefix) {
            if (atomicAdd(&s_tcur, 1u) < tie_budget) take = true;
        }
        if (take) {
            uint32_t pos = atomicAdd(&s_wcur, 1u);
            if (pos < target_k) r_out[pos] = (r_map != nullptr) ? r_map[i] : i;
        }
    }
    __syncthreads();

    for (int j = static_cast<int>(target_k) + tid; j < k; j += 256) r_out[j] = -1;
}

// Compute block-max coarse scores [num_rows, num_coarse_blocks] from dense logits
// so anchor layer 20 (`candidate_write=True`) can run Wave32 Radix Top-K directly
// to populate `candidate_blocks` without host syncs!
__global__ void dsv41_block_max_pool_logits_w32_kernel(
    const float* __restrict__ logits,       // [num_rows, logits_stride]
    const int32_t* __restrict__ seq_lens,   // [batch_size]
    float* __restrict__ block_scores,       // [num_rows, max_coarse_blocks]
    int num_rows,
    int next_n,
    int num_items,
    int64_t logits_stride,
    int cand_block_size,
    int max_coarse_blocks,
    bool seq_lens_is_2d
) {
    const int row = blockIdx.x;
    const int blk = blockIdx.y * blockDim.x + threadIdx.x;
    if (row >= num_rows || blk >= max_coarse_blocks) return;

    const int row_len = min(dsv41_indexer_row_end(seq_lens, row, next_n, seq_lens_is_2d), num_items);
    const int start = blk * cand_block_size;
    if (start >= row_len) {
        block_scores[static_cast<int64_t>(row) * max_coarse_blocks + blk] = -INFINITY;
        return;
    }
    const int end = min(start + cand_block_size, row_len);
    const float* r_ptr = logits + static_cast<int64_t>(row) * logits_stride;
    float best = -INFINITY;
    for (int i = start; i < end; ++i) {
        float v = r_ptr[i];
        if (v > best) best = v;
    }
    block_scores[static_cast<int64_t>(row) * max_coarse_blocks + blk] = best;
}

void launch_dsv41_radix_top512_w32(
    const float* logits, const int32_t* tok_id_map, const int32_t* seq_lens,
    int32_t* out_indices, int num_rows, int next_n, int num_items,
    int64_t logits_stride, int64_t out_stride, int k, bool seq_lens_is_2d, hipStream_t stream
) {
    hipLaunchKernelGGL(
        dsv41_radix_top512_w32_kernel,
        dim3(num_rows), dim3(256), 0, stream,
        logits, tok_id_map, seq_lens, out_indices,
        num_rows, next_n, num_items, logits_stride, out_stride, k, seq_lens_is_2d
    );
}

void launch_dsv41_select_candidate_blocks_w32(
    const float* logits, const int32_t* seq_lens, float* scratch_block_scores,
    int32_t* out_cand_blocks, int num_rows, int next_n, int num_items,
    int64_t logits_stride, int cand_block_size, int max_coarse_blocks,
    int num_cand_blocks, int64_t out_cand_stride, bool seq_lens_is_2d, hipStream_t stream
) {
    dim3 pool_grid(num_rows, (max_coarse_blocks + 127) / 128);
    hipLaunchKernelGGL(
        dsv41_block_max_pool_logits_w32_kernel,
        pool_grid, dim3(128), 0, stream,
        logits, seq_lens, scratch_block_scores,
        num_rows, next_n, num_items, logits_stride, cand_block_size, max_coarse_blocks, seq_lens_is_2d
    );
    hipLaunchKernelGGL(
        dsv41_radix_top512_w32_kernel,
        dim3(num_rows), dim3(256), 0, stream,
        scratch_block_scores, nullptr, nullptr, out_cand_blocks,
        num_rows, next_n, max_coarse_blocks, max_coarse_blocks, out_cand_stride, num_cand_blocks, false
    );
}

}  // namespace dsv41_rdna4_p2
