// Phase 3A: 1-Launch Wave32 Metadata & Top-K Packing Kernels for AMD RDNA4 (gfx1200/gfx1201)
//
// Collapses vLLM's multi-launch ROCm metadata prep on RDNA4:
//   1. `dsv41_topk_pack_1launch_w32_kernel`:
//        Replaces 4 launches (`_compute_topk_lens_kernel` + `zeros` + `cumsum` +
//        `_pack_global_topk_ragged_kernel`) in `rocm.py` with 1 single graph-safe launch!
//   2. `dsv41_swa_dense_to_ragged_1launch_w32_kernel`:
//        Replaces `build_ragged_indices_from_dense` + `_copy_ragged_to_graph_buffers`
//        with 1 single launch writing directly into vLLM's persistent graph buffers!

#include <hip/hip_runtime.h>
#include <cstdint>
#include "dsv41_mono_decode_hip.cuh"

namespace dsv41_rdna4_p2 {

// Single-workgroup 1-launch Top-K physical slot packer for B <= 64 decode tokens.
// Uses 256 threads (8 Wave32 waves):
//   Pass 1: Count valid (>=0) topk entries per token -> s_lens[0..num_tokens-1]
//   Pass 2: Exclusive prefix scan in LDS -> out_indptr[0..num_tokens]
//   Pass 3: Compact valid local_idx -> physical block_table slots directly into out_ragged!
__global__ void __launch_bounds__(256, 2)
dsv41_topk_pack_1launch_w32_kernel(
    const int32_t* __restrict__ topk_indices,    // [num_tokens, topk_stride]
    const int32_t* __restrict__ token_to_req,    // [num_tokens]
    const int32_t* __restrict__ block_table,     // [num_reqs, bt_stride]
    const bool* __restrict__ is_valid_token,     // [num_tokens]
    int32_t* __restrict__ out_ragged,            // [num_tokens * topk]
    int32_t* __restrict__ out_indptr,            // [num_tokens + 1]
    int32_t* __restrict__ out_lens,              // [num_tokens]
    int num_tokens,
    int topk,
    int64_t topk_stride,
    int64_t bt_stride,
    int max_blocks,
    int block_size
) {
    const int tid = threadIdx.x;  // 0..255
    const int wave_id = tid >> 5;
    const int lane_id = tid & 31;

    __shared__ int32_t s_lens[DSV41_META_PACK_MAX_ROWS];
    __shared__ int32_t s_indptr[DSV41_META_PACK_MAX_ROWS + 1];
    __shared__ int32_t s_req[DSV41_META_PACK_MAX_ROWS];
    __shared__ uint8_t s_valid_tok[DSV41_META_PACK_MAX_ROWS];

    // 1. Each wave counts valid entries for its assigned tokens (stride 8 waves across num_tokens)
    for (int t = wave_id; t < num_tokens; t += 8) {
        const bool vt = is_valid_token[t];
        int32_t lcnt = 0;
        if (vt) {
            const int32_t* row = topk_indices + static_cast<int64_t>(t) * topk_stride;
            for (int i = lane_id; i < topk; i += 32) {
                if (row[i] >= 0) lcnt += 1;
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) lcnt += __shfl_xor(lcnt, off, 32);
        }
        if (lane_id == 0) {
            s_lens[t] = lcnt;
            s_req[t] = token_to_req[t];
            s_valid_tok[t] = vt ? 1u : 0u;
            out_lens[t] = lcnt;
        }
    }
    __syncthreads();

    // 2. Exclusive prefix scan of s_lens[0..num_tokens-1] -> s_indptr & out_indptr
    if (tid == 0) {
        int32_t acc = 0;
        s_indptr[0] = 0;
        out_indptr[0] = 0;
        for (int t = 0; t < num_tokens; ++t) {
            acc += s_lens[t];
            s_indptr[t + 1] = acc;
            out_indptr[t + 1] = acc;
        }
    }
    __syncthreads();

    // 3. Compact & map valid topk entries to physical slots using Wave32 ballot prefix sums!
    //    Handles sparse/non-contiguous `-1` entries cleanly without assuming dense leading slots.
    for (int t = wave_id; t < num_tokens; t += 8) {
        if (!s_valid_tok[t] || s_lens[t] == 0) continue;
        const int32_t* row = topk_indices + static_cast<int64_t>(t) * topk_stride;
        const int32_t* bt = block_table + static_cast<int64_t>(s_req[t]) * bt_stride;
        int32_t write_base = s_indptr[t];

        for (int i_base = 0; i_base < topk; i_base += 32) {
            const int i = i_base + lane_id;
            const int32_t local_idx = (i < topk) ? row[i] : -1;
            const bool is_ok = (i < topk) && (local_idx >= 0);

            // Wave32 ballot + popcount for lock-free intra-wave compaction
            const uint32_t mask = static_cast<uint32_t>(__ballot(is_ok));
            const uint32_t lower_mask = (lane_id == 0) ? 0u : ((1u << lane_id) - 1u);
            const int lane_off = __popc(mask & lower_mask);
            const int wave_cnt = __popc(mask);

            if (is_ok) {
                const int b_idx = local_idx / block_size;
                const int b_off = local_idx % block_size;
                const int32_t phys_blk = (b_idx < max_blocks) ? bt[b_idx] : 0;
                out_ragged[write_base + lane_off] = phys_blk * block_size + b_off;
            }
            write_base += wave_cnt;
        }
    }
}

// Single-workgroup 1-launch SWA dense-to-ragged packer writing directly into vLLM's
// persistent HIP Graph buffers (`decode_swa_ragged_indices_buffer` & `indptr_buffer`).
__global__ void __launch_bounds__(256, 2)
dsv41_swa_dense_to_ragged_1launch_w32_kernel(
    const int32_t* __restrict__ dense_indices, // [num_tokens, row_width]
    const int32_t* __restrict__ lens,          // [num_tokens]
    int32_t* __restrict__ out_ragged_buf,      // persistent graph buffer
    int32_t* __restrict__ out_indptr_buf,      // persistent graph buffer
    int num_tokens,
    int row_width,
    int64_t dense_stride
) {
    const int tid = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane_id = tid & 31;

    __shared__ int32_t s_lens[DSV41_META_PACK_MAX_ROWS];
    __shared__ int32_t s_indptr[DSV41_META_PACK_MAX_ROWS + 1];

    if (tid < num_tokens) {
        int32_t l = lens[tid];
        s_lens[tid] = (l < 0) ? 0 : ((l > row_width) ? row_width : l);
    }
    __syncthreads();

    if (tid == 0) {
        int32_t acc = 0;
        s_indptr[0] = 0;
        out_indptr_buf[0] = 0;
        for (int t = 0; t < num_tokens; ++t) {
            acc += s_lens[t];
            s_indptr[t + 1] = acc;
            out_indptr_buf[t + 1] = acc;
        }
    }
    __syncthreads();

    for (int t = wave_id; t < num_tokens; t += 8) {
        const int32_t l = s_lens[t];
        const int32_t dst_base = s_indptr[t];
        const int32_t* src = dense_indices + static_cast<int64_t>(t) * dense_stride;
        for (int i = lane_id; i < l; i += 32) {
            out_ragged_buf[dst_base + i] = src[i];
        }
    }
}

void launch_dsv41_topk_pack_1launch_w32(
    const int32_t* topk_indices, const int32_t* token_to_req,
    const int32_t* block_table, const bool* is_valid_token,
    int32_t* out_ragged, int32_t* out_indptr, int32_t* out_lens,
    int num_tokens, int topk, int64_t topk_stride, int64_t bt_stride,
    int max_blocks, int block_size, hipStream_t stream
) {
    hipLaunchKernelGGL(
        dsv41_topk_pack_1launch_w32_kernel,
        dim3(1), dim3(256), 0, stream,
        topk_indices, token_to_req, block_table, is_valid_token,
        out_ragged, out_indptr, out_lens,
        num_tokens, topk, topk_stride, bt_stride, max_blocks, block_size
    );
}

void launch_dsv41_swa_dense_to_ragged_1launch_w32(
    const int32_t* dense_indices, const int32_t* lens,
    int32_t* out_ragged_buf, int32_t* out_indptr_buf,
    int num_tokens, int row_width, int64_t dense_stride, hipStream_t stream
) {
    hipLaunchKernelGGL(
        dsv41_swa_dense_to_ragged_1launch_w32_kernel,
        dim3(1), dim3(256), 0, stream,
        dense_indices, lens, out_ragged_buf, out_indptr_buf,
        num_tokens, row_width, dense_stride
    );
}

}  // namespace dsv41_rdna4_p2
