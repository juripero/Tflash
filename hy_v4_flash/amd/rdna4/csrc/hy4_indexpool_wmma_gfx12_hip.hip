// Phase 2B + 3B: Native AMD RDNA4 (gfx1200 / gfx1201) HIP FP8 WMMA IndexPool Scorer
// + 1-Launch Zero-(-inf)-Contention Wave32 Radix Select & Expand + Persistent Decode MonoKernel.
//
// Exact byte-for-byte match to `vllm/models/hy_v4_flash/amd/indexpool_ops.py:write_pool`:
//   - Planar-page FP8 cache (`cache_layout="NORMAL"`):
//       * quant bytes: `cache_base + phys_page * page_stride_bytes + row_in_page * 128`
//       * scale fp32:  `cache_base + phys_page * page_stride_bytes + page_size * 128 + row_in_page * 4`
//   - Zero-copy 64-bit addressing (never flattens/clones `k_cache`).
//   - Supports padded head counts `H_IDX in {16, 32, 64}` (`compressed_indexer.py` pads to >= 16 pow2).
//   - `hy4_indexpool_select_expand_w32_kernel` replaces BOTH `select_groups` and `expand_groups`
//     (~12 launches) with 1 single zero-(-inf)-contention Wave32 kernel that outputs sorted,
//     front-packed token indices + open tail group + `-1` padding.

#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include "hy4_rdna4_common_hip.cuh"
#include "hy4_rdna4_wmma_hip.cuh"

namespace hy4_rdna4 {

// ---------------------------------------------------------------------------
// Kernel 1: Phase 2B Native gfx12 FP8 WMMA Planar-Page IndexPool Logits
//   Grid: (num_rows, cdiv(width, 64)), Block: 128 threads (4 Wave32 waves x 16 groups/wave)
// ---------------------------------------------------------------------------
template <int H_IDX, int BLOCK_G = 64>
__global__ void __launch_bounds__(128, 2)
hy4_indexpool_planar_wmma_fp8_kernel(
    const uint8_t* __restrict__ q_fp8,       // [num_rows, H_IDX, 128]
    const uint8_t* __restrict__ k_cache_u8,  // planar-page cache [num_pages, page_size, row_bytes]
    const float* __restrict__ weights,       // [num_rows, H_IDX]
    const int32_t* __restrict__ block_table, // [num_rows, max_pages] (already indexed by owner!)
    const int32_t* __restrict__ upper_bounds,// [num_rows] live group count per query row
    float* __restrict__ out_logits,          // [num_rows, width]
    int num_rows,
    int width,
    int max_pages_per_row,
    int64_t num_pages,
    int64_t page_size,
    int64_t page_stride_bytes
) {
    const int row = blockIdx.x;
    const int g_blk = blockIdx.y;
    if (row >= num_rows) return;

    const int upper = upper_bounds[row];
    const int g_base = g_blk * BLOCK_G;
    const int tid = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane_id = tid & 31;

    __shared__ uint8_t s_Q[H_IDX][HY4_INDEX_DIM];
    __shared__ uint8_t s_K[BLOCK_G][HY4_INDEX_DIM];
    __shared__ float s_W[H_IDX];
    __shared__ float s_k_scale[BLOCK_G];
    __shared__ uint8_t s_valid[BLOCK_G];
    __shared__ const uint8_t* s_k_ptrs[BLOCK_G];

    const int32_t* bt_row = block_table + static_cast<int64_t>(row) * max_pages_per_row;
    if (tid < BLOCK_G) {
        const int g_idx = g_base + tid;
        const int page_col = g_idx / static_cast<int>(page_size);
        bool ok = (g_idx < upper) && (g_idx < width) && (page_col < max_pages_per_row);
        if (ok) {
            const int32_t phys_page = bt_row[page_col];
            ok = (phys_page >= 0) && (static_cast<int64_t>(phys_page) < num_pages);
            if (ok) {
                const int64_t row_in_page = g_idx % static_cast<int>(page_size);
                s_k_ptrs[tid] = indexpool_quant_ptr(k_cache_u8, phys_page, row_in_page, page_stride_bytes);
                s_k_scale[tid] = indexpool_load_scale(k_cache_u8, phys_page, row_in_page, page_size, page_stride_bytes);
            }
        }
        s_valid[tid] = ok ? 1u : 0u;
        if (!ok) { s_k_ptrs[tid] = nullptr; s_k_scale[tid] = 0.0f; }
    }

    const uint8_t* q_src = q_fp8 + static_cast<int64_t>(row) * H_IDX * HY4_INDEX_DIM;
    for (int idx = tid * 4; idx < H_IDX * HY4_INDEX_DIM; idx += 128 * 4) {
        *reinterpret_cast<uint32_t*>(&s_Q[idx / HY4_INDEX_DIM][idx % HY4_INDEX_DIM]) =
            *reinterpret_cast<const uint32_t*>(q_src + idx);
    }
    if (tid < H_IDX) s_W[tid] = weights[static_cast<int64_t>(row) * H_IDX + tid];
    __syncthreads();

    for (int idx = tid * 4; idx < BLOCK_G * HY4_INDEX_DIM; idx += 128 * 4) {
        int gb = idx / HY4_INDEX_DIM, d = idx % HY4_INDEX_DIM;
        uint32_t val = (s_valid[gb] && s_k_ptrs[gb] != nullptr)
                           ? *reinterpret_cast<const uint32_t*>(s_k_ptrs[gb] + d)
                           : 0u;
        *reinterpret_cast<uint32_t*>(&s_K[gb][d]) = val;
    }
    __syncthreads();

    const int n_local_base = wave_id * 16;
    const int col = lane_id & 15;
    const int half = lane_id >> 4;
    const int g_local = n_local_base + col;
    const int g_idx = g_base + g_local;
    const float k_sc = s_k_scale[g_local];

    float partial = 0.0f;
    constexpr int NUM_M_TILES = H_IDX / 16;
    constexpr int NUM_K_TILES = HY4_INDEX_DIM / 16;  // 8

    #pragma unroll
    for (int m_tile = 0; m_tile < NUM_M_TILES; ++m_tile) {
        f32x8_t acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int kt = 0; kt < NUM_K_TILES; ++kt) {
            fp8x8_t af = load_wmma_a_fp8_gfx12(&s_Q[m_tile * 16][kt * 16], HY4_INDEX_DIM, lane_id);
            fp8x8_t bf = load_wmma_b_nt_fp8_gfx12(&s_K[n_local_base][kt * 16], HY4_INDEX_DIM, lane_id);
            acc = wmma_f32_16x16x16_fp8_fp8_w32(af, bf, acc);
        }
        const int h_base = m_tile * 16 + half * 8;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float v = acc[i] * k_sc;
            if (v > 0.0f) partial += v * s_W[h_base + i];
        }
    }

    const float final_logit = partial + __shfl_xor(partial, 16, 32);
    if (half == 0 && g_idx < width) {
        out_logits[static_cast<int64_t>(row) * width + g_idx] =
            s_valid[g_local] ? final_logit : -INFINITY;
    }
}

// ---------------------------------------------------------------------------
// Device helper: Parallel Bitonic Sort of s_groups[0..pow2_n-1] in LDS
// (ensures sorted group order matching `indexpool_ops.py:select_groups`!)
// ---------------------------------------------------------------------------
__device__ __forceinline__ void lds_bitonic_sort_i32(int32_t* s_arr, int pow2_n, int tid) {
    for (int k = 2; k <= pow2_n; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < pow2_n; i += blockDim.x) {
                int ixj = i ^ j;
                if (ixj > i) {
                    bool asc = ((i & k) == 0);
                    int32_t a = s_arr[i], b = s_arr[ixj];
                    if ((asc && a > b) || (!asc && a < b)) {
                        s_arr[i] = b;
                        s_arr[ixj] = a;
                    }
                }
            }
            __syncthreads();
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 2: 1-Launch Zero-(-inf) Wave32 Radix SelectGroups + Sort + ExpandGroups
//   Replaces ~12 PyTorch launches (`select_groups` + `expand_groups`) with 1 launch!
//   Supports group_budget up to 2048 (covers 8K token budget at ratio=4).
// ---------------------------------------------------------------------------
constexpr int HY4_MAX_GROUP_BUDGET = 2048;

__global__ void __launch_bounds__(256, 2)
hy4_indexpool_select_expand_w32_kernel(
    const float* __restrict__ logits,       // [num_rows, width]
    const int32_t* __restrict__ upper_arr,  // [num_rows]
    const int32_t* __restrict__ logical_arr,// [num_rows]
    const bool* __restrict__ live_arr,      // [num_rows]
    int32_t* __restrict__ out_indices,      // [num_rows, out_stride]
    int num_rows,
    int width,
    int group_budget,
    int ratio,
    int out_width,
    int64_t out_stride
) {
    const int row = blockIdx.x;
    if (row >= num_rows) return;

    const int tid = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane_id = tid & 31;
    const int desc_b = 255 - tid;

    int32_t* r_out = out_indices + static_cast<int64_t>(row) * out_stride;
    const int logical_pos = logical_arr[row];
    const bool is_live = live_arr[row] && (logical_pos >= 0);

    if (!is_live) {
        for (int j = tid; j < out_width; j += 256) r_out[j] = -1;
        return;
    }

    const int valid_cols = min(max(upper_arr[row], 0), width);
    const int max_take = min(min(group_budget, valid_cols), HY4_MAX_GROUP_BUDGET);
    const float* r_logits = logits + static_cast<int64_t>(row) * width;

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_wave_totals[8];
    __shared__ uint32_t s_total_fin;
    __shared__ uint32_t s_thresh_b;
    __shared__ uint32_t s_gt_pass;
    __shared__ uint32_t s_bcnt;
    __shared__ uint32_t s_wcur;
    __shared__ uint32_t s_tcur;
    __shared__ int32_t  s_sel_groups[HY4_MAX_GROUP_BUDGET];  // 8 KB LDS!

    if (tid == 0) { s_total_fin = 0u; s_wcur = 0u; s_tcur = 0u; }
    __syncthreads();

    uint32_t target_k = 0u;
    if (max_take > 0) {
        uint32_t lfin = 0u;
        for (int i = tid; i < valid_cols; i += 256) {
            if (isfinite(r_logits[i])) lfin += 1u;
        }
        if (lfin > 0u) atomicAdd(&s_total_fin, lfin);
        __syncthreads();

        const uint32_t total_fin = s_total_fin;
        target_k = (total_fin < static_cast<uint32_t>(max_take)) ? total_fin : static_cast<uint32_t>(max_take);

        if (target_k > 0u) {
            uint32_t prefix = 0u, pmask = 0u, gt_total = 0u, tie_budget = 0u;
            for (int pass = 0; pass < 4; ++pass) {
                const int shift = 24 - pass * 8;
                s_hist[tid] = 0u;
                if (tid == 0) { s_thresh_b = 0u; s_gt_pass = 0u; s_bcnt = 0u; }
                __syncthreads();

                for (int i = tid; i < valid_cols; i += 256) {
                    float v = r_logits[i];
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

            // Collect winning group IDs into s_sel_groups[0..target_k-1]
            for (int i = tid; i < valid_cols; i += 256) {
                float v = r_logits[i];
                if (!isfinite(v)) continue;
                uint32_t mk = f32_to_ordered_u32(v) & pmask;
                bool take = false;
                if (mk > prefix) take = true;
                else if (mk == prefix && atomicAdd(&s_tcur, 1u) < tie_budget) take = true;
                if (take) {
                    uint32_t pos = atomicAdd(&s_wcur, 1u);
                    if (pos < target_k) s_sel_groups[pos] = i;
                }
            }
            __syncthreads();

            // Pad to next power-of-2 with INT32_MAX & Bitonic Sort ascending!
            int pow2_n = 1;
            while (pow2_n < static_cast<int>(target_k)) pow2_n <<= 1;
            for (int j = static_cast<int>(target_k) + tid; j < pow2_n; j += 256) {
                s_sel_groups[j] = 0x7FFFFFFF;
            }
            __syncthreads();
            lds_bitonic_sort_i32(s_sel_groups, pow2_n, tid);
        }
    }

    // Expand sorted groups + open tail group directly to the front of r_out, pad rest with -1!
    const int hist_tokens = static_cast<int>(target_k) * ratio;
    const int tail_group = logical_pos / ratio;
    const int tail_tokens = (logical_pos % ratio) + 1;
    const int total_live = hist_tokens + tail_tokens;

    for (int j = tid; j < out_width; j += 256) {
        if (j < hist_tokens) {
            r_out[j] = s_sel_groups[j / ratio] * ratio + (j % ratio);
        } else if (j < total_live) {
            r_out[j] = tail_group * ratio + (j - hist_tokens);
        } else {
            r_out[j] = -1;
        }
    }
}

void launch_hy4_indexpool_planar_wmma_fp8(
    const uint8_t* q_fp8, const uint8_t* k_cache_u8, const float* weights,
    const int32_t* block_table, const int32_t* upper_bounds, float* out_logits,
    int num_rows, int h_idx, int width, int max_pages_per_row,
    int64_t num_pages, int64_t page_size, int64_t page_stride_bytes, hipStream_t stream
) {
    dim3 grid(num_rows, (width + 63) / 64);
    dim3 block(128);
    if (h_idx == 16) {
        hipLaunchKernelGGL(
            (hy4_indexpool_planar_wmma_fp8_kernel<16, 64>), grid, block, 0, stream,
            q_fp8, k_cache_u8, weights, block_table, upper_bounds, out_logits,
            num_rows, width, max_pages_per_row, num_pages, page_size, page_stride_bytes
        );
    } else if (h_idx == 32) {
        hipLaunchKernelGGL(
            (hy4_indexpool_planar_wmma_fp8_kernel<32, 64>), grid, block, 0, stream,
            q_fp8, k_cache_u8, weights, block_table, upper_bounds, out_logits,
            num_rows, width, max_pages_per_row, num_pages, page_size, page_stride_bytes
        );
    } else if (h_idx == 64) {
        hipLaunchKernelGGL(
            (hy4_indexpool_planar_wmma_fp8_kernel<64, 64>), grid, block, 0, stream,
            q_fp8, k_cache_u8, weights, block_table, upper_bounds, out_logits,
            num_rows, width, max_pages_per_row, num_pages, page_size, page_stride_bytes
        );
    }
}

void launch_hy4_indexpool_select_expand_w32(
    const float* logits, const int32_t* upper_arr, const int32_t* logical_arr,
    const bool* live_arr, int32_t* out_indices,
    int num_rows, int width, int group_budget, int ratio, int out_width,
    int64_t out_stride, hipStream_t stream
) {
    hipLaunchKernelGGL(
        hy4_indexpool_select_expand_w32_kernel,
        dim3(num_rows), dim3(256), 0, stream,
        logits, upper_arr, logical_arr, live_arr, out_indices,
        num_rows, width, group_budget, ratio, out_width, out_stride
    );
}


// ---------------------------------------------------------------------------
// Kernel 3: Single-Launch Fused IndexPool Planar-Page FP8 WMMA + Pass-1 Histogram
//           + Zero-(-inf) Radix Top-K + LDS Bitonic Sort + ExpandGroups MonoKernel (B <= 16)
//   Eliminates the 2nd kernel launch AND Pass-1's full `[B, width]` DRAM read pass!
// ---------------------------------------------------------------------------
template <int H_IDX>
__global__ void __launch_bounds__(256, 1)
hy4_mono_indexpool_planar_wmma_select_expand_w32_kernel(
    const uint8_t* __restrict__ q_fp8,       // [num_rows, H_IDX, 128]
    const uint8_t* __restrict__ k_cache_u8,  // planar-page cache [num_pages, page_size, row_bytes]
    const float* __restrict__ weights,       // [num_rows, H_IDX]
    const int32_t* __restrict__ block_table, // [num_rows, max_pages]
    const int32_t* __restrict__ upper_arr,   // [num_rows]
    const int32_t* __restrict__ logical_arr, // [num_rows]
    const bool* __restrict__ live_arr,       // [num_rows]
    float* __restrict__ scratch_logits,      // [num_rows, width] static workspace
    int32_t* __restrict__ out_indices,       // [num_rows, out_stride]
    int num_rows,
    int width,
    int max_pages_per_row,
    int64_t num_pages,
    int64_t page_size,
    int64_t page_stride_bytes,
    int group_budget,
    int ratio,
    int out_width,
    int64_t out_stride
) {
    constexpr int BLOCK_G = 128;  // 8 Wave32 waves x 16 groups/wave = 128 groups/tile!
    const int row = blockIdx.x;
    if (row >= num_rows) return;

    const int tid = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane_id = tid & 31;
    const int desc_b = 255 - tid;

    int32_t* r_out = out_indices + static_cast<int64_t>(row) * out_stride;
    const int logical_pos = logical_arr[row];
    const bool is_live = live_arr[row] && (logical_pos >= 0);
    if (!is_live) {
        for (int j = tid; j < out_width; j += 256) r_out[j] = -1;
        return;
    }

    const int valid_cols = min(max(upper_arr[row], 0), width);
    const int max_take = min(min(group_budget, valid_cols), HY4_MAX_GROUP_BUDGET);

    __shared__ uint8_t s_Q[H_IDX][HY4_INDEX_DIM];        // <= 8 KB
    __shared__ uint8_t s_K[BLOCK_G][HY4_INDEX_DIM];      // 16 KB
    __shared__ float s_W[H_IDX];                         // 256 B
    __shared__ float s_k_scale[BLOCK_G];                 // 512 B
    __shared__ uint8_t s_valid[BLOCK_G];                 // 128 B
    __shared__ const uint8_t* s_k_ptrs[BLOCK_G];         // 1 KB
    __shared__ uint32_t s_hist[256];                     // 1 KB
    __shared__ uint32_t s_wave_totals[8];
    __shared__ uint32_t s_total_fin;
    __shared__ uint32_t s_thresh_b;
    __shared__ uint32_t s_gt_pass;
    __shared__ uint32_t s_bcnt;
    __shared__ uint32_t s_wcur;
    __shared__ uint32_t s_tcur;
    __shared__ int32_t s_sel_groups[HY4_MAX_GROUP_BUDGET];  // 8 KB -> Total LDS ~35 KB (< 64 KB/CU!)

    const uint8_t* q_src = q_fp8 + static_cast<int64_t>(row) * H_IDX * HY4_INDEX_DIM;
    for (int idx = tid * 4; idx < H_IDX * HY4_INDEX_DIM; idx += 256 * 4) {
        *reinterpret_cast<uint32_t*>(&s_Q[idx / HY4_INDEX_DIM][idx % HY4_INDEX_DIM]) =
            *reinterpret_cast<const uint32_t*>(q_src + idx);
    }
    if (tid < H_IDX) s_W[tid] = weights[static_cast<int64_t>(row) * H_IDX + tid];
    s_hist[tid] = 0u;
    if (tid == 0) { s_total_fin = 0u; s_wcur = 0u; s_tcur = 0u; }
    __syncthreads();

    const int32_t* bt_row = block_table + static_cast<int64_t>(row) * max_pages_per_row;
    float* r_logits = scratch_logits + static_cast<int64_t>(row) * width;

    const int n_local_base = wave_id * 16;
    const int col = lane_id & 15;
    const int half = lane_id >> 4;
    const int g_local = n_local_base + col;
    constexpr int NUM_M_TILES = H_IDX / 16;

    // 1. Stream all valid planar-page groups in 128-group tiles: FP8 WMMA + FUSED Pass-0 MSB Histogram!
    for (int g_base = 0; g_base < valid_cols; g_base += BLOCK_G) {
        if (tid < BLOCK_G) {
            const int g_idx = g_base + tid;
            const int page_col = g_idx / static_cast<int>(page_size);
            bool ok = (g_idx < valid_cols) && (page_col < max_pages_per_row);
            if (ok) {
                const int32_t phys_page = bt_row[page_col];
                ok = (phys_page >= 0) && (static_cast<int64_t>(phys_page) < num_pages);
                if (ok) {
                    const int64_t rip = g_idx % static_cast<int>(page_size);
                    s_k_ptrs[tid] = indexpool_quant_ptr(k_cache_u8, phys_page, rip, page_stride_bytes);
                    s_k_scale[tid] = indexpool_load_scale(k_cache_u8, phys_page, rip, page_size, page_stride_bytes);
                }
            }
            s_valid[tid] = ok ? 1u : 0u;
            if (!ok) { s_k_ptrs[tid] = nullptr; s_k_scale[tid] = 0.0f; }
        }
        __syncthreads();

        for (int idx = tid * 4; idx < BLOCK_G * HY4_INDEX_DIM; idx += 256 * 4) {
            int gb = idx / HY4_INDEX_DIM, d = idx % HY4_INDEX_DIM;
            uint32_t val = (s_valid[gb] && s_k_ptrs[gb] != nullptr)
                               ? *reinterpret_cast<const uint32_t*>(s_k_ptrs[gb] + d)
                               : 0u;
            *reinterpret_cast<uint32_t*>(&s_K[gb][d]) = val;
        }
        __syncthreads();

        const float k_sc = s_k_scale[g_local];
        float partial = 0.0f;
        #pragma unroll
        for (int m_tile = 0; m_tile < NUM_M_TILES; ++m_tile) {
            f32x8_t acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                fp8x8_t af = load_wmma_a_fp8_gfx12(&s_Q[m_tile * 16][kt * 16], HY4_INDEX_DIM, lane_id);
                fp8x8_t bf = load_wmma_b_nt_fp8_gfx12(&s_K[n_local_base][kt * 16], HY4_INDEX_DIM, lane_id);
                acc = wmma_f32_16x16x16_fp8_fp8_w32(af, bf, acc);
            }
            const int h_base = m_tile * 16 + half * 8;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float v = acc[i] * k_sc;
                if (v > 0.0f) partial += v * s_W[h_base + i];
            }
        }
        const float final_l = partial + __shfl_xor(partial, 16, 32);
        const int g_idx = g_base + g_local;
        if (half == 0 && g_idx < valid_cols) {
            const bool v_ok = (s_valid[g_local] != 0u) && isfinite(final_l);
            r_logits[g_idx] = v_ok ? final_l : -INFINITY;
            if (v_ok) {
                uint32_t key = f32_to_ordered_u32(final_l);
                atomicAdd(&s_hist[(key >> 24) & 0xFFu], 1u);
                atomicAdd(&s_total_fin, 1u);
            }
        }
        __syncthreads();
    }

    // 2. In-CTA Adaptive Exact 32-bit Wave32 Radix Top-K (Pass 0 already in s_hist!) + Bitonic Sort
    const uint32_t total_fin = s_total_fin;
    const uint32_t target_k = (max_take > 0)
                                  ? ((total_fin < static_cast<uint32_t>(max_take)) ? total_fin : static_cast<uint32_t>(max_take))
                                  : 0u;
    if (target_k > 0u) {
        uint32_t prefix = 0u, pmask = 0u, gt_total = 0u, tie_budget = 0u;
        for (int pass = 0; pass < 4; ++pass) {
            const int shift = 24 - pass * 8;
            if (pass > 0) {
                s_hist[tid] = 0u;
                __syncthreads();
                for (int i = tid; i < valid_cols; i += 256) {
                    float v = r_logits[i];
                    if (isfinite(v)) {
                        uint32_t key = f32_to_ordered_u32(v);
                        if ((key & pmask) == prefix) atomicAdd(&s_hist[(key >> shift) & 0xFFu], 1u);
                    }
                }
                __syncthreads();
            }
            if (tid == 0) { s_thresh_b = 0u; s_gt_pass = 0u; s_bcnt = 0u; }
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

        for (int i = tid; i < valid_cols; i += 256) {
            float v = r_logits[i];
            if (!isfinite(v)) continue;
            uint32_t mk = f32_to_ordered_u32(v) & pmask;
            bool take = false;
            if (mk > prefix) take = true;
            else if (mk == prefix && atomicAdd(&s_tcur, 1u) < tie_budget) take = true;
            if (take) {
                uint32_t pos = atomicAdd(&s_wcur, 1u);
                if (pos < target_k) s_sel_groups[pos] = i;
            }
        }
        __syncthreads();

        int pow2_n = 1;
        while (pow2_n < static_cast<int>(target_k)) pow2_n <<= 1;
        for (int j = static_cast<int>(target_k) + tid; j < pow2_n; j += 256) s_sel_groups[j] = 0x7FFFFFFF;
        __syncthreads();
        lds_bitonic_sort_i32(s_sel_groups, pow2_n, tid);
    }

    // 3. Expand sorted groups + open tail group directly to the front of r_out!
    const int hist_tokens = static_cast<int>(target_k) * ratio;
    const int tail_group = logical_pos / ratio;
    const int tail_tokens = (logical_pos % ratio) + 1;
    const int total_live = hist_tokens + tail_tokens;
    for (int j = tid; j < out_width; j += 256) {
        if (j < hist_tokens)      r_out[j] = s_sel_groups[j / ratio] * ratio + (j % ratio);
        else if (j < total_live)  r_out[j] = tail_group * ratio + (j - hist_tokens);
        else                      r_out[j] = -1;
    }
}

void launch_hy4_mono_indexpool_planar_wmma_select_expand_w32(
    const uint8_t* q_fp8, const uint8_t* k_cache_u8, const float* weights,
    const int32_t* block_table, const int32_t* upper_arr, const int32_t* logical_arr,
    const bool* live_arr, float* scratch_logits, int32_t* out_indices,
    int num_rows, int h_idx, int width, int max_pages_per_row,
    int64_t num_pages, int64_t page_size, int64_t page_stride_bytes,
    int group_budget, int ratio, int out_width, int64_t out_stride, hipStream_t stream
) {
    dim3 grid(num_rows), block(256);
    #define LAUNCH_MONO_IP(H) \
        hipLaunchKernelGGL((hy4_mono_indexpool_planar_wmma_select_expand_w32_kernel<H>), grid, block, 0, stream, \
            q_fp8, k_cache_u8, weights, block_table, upper_arr, logical_arr, live_arr, \
            scratch_logits, out_indices, num_rows, width, max_pages_per_row, \
            num_pages, page_size, page_stride_bytes, group_budget, ratio, out_width, out_stride)
    if (h_idx == 16)      { LAUNCH_MONO_IP(16); }
    else if (h_idx == 32) { LAUNCH_MONO_IP(32); }
    else if (h_idx == 64) { LAUNCH_MONO_IP(64); }
    #undef LAUNCH_MONO_IP
}

}  // namespace hy4_rdna4

