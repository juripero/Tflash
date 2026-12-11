// Phase 2B: Native AMD RDNA4 (gfx1200 / gfx1201) HIP FP8 WMMA Sparse Indexer Kernels
// for vLLM v0.34 DeepSeek-V4.1-Flash.
//
// Targets ~325 TFLOP/s native FP8 WMMA (`__builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12`)
// with zero-copy 64-bit 3D strided reads over vLLM's paged FP8 indexer cache:
//   - k_cache layout: [num_blocks, block_size, (1,) row_bytes] uint8
//       * bytes [0 : D_IDX]         -> D_IDX OCP FP8 (e4m3fn) values (D_IDX = 128)
//       * bytes [D_IDX : D_IDX + 4] -> 1 float32 per-128-dim scale
//   - q_fp8: [num_rows, H_IDX, D_IDX] float8_e4m3fn (Q scale already folded into `weights`)
//   - weights: [num_rows, H_IDX] float32
//
// Provides two kernels:
//   1. `dsv41_indexer_dense_paged_wmma_fp8_kernel`:
//        Scores all causally visible compressed positions [0 .. seq_len-1] for anchor layers
//        (e.g., layer 20 with `candidate_write=True`).
//   2. `dsv41_indexer_candidate_paged_wmma_fp8_kernel`:
//        For consumer layers 24..36 (`candidate_blocks != nullptr && !candidate_write`),
//        scores ONLY the `num_cand_blocks * candidate_block_size` (2048 * 8 = 16,384)
//        candidate keys directly into compact `[num_rows, num_cands]` rows (8x compute
//        reduction at 128K context, zero `-inf` mask pass!).

#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include "dsv41_e8m0_3d_loader.cuh"
#include "dsv41_rdna4_wmma.cuh"

namespace dsv41_rdna4_p2 {

// ---------------------------------------------------------------------------
// Kernel 1: Dense Paged MQA Indexer Logits (FP8 WMMA, zero-copy 3D strided)
//   Grid:  (num_rows, cdiv(max_seq_len, BLOCK_K=64))
//   Block: 128 threads = 4 Wave32 waves (each wave computes 16 keys across all H_IDX heads)
//   LDS:   s_Q[64][128] (8 KB) + s_K[64][128] (8 KB) + scales/weights = ~16.5 KB/CU
// ---------------------------------------------------------------------------
template <int H_IDX = 64, int D_IDX = 128, int BLOCK_K = 64>
__global__ void __launch_bounds__(128, 2)
dsv41_indexer_dense_paged_wmma_fp8_kernel(
    const uint8_t* __restrict__ q_fp8,       // [num_rows, H_IDX, D_IDX]
    const uint8_t* __restrict__ k_cache_u8,  // 3D strided [num_blocks, block_size, row_bytes]
    const float* __restrict__ weights,       // [num_rows, H_IDX]
    const int32_t* __restrict__ block_table, // [batch_size, max_blocks]
    const int32_t* __restrict__ seq_lens,    // [batch_size] compressed seq lens
    float* __restrict__ out_logits,          // [num_rows, max_seq_len]
    int num_rows,
    int next_n,
    int max_seq_len,
    int max_blocks_per_seq,
    int64_t k_block_size,
    int64_t k_stride_blk,
    int64_t k_stride_tok,
    int64_t num_k_blocks,
    int64_t stride_out_r,
    bool seq_lens_is_2d
) {
    const int row = blockIdx.x;
    const int k_blk = blockIdx.y;
    if (row >= num_rows) return;

    const int req_id = row / next_n;
    const int seq_len = dsv41_indexer_row_end(seq_lens, row, next_n, seq_lens_is_2d);
    const int k_base = k_blk * BLOCK_K;

    const int tid = threadIdx.x;   // 0..127
    const int wave_id = tid >> 5;  // 0..3 -> 16 keys/wave
    const int lane_id = tid & 31;

    constexpr int D_PAD = D_IDX + 16;
    __shared__ uint8_t s_Q[H_IDX][D_PAD];
    __shared__ uint8_t s_K[BLOCK_K][D_PAD];
    __shared__ float s_W[H_IDX];
    __shared__ float s_k_scale[BLOCK_K];
    __shared__ uint8_t s_valid[BLOCK_K];
    __shared__ const uint8_t* s_k_ptrs[BLOCK_K];

    // 1. Resolve 64-bit 3D strided K row pointers for BLOCK_K=64 keys
    const int32_t* bt_row = block_table + static_cast<int64_t>(req_id) * max_blocks_per_seq;
    if (tid < BLOCK_K) {
        int g_k = k_base + tid;
        int blk_idx = g_k / static_cast<int>(k_block_size);
        bool ok = (g_k < seq_len) && (blk_idx < max_blocks_per_seq);
        if (ok) {
            int32_t phys_blk = bt_row[blk_idx];
            ok = (phys_blk >= 0) && (static_cast<int64_t>(phys_blk) < num_k_blocks);
            if (ok) {
                int64_t blk_off = g_k % static_cast<int>(k_block_size);
                const uint8_t* ptr = k_cache_u8 + static_cast<int64_t>(phys_blk) * k_stride_blk + blk_off * k_stride_tok;
                s_k_ptrs[tid] = ptr;
                float k_sc;
                std::memcpy(&k_sc, ptr + D_IDX, sizeof(float));
                s_k_scale[tid] = k_sc;
            }
        }
        s_valid[tid] = ok ? 1u : 0u;
        if (!ok) {
            s_k_ptrs[tid] = nullptr;
            s_k_scale[tid] = 0.0f;
        }
    }

    // 2. Cooperative load of Q[row, H_IDX, D_IDX] into LDS
    const uint8_t* q_src = q_fp8 + static_cast<int64_t>(row) * H_IDX * D_IDX;
    for (int idx = tid * 4; idx < H_IDX * D_IDX; idx += 128 * 4) {
        *reinterpret_cast<uint32_t*>(&s_Q[idx / D_IDX][idx % D_IDX]) =
            *reinterpret_cast<const uint32_t*>(q_src + idx);
    }
    if (tid < H_IDX) s_W[tid] = weights[static_cast<int64_t>(row) * H_IDX + tid];
    __syncthreads();

    // 3. Cooperative load of K[k_base .. +63, 0..127] into LDS
    for (int idx = tid * 4; idx < BLOCK_K * D_IDX; idx += 128 * 4) {
        int kb = idx / D_IDX;
        int d = idx % D_IDX;
        uint32_t val = (s_valid[kb] && s_k_ptrs[kb] != nullptr)
                           ? *reinterpret_cast<const uint32_t*>(s_k_ptrs[kb] + d)
                           : 0u;
        *reinterpret_cast<uint32_t*>(&s_K[kb][d]) = val;
    }
    __syncthreads();

    // 4. Native RDNA4 gfx12 FP8 WMMA across H_IDX heads
    const int n_local_base = wave_id * 16;
    const int col = lane_id & 15;
    const int half = lane_id >> 4;
    const int k_local = n_local_base + col;
    const int g_k = k_base + k_local;
    const float k_sc = s_k_scale[k_local];

    float partial_logit = 0.0f;
    constexpr int NUM_M_TILES = H_IDX / 16;
    constexpr int NUM_K_TILES = D_IDX / 16;

    #pragma unroll
    for (int m_tile = 0; m_tile < NUM_M_TILES; ++m_tile) {
        f32x8_t acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int kt = 0; kt < NUM_K_TILES; ++kt) {
            fp8x8_t af = load_wmma_a_fp8_gfx12(&s_Q[m_tile * 16][kt * 16], D_PAD, lane_id);
            fp8x8_t bf = load_wmma_b_nt_fp8_gfx12(&s_K[n_local_base][kt * 16], D_IDX, lane_id);
            acc = wmma_f32_16x16x16_fp8_fp8_w32(af, bf, acc);
        }
        const int h_base = m_tile * 16 + half * 8;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float v = acc[i] * k_sc;
            if (v > 0.0f) partial_logit += v * s_W[h_base + i];
        }
    }

    // Wave32 cross-half shuffle reduction (lanes 0..15 + lanes 16..31)
    const float final_logit = partial_logit + __shfl_xor(partial_logit, 16, 32);
    if (half == 0 && g_k < max_seq_len) {
        out_logits[static_cast<int64_t>(row) * stride_out_r + g_k] =
            s_valid[k_local] ? final_logit : -INFINITY;
    }
}

// ---------------------------------------------------------------------------
// Kernel 2: Candidate-Only Paged MQA Indexer Logits (FP8 WMMA, Layers 24..36)
//   Scores ONLY `num_cand_blocks * candidate_block_size` keys directly into
//   compact `[num_rows, num_cands]` rows (8x compute reduction at 128K context!).
// ---------------------------------------------------------------------------
template <int H_IDX = 64, int D_IDX = 128, int BLOCK_C = 64>
__global__ void __launch_bounds__(128, 2)
dsv41_indexer_candidate_paged_wmma_fp8_kernel(
    const uint8_t* __restrict__ q_fp8,          // [num_rows, H_IDX, D_IDX]
    const uint8_t* __restrict__ k_cache_u8,     // 3D strided [num_blocks, block_size, row_bytes]
    const float* __restrict__ weights,          // [num_rows, H_IDX]
    const int32_t* __restrict__ block_table,    // [batch_size, max_blocks]
    const int32_t* __restrict__ seq_lens,       // [batch_size]
    const int32_t* __restrict__ cand_blocks,    // [num_rows, num_cand_blocks] coarse block IDs (-1 = invalid)
    float* __restrict__ out_compact_logits,     // [num_rows, num_cands]
    int32_t* __restrict__ out_compact_tok_ids,  // [num_rows, num_cands] logical compressed token IDs (-1 = invalid)
    int num_rows,
    int next_n,
    int num_cand_blocks,
    int cand_block_size,
    int max_blocks_per_seq,
    int64_t k_block_size,
    int64_t k_stride_blk,
    int64_t k_stride_tok,
    int64_t num_k_blocks,
    bool seq_lens_is_2d
) {
    const int row = blockIdx.x;
    const int c_blk = blockIdx.y;
    const int num_cands = num_cand_blocks * cand_block_size;
    if (row >= num_rows) return;

    const int req_id = row / next_n;
    const int seq_len = dsv41_indexer_row_end(seq_lens, row, next_n, seq_lens_is_2d);
    const int c_base = c_blk * BLOCK_C;

    const int tid = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane_id = tid & 31;

    constexpr int D_PAD = D_IDX + 16;
    __shared__ uint8_t s_Q[H_IDX][D_PAD];
    __shared__ uint8_t s_K[BLOCK_C][D_PAD];
    __shared__ float s_W[H_IDX];
    __shared__ float s_k_scale[BLOCK_C];
    __shared__ uint8_t s_valid[BLOCK_C];
    __shared__ const uint8_t* s_k_ptrs[BLOCK_C];

    const int32_t* bt_row = block_table + static_cast<int64_t>(req_id) * max_blocks_per_seq;
    const int32_t* cb_row = cand_blocks + static_cast<int64_t>(row) * num_cand_blocks;

    // 1. Expand candidate block ID -> logical compressed token position -> 64-bit 3D K pointer
    if (tid < BLOCK_C) {
        int g_c = c_base + tid;
        int32_t tok_pos = -1;
        bool ok = false;
        if (g_c < num_cands) {
            int cb_idx = g_c / cand_block_size;
            int cb_off = g_c % cand_block_size;
            int32_t coarse_id = cb_row[cb_idx];
            if (coarse_id >= 0) {
                tok_pos = coarse_id * cand_block_size + cb_off;
                int blk_idx = tok_pos / static_cast<int>(k_block_size);
                if (tok_pos < seq_len && blk_idx < max_blocks_per_seq) {
                    int32_t phys_blk = bt_row[blk_idx];
                    if (phys_blk >= 0 && static_cast<int64_t>(phys_blk) < num_k_blocks) {
                        int64_t blk_off = tok_pos % static_cast<int>(k_block_size);
                        const uint8_t* ptr = k_cache_u8 + static_cast<int64_t>(phys_blk) * k_stride_blk + blk_off * k_stride_tok;
                        s_k_ptrs[tid] = ptr;
                        float k_sc;
                        std::memcpy(&k_sc, ptr + D_IDX, sizeof(float));
                        s_k_scale[tid] = k_sc;
                        ok = true;
                    }
                }
            }
            out_compact_tok_ids[static_cast<int64_t>(row) * num_cands + g_c] = ok ? tok_pos : -1;
        }
        s_valid[tid] = ok ? 1u : 0u;
        if (!ok) {
            s_k_ptrs[tid] = nullptr;
            s_k_scale[tid] = 0.0f;
        }
    }

    // 2. Load Q[row, H_IDX, D_IDX] into LDS
    const uint8_t* q_src = q_fp8 + static_cast<int64_t>(row) * H_IDX * D_IDX;
    for (int idx = tid * 4; idx < H_IDX * D_IDX; idx += 128 * 4) {
        *reinterpret_cast<uint32_t*>(&s_Q[idx / D_IDX][idx % D_IDX]) =
            *reinterpret_cast<const uint32_t*>(q_src + idx);
    }
    if (tid < H_IDX) s_W[tid] = weights[static_cast<int64_t>(row) * H_IDX + tid];
    __syncthreads();

    // 3. Gather candidate K rows into LDS
    for (int idx = tid * 4; idx < BLOCK_C * D_IDX; idx += 128 * 4) {
        int cb = idx / D_IDX;
        int d = idx % D_IDX;
        uint32_t val = (s_valid[cb] && s_k_ptrs[cb] != nullptr)
                           ? *reinterpret_cast<const uint32_t*>(s_k_ptrs[cb] + d)
                           : 0u;
        *reinterpret_cast<uint32_t*>(&s_K[cb][d]) = val;
    }
    __syncthreads();

    // 4. Native RDNA4 FP8 WMMA
    const int n_local_base = wave_id * 16;
    const int col = lane_id & 15;
    const int half = lane_id >> 4;
    const int c_local = n_local_base + col;
    const int g_c = c_base + c_local;
    const float k_sc = s_k_scale[c_local];

    float partial_logit = 0.0f;
    constexpr int NUM_M_TILES = H_IDX / 16;
    constexpr int NUM_K_TILES = D_IDX / 16;

    #pragma unroll
    for (int m_tile = 0; m_tile < NUM_M_TILES; ++m_tile) {
        f32x8_t acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int kt = 0; kt < NUM_K_TILES; ++kt) {
            fp8x8_t af = load_wmma_a_fp8_gfx12(&s_Q[m_tile * 16][kt * 16], D_PAD, lane_id);
            fp8x8_t bf = load_wmma_b_nt_fp8_gfx12(&s_K[n_local_base][kt * 16], D_IDX, lane_id);
            acc = wmma_f32_16x16x16_fp8_fp8_w32(af, bf, acc);
        }
        const int h_base = m_tile * 16 + half * 8;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float v = acc[i] * k_sc;
            if (v > 0.0f) partial_logit += v * s_W[h_base + i];
        }
    }

    const float final_logit = partial_logit + __shfl_xor(partial_logit, 16, 32);
    if (half == 0 && g_c < num_cands) {
        out_compact_logits[static_cast<int64_t>(row) * num_cands + g_c] =
            s_valid[c_local] ? final_logit : -INFINITY;
    }
}

void launch_dsv41_indexer_dense_paged_wmma_fp8(
    const uint8_t* q_fp8, const uint8_t* k_cache_u8, const float* weights,
    const int32_t* block_table, const int32_t* seq_lens, float* out_logits,
    int num_rows, int next_n, int h_idx, int d_idx, int max_seq_len,
    int max_blocks_per_seq, int64_t k_block_size, int64_t k_stride_blk,
    int64_t k_stride_tok, int64_t num_k_blocks, int64_t stride_out_r, bool seq_lens_is_2d, hipStream_t stream
) {
    dim3 grid(num_rows, (max_seq_len + 63) / 64);
    dim3 block(128);
    if (h_idx == 64 && d_idx == 128) {
        hipLaunchKernelGGL(
            (dsv41_indexer_dense_paged_wmma_fp8_kernel<64, 128, 64>),
            grid, block, 0, stream,
            q_fp8, k_cache_u8, weights, block_table, seq_lens, out_logits,
            num_rows, next_n, max_seq_len, max_blocks_per_seq,
            k_block_size, k_stride_blk, k_stride_tok, num_k_blocks, stride_out_r, seq_lens_is_2d
        );
    } else if (h_idx == 32 && d_idx == 128) {
        hipLaunchKernelGGL(
            (dsv41_indexer_dense_paged_wmma_fp8_kernel<32, 128, 64>),
            grid, block, 0, stream,
            q_fp8, k_cache_u8, weights, block_table, seq_lens, out_logits,
            num_rows, next_n, max_seq_len, max_blocks_per_seq,
            k_block_size, k_stride_blk, k_stride_tok, num_k_blocks, stride_out_r, seq_lens_is_2d
        );
    }
}

void launch_dsv41_indexer_candidate_paged_wmma_fp8(
    const uint8_t* q_fp8, const uint8_t* k_cache_u8, const float* weights,
    const int32_t* block_table, const int32_t* seq_lens, const int32_t* cand_blocks,
    float* out_compact_logits, int32_t* out_compact_tok_ids,
    int num_rows, int next_n, int h_idx, int d_idx, int num_cand_blocks, int cand_block_size,
    int max_blocks_per_seq, int64_t k_block_size, int64_t k_stride_blk,
    int64_t k_stride_tok, int64_t num_k_blocks, bool seq_lens_is_2d, hipStream_t stream
) {
    const int num_cands = num_cand_blocks * cand_block_size;
    dim3 grid(num_rows, (num_cands + 63) / 64);
    dim3 block(128);
    if (h_idx == 64 && d_idx == 128) {
        hipLaunchKernelGGL(
            (dsv41_indexer_candidate_paged_wmma_fp8_kernel<64, 128, 64>),
            grid, block, 0, stream,
            q_fp8, k_cache_u8, weights, block_table, seq_lens, cand_blocks,
            out_compact_logits, out_compact_tok_ids,
            num_rows, next_n, num_cand_blocks, cand_block_size,
            max_blocks_per_seq, k_block_size, k_stride_blk, k_stride_tok, num_k_blocks, seq_lens_is_2d
        );
    } else if (h_idx == 32 && d_idx == 128) {
        hipLaunchKernelGGL(
            (dsv41_indexer_candidate_paged_wmma_fp8_kernel<32, 128, 64>),
            grid, block, 0, stream,
            q_fp8, k_cache_u8, weights, block_table, seq_lens, cand_blocks,
            out_compact_logits, out_compact_tok_ids,
            num_rows, next_n, num_cand_blocks, cand_block_size,
            max_blocks_per_seq, k_block_size, k_stride_blk, k_stride_tok, num_k_blocks, seq_lens_is_2d
        );
    }
}


template <int H_IDX = 64, int D_IDX = 128, int BLOCK_K = 64>
__global__ void __launch_bounds__(128, 2)
dsv41_indexer_prefill_paged_wmma_fp8_kernel(
    const uint8_t* __restrict__ q_fp8, const uint8_t* __restrict__ k_cache_u8,
    const float* __restrict__ weights, const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ token_to_req, const int32_t* __restrict__ cu_seqlen_ks,
    const int32_t* __restrict__ cu_seqlen_ke, float* __restrict__ out_logits,
    int num_rows, int max_k_len, int max_blocks_per_seq,
    int64_t k_block_size, int64_t k_stride_blk, int64_t k_stride_tok, int64_t num_k_blocks, int64_t stride_out_r
) {
    constexpr int D_PAD = D_IDX + 16;
    const int row = blockIdx.x, k_blk = blockIdx.y;
    if (row >= num_rows) return;
    const int k_base = k_blk * BLOCK_K, ks = cu_seqlen_ks[row], ke = cu_seqlen_ke[row], req_id = token_to_req[row];
    const int tid = threadIdx.x, wave_id = tid >> 5, lane_id = tid & 31;
    if (k_base >= ke || (k_base + BLOCK_K) <= ks) {
        if (tid < BLOCK_K && (k_base + tid) < max_k_len)
            out_logits[static_cast<int64_t>(row) * stride_out_r + k_base + tid] = -INFINITY;
        return;
    }
    __shared__ uint8_t s_Q[H_IDX][D_PAD];
    __shared__ uint8_t s_K[BLOCK_K][D_PAD];
    __shared__ float s_W[H_IDX];
    __shared__ float s_k_scale[BLOCK_K];
    __shared__ uint8_t s_valid[BLOCK_K];
    __shared__ const uint8_t* s_k_ptrs[BLOCK_K];

    const int32_t* bt_row = block_table + static_cast<int64_t>(req_id) * max_blocks_per_seq;
    if (tid < BLOCK_K) {
        const int g_k = k_base + tid;
        bool ok = (g_k >= ks) && (g_k < ke) && (g_k < max_k_len);
        if (ok) {
            const int blk_idx = g_k / static_cast<int>(k_block_size);
            ok = (blk_idx >= 0) && (blk_idx < max_blocks_per_seq);
            if (ok) {
                const int32_t phys_blk = bt_row[blk_idx];
                ok = (phys_blk >= 0) && (static_cast<int64_t>(phys_blk) < num_k_blocks);
                if (ok) {
                    const uint8_t* ptr = k_cache_u8 + static_cast<int64_t>(phys_blk) * k_stride_blk + (g_k % static_cast<int>(k_block_size)) * k_stride_tok;
                    s_k_ptrs[tid] = ptr;
                    float k_sc; std::memcpy(&k_sc, ptr + D_IDX, sizeof(float));
                    s_k_scale[tid] = k_sc;
                }
            }
        }
        s_valid[tid] = ok ? 1u : 0u;
        if (!ok) { s_k_ptrs[tid] = nullptr; s_k_scale[tid] = 0.0f; }
    }
    if (tid < H_IDX) s_W[tid] = weights[static_cast<int64_t>(row) * H_IDX + tid];
    const uint8_t* q_src = q_fp8 + static_cast<int64_t>(row) * H_IDX * D_IDX;
    for (int idx = tid * 4; idx < H_IDX * D_IDX; idx += 128 * 4)
        *reinterpret_cast<uint32_t*>(&s_Q[idx / D_IDX][idx % D_IDX]) = *reinterpret_cast<const uint32_t*>(q_src + idx);
    __syncthreads();

    for (int idx = tid * 4; idx < BLOCK_K * D_IDX; idx += 128 * 4) {
        const int k_loc = idx / D_IDX, d_loc = idx % D_IDX;
        uint32_t v = 0u;
        if (s_valid[k_loc]) std::memcpy(&v, s_k_ptrs[k_loc] + d_loc, sizeof(uint32_t));
        *reinterpret_cast<uint32_t*>(&s_K[k_loc][d_loc]) = v;
    }
    __syncthreads();

    const int k_tile_base = wave_id * 16, col = lane_id & 15, half = lane_id >> 4, k_local = k_tile_base + col;
    const float k_sc = s_k_scale[k_local];
    float partial_score = 0.0f;
    #pragma unroll
    for (int m_tile = 0; m_tile < H_IDX / 16; ++m_tile) {
        f32x8_t acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int kt = 0; kt < D_IDX / 16; ++kt) {
            acc = wmma_f32_16x16x16_fp8_fp8_w32(
                load_wmma_a_fp8_gfx12(&s_Q[m_tile * 16][kt * 16], D_PAD, lane_id),
                load_wmma_b_nt_fp8_gfx12(&s_K[k_tile_base][kt * 16], D_PAD, lane_id), acc);
        }
        const int h_base = m_tile * 16 + half * 8;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float v = acc[i] * k_sc;
            if (v > 0.0f) partial_score += v * s_W[h_base + i];
        }
    }
    const float final_logit = partial_score + __shfl_xor(partial_score, 16, 32);
    const int g_k = k_base + k_local;
    if (half == 0 && g_k < max_k_len)
        out_logits[static_cast<int64_t>(row) * stride_out_r + g_k] = s_valid[k_local] ? final_logit : -INFINITY;
}

void launch_dsv41_indexer_prefill_paged_wmma_fp8(
    const uint8_t* q_fp8, const uint8_t* k_cache_u8, const float* weights,
    const int32_t* block_table, const int32_t* token_to_req,
    const int32_t* cu_seqlen_ks, const int32_t* cu_seqlen_ke,
    float* out_logits, int num_rows, int h_idx, int d_idx, int max_k_len,
    int max_blocks_per_seq, int64_t k_block_size, int64_t k_stride_blk,
    int64_t k_stride_tok, int64_t num_k_blocks, int64_t stride_out_r, hipStream_t stream
) {
    if (num_rows <= 0 || max_k_len <= 0) return;
    dim3 grid(num_rows, (max_k_len + 63) / 64), block(128);
    if (h_idx == 64 && d_idx == 128) {
        hipLaunchKernelGGL((dsv41_indexer_prefill_paged_wmma_fp8_kernel<64, 128, 64>), grid, block, 0, stream,
            q_fp8, k_cache_u8, weights, block_table, token_to_req, cu_seqlen_ks, cu_seqlen_ke,
            out_logits, num_rows, max_k_len, max_blocks_per_seq, k_block_size, k_stride_blk, k_stride_tok, num_k_blocks, stride_out_r);
    } else if (h_idx == 32 && d_idx == 128) {
        hipLaunchKernelGGL((dsv41_indexer_prefill_paged_wmma_fp8_kernel<32, 128, 64>), grid, block, 0, stream,
            q_fp8, k_cache_u8, weights, block_table, token_to_req, cu_seqlen_ks, cu_seqlen_ke,
            out_logits, num_rows, max_k_len, max_blocks_per_seq, k_block_size, k_stride_blk, k_stride_tok, num_k_blocks, stride_out_r);
    }
}

}  // namespace dsv41_rdna4_p2
