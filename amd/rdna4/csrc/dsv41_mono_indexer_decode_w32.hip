// Phase 3B: Single-Launch Fused Candidate-Indexer + Zero-(-inf)-Contention Radix Top-512 MonoKernel
// for DeepSeek-V4.1 Consumer Layers 24..36 on AMD RDNA4 (gfx1200 / gfx1201, B in [1, 16]).
//
// Collapses 2 separate GPU launches (candidate FP8 WMMA logits + Radix Top-512) into 1 launch:
//   - Grid = (num_rows,), Block = 256 threads (8 Wave32 waves, 1:1 thread-to-radix-bucket).
//   - Loads Q_fp8[row, 64, 128] ONCE into LDS (8 KB) for the entire row!
//   - Streams all candidate keys (e.g., 2048 * 8 = 16,384) in tiles of BLOCK_C = 128
//     (8 Wave32 waves x 16 keys/wave = 128 keys per tile!) using native gfx12 FP8 WMMA
//     directly into a static pre-allocated compact scratch row `scratch_logits[row, :]`
//     (and `scratch_toks[row, :]`), while simultaneously counting `s_total_fin` and
//     building Pass-1 MSB histogram `s_hist[256]` IN THE EXACT SAME PASS!
//   - Runs Pass 2 (and Pass 3-4 only on ties) directly inside the same workgroup and
//     compacts winning Top-512 logical compressed token IDs straight into `out_topk[row, :512]`!
//   - Saves 1 kernel launch + 1 full `[B, 16384]` VRAM read pass on every consumer index layer!

#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include "dsv41_e8m0_3d_loader.cuh"
#include "dsv41_rdna4_wmma.cuh"
#include "dsv41_radix_top512_w32.cuh"

namespace dsv41_rdna4_p2 {

template <int H_IDX = 64, int D_IDX = 128>
__global__ void __launch_bounds__(256, 1)
dsv41_mono_cand_indexer_top512_w32_kernel(
    const uint8_t* __restrict__ q_fp8,          // [num_rows, H_IDX, D_IDX]
    const uint8_t* __restrict__ k_cache_u8,     // 3D strided [num_blocks, block_size, row_bytes]
    const float* __restrict__ weights,          // [num_rows, H_IDX]
    const int32_t* __restrict__ block_table,    // [batch_size, max_blocks]
    const int32_t* __restrict__ seq_lens,       // [batch_size]
    const int32_t* __restrict__ cand_blocks,    // [num_rows, num_cand_blocks]
    float* __restrict__ scratch_logits,         // [num_rows, num_cands] static workspace
    int32_t* __restrict__ scratch_tok_ids,      // [num_rows, num_cands] static workspace
    int32_t* __restrict__ out_topk,             // [num_rows, out_stride]
    int num_rows,
    int next_n,
    int num_cand_blocks,
    int cand_block_size,
    int max_blocks_per_seq,
    int64_t k_block_size,
    int64_t k_stride_blk,
    int64_t k_stride_tok,
    int64_t num_k_blocks,
    int64_t out_stride,
    int k_top,
    bool seq_lens_is_2d
) {
    constexpr int BLOCK_C = 128;  // 8 Wave32 waves x 16 keys/wave = 128 keys/tile!
    const int row = blockIdx.x;
    if (row >= num_rows) return;

    const int tid = threadIdx.x;   // 0..255
    const int wave_id = tid >> 5;  // 0..7
    const int lane_id = tid & 31;
    const int desc_b = 255 - tid;

    const int req_id = row / next_n;
    const int seq_len = dsv41_indexer_row_end(seq_lens, row, next_n, seq_lens_is_2d);
    const int num_cands = num_cand_blocks * cand_block_size;

    __shared__ uint8_t s_Q[H_IDX][D_IDX];         // 8 KB
    __shared__ uint8_t s_K[BLOCK_C][D_IDX];       // 16 KB
    __shared__ float s_W[H_IDX];                  // 256 B
    __shared__ float s_k_scale[BLOCK_C];          // 512 B
    __shared__ uint8_t s_valid[BLOCK_C];          // 128 B
    __shared__ const uint8_t* s_k_ptrs[BLOCK_C];  // 1 KB
    __shared__ uint32_t s_hist[256];              // 1 KB
    __shared__ uint32_t s_wave_totals[8];
    __shared__ uint32_t s_total_fin;
    __shared__ uint32_t s_thresh_b;
    __shared__ uint32_t s_gt_pass;
    __shared__ uint32_t s_bcnt;
    __shared__ uint32_t s_wcur;
    __shared__ uint32_t s_tcur;
    // Total LDS = ~27.5 KB (< 64 KB/CU, zero spill!)

    // 1. Load Q[row] & weights once + initialize Pass-1 MSB histogram
    const uint8_t* q_src = q_fp8 + static_cast<int64_t>(row) * H_IDX * D_IDX;
    for (int idx = tid * 4; idx < H_IDX * D_IDX; idx += 256 * 4) {
        *reinterpret_cast<uint32_t*>(&s_Q[idx / D_IDX][idx % D_IDX]) =
            *reinterpret_cast<const uint32_t*>(q_src + idx);
    }
    if (tid < H_IDX) s_W[tid] = weights[static_cast<int64_t>(row) * H_IDX + tid];
    s_hist[tid] = 0u;
    if (tid == 0) {
        s_total_fin = 0u;
        s_wcur = 0u;
        s_tcur = 0u;
    }
    __syncthreads();

    const int32_t* bt_row = block_table + static_cast<int64_t>(req_id) * max_blocks_per_seq;
    const int32_t* cb_row = cand_blocks + static_cast<int64_t>(row) * num_cand_blocks;
    float* r_logits = scratch_logits + static_cast<int64_t>(row) * num_cands;
    int32_t* r_toks = scratch_tok_ids + static_cast<int64_t>(row) * num_cands;
    int32_t* r_out = out_topk + static_cast<int64_t>(row) * out_stride;

    const int n_local_base = wave_id * 16;
    const int col = lane_id & 15;
    const int half = lane_id >> 4;
    const int c_local = n_local_base + col;
    constexpr int NUM_M_TILES = H_IDX / 16;
    constexpr int NUM_K_TILES = D_IDX / 16;

    // 2. Stream candidate tiles of 128 keys: FP8 WMMA + FUSED Pass-1 MSB Histogram!
    for (int c_base = 0; c_base < num_cands; c_base += BLOCK_C) {
        if (tid < BLOCK_C) {
            int g_c = c_base + tid;
            int32_t tok_pos = -1;
            bool ok = false;
            if (g_c < num_cands) {
                int32_t coarse_id = cb_row[g_c / cand_block_size];
                if (coarse_id >= 0) {
                    tok_pos = coarse_id * cand_block_size + (g_c % cand_block_size);
                    int blk_idx = tok_pos / static_cast<int>(k_block_size);
                    if (tok_pos < seq_len && blk_idx < max_blocks_per_seq) {
                        int32_t phys_blk = bt_row[blk_idx];
                        if (phys_blk >= 0 && static_cast<int64_t>(phys_blk) < num_k_blocks) {
                            const uint8_t* ptr = k_cache_u8 + static_cast<int64_t>(phys_blk) * k_stride_blk
                                                 + (tok_pos % static_cast<int>(k_block_size)) * k_stride_tok;
                            s_k_ptrs[tid] = ptr;
                            float ksc;
                            std::memcpy(&ksc, ptr + D_IDX, sizeof(float));
                            s_k_scale[tid] = ksc;
                            ok = true;
                        }
                    }
                }
                r_toks[g_c] = ok ? tok_pos : -1;
            }
            s_valid[tid] = ok ? 1u : 0u;
            if (!ok) { s_k_ptrs[tid] = nullptr; s_k_scale[tid] = 0.0f; }
        }
        __syncthreads();

        for (int idx = tid * 4; idx < BLOCK_C * D_IDX; idx += 256 * 4) {
            int cb = idx / D_IDX, d = idx % D_IDX;
            uint32_t val = (s_valid[cb] && s_k_ptrs[cb] != nullptr)
                               ? *reinterpret_cast<const uint32_t*>(s_k_ptrs[cb] + d)
                               : 0u;
            *reinterpret_cast<uint32_t*>(&s_K[cb][d]) = val;
        }
        __syncthreads();

        const float k_sc = s_k_scale[c_local];
        float partial = 0.0f;
        #pragma unroll
        for (int m_tile = 0; m_tile < NUM_M_TILES; ++m_tile) {
            f32x8_t acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int kt = 0; kt < NUM_K_TILES; ++kt) {
                fp8x8_t af = load_wmma_a_fp8_gfx12(&s_Q[m_tile * 16][kt * 16], D_IDX, lane_id);
                fp8x8_t bf = load_wmma_b_nt_fp8_gfx12(&s_K[n_local_base][kt * 16], D_IDX, lane_id);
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
        const int g_c = c_base + c_local;
        if (half == 0 && g_c < num_cands) {
            const bool v_ok = (s_valid[c_local] != 0u) && isfinite(final_l);
            r_logits[g_c] = v_ok ? final_l : -INFINITY;
            if (v_ok) {
                uint32_t key = f32_to_ordered_u32(final_l);
                atomicAdd(&s_hist[(key >> 24) & 0xFFu], 1u);
                atomicAdd(&s_total_fin, 1u);
            }
        }
        __syncthreads();
    }

    // 3. In-CTA Adaptive Exact 32-bit Wave32 Radix Top-512 (Pass 0 already built in s_hist!)
    const uint32_t total_fin = s_total_fin;
    if (total_fin == 0u || k_top <= 0) {
        for (int j = tid; j < k_top; j += 256) r_out[j] = -1;
        return;
    }
    const uint32_t target_k = (total_fin < static_cast<uint32_t>(k_top)) ? total_fin : static_cast<uint32_t>(k_top);

    uint32_t prefix = 0u, pmask = 0u, gt_total = 0u, tie_budget = 0u;
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        if (pass > 0) {
            s_hist[tid] = 0u;
            __syncthreads();
            for (int i = tid; i < num_cands; i += 256) {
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

    // 4. Compact winning Top-512 logical token IDs directly into out_topk[row, :k_top]
    for (int i = tid; i < num_cands; i += 256) {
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
            if (pos < target_k) r_out[pos] = r_toks[i];
        }
    }
    __syncthreads();
    for (int j = static_cast<int>(target_k) + tid; j < k_top; j += 256) r_out[j] = -1;
}

void launch_dsv41_mono_cand_indexer_top512_w32(
    const uint8_t* q_fp8, const uint8_t* k_cache_u8, const float* weights,
    const int32_t* block_table, const int32_t* seq_lens, const int32_t* cand_blocks,
    float* scratch_logits, int32_t* scratch_tok_ids, int32_t* out_topk,
    int num_rows, int next_n, int h_idx, int d_idx, int num_cand_blocks, int cand_block_size,
    int max_blocks_per_seq, int64_t k_block_size, int64_t k_stride_blk,
    int64_t k_stride_tok, int64_t num_k_blocks, int64_t out_stride, int k_top, bool seq_lens_is_2d, hipStream_t stream
) {
    dim3 grid(num_rows), block(256);
    if (h_idx == 64 && d_idx == 128) {
        hipLaunchKernelGGL(
            (dsv41_mono_cand_indexer_top512_w32_kernel<64, 128>),
            grid, block, 0, stream,
            q_fp8, k_cache_u8, weights, block_table, seq_lens, cand_blocks,
            scratch_logits, scratch_tok_ids, out_topk,
            num_rows, next_n, num_cand_blocks, cand_block_size, max_blocks_per_seq,
            k_block_size, k_stride_blk, k_stride_tok, num_k_blocks, out_stride, k_top, seq_lens_is_2d
        );
    } else if (h_idx == 32 && d_idx == 128) {
        hipLaunchKernelGGL(
            (dsv41_mono_cand_indexer_top512_w32_kernel<32, 128>),
            grid, block, 0, stream,
            q_fp8, k_cache_u8, weights, block_table, seq_lens, cand_blocks,
            scratch_logits, scratch_tok_ids, out_topk,
            num_rows, next_n, num_cand_blocks, cand_block_size, max_blocks_per_seq,
            k_block_size, k_stride_blk, k_stride_tok, num_k_blocks, out_stride, k_top, seq_lens_is_2d
        );
    }
}

}  // namespace dsv41_rdna4_p2
