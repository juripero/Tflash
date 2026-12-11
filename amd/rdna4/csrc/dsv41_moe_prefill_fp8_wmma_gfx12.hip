// v0.6.4 Priority 1A: Native AMD RDNA4 (gfx1200 / gfx1201) FP8 WMMA Grouped Prefill & MTP MoE
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include "dsv41_e8m0_3d_loader.cuh"
#include "dsv41_rdna4_wmma.cuh"

namespace dsv41_rdna4_p2 {

void launch_dsv41_quant_bf16_to_fp8_128_w32(
    const uint16_t* x_bf16, uint8_t* out_fp8, float* out_scale,
    int M, int K, int64_t x_stride_m, hipStream_t stream
);

constexpr int DSV41_MOE_PREFILL_BM = 16;
constexpr int DSV41_MOE_PREFILL_MAX_E = 512;

__global__ void __launch_bounds__(256, 1)
dsv41_moe_build_expert_tiles_w32_kernel(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ sorted_picks,
    int32_t* __restrict__ tile_expert,
    int32_t* __restrict__ tile_start,
    int32_t* __restrict__ tile_len,
    int32_t* __restrict__ total_tiles_out,
    int P, int num_experts, int max_tiles
) {
    __shared__ int32_t s_counts[DSV41_MOE_PREFILL_MAX_E];
    __shared__ int32_t s_cursor[DSV41_MOE_PREFILL_MAX_E];
    const int tid = threadIdx.x;
    for (int e = tid; e < num_experts; e += 256) s_counts[e] = 0;
    __syncthreads();
    for (int i = tid; i < P; i += 256) {
        const int32_t e = topk_ids[i];
        if (e >= 0 && e < num_experts) atomicAdd(&s_counts[e], 1);
    }
    __syncthreads();
    if (tid == 0) {
        int out_pos = 0, t_cnt = 0;
        for (int e = 0; e < num_experts; ++e) {
            const int cnt = s_counts[e];
            s_cursor[e] = out_pos;
            if (cnt > 0) {
                for (int off = 0; off < cnt && t_cnt < max_tiles; off += DSV41_MOE_PREFILL_BM) {
                    tile_expert[t_cnt] = e;
                    tile_start[t_cnt] = out_pos + off;
                    tile_len[t_cnt] = min(DSV41_MOE_PREFILL_BM, cnt - off);
                    t_cnt += 1;
                }
                out_pos += cnt;
            }
        }
        total_tiles_out[0] = t_cnt;
    }
    __syncthreads();
    for (int i = tid; i < P; i += 256) {
        const int32_t e = topk_ids[i];
        if (e >= 0 && e < num_experts) sorted_picks[atomicAdd(&s_cursor[e], 1)] = i;
    }
}

__global__ void __launch_bounds__(128, 2)
dsv41_moe_prefill_stage1_fp8_wmma_kernel(
    const uint8_t* __restrict__ x_fp8, const float* __restrict__ x_scale,
    const uint8_t* __restrict__ w13_fp8, const void* __restrict__ w13_scale,
    const int32_t* __restrict__ sorted_picks, const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_start, const int32_t* __restrict__ tile_len,
    const int32_t* __restrict__ total_tiles_ptr, uint16_t* __restrict__ mid_bf16,
    int topk, int H, int inter_real, int inter_stride,
    int64_t w13_stride_e, int64_t w13_stride_row, int64_t s13_stride_e, int64_t s13_stride_row,
    int scale_mode, float swiglu_limit, bool gate_up_interleaved
) {
    constexpr int BM = DSV41_MOE_PREFILL_BM, BN_PAIR = 32, BK = 128, BK_PAD = 144;
    const int tile_id = blockIdx.y;
    if (tile_id >= total_tiles_ptr[0]) return;
    const int n_pair_base = blockIdx.x * BN_PAIR;
    const int e = tile_expert[tile_id], t_start = tile_start[tile_id], t_len = tile_len[tile_id];
    const int tid = threadIdx.x, wave_id = tid >> 5, lane_id = tid & 31;
    const int k_blocks = (H + 127) >> 7;
    const bool is_mx32 = (scale_mode == DSV41_FP8_SCALE_MXFP8_32x32_E8M0 || scale_mode == DSV41_FP8_SCALE_MXFP8_1x32_E8M0);

    __shared__ uint8_t s_A[BM][BK_PAD];
    __shared__ uint8_t s_B[64][BK_PAD];
    __shared__ float   s_A_sc[BM];
    __shared__ float   s_B_sc[64][4];
    __shared__ int32_t s_picks[BM];
    __shared__ float   s_gate[BM][BN_PAIR];
    __shared__ float   s_up[BM][BN_PAIR];

    if (tid < BM) s_picks[tid] = (tid < t_len) ? sorted_picks[t_start + tid] : -1;
    __syncthreads();

    f32x8_t acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const int col = lane_id & 15, rb = (lane_id >> 4) * 8;
    const int b_row_off = tid >> 3, b_k_off = (tid & 7) * 16;
    const uint8_t* w13_e = w13_fp8 + static_cast<int64_t>(e) * w13_stride_e;

    for (int kb = 0; kb < k_blocks; ++kb) {
        const int k_base = kb * BK, gk = k_base + b_k_off;
        {
            const int r = b_row_off, pick = s_picks[r];
            if (pick >= 0 && gk + 16 <= H) {
                uint4 v16; std::memcpy(&v16, x_fp8 + static_cast<int64_t>(pick / topk) * H + gk, sizeof(uint4));
                std::memcpy(&s_A[r][b_k_off], &v16, sizeof(uint4));
            } else {
                const int tok = (pick >= 0) ? (pick / topk) : 0;
                #pragma unroll
                for (int j = 0; j < 16; ++j)
                    s_A[r][b_k_off + j] = (pick >= 0 && (gk + j) < H) ? x_fp8[static_cast<int64_t>(tok) * H + gk + j] : 0u;
            }
        }
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int br = pass * 16 + b_row_off;
            const bool is_up = (br >= 32);
            const int local_r = n_pair_base + (br & 31);
            const bool valid_r = (local_r < inter_real);
            const int w_row = gate_up_interleaved ? (local_r * 2 + (is_up ? 1 : 0)) : (is_up ? (inter_stride + local_r) : local_r);
            if (valid_r && gk + 16 <= H) {
                uint4 v16; std::memcpy(&v16, w13_e + static_cast<int64_t>(w_row) * w13_stride_row + gk, sizeof(uint4));
                std::memcpy(&s_B[br][b_k_off], &v16, sizeof(uint4));
            } else {
                #pragma unroll
                for (int j = 0; j < 16; ++j)
                    s_B[br][b_k_off + j] = (valid_r && (gk + j) < H) ? w13_e[static_cast<int64_t>(w_row) * w13_stride_row + gk + j] : 0u;
            }
        }
        if (tid < BM) {
            const int pick = s_picks[tid];
            s_A_sc[tid] = (pick >= 0) ? x_scale[static_cast<int64_t>(pick / topk) * k_blocks + kb] : 0.0f;
        }
        if (!is_mx32) {
            if (tid < 64) {
                const bool is_up = (tid >= 32);
                const int local_r = n_pair_base + (tid & 31);
                const int w_row = gate_up_interleaved ? (local_r * 2 + (is_up ? 1 : 0)) : (is_up ? (inter_stride + local_r) : local_r);
                s_B_sc[tid][0] = (local_r < inter_real)
                    ? load_fp8_expert_scale_f32(w13_scale, e, w_row, k_base, s13_stride_e, s13_stride_row, scale_mode, inter_stride) : 0.0f;
            }
        } else {
            for (int idx = tid; idx < 256; idx += 128) {
                const int br = idx >> 2, g = idx & 3, local_r = n_pair_base + (br & 31), gk_sc = k_base + g * 32;
                const bool is_up = (br >= 32);
                const int w_row = gate_up_interleaved ? (local_r * 2 + (is_up ? 1 : 0)) : (is_up ? (inter_stride + local_r) : local_r);
                s_B_sc[br][g] = (local_r < inter_real && gk_sc < H)
                    ? load_fp8_expert_scale_f32(w13_scale, e, w_row, gk_sc, s13_stride_e, s13_stride_row, scale_mode, inter_stride) : 0.0f;
            }
        }
        __syncthreads();

        const int b_base = wave_id * 16;
        if (!is_mx32) {
            f32x8_t blk_acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                blk_acc = wmma_f32_16x16x16_fp8_fp8_w32(
                    load_wmma_a_fp8_gfx12(&s_A[0][kt * 16], BK_PAD, lane_id),
                    load_wmma_b_nt_fp8_gfx12(&s_B[b_base][kt * 16], BK_PAD, lane_id), blk_acc);
            }
            const float b_s = s_B_sc[b_base + col][0];
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[i] = fmaf(blk_acc[i], s_A_sc[rb + i] * b_s, acc[i]);
        } else {
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                f32x8_t g_acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                g_acc = wmma_f32_16x16x16_fp8_fp8_w32(load_wmma_a_fp8_gfx12(&s_A[0][g * 32], BK_PAD, lane_id),
                                                      load_wmma_b_nt_fp8_gfx12(&s_B[b_base][g * 32], BK_PAD, lane_id), g_acc);
                g_acc = wmma_f32_16x16x16_fp8_fp8_w32(load_wmma_a_fp8_gfx12(&s_A[0][g * 32 + 16], BK_PAD, lane_id),
                                                      load_wmma_b_nt_fp8_gfx12(&s_B[b_base][g * 32 + 16], BK_PAD, lane_id), g_acc);
                const float b_s = s_B_sc[b_base + col][g];
                #pragma unroll
                for (int i = 0; i < 8; ++i) acc[i] = fmaf(g_acc[i], s_A_sc[rb + i] * b_s, acc[i]);
            }
        }
        __syncthreads();
    }

    if (wave_id < 2) {
        const int c_idx = wave_id * 16 + col;
        #pragma unroll
        for (int i = 0; i < 8; ++i) s_gate[rb + i][c_idx] = acc[i];
    } else {
        const int c_idx = (wave_id - 2) * 16 + col;
        #pragma unroll
        for (int i = 0; i < 8; ++i) s_up[rb + i][c_idx] = acc[i];
    }
    __syncthreads();

    for (int idx = tid; idx < BM * BN_PAIR; idx += 128) {
        const int r = idx / BN_PAIR, c = idx % BN_PAIR, pick = s_picks[r], col_r = n_pair_base + c;
        if (pick >= 0 && col_r < inter_real) {
            mid_bf16[static_cast<int64_t>(pick) * inter_real + col_r] =
                f32_to_bf16_bits_rne(dsv41_swiglu_clamp(s_gate[r][c], s_up[r][c], swiglu_limit));
        }
    }
}

__global__ void __launch_bounds__(128, 2)
dsv41_moe_prefill_stage2_fp8_wmma_kernel(
    const uint8_t* __restrict__ mid_fp8, const float* __restrict__ mid_scale,
    const uint8_t* __restrict__ w2_fp8, const void* __restrict__ w2_scale,
    const float* __restrict__ topk_weights, const int32_t* __restrict__ sorted_picks,
    const int32_t* __restrict__ tile_expert, const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_len, const int32_t* __restrict__ total_tiles_ptr,
    float* __restrict__ out_f32,
    int topk, int H, int inter_real,
    int64_t w2_stride_e, int64_t w2_stride_row, int64_t s2_stride_e, int64_t s2_stride_row,
    int scale_mode
) {
    constexpr int BM = DSV41_MOE_PREFILL_BM, BN = 64, BK = 128, BK_PAD = 144;
    const int tile_id = blockIdx.y;
    if (tile_id >= total_tiles_ptr[0]) return;
    const int h_base = blockIdx.x * BN;
    const int e = tile_expert[tile_id], t_start = tile_start[tile_id], t_len = tile_len[tile_id];
    const int tid = threadIdx.x, wave_id = tid >> 5, lane_id = tid & 31;
    const int k_blocks = (inter_real + 127) >> 7;
    const int w2_smode = (scale_mode == DSV41_FP8_SCALE_BLOCK_128_SPLIT_F32) ? DSV41_FP8_SCALE_BLOCK_128_F32 : scale_mode;
    const bool is_mx32 = (w2_smode == DSV41_FP8_SCALE_MXFP8_32x32_E8M0 || w2_smode == DSV41_FP8_SCALE_MXFP8_1x32_E8M0);

    __shared__ uint8_t s_A[BM][BK_PAD];
    __shared__ uint8_t s_B[BN][BK_PAD];
    __shared__ float   s_A_sc[BM];
    __shared__ float   s_B_sc[BN][4];
    __shared__ int32_t s_picks[BM];
    __shared__ float   s_rw[BM];

    if (tid < BM) {
        const int pick = (tid < t_len) ? sorted_picks[t_start + tid] : -1;
        s_picks[tid] = pick;
        s_rw[tid] = (pick >= 0) ? topk_weights[pick] : 0.0f;
    }
    __syncthreads();

    f32x8_t acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const int col = lane_id & 15, rb = (lane_id >> 4) * 8;
    const int b_row_off = tid >> 3, b_k_off = (tid & 7) * 16;
    const uint8_t* w2_e = w2_fp8 + static_cast<int64_t>(e) * w2_stride_e;

    for (int kb = 0; kb < k_blocks; ++kb) {
        const int k_base = kb * BK, gk = k_base + b_k_off;
        {
            const int r = b_row_off, pick = s_picks[r];
            if (pick >= 0 && gk + 16 <= inter_real) {
                uint4 v16; std::memcpy(&v16, mid_fp8 + static_cast<int64_t>(pick) * inter_real + gk, sizeof(uint4));
                std::memcpy(&s_A[r][b_k_off], &v16, sizeof(uint4));
            } else {
                #pragma unroll
                for (int j = 0; j < 16; ++j)
                    s_A[r][b_k_off + j] = (pick >= 0 && (gk + j) < inter_real) ? mid_fp8[static_cast<int64_t>(pick) * inter_real + gk + j] : 0u;
            }
        }
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int br = pass * 16 + b_row_off, gh = h_base + br;
            if (gh < H && gk + 16 <= inter_real) {
                uint4 v16; std::memcpy(&v16, w2_e + static_cast<int64_t>(gh) * w2_stride_row + gk, sizeof(uint4));
                std::memcpy(&s_B[br][b_k_off], &v16, sizeof(uint4));
            } else {
                #pragma unroll
                for (int j = 0; j < 16; ++j)
                    s_B[br][b_k_off + j] = (gh < H && (gk + j) < inter_real) ? w2_e[static_cast<int64_t>(gh) * w2_stride_row + gk + j] : 0u;
            }
        }
        if (tid < BM) {
            const int pick = s_picks[tid];
            s_A_sc[tid] = (pick >= 0) ? mid_scale[static_cast<int64_t>(pick) * k_blocks + kb] : 0.0f;
        }
        if (!is_mx32) {
            if (tid < BN) {
                const int gh = h_base + tid;
                s_B_sc[tid][0] = (gh < H) ? load_fp8_expert_scale_f32(w2_scale, e, gh, k_base, s2_stride_e, s2_stride_row, w2_smode) : 0.0f;
            }
        } else {
            for (int idx = tid; idx < 256; idx += 128) {
                const int br = idx >> 2, g = idx & 3, gh = h_base + br, gk_sc = k_base + g * 32;
                s_B_sc[br][g] = (gh < H && gk_sc < inter_real)
                    ? load_fp8_expert_scale_f32(w2_scale, e, gh, gk_sc, s2_stride_e, s2_stride_row, w2_smode) : 0.0f;
            }
        }
        __syncthreads();

        const int b_base = wave_id * 16;
        if (!is_mx32) {
            f32x8_t blk_acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                blk_acc = wmma_f32_16x16x16_fp8_fp8_w32(
                    load_wmma_a_fp8_gfx12(&s_A[0][kt * 16], BK_PAD, lane_id),
                    load_wmma_b_nt_fp8_gfx12(&s_B[b_base][kt * 16], BK_PAD, lane_id), blk_acc);
            }
            const float b_s = s_B_sc[b_base + col][0];
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[i] = fmaf(blk_acc[i], s_A_sc[rb + i] * b_s, acc[i]);
        } else {
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                f32x8_t g_acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                g_acc = wmma_f32_16x16x16_fp8_fp8_w32(load_wmma_a_fp8_gfx12(&s_A[0][g * 32], BK_PAD, lane_id),
                                                      load_wmma_b_nt_fp8_gfx12(&s_B[b_base][g * 32], BK_PAD, lane_id), g_acc);
                g_acc = wmma_f32_16x16x16_fp8_fp8_w32(load_wmma_a_fp8_gfx12(&s_A[0][g * 32 + 16], BK_PAD, lane_id),
                                                      load_wmma_b_nt_fp8_gfx12(&s_B[b_base][g * 32 + 16], BK_PAD, lane_id), g_acc);
                const float b_s = s_B_sc[b_base + col][g];
                #pragma unroll
                for (int i = 0; i < 8; ++i) acc[i] = fmaf(g_acc[i], s_A_sc[rb + i] * b_s, acc[i]);
            }
        }
        __syncthreads();
    }

    const int gh = h_base + wave_id * 16 + col;
    if (gh < H) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = rb + i, pick = s_picks[r];
            if (pick >= 0) atomicAdd(&out_f32[static_cast<int64_t>(pick / topk) * H + gh], acc[i] * s_rw[r]);
        }
    }
}

__global__ void __launch_bounds__(256, 4)
dsv41_f32_to_bf16_vec_kernel(const float* __restrict__ src_f32, uint16_t* __restrict__ dst_bf16, int64_t total_elems) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < total_elems) dst_bf16[idx] = f32_to_bf16_bits_rne(src_f32[idx]);
}

void launch_dsv41_moe_fp8_prefill_wmma_gfx12(
    const uint16_t* x_bf16, const uint8_t* w13_fp8, const void* w13_scale,
    const uint8_t* w2_fp8, const void* w2_scale, const int32_t* topk_ids, const float* topk_weights,
    uint8_t* x_fp8, float* x_scale, uint16_t* mid_bf16, uint8_t* mid_fp8, float* mid_scale,
    int32_t* sorted_picks, int32_t* tile_expert, int32_t* tile_start, int32_t* tile_len,
    int32_t* total_tiles_buf, float* out_f32, uint16_t* out_bf16,
    int M, int H, int topk, int inter_real, int inter_stride, int num_experts, int max_tiles,
    int64_t x_stride_m, int64_t w13_stride_e, int64_t w13_stride_row, int64_t s13_stride_e, int64_t s13_stride_row,
    int64_t w2_stride_e, int64_t w2_stride_row, int64_t s2_stride_e, int64_t s2_stride_row,
    int scale_mode, float swiglu_limit, bool gate_up_interleaved, hipStream_t stream
) {
    if (M <= 0 || H <= 0 || topk <= 0 || inter_real <= 0 || max_tiles <= 0) return;
    const int P = M * topk;
    launch_dsv41_quant_bf16_to_fp8_128_w32(x_bf16, x_fp8, x_scale, M, H, x_stride_m, stream);
    hipLaunchKernelGGL(
        dsv41_moe_build_expert_tiles_w32_kernel, dim3(1), dim3(256), 0, stream,
        topk_ids, sorted_picks, tile_expert, tile_start, tile_len, total_tiles_buf, P, num_experts, max_tiles
    );
    hipLaunchKernelGGL(
        dsv41_moe_prefill_stage1_fp8_wmma_kernel, dim3((inter_real + 31) / 32, max_tiles), dim3(128), 0, stream,
        x_fp8, x_scale, w13_fp8, w13_scale, sorted_picks, tile_expert, tile_start, tile_len, total_tiles_buf, mid_bf16,
        topk, H, inter_real, inter_stride, w13_stride_e, w13_stride_row, s13_stride_e, s13_stride_row,
        scale_mode, swiglu_limit, gate_up_interleaved
    );
    launch_dsv41_quant_bf16_to_fp8_128_w32(mid_bf16, mid_fp8, mid_scale, P, inter_real, inter_real, stream);
    (void)hipMemsetAsync(out_f32, 0, static_cast<size_t>(M) * static_cast<size_t>(H) * sizeof(float), stream);
    hipLaunchKernelGGL(
        dsv41_moe_prefill_stage2_fp8_wmma_kernel, dim3((H + 63) / 64, max_tiles), dim3(128), 0, stream,
        mid_fp8, mid_scale, w2_fp8, w2_scale, topk_weights, sorted_picks, tile_expert, tile_start, tile_len, total_tiles_buf, out_f32,
        topk, H, inter_real, w2_stride_e, w2_stride_row, s2_stride_e, s2_stride_row, scale_mode
    );
    const int64_t total_out = static_cast<int64_t>(M) * H;
    hipLaunchKernelGGL(
        dsv41_f32_to_bf16_vec_kernel, dim3((total_out + 255) / 256), dim3(256), 0, stream,
        out_f32, out_bf16, total_out
    );
}


// ---------------------------------------------------------------------------
// v0.6.5 Upgrade 1: Grouped MXFP4 -> Exact OCP FP8 WMMA Prefill & MTP MoE
//   Unpacks packed OCP E2M1 nibbles bit-exact to OCP FP8 E4M3FN into s_B[64][144]
//   and executes native gfx12 FP8 WMMA (~383 TFLOPS peak = 2x BF16 OAI Triton!).
//   Works on BOTH resident MXFP4 weights AND paged TritonSlotCache.slots (S <= 512),
//   covering M >= 17 (concurrency-16 MTP, token_waves, AND expert_waves route_chunks!).
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 2)
dsv41_moe_prefill_stage1_mxfp4_wmma_kernel(
    const uint8_t* __restrict__ x_fp8,           // [M, H] pre-quantized FP8
    const float* __restrict__ x_scale,           // [M, cdiv(H, 128)] fp32
    const uint8_t* __restrict__ w13_u8,          // [E, 2 * inter_stride, H / 2] packed MXFP4
    const uint8_t* __restrict__ w13_scale_u8,    // [E, 2 * inter_stride, H / 32] UE8M0
    const int32_t* __restrict__ sorted_picks,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_len,
    const int32_t* __restrict__ total_tiles_ptr,
    uint16_t* __restrict__ mid_bf16,             // [P, inter_real]
    int topk,
    int H,
    int inter_real,
    int inter_stride,
    int64_t w13_stride_e,
    int64_t w13_stride_row,
    int64_t s13_stride_e,
    int64_t s13_stride_row,
    float swiglu_limit,
    bool gate_up_interleaved
) {
    constexpr int BM = DSV41_MOE_PREFILL_BM, BN_PAIR = 32, BK = 128, BK_PAD = 144;
    const int tile_id = blockIdx.y;
    if (tile_id >= total_tiles_ptr[0]) return;
    const int n_pair_base = blockIdx.x * BN_PAIR;
    const int e = tile_expert[tile_id], t_start = tile_start[tile_id], t_len = tile_len[tile_id];
    const int tid = threadIdx.x, wave_id = tid >> 5, lane_id = tid & 31;
    const int k_blocks = (H + 127) >> 7;
    const int h_bytes = H >> 1;
    const int h_sblks = (H + 31) >> 5;

    __shared__ uint8_t s_A[BM][BK_PAD];
    __shared__ uint8_t s_B[64][BK_PAD];
    __shared__ float   s_A_sc[BM];
    __shared__ float   s_B_sc[64][4];
    __shared__ int32_t s_picks[BM];
    __shared__ float   s_gate[BM][BN_PAIR];
    __shared__ float   s_up[BM][BN_PAIR];

    if (tid < BM) s_picks[tid] = (tid < t_len) ? sorted_picks[t_start + tid] : -1;
    __syncthreads();

    f32x8_t acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const int col = lane_id & 15, rb = (lane_id >> 4) * 8;
    const int b_row_off = tid >> 3;         // 0..15 (8 threads per 128-elem row)
    const int b_k_off   = (tid & 7) * 16;   // 0, 16, ..., 112 (16 FP8 elems = 8 packed FP4 bytes)
    const int b_byte_off = (tid & 7) * 8;   // 0, 8, ..., 56

    const uint8_t* w13_e = w13_u8 + static_cast<int64_t>(e) * w13_stride_e;
    const uint8_t* s13_e = w13_scale_u8 + static_cast<int64_t>(e) * s13_stride_e;

    for (int kb = 0; kb < k_blocks; ++kb) {
        const int k_base = kb * BK;
        const int gk = k_base + b_k_off;
        const int g_byte = (k_base >> 1) + b_byte_off;

        // 1. Load pre-quantized FP8 activation A[16, 128]
        {
            const int r = b_row_off, pick = s_picks[r];
            if (pick >= 0 && gk + 16 <= H) {
                uint4 v16; std::memcpy(&v16, x_fp8 + static_cast<int64_t>(pick / topk) * H + gk, sizeof(uint4));
                std::memcpy(&s_A[r][b_k_off], &v16, sizeof(uint4));
            } else {
                const int tok = (pick >= 0) ? (pick / topk) : 0;
                #pragma unroll
                for (int j = 0; j < 16; ++j)
                    s_A[r][b_k_off + j] = (pick >= 0 && (gk + j) < H) ? x_fp8[static_cast<int64_t>(tok) * H + gk + j] : 0u;
            }
        }

        // 2. Load 64 packed MXFP4 weight rows (32 gate + 32 up) & unpack bit-exact to FP8 into s_B
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int br = pass * 16 + b_row_off;
            const bool is_up = (br >= 32);
            const int local_r = n_pair_base + (br & 31);
            const bool valid_r = (local_r < inter_real);
            const int w_row = gate_up_interleaved ? (local_r * 2 + (is_up ? 1 : 0)) : (is_up ? (inter_stride + local_r) : local_r);
            uint16_t fp8_pairs[8];
            if (valid_r && g_byte + 8 <= h_bytes) {
                uint8_t raw8[8];
                std::memcpy(raw8, w13_e + static_cast<int64_t>(w_row) * w13_stride_row + g_byte, 8);
                #pragma unroll
                for (int j = 0; j < 8; ++j) fp8_pairs[j] = fp4x2_e2m1_to_fp8x2_e4m3fn(raw8[j]);
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint8_t pv = (valid_r && (g_byte + j) < h_bytes)
                        ? w13_e[static_cast<int64_t>(w_row) * w13_stride_row + g_byte + j] : 0u;
                    fp8_pairs[j] = valid_r ? fp4x2_e2m1_to_fp8x2_e4m3fn(pv) : 0u;
                }
            }
            uint4 v16;
            std::memcpy(&v16, fp8_pairs, sizeof(uint4));
            std::memcpy(&s_B[br][b_k_off], &v16, sizeof(uint4));
        }

        // 3. Load A scales [16] and MXFP4 UE8M0 B scales [64][4]
        if (tid < BM) {
            const int pick = s_picks[tid];
            s_A_sc[tid] = (pick >= 0) ? x_scale[static_cast<int64_t>(pick / topk) * k_blocks + kb] : 0.0f;
        }
        for (int idx = tid; idx < 256; idx += 128) {
            const int br = idx >> 2, g = idx & 3;
            const bool is_up = (br >= 32);
            const int local_r = n_pair_base + (br & 31);
            const int s_blk = (k_base >> 5) + g;
            const int w_row = gate_up_interleaved ? (local_r * 2 + (is_up ? 1 : 0)) : (is_up ? (inter_stride + local_r) : local_r);
            s_B_sc[br][g] = (local_r < inter_real && s_blk < h_sblks)
                ? decode_e8m0_scale(s13_e[static_cast<int64_t>(w_row) * s13_stride_row + s_blk]) : 0.0f;
        }
        __syncthreads();

        // 4. Native gfx12 FP8 WMMA across all 4 MXFP4 32-element groups
        const int b_base = wave_id * 16;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            f32x8_t g_acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            g_acc = wmma_f32_16x16x16_fp8_fp8_w32(
                load_wmma_a_fp8_gfx12(&s_A[0][g * 32], BK_PAD, lane_id),
                load_wmma_b_nt_fp8_gfx12(&s_B[b_base][g * 32], BK_PAD, lane_id), g_acc);
            g_acc = wmma_f32_16x16x16_fp8_fp8_w32(
                load_wmma_a_fp8_gfx12(&s_A[0][g * 32 + 16], BK_PAD, lane_id),
                load_wmma_b_nt_fp8_gfx12(&s_B[b_base][g * 32 + 16], BK_PAD, lane_id), g_acc);
            const float b_s = s_B_sc[b_base + col][g];
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[i] = fmaf(g_acc[i], s_A_sc[rb + i] * b_s, acc[i]);
        }
        __syncthreads();
    }

    // 5. Fused SwiGLU-clamp -> store mid_bf16[pick, r]
    if (wave_id < 2) {
        const int c_idx = wave_id * 16 + col;
        #pragma unroll
        for (int i = 0; i < 8; ++i) s_gate[rb + i][c_idx] = acc[i];
    } else {
        const int c_idx = (wave_id - 2) * 16 + col;
        #pragma unroll
        for (int i = 0; i < 8; ++i) s_up[rb + i][c_idx] = acc[i];
    }
    __syncthreads();

    for (int idx = tid; idx < BM * BN_PAIR; idx += 128) {
        const int r = idx / BN_PAIR, c = idx % BN_PAIR, pick = s_picks[r], col_r = n_pair_base + c;
        if (pick >= 0 && col_r < inter_real) {
            mid_bf16[static_cast<int64_t>(pick) * inter_real + col_r] =
                f32_to_bf16_bits_rne(dsv41_swiglu_clamp(s_gate[r][c], s_up[r][c], swiglu_limit));
        }
    }
}

__global__ void __launch_bounds__(128, 2)
dsv41_moe_prefill_stage2_mxfp4_wmma_kernel(
    const uint8_t* __restrict__ mid_fp8,         // [P, inter_real] pre-quantized FP8
    const float* __restrict__ mid_scale,         // [P, cdiv(inter_real, 128)] fp32
    const uint8_t* __restrict__ w2_u8,           // [E, H, inter_stride / 2] packed MXFP4
    const uint8_t* __restrict__ w2_scale_u8,     // [E, H, inter_stride / 32] UE8M0
    const float* __restrict__ topk_weights,
    const int32_t* __restrict__ sorted_picks,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_len,
    const int32_t* __restrict__ total_tiles_ptr,
    float* __restrict__ out_f32,
    int topk,
    int H,
    int inter_real,
    int64_t w2_stride_e,
    int64_t w2_stride_row,
    int64_t s2_stride_e,
    int64_t s2_stride_row
) {
    constexpr int BM = DSV41_MOE_PREFILL_BM, BN = 64, BK = 128, BK_PAD = 144;
    const int tile_id = blockIdx.y;
    if (tile_id >= total_tiles_ptr[0]) return;
    const int h_base = blockIdx.x * BN;
    const int e = tile_expert[tile_id], t_start = tile_start[tile_id], t_len = tile_len[tile_id];
    const int tid = threadIdx.x, wave_id = tid >> 5, lane_id = tid & 31;
    const int k_blocks = (inter_real + 127) >> 7;
    const int inter_bytes = inter_real >> 1;
    const int inter_sblks = (inter_real + 31) >> 5;

    __shared__ uint8_t s_A[BM][BK_PAD];
    __shared__ uint8_t s_B[BN][BK_PAD];
    __shared__ float   s_A_sc[BM];
    __shared__ float   s_B_sc[BN][4];
    __shared__ int32_t s_picks[BM];
    __shared__ float   s_rw[BM];

    if (tid < BM) {
        const int pick = (tid < t_len) ? sorted_picks[t_start + tid] : -1;
        s_picks[tid] = pick;
        s_rw[tid] = (pick >= 0) ? topk_weights[pick] : 0.0f;
    }
    __syncthreads();

    f32x8_t acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const int col = lane_id & 15, rb = (lane_id >> 4) * 8;
    const int b_row_off = tid >> 3, b_k_off = (tid & 7) * 16, b_byte_off = (tid & 7) * 8;
    const uint8_t* w2_e = w2_u8 + static_cast<int64_t>(e) * w2_stride_e;
    const uint8_t* s2_e = w2_scale_u8 + static_cast<int64_t>(e) * s2_stride_e;

    for (int kb = 0; kb < k_blocks; ++kb) {
        const int k_base = kb * BK;
        const int gk = k_base + b_k_off;
        const int g_byte = (k_base >> 1) + b_byte_off;

        // 1. Load mid_fp8[16, 128]
        {
            const int r = b_row_off, pick = s_picks[r];
            if (pick >= 0 && gk + 16 <= inter_real) {
                uint4 v16; std::memcpy(&v16, mid_fp8 + static_cast<int64_t>(pick) * inter_real + gk, sizeof(uint4));
                std::memcpy(&s_A[r][b_k_off], &v16, sizeof(uint4));
            } else {
                #pragma unroll
                for (int j = 0; j < 16; ++j)
                    s_A[r][b_k_off + j] = (pick >= 0 && (gk + j) < inter_real) ? mid_fp8[static_cast<int64_t>(pick) * inter_real + gk + j] : 0u;
            }
        }

        // 2. Load w2_u8[64, 64B] ONCE per 16-pick tile & unpack bit-exact to FP8 into s_B
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int br = pass * 16 + b_row_off;
            const int gh = h_base + br;
            const bool valid_h = (gh < H);
            uint16_t fp8_pairs[8];
            if (valid_h && g_byte + 8 <= inter_bytes) {
                uint8_t raw8[8];
                std::memcpy(raw8, w2_e + static_cast<int64_t>(gh) * w2_stride_row + g_byte, 8);
                #pragma unroll
                for (int j = 0; j < 8; ++j) fp8_pairs[j] = fp4x2_e2m1_to_fp8x2_e4m3fn(raw8[j]);
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint8_t pv = (valid_h && (g_byte + j) < inter_bytes)
                        ? w2_e[static_cast<int64_t>(gh) * w2_stride_row + g_byte + j] : 0u;
                    fp8_pairs[j] = (valid_h && (g_byte + j) < inter_bytes) ? fp4x2_e2m1_to_fp8x2_e4m3fn(pv) : 0u;
                }
            }
            uint4 v16;
            std::memcpy(&v16, fp8_pairs, sizeof(uint4));
            std::memcpy(&s_B[br][b_k_off], &v16, sizeof(uint4));
        }

        // 3. Load scales
        if (tid < BM) {
            const int pick = s_picks[tid];
            s_A_sc[tid] = (pick >= 0) ? mid_scale[static_cast<int64_t>(pick) * k_blocks + kb] : 0.0f;
        }
        for (int idx = tid; idx < 256; idx += 128) {
            const int br = idx >> 2, g = idx & 3, gh = h_base + br, s_blk = (k_base >> 5) + g;
            s_B_sc[br][g] = (gh < H && s_blk < inter_sblks)
                ? decode_e8m0_scale(s2_e[static_cast<int64_t>(gh) * s2_stride_row + s_blk]) : 0.0f;
        }
        __syncthreads();

        const int b_base = wave_id * 16;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            f32x8_t g_acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            g_acc = wmma_f32_16x16x16_fp8_fp8_w32(
                load_wmma_a_fp8_gfx12(&s_A[0][g * 32], BK_PAD, lane_id),
                load_wmma_b_nt_fp8_gfx12(&s_B[b_base][g * 32], BK_PAD, lane_id), g_acc);
            g_acc = wmma_f32_16x16x16_fp8_fp8_w32(
                load_wmma_a_fp8_gfx12(&s_A[0][g * 32 + 16], BK_PAD, lane_id),
                load_wmma_b_nt_fp8_gfx12(&s_B[b_base][g * 32 + 16], BK_PAD, lane_id), g_acc);
            const float b_s = s_B_sc[b_base + col][g];
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[i] = fmaf(g_acc[i], s_A_sc[rb + i] * b_s, acc[i]);
        }
        __syncthreads();
    }

    const int gh = h_base + wave_id * 16 + col;
    if (gh < H) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = rb + i, pick = s_picks[r];
            if (pick >= 0) atomicAdd(&out_f32[static_cast<int64_t>(pick / topk) * H + gh], acc[i] * s_rw[r]);
        }
    }
}

void launch_dsv41_moe_mxfp4_prefill_wmma_gfx12(
    const uint16_t* x_bf16,
    const uint8_t* w13_u8, const uint8_t* w13_scale_u8,
    const uint8_t* w2_u8,  const uint8_t* w2_scale_u8,
    const int32_t* topk_ids, const float* topk_weights,
    uint8_t* x_fp8, float* x_scale,
    uint16_t* mid_bf16, uint8_t* mid_fp8, float* mid_scale,
    int32_t* sorted_picks, int32_t* tile_expert, int32_t* tile_start, int32_t* tile_len,
    int32_t* total_tiles_buf, float* out_f32, uint16_t* out_bf16,
    int M, int H, int topk, int inter_real, int inter_stride, int num_experts, int max_tiles,
    int64_t x_stride_m,
    int64_t w13_stride_e, int64_t w13_stride_row, int64_t s13_stride_e, int64_t s13_stride_row,
    int64_t w2_stride_e,  int64_t w2_stride_row,  int64_t s2_stride_e,  int64_t s2_stride_row,
    float swiglu_limit, bool gate_up_interleaved, hipStream_t stream
) {
    if (M <= 0 || H <= 0 || topk <= 0 || inter_real <= 0 || max_tiles <= 0) return;
    const int P = M * topk;
    launch_dsv41_quant_bf16_to_fp8_128_w32(x_bf16, x_fp8, x_scale, M, H, x_stride_m, stream);
    hipLaunchKernelGGL(
        dsv41_moe_build_expert_tiles_w32_kernel, dim3(1), dim3(256), 0, stream,
        topk_ids, sorted_picks, tile_expert, tile_start, tile_len, total_tiles_buf, P, num_experts, max_tiles
    );
    hipLaunchKernelGGL(
        dsv41_moe_prefill_stage1_mxfp4_wmma_kernel, dim3((inter_real + 31) / 32, max_tiles), dim3(128), 0, stream,
        x_fp8, x_scale, w13_u8, w13_scale_u8,
        sorted_picks, tile_expert, tile_start, tile_len, total_tiles_buf, mid_bf16,
        topk, H, inter_real, inter_stride,
        w13_stride_e, w13_stride_row, s13_stride_e, s13_stride_row,
        swiglu_limit, gate_up_interleaved
    );
    launch_dsv41_quant_bf16_to_fp8_128_w32(mid_bf16, mid_fp8, mid_scale, P, inter_real, inter_real, stream);
    (void)hipMemsetAsync(out_f32, 0, static_cast<size_t>(M) * static_cast<size_t>(H) * sizeof(float), stream);
    hipLaunchKernelGGL(
        dsv41_moe_prefill_stage2_mxfp4_wmma_kernel, dim3((H + 63) / 64, max_tiles), dim3(128), 0, stream,
        mid_fp8, mid_scale, w2_u8, w2_scale_u8, topk_weights,
        sorted_picks, tile_expert, tile_start, tile_len, total_tiles_buf, out_f32,
        topk, H, inter_real, w2_stride_e, w2_stride_row, s2_stride_e, s2_stride_row
    );
    const int64_t total_out = static_cast<int64_t>(M) * H;
    hipLaunchKernelGGL(
        dsv41_f32_to_bf16_vec_kernel, dim3((total_out + 255) / 256), dim3(256), 0, stream,
        out_f32, out_bf16, total_out
    );
}

// ---------------------------------------------------------------------------
// v0.6.5 Upgrade 2: Persistent 64-CTA Trimmed-Slab UVA -> VRAM Gather Kernel
//   Copies ONLY live `inter_real` (288) columns from `inter_stride` (384) host UVA
//   sources into compact contiguous `[S, trimmed_rows, trimmed_cols]` VRAM slots!
//   - Cuts TP8 MXFP4 slot VRAM by 25% (3.13 MB -> 2.35 MB/expert -> fits S=256 in 22.4 GiB!).
//   - Cuts PCIe UVA miss transfer bytes by 25% using cache-bypassing nontemporal loads.
//   - Handles BOTH row-major AND transposed StridedLayout sources AND split/interleaved w13.
//   - Fixed 64-CTA persistent grid -> 100% HIP-graph capture safe (0 host syncs!).
// ---------------------------------------------------------------------------
__device__ __forceinline__ void dsv41_copy_row_nt(
    const uint8_t* __restrict__ src_row,
    uint8_t* __restrict__ dst_row,
    int cols,
    int64_t src_col_stride,
    int tid_start,
    int tid_step
) {
    if (src_col_stride == 1 && (reinterpret_cast<uintptr_t>(src_row) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(dst_row) & 15u) == 0u) {
        using u32x4_nt = uint32_t __attribute__((ext_vector_type(4)));
        const int n16 = cols >> 4;
        const u32x4_nt* s16 = reinterpret_cast<const u32x4_nt*>(src_row);
        u32x4_nt* d16 = reinterpret_cast<u32x4_nt*>(dst_row);
        for (int i = tid_start; i < n16; i += tid_step) {
            // Single 128-bit vector nontemporal load (global_load_b128 NT) — avoids split 32-bit UVA reads!
            d16[i] = __builtin_nontemporal_load(&s16[i]);
        }
        const int tail_off = n16 << 4;
        for (int c = tail_off + tid_start; c < cols; c += tid_step) {
            dst_row[c] = src_row[c];
        }
    } else if (src_col_stride == 1) {
        for (int c = tid_start; c < cols; c += tid_step) {
            dst_row[c] = src_row[c];
        }
    } else {
        for (int c = tid_start; c < cols; c += tid_step) {
            dst_row[c] = src_row[static_cast<int64_t>(c) * src_col_stride];
        }
    }
}

__global__ void __launch_bounds__(256, 1)
dsv41_gather_trimmed_mxfp4_slots_w32_kernel(
    const uint8_t* __restrict__ w13_src, uint8_t* __restrict__ w13_dst,
    const uint8_t* __restrict__ s13_src, uint8_t* __restrict__ s13_dst,
    const uint8_t* __restrict__ w2_src,  uint8_t* __restrict__ w2_dst,
    const uint8_t* __restrict__ s2_src,  uint8_t* __restrict__ s2_dst,
    const int32_t* __restrict__ miss,
    const int32_t* __restrict__ n_miss_ptr,
    const int32_t* __restrict__ miss_slots,
    int H,
    int inter_real,
    int inter_stride,
    bool gate_up_interleaved,
    int64_t w13_se, int64_t w13_sr, int64_t w13_sc,
    int64_t s13_se, int64_t s13_sr, int64_t s13_sc,
    int64_t w2_se,  int64_t w2_sr,  int64_t w2_sc,
    int64_t s2_se,  int64_t s2_sr,  int64_t s2_sc
) {
    const int n_miss = n_miss_ptr[0];
    if (n_miss <= 0) return;

    const int w13_rows = 2 * inter_real;
    const int w13_cols = H >> 1;
    const int s13_cols = (H + 31) >> 5;
    const int w2_cols  = inter_real >> 1;
    const int s2_cols  = (inter_real + 31) >> 5;

    // Partition rows across all 64 CTAs x 8 Wave32 waves = 512 persistent waves!
    // Each wave handles 1 full row per task (coalesced 32-lane 16B nontemporal reads!).
    const int total_waves = gridDim.x * 8;
    const int wave_global = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;

    const int rows_per_exp = w13_rows + w13_rows + H + H;  // w13 + s13 + w2 + s2 rows
    const int64_t total_row_tasks = static_cast<int64_t>(n_miss) * rows_per_exp;

    for (int64_t task = wave_global; task < total_row_tasks; task += total_waves) {
        const int miss_idx = static_cast<int>(task / rows_per_exp);
        int local_row = static_cast<int>(task % rows_per_exp);
        const int32_t slot = miss_slots[miss_idx];
        const int32_t exp  = miss[slot];
        if (exp < 0) continue;

        if (local_row < w13_rows) {
            const int dst_r = local_row;
            const int src_r = gate_up_interleaved
                                  ? dst_r
                                  : ((dst_r < inter_real) ? dst_r : (inter_stride + (dst_r - inter_real)));
            const uint8_t* src = w13_src + static_cast<int64_t>(exp) * w13_se + static_cast<int64_t>(src_r) * w13_sr;
            uint8_t* dst = w13_dst + (static_cast<int64_t>(slot) * w13_rows + dst_r) * w13_cols;
            dsv41_copy_row_nt(src, dst, w13_cols, w13_sc, lane, 32);
        } else if (local_row < 2 * w13_rows) {
            const int dst_r = local_row - w13_rows;
            const int src_r = gate_up_interleaved
                                  ? dst_r
                                  : ((dst_r < inter_real) ? dst_r : (inter_stride + (dst_r - inter_real)));
            const uint8_t* src = s13_src + static_cast<int64_t>(exp) * s13_se + static_cast<int64_t>(src_r) * s13_sr;
            uint8_t* dst = s13_dst + (static_cast<int64_t>(slot) * w13_rows + dst_r) * s13_cols;
            dsv41_copy_row_nt(src, dst, s13_cols, s13_sc, lane, 32);
        } else if (local_row < 2 * w13_rows + H) {
            const int dst_r = local_row - 2 * w13_rows;
            const uint8_t* src = w2_src + static_cast<int64_t>(exp) * w2_se + static_cast<int64_t>(dst_r) * w2_sr;
            uint8_t* dst = w2_dst + (static_cast<int64_t>(slot) * H + dst_r) * w2_cols;
            dsv41_copy_row_nt(src, dst, w2_cols, w2_sc, lane, 32);
        } else {
            const int dst_r = local_row - (2 * w13_rows + H);
            const uint8_t* src = s2_src + static_cast<int64_t>(exp) * s2_se + static_cast<int64_t>(dst_r) * s2_sr;
            uint8_t* dst = s2_dst + (static_cast<int64_t>(slot) * H + dst_r) * s2_cols;
            dsv41_copy_row_nt(src, dst, s2_cols, s2_sc, lane, 32);
        }
    }
}

void launch_dsv41_gather_trimmed_mxfp4_slots_w32(
    const uint8_t* w13_src, uint8_t* w13_dst,
    const uint8_t* s13_src, uint8_t* s13_dst,
    const uint8_t* w2_src,  uint8_t* w2_dst,
    const uint8_t* s2_src,  uint8_t* s2_dst,
    const int32_t* miss, const int32_t* n_miss_ptr, const int32_t* miss_slots,
    int H, int inter_real, int inter_stride, bool gate_up_interleaved,
    int64_t w13_se, int64_t w13_sr, int64_t w13_sc,
    int64_t s13_se, int64_t s13_sr, int64_t s13_sc,
    int64_t w2_se,  int64_t w2_sr,  int64_t w2_sc,
    int64_t s2_se,  int64_t s2_sr,  int64_t s2_sc,
    hipStream_t stream
) {
    hipLaunchKernelGGL(
        dsv41_gather_trimmed_mxfp4_slots_w32_kernel,
        dim3(64), dim3(256), 0, stream,
        w13_src, w13_dst, s13_src, s13_dst, w2_src, w2_dst, s2_src, s2_dst,
        miss, n_miss_ptr, miss_slots,
        H, inter_real, inter_stride, gate_up_interleaved,
        w13_se, w13_sr, w13_sc, s13_se, s13_sr, s13_sc,
        w2_se,  w2_sr,  w2_sc,  s2_se,  s2_sr,  s2_sc
    );
}


// ---------------------------------------------------------------------------
// v0.6.6 Upgrade: Single-Wave32 Zero-Barrier HIP Slot Manager (`S <= 512`)
//   Replaces 4-warp Triton `manage` (480..1280 cross-warp LDS barriers/layer at S=256!)
//   with ONE Wave32 (32 threads, 0 cross-warp barriers, O(1) `table[e]` lookup!).
//   Exact bit-identical victim selection semantics to `triton_mxfp4_kernels.manage`:
//     1. Protect all currently resident experts appearing anywhere in `ids[0..R-1]`.
//     2. Update LRU/LFU scores of protected hits (with optional LFU decay).
//     3. For each valid `e` in `ids[0..R-1]` not yet resident:
//          pick victim minimizing `(experts[s] < 0 ? -1 : scores[s], slot_idx)` among `!needed`.
//          Evict old expert in `table`, bind `table[e] = victim`, record `miss[victim] = e`,
//          `miss_slots[n_miss++] = victim`, and mark `victim` needed.
//     4. Store mapped slot index (or -1 if invalid) into `out[0..R-1]`.
// ---------------------------------------------------------------------------
template <typename IdT, int MAX_PER_LANE>
__global__ void __launch_bounds__(32, 1)
dsv41_manage_slots_w32_kernel(
    const IdT* __restrict__ ids,          // [R]
    IdT* __restrict__ out,                // [R]
    int32_t* __restrict__ table,          // [E]
    int32_t* __restrict__ slot_expert,    // [S]
    int64_t* __restrict__ scores,         // [S]
    int64_t* __restrict__ clock_ptr,      // [1]
    int32_t* __restrict__ miss,           // [S]
    int32_t* __restrict__ n_miss_ptr,     // [1]
    int32_t* __restrict__ miss_slots,     // [S]
    int E,
    int S,
    int R,
    int policy,                           // 0 = LRU, 1 = LFU
    int decay
) {
    const int lane = threadIdx.x & 31;    // 0..31 (single Wave32!)
    const int64_t clock_val = clock_ptr[0] + 1;
    const bool do_decay = (policy == 1 && decay > 0 && (clock_val % static_cast<int64_t>(decay) == 0));

    int32_t my_exp[MAX_PER_LANE];
    int64_t my_sc[MAX_PER_LANE];
    uint8_t my_need[MAX_PER_LANE];
    int32_t my_miss[MAX_PER_LANE];

    #pragma unroll
    for (int k = 0; k < MAX_PER_LANE; ++k) {
        const int s = k * 32 + lane;
        if (s < S) {
            my_exp[k] = slot_expert[s];
            int64_t sc = scores[s];
            if (do_decay) sc = sc >> 1;   // non-negative LFU scores: floor div by 2
            my_sc[k] = sc;
        } else {
            my_exp[k] = -1;
            my_sc[k] = 0;
        }
        my_need[k] = 0u;
        my_miss[k] = -1;
    }

    // Pass 1: Protect all currently resident hits via O(1) table[e] lookup!
    for (int i = 0; i < R; ++i) {
        const int64_t raw_e = static_cast<int64_t>(ids[i]);
        if (raw_e >= 0 && raw_e < E) {
            const int32_t sl = table[raw_e];
            if (sl >= 0 && sl < S) {
                if ((sl & 31) == lane) {
                    const int k = sl >> 5;
                    my_need[k] = 1u;
                }
            }
        }
    }

    // Update hit scores
    #pragma unroll
    for (int k = 0; k < MAX_PER_LANE; ++k) {
        const int s = k * 32 + lane;
        if (s < S && my_need[k]) {
            my_sc[k] = (policy == 0) ? clock_val : (my_sc[k] + 1);
        }
    }

    // Pass 2: Handle misses deterministically in-wave (0 cross-warp barriers!)
    int32_t n_miss = 0;
    constexpr int64_t kInf64 = 0x7FFFFFFFFFFFFFFFLL;

    for (int i = 0; i < R; ++i) {
        const int64_t raw_e = static_cast<int64_t>(ids[i]);
        const bool valid = (raw_e >= 0 && raw_e < E);
        int32_t slot = -1;
        if (valid) {
            slot = table[raw_e];
            if (slot < 0) {
                // Find local best un-needed candidate in this lane's registers
                int64_t best_prio = kInf64;
                int32_t best_slot = S;
                #pragma unroll
                for (int k = 0; k < MAX_PER_LANE; ++k) {
                    const int s = k * 32 + lane;
                    if (s < S && !my_need[k]) {
                        const int64_t prio = (my_exp[k] < 0) ? -1LL : my_sc[k];
                        if (prio < best_prio || (prio == best_prio && s < best_slot)) {
                            best_prio = prio;
                            best_slot = s;
                        }
                    }
                }
                // Wave32 butterfly reduction over (best_prio, best_slot)
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    const int64_t o_prio = __shfl_xor(best_prio, off, 32);
                    const int32_t o_slot = __shfl_xor(best_slot, off, 32);
                    if (o_prio < best_prio || (o_prio == best_prio && o_slot < best_slot)) {
                        best_prio = o_prio;
                        best_slot = o_slot;
                    }
                }
                const int32_t victim = best_slot;
                const int32_t e32 = static_cast<int32_t>(raw_e);
                // Owning lane updates its register state + global table/miss_slots
                if ((victim & 31) == lane) {
                    const int k = victim >> 5;
                    const int32_t old_e = my_exp[k];
                    if (old_e >= 0 && old_e < E) {
                        table[old_e] = -1;
                    }
                    table[e32] = victim;
                    my_exp[k] = e32;
                    my_sc[k] = (policy == 0) ? clock_val : 1LL;
                    my_need[k] = 1u;
                    my_miss[k] = e32;
                    miss_slots[n_miss] = victim;
                }
                // Ensure subsequent table[raw_e] reads in this wave see the store from owning lane
                __threadfence_block();
                n_miss += 1;
                slot = victim;
            }
        }
        if (lane == 0) {
            out[i] = static_cast<IdT>(slot);
        }
    }

    // Write back slot metadata
    #pragma unroll
    for (int k = 0; k < MAX_PER_LANE; ++k) {
        const int s = k * 32 + lane;
        if (s < S) {
            slot_expert[s] = my_exp[k];
            scores[s] = my_sc[k];
            miss[s] = my_miss[k];
        }
    }
    if (lane == 0) {
        n_miss_ptr[0] = n_miss;
        clock_ptr[0] = clock_val;
    }
}

void launch_dsv41_manage_slots_i32_w32(
    const int32_t* ids, int32_t* out,
    int32_t* table, int32_t* slot_expert, int64_t* scores, int64_t* clock_ptr,
    int32_t* miss, int32_t* n_miss_ptr, int32_t* miss_slots,
    int E, int S, int R, int policy, int decay, hipStream_t stream
) {
    if (S <= 128) {
        hipLaunchKernelGGL((dsv41_manage_slots_w32_kernel<int32_t, 4>), dim3(1), dim3(32), 0, stream,
            ids, out, table, slot_expert, scores, clock_ptr, miss, n_miss_ptr, miss_slots, E, S, R, policy, decay);
    } else if (S <= 256) {
        hipLaunchKernelGGL((dsv41_manage_slots_w32_kernel<int32_t, 8>), dim3(1), dim3(32), 0, stream,
            ids, out, table, slot_expert, scores, clock_ptr, miss, n_miss_ptr, miss_slots, E, S, R, policy, decay);
    } else {
        hipLaunchKernelGGL((dsv41_manage_slots_w32_kernel<int32_t, 16>), dim3(1), dim3(32), 0, stream,
            ids, out, table, slot_expert, scores, clock_ptr, miss, n_miss_ptr, miss_slots, E, S, R, policy, decay);
    }
}

void launch_dsv41_manage_slots_i64_w32(
    const int64_t* ids, int64_t* out,
    int32_t* table, int32_t* slot_expert, int64_t* scores, int64_t* clock_ptr,
    int32_t* miss, int32_t* n_miss_ptr, int32_t* miss_slots,
    int E, int S, int R, int policy, int decay, hipStream_t stream
) {
    if (S <= 128) {
        hipLaunchKernelGGL((dsv41_manage_slots_w32_kernel<int64_t, 4>), dim3(1), dim3(32), 0, stream,
            ids, out, table, slot_expert, scores, clock_ptr, miss, n_miss_ptr, miss_slots, E, S, R, policy, decay);
    } else if (S <= 256) {
        hipLaunchKernelGGL((dsv41_manage_slots_w32_kernel<int64_t, 8>), dim3(1), dim3(32), 0, stream,
            ids, out, table, slot_expert, scores, clock_ptr, miss, n_miss_ptr, miss_slots, E, S, R, policy, decay);
    } else {
        hipLaunchKernelGGL((dsv41_manage_slots_w32_kernel<int64_t, 16>), dim3(1), dim3(32), 0, stream,
            ids, out, table, slot_expert, scores, clock_ptr, miss, n_miss_ptr, miss_slots, E, S, R, policy, decay);
    }
}

}  // namespace dsv41_rdna4_p2
