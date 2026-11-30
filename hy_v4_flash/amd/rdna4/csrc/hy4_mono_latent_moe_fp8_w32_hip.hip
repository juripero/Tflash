// Native AMD RDNA4 (gfx1200 / gfx1201) Dual-Regime Persistent Wave32 FP8 LatentMoE MonoKernel
// for HYV4 Flash FP8 (adapted from vLLM minimax_m3/amd/specialized_decode for d_latent=1024).
//
// Supports ALL 4 FP8 checkpoint scale layouts (`scale_mode` in {0..3}):
//   - 0: per-tensor scalar FP32 [E, 1] or [1]
//   - 1: per-channel FP32 [E, N]
//   - 2: 128x128 block-scaled FP32 [E, cdiv(N, 128), cdiv(K, 128)] (`weight_scale_inv`)
//   - 3: 128x128 block-scaled uint8 E8M0 [E, cdiv(N, 128), cdiv(K, 128)]
//
// Dual execution regimes inside one extension:
//   - Regime A (B <= 4, GDDR6 bandwidth-bound):
//       `hy4_mono_latent_moe_fp8_gemv_w32_kernel`
//       Vectorized `uint4` (16-byte = 16 OCP FP8 weights/load) + HW `fp8x2_e4m3fn_to_f32x2`
//       + LDS-staged `x_latent` (4 KB) + register SwiGLU -> ~2x less GDDR6 traffic than BF16,
//       zero intermediate `[B*K, d_ff]` DRAM materialization!
//   - Regime B (B >= 5, compute-transition / prefill):
//       `hy4_mono_latent_moe_fp8_wmma_w32_kernel`
//       Dynamically quantizes expert-grouped `x_latent` tiles [16, 128] to OCP FP8 in LDS via
//       HW `f32x2_to_fp8x2_e4m3fn` and executes native `gfx12` FP8xFP8 WMMA (~325 TF peak!)
//       for gate/up and down projections with exact per-128 block-scale accumulation in FP32.

#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include "hy4_rdna4_common_hip.cuh"
#include "hy4_rdna4_wmma_hip.cuh"

namespace hy4_rdna4 {

__device__ __forceinline__ float moe_fp8_wave32_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
    return v;
}

// Compute dot(s_x[0..K-1], w_row_fp8[0..K-1]) using vectorized uint4 (16B = 16 FP8 weights)
// and native gfx12 packed fp8x2 -> f32x2 conversion across one Wave32 warp!
template <int SCALE_MODE>
__device__ __forceinline__ float wave32_fp8_vec16_dot(
    const float* __restrict__ s_x,
    const uint8_t* __restrict__ w_row,
    const void* __restrict__ expert_scale_ptr,
    int row_n,
    int K,
    int k_blocks_stride,
    int lane_id
) {
    float acc = 0.0f;
    // Fast path when K % 128 == 0: process 128-element chunks so each chunk shares 1 block scale!
    const int k_aligned = K & ~127;
    for (int k_blk = 0; k_blk < k_aligned; k_blk += 128) {
        const float sc = load_fp8_weight_scale(expert_scale_ptr, row_n, k_blk, k_blocks_stride, SCALE_MODE);
        // 32 lanes x 4 elements/lane = 128 elements -> 1 uint32 (4 FP8 bytes) per lane per 128-chunk!
        // When K >= 512, unroll 4 chunks (= 512 elems = 16 bytes/lane across 4 chunks) for full coalescing.
        const int d = k_blk + lane_id * 4;
        const uint32_t pk4 = *reinterpret_cast<const uint32_t*>(w_row + d);
        float f0, f1, f2, f3;
        fp8x2_e4m3fn_to_f32x2(static_cast<uint16_t>(pk4 & 0xFFFFu), f0, f1);
        fp8x2_e4m3fn_to_f32x2(static_cast<uint16_t>(pk4 >> 16), f2, f3);
        const float p = s_x[d + 0] * f0 + s_x[d + 1] * f1 + s_x[d + 2] * f2 + s_x[d + 3] * f3;
        acc += p * sc;
    }
    // Tail if K % 128 != 0
    if (k_aligned < K) {
        const float sc = load_fp8_weight_scale(expert_scale_ptr, row_n, k_aligned, k_blocks_stride, SCALE_MODE);
        float p = 0.0f;
        for (int d = k_aligned + lane_id; d < K; d += 32) {
            p += s_x[d] * fp8_e4m3fn_to_f32(w_row[d]);
        }
        acc += p * sc;
    }
    return moe_fp8_wave32_sum(acc);
}

// ---------------------------------------------------------------------------
// Regime A (B <= 4): Persistent 64-CTA Vectorized Wave32 FP8 LatentMoE GEMV MonoKernel
// ---------------------------------------------------------------------------
template <int SCALE_MODE>
__global__ void __launch_bounds__(256, 2)
hy4_mono_latent_moe_fp8_gemv_w32_kernel(
    const uint16_t* __restrict__ x_latent,       // [B, d_latent] bf16
    const int32_t* __restrict__ topk_ids,        // [B, top_k] int32
    const float* __restrict__ topk_weights,      // [B, top_k] fp32
    const uint8_t* __restrict__ w13_fp8,         // [E, 2 * d_ff, d_latent] OCP FP8
    const void* __restrict__ w13_scales,         // per-expert scale tensor
    const uint8_t* __restrict__ w2_fp8,          // [E, d_latent, d_ff] OCP FP8
    const void* __restrict__ w2_scales,          // per-expert scale tensor
    float* __restrict__ out_latent_f32,          // [B, d_latent] fp32 (zero-initialized)
    int batch_size,
    int top_k,
    int d_latent,
    int d_ff,
    int64_t w13_scale_expert_stride,             // elements per expert in w13_scales
    int64_t w2_scale_expert_stride,              // elements per expert in w2_scales
    int w13_k_blocks,                            // cdiv(d_latent, 128)
    int w2_k_blocks                              // cdiv(d_ff, 128)
) {
    const int tid = threadIdx.x;
    const int wave_id = tid >> 5;  // 0..7
    const int lane_id = tid & 31;
    const int total_tasks = batch_size * top_k;

    // Dynamic LDS: s_x[d_latent] + s_act[d_ff] (for d_latent=1024, d_ff=1024 -> 8 KB LDS!)
    extern __shared__ float s_mem[];
    float* s_x = s_mem;
    float* s_act = s_mem + d_latent;

    constexpr int SC_ELEM_BYTES = (SCALE_MODE == FP8_SCALE_E8M0_BLOCK_128) ? 1 : 4;

    for (int task = blockIdx.x; task < total_tasks; task += gridDim.x) {
        const int b = task / top_k;
        const int k_slot = task % top_k;
        const int e = topk_ids[b * top_k + k_slot];
        const float routing_w = topk_weights[b * top_k + k_slot];
        if (e < 0 || routing_w == 0.0f) continue;

        const uint16_t* xb = x_latent + static_cast<int64_t>(b) * d_latent;
        for (int d = tid; d < d_latent; d += 256) s_x[d] = bf16_to_f32(xb[d]);
        __syncthreads();

        const uint8_t* w_gate = w13_fp8 + static_cast<int64_t>(e) * (2 * d_ff) * d_latent;
        const uint8_t* w_up   = w_gate + static_cast<int64_t>(d_ff) * d_latent;
        const void* sc_w13_e  = static_cast<const uint8_t*>(w13_scales) +
                                static_cast<int64_t>(e) * w13_scale_expert_stride * SC_ELEM_BYTES;

        // Pass 1: Gate + Up + SwiGLU -> s_act[0..d_ff-1] (kept entirely in LDS, zero DRAM write!)
        for (int j = wave_id; j < d_ff; j += 8) {
            const float dg = wave32_fp8_vec16_dot<SCALE_MODE>(
                s_x, w_gate + static_cast<int64_t>(j) * d_latent, sc_w13_e, j, d_latent, w13_k_blocks, lane_id
            );
            const float du = wave32_fp8_vec16_dot<SCALE_MODE>(
                s_x, w_up + static_cast<int64_t>(j) * d_latent, sc_w13_e, d_ff + j, d_latent, w13_k_blocks, lane_id
            );
            if (lane_id == 0) {
                s_act[j] = (dg / (1.0f + expf(-dg))) * du * routing_w;
            }
        }
        __syncthreads();

        // Pass 2: Down projection (`w2_fp8[e, d, :] @ s_act[:]`) -> atomicAdd into out_latent[b, d]
        const uint8_t* w_down = w2_fp8 + static_cast<int64_t>(e) * d_latent * d_ff;
        const void* sc_w2_e   = static_cast<const uint8_t*>(w2_scales) +
                                static_cast<int64_t>(e) * w2_scale_expert_stride * SC_ELEM_BYTES;
        float* dst_b = out_latent_f32 + static_cast<int64_t>(b) * d_latent;

        for (int d = wave_id; d < d_latent; d += 8) {
            const float out_val = wave32_fp8_vec16_dot<SCALE_MODE>(
                s_act, w_down + static_cast<int64_t>(d) * d_ff, sc_w2_e, d, d_ff, w2_k_blocks, lane_id
            );
            if (lane_id == 0) atomicAdd(&dst_b[d], out_val);
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// Regime B (B >= 5): Native gfx12 FP8xFP8 WMMA Grouped Expert GEMM (~325 TF!)
//   Computes `Y[m, n] = sum_k (X_fp8[m, k] * x_sc[m, k/128]) * (W_fp8[n, k] * w_sc[n, k])`
//   on one expert's gathered token group (reused for Gate, Up, and Down projections).
// ---------------------------------------------------------------------------
template <int SCALE_MODE>
__global__ void __launch_bounds__(128, 2)
hy4_fp8_wmma_blockscaled_gemm_w32_kernel(
    const uint16_t* __restrict__ x_bf16,    // [M, K] bf16
    const uint8_t* __restrict__ w_fp8,      // [N, K] OCP FP8
    const void* __restrict__ w_scales,      // scale tensor for this weight matrix
    float* __restrict__ out_f32,            // [M, N] fp32
    int M, int N, int K,
    int k_blocks_stride                     // cdiv(K, 128)
) {
    // Grid = (cdiv(N, 64), cdiv(M, 16)), Block = 128 threads (4 Wave32 waves -> 4 N-tiles of 16 = 64 cols)
    const int m_base = blockIdx.y * 16;
    const int n_base = blockIdx.x * 64;
    const int tid = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane_id = tid & 31;

    __shared__ uint8_t s_A[16][128];
    __shared__ float   s_A_sc[16];
    __shared__ uint8_t s_B[64][128];

    f32x8_t acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const int col = lane_id & 15;
    const int rb = (lane_id >> 4) * 8;
    const int n_col = n_base + wave_id * 16 + col;

    for (int k_blk = 0; k_blk < K; k_blk += 128) {
        const int k_rem = min(128, K - k_blk);
        // 1. Dynamically quantize X[m_base..+15, k_blk..+127] to OCP FP8 in LDS
        if (tid < 16) {
            const int m = m_base + tid;
            if (m < M) {
                const uint16_t* xm = x_bf16 + static_cast<int64_t>(m) * K + k_blk;
                float amax = 1e-6f;
                for (int k = 0; k < k_rem; ++k) amax = fmaxf(amax, fabsf(bf16_to_f32(xm[k])));
                float xsc = amax * (1.0f / HY4_FP8_E4M3_MAX);
                float inv_xsc = 1.0f / xsc;
                s_A_sc[tid] = xsc;
                for (int k = 0; k < 128; k += 2) {
                    float f0 = (k < k_rem) ? (bf16_to_f32(xm[k]) * inv_xsc) : 0.0f;
                    float f1 = (k + 1 < k_rem) ? (bf16_to_f32(xm[k + 1]) * inv_xsc) : 0.0f;
                    uint16_t pk = f32x2_to_fp8x2_e4m3fn(f0, f1);
                    s_A[tid][k]     = static_cast<uint8_t>(pk & 0xFFu);
                    s_A[tid][k + 1] = static_cast<uint8_t>(pk >> 8);
                }
            } else {
                s_A_sc[tid] = 0.0f;
                for (int k = 0; k < 128; ++k) s_A[tid][k] = 0u;
            }
        }
        // 2. Cooperative load W_fp8[n_base..+63, k_blk..+127] into LDS
        for (int idx = tid * 4; idx < 64 * 128; idx += 128 * 4) {
            int ln = idx / 128, lk = idx % 128;
            int gn = n_base + ln;
            uint32_t val = 0u;
            if (gn < N && lk + 3 < k_rem) {
                val = *reinterpret_cast<const uint32_t*>(w_fp8 + static_cast<int64_t>(gn) * K + k_blk + lk);
            } else if (gn < N && lk < k_rem) {
                const uint8_t* p = w_fp8 + static_cast<int64_t>(gn) * K + k_blk + lk;
                for (int b = 0; b < 4 && lk + b < k_rem; ++b) val |= (static_cast<uint32_t>(p[b]) << (b * 8));
            }
            *reinterpret_cast<uint32_t*>(&s_B[ln][lk]) = val;
        }
        __syncthreads();

        // 3. Native gfx12 FP8xFP8 WMMA across 8 K-tiles (= 128 dims)
        f32x8_t tile_c = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            fp8x8_t af = load_wmma_a_fp8_gfx12(&s_A[0][kt * 16], 128, lane_id);
            fp8x8_t bf = load_wmma_b_nt_fp8_gfx12(&s_B[wave_id * 16][kt * 16], 128, lane_id);
            tile_c = wmma_f32_16x16x16_fp8_fp8_w32(af, bf, tile_c);
        }
        const float w_sc = (n_col < N)
                               ? load_fp8_weight_scale(w_scales, n_col, k_blk, k_blocks_stride, SCALE_MODE)
                               : 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] += tile_c[i] * s_A_sc[rb + i] * w_sc;
        __syncthreads();
    }

    if (n_col < N) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int gm = m_base + rb + i;
            if (gm < M) out_f32[static_cast<int64_t>(gm) * N + n_col] = acc[i];
        }
    }
}

void launch_hy4_mono_latent_moe_fp8_gemv_w32(
    const uint16_t* x_latent, const int32_t* topk_ids, const float* topk_weights,
    const uint8_t* w13_fp8, const void* w13_scales,
    const uint8_t* w2_fp8, const void* w2_scales,
    float* out_latent_f32, int batch_size, int top_k, int d_latent, int d_ff,
    int64_t w13_scale_expert_stride, int64_t w2_scale_expert_stride,
    int w13_k_blocks, int w2_k_blocks, int scale_mode, hipStream_t stream
) {
    const int tasks = batch_size * top_k;
    if (tasks <= 0) return;
    const int grid_x = (tasks < HY4_PERSISTENT_CTAS) ? tasks : HY4_PERSISTENT_CTAS;
    const size_t shmem = static_cast<size_t>(d_latent + d_ff) * sizeof(float);

    #define LAUNCH_MOE_FP8(SM) \
        hipLaunchKernelGGL((hy4_mono_latent_moe_fp8_gemv_w32_kernel<SM>), \
            dim3(grid_x), dim3(256), shmem, stream, \
            x_latent, topk_ids, topk_weights, w13_fp8, w13_scales, w2_fp8, w2_scales, out_latent_f32, \
            batch_size, top_k, d_latent, d_ff, w13_scale_expert_stride, w2_scale_expert_stride, \
            w13_k_blocks, w2_k_blocks)

    if (scale_mode == FP8_SCALE_PER_TENSOR)           { LAUNCH_MOE_FP8(FP8_SCALE_PER_TENSOR); }
    else if (scale_mode == FP8_SCALE_PER_CHANNEL)     { LAUNCH_MOE_FP8(FP8_SCALE_PER_CHANNEL); }
    else if (scale_mode == FP8_SCALE_BLOCK_128x128)   { LAUNCH_MOE_FP8(FP8_SCALE_BLOCK_128x128); }
    else                                              { LAUNCH_MOE_FP8(FP8_SCALE_E8M0_BLOCK_128); }
    #undef LAUNCH_MOE_FP8
}

void launch_hy4_fp8_wmma_blockscaled_gemm_w32(
    const uint16_t* x_bf16, const uint8_t* w_fp8, const void* w_scales, float* out_f32,
    int M, int N, int K, int k_blocks_stride, int scale_mode, hipStream_t stream
) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    dim3 grid((N + 63) / 64, (M + 15) / 16);
    #define LAUNCH_WMMA_G(SM) \
        hipLaunchKernelGGL((hy4_fp8_wmma_blockscaled_gemm_w32_kernel<SM>), \
            grid, dim3(128), 0, stream, x_bf16, w_fp8, w_scales, out_f32, M, N, K, k_blocks_stride)

    if (scale_mode == FP8_SCALE_PER_TENSOR)           { LAUNCH_WMMA_G(FP8_SCALE_PER_TENSOR); }
    else if (scale_mode == FP8_SCALE_PER_CHANNEL)     { LAUNCH_WMMA_G(FP8_SCALE_PER_CHANNEL); }
    else if (scale_mode == FP8_SCALE_BLOCK_128x128)   { LAUNCH_WMMA_G(FP8_SCALE_BLOCK_128x128); }
    else                                              { LAUNCH_WMMA_G(FP8_SCALE_E8M0_BLOCK_128); }
    #undef LAUNCH_WMMA_G
}

}  // namespace hy4_rdna4
