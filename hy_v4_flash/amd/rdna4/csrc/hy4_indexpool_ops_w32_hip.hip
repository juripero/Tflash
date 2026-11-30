// Phase 2B + 3A: 1-Launch Wave32 IndexPool & SWA Prep Kernels for HYV4 Flash on AMD RDNA4
//
// Replaces 30+ small PyTorch/Triton launches per layer with 3 single-launch Wave32 HIP kernels:
//   1. `hy4_fwht128_quantize_w32_kernel`:
//        1 Wave32 warp per row (32 lanes x 4 contiguous dims = 128 dims):
//        2 local VGPR butterflies (stride 1, 2) + 5 __shfl_xor butterflies (stride 4..64)
//        + pow2 FP8 scale + OCP float8_e4m3fn quantization. Zero LDS, 1 launch!
//   2. `hy4_gated_pool_rmsnorm128_w32_kernel`:
//        1 Wave32 warp per group: softmax(gates + ape, dim=ratio) weighted sum + RMSNorm-128 -> BF16.
//   3. `hy4_flash_window_indices_1launch_w32_kernel`:
//        1 launch replacing `FlashWindowIndexer.forward` (`arange` + `searchsorted` + `window_indices` + `copy_`),
//        writing front-packed causal window indices straight into `topk_indices_buffer`.

#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include "hy4_rdna4_common_hip.cuh"

namespace hy4_rdna4 {

// ---------------------------------------------------------------------------
// Kernel 1: 1-Launch Wave32 Butterfly FWHT-128 + Pow2 OCP FP8 Quantize
//   Grid: (cdiv(num_rows, 8),), Block: 256 threads (8 Wave32 warps = 8 rows/CTA)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 4)
hy4_fwht128_quantize_w32_kernel(
    const uint16_t* __restrict__ in_bf16,  // [num_rows, 128]
    uint8_t* __restrict__ out_fp8,        // [num_rows, 128] float8_e4m3fn
    float* __restrict__ out_scales,       // [num_rows] fp32 power-of-2 scales
    int num_rows,
    int64_t in_stride
) {
    const int warp_in_blk = threadIdx.x >> 5;  // 0..7
    const int lane_id = threadIdx.x & 31;      // 0..31
    const int row = blockIdx.x * 8 + warp_in_blk;
    if (row >= num_rows) return;

    const uint16_t* src = in_bf16 + static_cast<int64_t>(row) * in_stride + lane_id * 4;
    float v0 = bf16_to_f32(src[0]);
    float v1 = bf16_to_f32(src[1]);
    float v2 = bf16_to_f32(src[2]);
    float v3 = bf16_to_f32(src[3]);

    // Stride 1 butterfly (bit 0)
    {
        float a0 = v0 + v1, b0 = v0 - v1;
        float a2 = v2 + v3, b2 = v2 - v3;
        v0 = a0; v1 = b0; v2 = a2; v3 = b2;
    }
    // Stride 2 butterfly (bit 1)
    {
        float a0 = v0 + v2, b0 = v0 - v2;
        float a1 = v1 + v3, b1 = v1 - v3;
        v0 = a0; v2 = b0; v1 = a1; v3 = b1;
    }
    // Strides 4, 8, 16, 32, 64 via Wave32 __shfl_xor (lane bits 0..4)
    #pragma unroll
    for (int xor_mask = 1; xor_mask <= 16; xor_mask <<= 1) {
        const bool is_right = (lane_id & xor_mask) != 0;
        float p0 = __shfl_xor(v0, xor_mask, 32);
        float p1 = __shfl_xor(v1, xor_mask, 32);
        float p2 = __shfl_xor(v2, xor_mask, 32);
        float p3 = __shfl_xor(v3, xor_mask, 32);
        v0 = is_right ? (p0 - v0) : (v0 + p0);
        v1 = is_right ? (p1 - v1) : (v1 + p1);
        v2 = is_right ? (p2 - v2) : (v2 + p2);
        v3 = is_right ? (p3 - v3) : (v3 + p3);
    }

    constexpr float INV_SQRT128 = 0.08838834764831845f;  // 1 / sqrt(128)
    v0 *= INV_SQRT128; v1 *= INV_SQRT128; v2 *= INV_SQRT128; v3 *= INV_SQRT128;

    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
    amax = fmaxf(amax, 1e-4f);

    const float scale = exp2f(ceilf(log2f(amax / HY4_FP8_E4M3_MAX)));
    const float inv_scale = 1.0f / scale;
    if (lane_id == 0) out_scales[row] = scale;

    uint8_t* dst = out_fp8 + static_cast<int64_t>(row) * HY4_INDEX_DIM + lane_id * 4;
    dst[0] = f32_to_fp8_e4m3fn(fmaxf(-HY4_FP8_E4M3_MAX, fminf(HY4_FP8_E4M3_MAX, v0 * inv_scale)));
    dst[1] = f32_to_fp8_e4m3fn(fmaxf(-HY4_FP8_E4M3_MAX, fminf(HY4_FP8_E4M3_MAX, v1 * inv_scale)));
    dst[2] = f32_to_fp8_e4m3fn(fmaxf(-HY4_FP8_E4M3_MAX, fminf(HY4_FP8_E4M3_MAX, v2 * inv_scale)));
    dst[3] = f32_to_fp8_e4m3fn(fmaxf(-HY4_FP8_E4M3_MAX, fminf(HY4_FP8_E4M3_MAX, v3 * inv_scale)));
}

// ---------------------------------------------------------------------------
// Kernel 2: 1-Launch Wave32 Gated Pool + RMSNorm-128
//   values/gates: [num_groups, ratio, 128] fp32, ape: [ratio, 128] fp32, norm_w: [128] fp32
//   out: [num_groups, 128] bf16
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 4)
hy4_gated_pool_rmsnorm128_w32_kernel(
    const float* __restrict__ values,   // [G, ratio, 128]
    const float* __restrict__ gates,    // [G, ratio, 128]
    const float* __restrict__ ape,      // [ratio, 128]
    const float* __restrict__ norm_w,   // [128]
    uint16_t* __restrict__ out_bf16,    // [G, 128]
    int num_groups,
    int ratio,
    float eps
) {
    const int warp_in_blk = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int g = blockIdx.x * 8 + warp_in_blk;
    if (g >= num_groups) return;

    const float* val_g = values + static_cast<int64_t>(g) * ratio * HY4_INDEX_DIM;
    const float* gat_g = gates + static_cast<int64_t>(g) * ratio * HY4_INDEX_DIM;

    float pooled[4];
    float sq_sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int d = lane_id + k * 32;
        float mx = -INFINITY;
        for (int r = 0; r < ratio; ++r) {
            float s = gat_g[r * HY4_INDEX_DIM + d] + ape[r * HY4_INDEX_DIM + d];
            if (s > mx) mx = s;
        }
        float den = 0.0f;
        float acc = 0.0f;
        for (int r = 0; r < ratio; ++r) {
            float w = expf((gat_g[r * HY4_INDEX_DIM + d] + ape[r * HY4_INDEX_DIM + d]) - mx);
            den += w;
            acc += w * val_g[r * HY4_INDEX_DIM + d];
        }
        pooled[k] = acc / fmaxf(den, 1e-12f);
        sq_sum += pooled[k] * pooled[k];
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq_sum += __shfl_xor(sq_sum, off, 32);
    const float inv_rms = rsqrtf(sq_sum * (1.0f / static_cast<float>(HY4_INDEX_DIM)) + eps);

    uint16_t* dst = out_bf16 + static_cast<int64_t>(g) * HY4_INDEX_DIM;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int d = lane_id + k * 32;
        dst[d] = f32_to_bf16_rne(pooled[k] * inv_rms * norm_w[d]);
    }
}

// ---------------------------------------------------------------------------
// Kernel 3: 1-Launch Wave32 FlashWindowIndexer (Causal Front-Packed SWA Indices)
//   Replaces ~10 PyTorch launches in `swa.py:FlashWindowIndexer.forward`!
//   Grid: (num_rows,), Block: 256 threads
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 4)
hy4_flash_window_indices_1launch_w32_kernel(
    const int32_t* __restrict__ query_start_loc,  // [num_reqs + 1]
    const int32_t* __restrict__ seq_lens,         // [num_reqs]
    int32_t* __restrict__ out_indices,            // [num_rows, out_stride]
    int num_rows,
    int num_actual_tokens,
    int num_reqs,
    int window,
    int width,
    int64_t out_stride
) {
    const int row = blockIdx.x;
    if (row >= num_rows) return;
    const int tid = threadIdx.x;

    __shared__ int32_t s_logical;
    __shared__ uint8_t s_live;

    if (tid == 0) {
        const int total_starts = query_start_loc[num_reqs];
        const bool is_live = (row < num_actual_tokens) && (row < total_starts) && (num_reqs > 0);
        if (!is_live) {
            s_live = 0u;
            s_logical = -1;
        } else {
            // Binary search over query_start_loc[1..num_reqs] (matches torch.searchsorted(right=True))
            int lo = 0, hi = num_reqs - 1;
            while (lo < hi) {
                int mid = (lo + hi) >> 1;
                if (query_start_loc[mid + 1] <= row) lo = mid + 1;
                else hi = mid;
            }
            const int req = lo;
            const int start = query_start_loc[req];
            const int end = query_start_loc[req + 1];
            const int logical = seq_lens[req] - (end - start) + (row - start);
            s_live = (logical >= 0) ? 1u : 0u;
            s_logical = logical;
        }
    }
    __syncthreads();

    int32_t* dst = out_indices + static_cast<int64_t>(row) * out_stride;
    if (!s_live) {
        for (int c = tid; c < width; c += 256) dst[c] = -1;
        return;
    }
    const int32_t pos = s_logical;
    const int32_t first = max(pos - window + 1, 0);
    const int32_t count = min(pos + 1, window);
    for (int c = tid; c < width; c += 256) {
        dst[c] = (c < count) ? (first + c) : -1;
    }
}

void launch_hy4_fwht128_quantize_w32(
    const uint16_t* in_bf16, uint8_t* out_fp8, float* out_scales,
    int num_rows, int64_t in_stride, hipStream_t stream
) {
    if (num_rows <= 0) return;
    hipLaunchKernelGGL(
        hy4_fwht128_quantize_w32_kernel,
        dim3((num_rows + 7) / 8), dim3(256), 0, stream,
        in_bf16, out_fp8, out_scales, num_rows, in_stride
    );
}

void launch_hy4_gated_pool_rmsnorm128_w32(
    const float* values, const float* gates, const float* ape, const float* norm_w,
    uint16_t* out_bf16, int num_groups, int ratio, float eps, hipStream_t stream
) {
    if (num_groups <= 0) return;
    hipLaunchKernelGGL(
        hy4_gated_pool_rmsnorm128_w32_kernel,
        dim3((num_groups + 7) / 8), dim3(256), 0, stream,
        values, gates, ape, norm_w, out_bf16, num_groups, ratio, eps
    );
}

void launch_hy4_flash_window_indices_1launch_w32(
    const int32_t* query_start_loc, const int32_t* seq_lens, int32_t* out_indices,
    int num_rows, int num_actual_tokens, int num_reqs, int window, int width,
    int64_t out_stride, hipStream_t stream
) {
    if (num_rows <= 0) return;
    hipLaunchKernelGGL(
        hy4_flash_window_indices_1launch_w32_kernel,
        dim3(num_rows), dim3(256), 0, stream,
        query_start_loc, seq_lens, out_indices,
        num_rows, num_actual_tokens, num_reqs, window, width, out_stride
    );
}

}  // namespace hy4_rdna4
