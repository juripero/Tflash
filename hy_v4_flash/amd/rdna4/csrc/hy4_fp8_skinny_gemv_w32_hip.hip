// Native AMD RDNA4 (gfx1200 / gfx1201) Dual-Regime FP8 Linear & Fused Activation->FP8 Kernels
//
// Supports BOTH BF16 activations AND pre-quantized `(x_fp8, x_scales)` from fused
// `hy4_rmsnorm_fp8_quant128_w32` (`q_a_layernorm -> q_b_proj`) and
// `hy4_sigmoid_gate_mul_fp8_quant128_w32` (`out * sigmoid(gate) -> o_proj`), eliminating
// intermediate BF16 DRAM read/write roundtrips across all 4 FP8 weight scale formats!

#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include "hy4_rdna4_common_hip.cuh"
#include "hy4_rdna4_wmma_hip.cuh"

namespace hy4_rdna4 {

__device__ __forceinline__ float skinny_wave32_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
    return v;
}

__device__ __forceinline__ float skinny_wave32_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor(v, off, 32));
    return v;
}

// ---------------------------------------------------------------------------
// Kernel 1A: Wave32 FP8 Skinny-GEMV (M in [1, 8], BF16 OR Pre-Quantized FP8 input)
// ---------------------------------------------------------------------------
template <int SCALE_MODE, bool INPUT_IS_FP8>
__global__ void __launch_bounds__(256, 2)
hy4_fp8_skinny_gemv_w32_kernel(
    const void* __restrict__ x_ptr,        // [M, K] bf16 OR uint8 FP8
    const float* __restrict__ x_scales,    // [M, K / 128] fp32 (when INPUT_IS_FP8)
    const uint8_t* __restrict__ w_fp8,     // [N, K] OCP FP8
    const void* __restrict__ w_scales,     // FP8 weight scale tensor
    uint16_t* __restrict__ out_bf16,       // [M, N] bf16
    int M, int N, int K,
    int k_blocks_stride
) {
    const int m = blockIdx.y;
    const int wave_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int n = blockIdx.x * 8 + wave_id;
    if (m >= M || n >= N) return;

    const uint8_t* wn = w_fp8 + static_cast<int64_t>(n) * K;
    float acc = 0.0f;
    const int k_aligned = K & ~127;

    for (int k_blk = 0; k_blk < k_aligned; k_blk += 128) {
        float sc = load_fp8_weight_scale(w_scales, n, k_blk, k_blocks_stride, SCALE_MODE);
        if constexpr (INPUT_IS_FP8) {
            sc *= x_scales[static_cast<int64_t>(m) * k_blocks_stride + (k_blk >> 7)];
        }
        const int d = k_blk + lane_id * 4;
        const uint32_t w4 = *reinterpret_cast<const uint32_t*>(wn + d);
        float wf0, wf1, wf2, wf3;
        fp8x2_e4m3fn_to_f32x2(static_cast<uint16_t>(w4 & 0xFFFFu), wf0, wf1);
        fp8x2_e4m3fn_to_f32x2(static_cast<uint16_t>(w4 >> 16), wf2, wf3);

        float p;
        if constexpr (INPUT_IS_FP8) {
            const uint8_t* xm = static_cast<const uint8_t*>(x_ptr) + static_cast<int64_t>(m) * K + d;
            const uint32_t x4 = *reinterpret_cast<const uint32_t*>(xm);
            float xf0, xf1, xf2, xf3;
            fp8x2_e4m3fn_to_f32x2(static_cast<uint16_t>(x4 & 0xFFFFu), xf0, xf1);
            fp8x2_e4m3fn_to_f32x2(static_cast<uint16_t>(x4 >> 16), xf2, xf3);
            p = xf0 * wf0 + xf1 * wf1 + xf2 * wf2 + xf3 * wf3;
        } else {
            const uint16_t* xm = static_cast<const uint16_t*>(x_ptr) + static_cast<int64_t>(m) * K + d;
            p = bf16_to_f32(xm[0]) * wf0 + bf16_to_f32(xm[1]) * wf1 +
                bf16_to_f32(xm[2]) * wf2 + bf16_to_f32(xm[3]) * wf3;
        }
        acc += p * sc;
    }
    if (k_aligned < K) {
        const float sc = load_fp8_weight_scale(w_scales, n, k_aligned, k_blocks_stride, SCALE_MODE);
        float p = 0.0f;
        const uint16_t* xm = static_cast<const uint16_t*>(x_ptr) + static_cast<int64_t>(m) * K;
        for (int d = k_aligned + lane_id; d < K; d += 32) {
            p += bf16_to_f32(xm[d]) * fp8_e4m3fn_to_f32(wn[d]);
        }
        acc += p * sc;
    }
    const float sum = skinny_wave32_sum(acc);
    if (lane_id == 0) out_bf16[static_cast<int64_t>(m) * N + n] = f32_to_bf16_rne(sum);
}

// ---------------------------------------------------------------------------
// Kernel 1B: Native gfx12 FP8xFP8 WMMA Block-Scaled GEMM (M > 8, BF16 OR FP8 input!)
// ---------------------------------------------------------------------------
template <int SCALE_MODE, bool INPUT_IS_FP8>
__global__ void __launch_bounds__(128, 2)
hy4_fp8_wmma_gemm_w32_kernel(
    const void* __restrict__ x_ptr,
    const float* __restrict__ x_scales,
    const uint8_t* __restrict__ w_fp8,
    const void* __restrict__ w_scales,
    uint16_t* __restrict__ out_bf16,
    int M, int N, int K,
    int k_blocks_stride
) {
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
        if (tid < 16) {
            const int m = m_base + tid;
            if (m < M) {
                if constexpr (INPUT_IS_FP8) {
                    s_A_sc[tid] = x_scales[static_cast<int64_t>(m) * k_blocks_stride + (k_blk >> 7)];
                    const uint8_t* xm = static_cast<const uint8_t*>(x_ptr) + static_cast<int64_t>(m) * K + k_blk;
                    for (int k = 0; k < 128; ++k) s_A[tid][k] = (k < k_rem) ? xm[k] : 0u;
                } else {
                    const uint16_t* xm = static_cast<const uint16_t*>(x_ptr) + static_cast<int64_t>(m) * K + k_blk;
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
                }
            } else {
                s_A_sc[tid] = 0.0f;
                for (int k = 0; k < 128; ++k) s_A[tid][k] = 0u;
            }
        }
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
            if (gm < M) out_bf16[static_cast<int64_t>(gm) * N + n_col] = f32_to_bf16_rne(acc[i]);
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 2: Fused RMSNorm + Per-1x128 Dynamic OCP FP8 Quantization
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 4)
hy4_rmsnorm_fp8_quant128_w32_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint16_t* __restrict__ norm_w,
    uint8_t* __restrict__ out_fp8,
    float* __restrict__ out_scales,
    int hidden_size,
    float eps
) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane_id = tid & 31;
    const uint16_t* xt = x_bf16 + static_cast<int64_t>(t) * hidden_size;

    __shared__ float s_wave_sq[8];
    float lsq = 0.0f;
    for (int d = tid; d < hidden_size; d += 256) {
        float v = bf16_to_f32(xt[d]);
        lsq += v * v;
    }
    lsq = skinny_wave32_sum(lsq);
    if (lane_id == 0) s_wave_sq[wave_id] = lsq;
    __syncthreads();

    float total_sq = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) total_sq += s_wave_sq[w];
    const float inv_rms = rsqrtf(total_sq / static_cast<float>(hidden_size) + eps);

    const int num_groups = hidden_size >> 7;
    uint8_t* dst_q = out_fp8 + static_cast<int64_t>(t) * hidden_size;
    float* dst_sc = out_scales + static_cast<int64_t>(t) * num_groups;

    for (int g = wave_id; g < num_groups; g += 8) {
        const int base = g * 128 + lane_id * 4;
        float v0 = bf16_to_f32(xt[base + 0]) * inv_rms * bf16_to_f32(norm_w[base + 0]);
        float v1 = bf16_to_f32(xt[base + 1]) * inv_rms * bf16_to_f32(norm_w[base + 1]);
        float v2 = bf16_to_f32(xt[base + 2]) * inv_rms * bf16_to_f32(norm_w[base + 2]);
        float v3 = bf16_to_f32(xt[base + 3]) * inv_rms * bf16_to_f32(norm_w[base + 3]);

        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        amax = fmaxf(skinny_wave32_max(amax), 1e-6f);
        const float sc = amax * (1.0f / HY4_FP8_E4M3_MAX);
        const float inv_sc = 1.0f / sc;
        if (lane_id == 0) dst_sc[g] = sc;

        const uint16_t pk0 = f32x2_to_fp8x2_e4m3fn(v0 * inv_sc, v1 * inv_sc);
        const uint16_t pk1 = f32x2_to_fp8x2_e4m3fn(v2 * inv_sc, v3 * inv_sc);
        *reinterpret_cast<uint32_t*>(dst_q + base) =
            static_cast<uint32_t>(pk0) | (static_cast<uint32_t>(pk1) << 16);
    }
}

// ---------------------------------------------------------------------------
// Kernel 3: Fused `out * sigmoid(gate)` + Per-1x128 Dynamic OCP FP8 Quantization
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 4)
hy4_sigmoid_gate_mul_fp8_quant128_w32_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint16_t* __restrict__ gate_bf16,
    uint8_t* __restrict__ out_fp8,
    float* __restrict__ out_scales,
    int dim
) {
    const int t = blockIdx.x;
    const int wave_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int num_groups = dim >> 7;
    const int g = blockIdx.y * 8 + wave_id;
    if (g >= num_groups) return;

    const int64_t row_off = static_cast<int64_t>(t) * dim + g * 128 + lane_id * 4;
    const uint16_t* xp = x_bf16 + row_off;
    const uint16_t* gp = gate_bf16 + row_off;

    auto sig = [](float z) { return 1.0f / (1.0f + expf(-z)); };
    float v0 = bf16_to_f32(xp[0]) * sig(bf16_to_f32(gp[0]));
    float v1 = bf16_to_f32(xp[1]) * sig(bf16_to_f32(gp[1]));
    float v2 = bf16_to_f32(xp[2]) * sig(bf16_to_f32(gp[2]));
    float v3 = bf16_to_f32(xp[3]) * sig(bf16_to_f32(gp[3]));

    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = fmaxf(skinny_wave32_max(amax), 1e-6f);
    const float sc = amax * (1.0f / HY4_FP8_E4M3_MAX);
    const float inv_sc = 1.0f / sc;
    if (lane_id == 0) out_scales[static_cast<int64_t>(t) * num_groups + g] = sc;

    const uint16_t pk0 = f32x2_to_fp8x2_e4m3fn(v0 * inv_sc, v1 * inv_sc);
    const uint16_t pk1 = f32x2_to_fp8x2_e4m3fn(v2 * inv_sc, v3 * inv_sc);
    *reinterpret_cast<uint32_t*>(out_fp8 + row_off) =
        static_cast<uint32_t>(pk0) | (static_cast<uint32_t>(pk1) << 16);
}

void launch_hy4_fp8_linear_w32(
    const void* x_ptr, const float* x_scales, bool input_is_fp8,
    const uint8_t* w_fp8, const void* w_scales, uint16_t* out_bf16,
    int M, int N, int K, int k_blocks_stride, int scale_mode, int skinny_max_m, hipStream_t stream
) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    if (M <= skinny_max_m) {
        dim3 grid((N + 7) / 8, M);
        #define L_SK(SM, INFP8) \
            hipLaunchKernelGGL((hy4_fp8_skinny_gemv_w32_kernel<SM, INFP8>), \
                grid, dim3(256), 0, stream, x_ptr, x_scales, w_fp8, w_scales, out_bf16, M, N, K, k_blocks_stride)
        if (input_is_fp8) {
            if (scale_mode == FP8_SCALE_PER_TENSOR)           { L_SK(FP8_SCALE_PER_TENSOR, true); }
            else if (scale_mode == FP8_SCALE_PER_CHANNEL)     { L_SK(FP8_SCALE_PER_CHANNEL, true); }
            else if (scale_mode == FP8_SCALE_BLOCK_128x128)   { L_SK(FP8_SCALE_BLOCK_128x128, true); }
            else                                              { L_SK(FP8_SCALE_E8M0_BLOCK_128, true); }
        } else {
            if (scale_mode == FP8_SCALE_PER_TENSOR)           { L_SK(FP8_SCALE_PER_TENSOR, false); }
            else if (scale_mode == FP8_SCALE_PER_CHANNEL)     { L_SK(FP8_SCALE_PER_CHANNEL, false); }
            else if (scale_mode == FP8_SCALE_BLOCK_128x128)   { L_SK(FP8_SCALE_BLOCK_128x128, false); }
            else                                              { L_SK(FP8_SCALE_E8M0_BLOCK_128, false); }
        }
        #undef L_SK
    } else {
        dim3 grid((N + 63) / 64, (M + 15) / 16);
        #define L_WM(SM, INFP8) \
            hipLaunchKernelGGL((hy4_fp8_wmma_gemm_w32_kernel<SM, INFP8>), \
                grid, dim3(128), 0, stream, x_ptr, x_scales, w_fp8, w_scales, out_bf16, M, N, K, k_blocks_stride)
        if (input_is_fp8) {
            if (scale_mode == FP8_SCALE_PER_TENSOR)           { L_WM(FP8_SCALE_PER_TENSOR, true); }
            else if (scale_mode == FP8_SCALE_PER_CHANNEL)     { L_WM(FP8_SCALE_PER_CHANNEL, true); }
            else if (scale_mode == FP8_SCALE_BLOCK_128x128)   { L_WM(FP8_SCALE_BLOCK_128x128, true); }
            else                                              { L_WM(FP8_SCALE_E8M0_BLOCK_128, true); }
        } else {
            if (scale_mode == FP8_SCALE_PER_TENSOR)           { L_WM(FP8_SCALE_PER_TENSOR, false); }
            else if (scale_mode == FP8_SCALE_PER_CHANNEL)     { L_WM(FP8_SCALE_PER_CHANNEL, false); }
            else if (scale_mode == FP8_SCALE_BLOCK_128x128)   { L_WM(FP8_SCALE_BLOCK_128x128, false); }
            else                                              { L_WM(FP8_SCALE_E8M0_BLOCK_128, false); }
        }
        #undef L_WM
    }
}

void launch_hy4_rmsnorm_fp8_quant128_w32(
    const uint16_t* x_bf16, const uint16_t* norm_w, uint8_t* out_fp8, float* out_scales,
    int num_tokens, int hidden_size, float eps, hipStream_t stream
) {
    if (num_tokens <= 0 || hidden_size <= 0) return;
    hipLaunchKernelGGL(
        hy4_rmsnorm_fp8_quant128_w32_kernel,
        dim3(num_tokens), dim3(256), 0, stream,
        x_bf16, norm_w, out_fp8, out_scales, hidden_size, eps
    );
}

void launch_hy4_sigmoid_gate_mul_fp8_quant128_w32(
    const uint16_t* x_bf16, const uint16_t* gate_bf16, uint8_t* out_fp8, float* out_scales,
    int num_tokens, int dim, hipStream_t stream
) {
    if (num_tokens <= 0 || dim <= 0) return;
    int num_groups = dim >> 7;
    hipLaunchKernelGGL(
        hy4_sigmoid_gate_mul_fp8_quant128_w32_kernel,
        dim3(num_tokens, (num_groups + 7) / 8), dim3(256), 0, stream,
        x_bf16, gate_bf16, out_fp8, out_scales, dim
    );
}

}  // namespace hy4_rdna4
