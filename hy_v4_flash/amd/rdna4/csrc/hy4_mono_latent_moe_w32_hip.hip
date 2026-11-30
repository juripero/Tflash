// Phase 3B: Persistent Wave32 LatentMoE Decode MonoKernel for HYV4 Flash on AMD RDNA4
//
// Operates directly in the compressed latent space (`d_latent = 1024`, `B <= 16`) with
// zero intermediate `[B * top_k, d_ff]` global DRAM materialization:
//   - Grid = min(64, B * top_k), Block = 256 threads (8 Wave32 waves).
//   - Loads `x_latent[b, 0..d_latent-1]` once into LDS (4 KB for d_latent=1024).
//   - Computes SwiGLU `silu(x @ W_gate^T) * (x @ W_up^T)` per intermediate dim in registers
//     and immediately accumulates weighted `out_latent[b]` via atomicAdd (or per-token reduce).

#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include "hy4_rdna4_common_hip.cuh"

namespace hy4_rdna4 {

__device__ __forceinline__ float hy4_moe_wave32_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
    return v;
}

__global__ void __launch_bounds__(256, 2)
hy4_mono_latent_moe_bf16_decode_w32_kernel(
    const uint16_t* __restrict__ x_latent,     // [B, d_latent] bf16
    const int32_t* __restrict__ topk_ids,      // [B, top_k] int32
    const float* __restrict__ topk_weights,    // [B, top_k] fp32
    const uint16_t* __restrict__ w13_bf16,     // [E, 2 * d_ff, d_latent] bf16
    const uint16_t* __restrict__ w2_bf16,      // [E, d_latent, d_ff] bf16
    float* __restrict__ out_latent_f32,        // [B, d_latent] fp32 (zero-initialized)
    int batch_size,
    int top_k,
    int d_latent,
    int d_ff
) {
    const int tid = threadIdx.x;
    const int wave_id = tid >> 5;  // 0..7
    const int lane_id = tid & 31;  // 0..31
    const int total_tasks = batch_size * top_k;

    extern __shared__ float s_x[];  // [d_latent] fp32 (4 KB for d_latent=1024)

    for (int task = blockIdx.x; task < total_tasks; task += gridDim.x) {
        const int b = task / top_k;
        const int k_slot = task % top_k;
        const int e = topk_ids[b * top_k + k_slot];
        const float routing_w = topk_weights[b * top_k + k_slot];
        if (e < 0 || routing_w == 0.0f) continue;

        const uint16_t* xb = x_latent + static_cast<int64_t>(b) * d_latent;
        for (int d = tid; d < d_latent; d += 256) s_x[d] = bf16_to_f32(xb[d]);
        __syncthreads();

        const uint16_t* w_gate = w13_bf16 + static_cast<int64_t>(e) * (2 * d_ff) * d_latent;
        const uint16_t* w_up   = w_gate + static_cast<int64_t>(d_ff) * d_latent;
        const uint16_t* w_down = w2_bf16 + static_cast<int64_t>(e) * d_latent * d_ff;
        float* dst_b = out_latent_f32 + static_cast<int64_t>(b) * d_latent;

        // Each wave computes 1 intermediate channel `j` at a time and scatters directly into dst_b
        for (int j = wave_id; j < d_ff; j += 8) {
            const uint16_t* wg_j = w_gate + static_cast<int64_t>(j) * d_latent;
            const uint16_t* wu_j = w_up   + static_cast<int64_t>(j) * d_latent;
            float dg = 0.0f, du = 0.0f;
            for (int d = lane_id; d < d_latent; d += 32) {
                float xv = s_x[d];
                dg += xv * bf16_to_f32(wg_j[d]);
                du += xv * bf16_to_f32(wu_j[d]);
            }
            dg = hy4_moe_wave32_sum(dg);
            du = hy4_moe_wave32_sum(du);
            const float act = (dg / (1.0f + expf(-dg))) * du * routing_w;
            for (int d = lane_id; d < d_latent; d += 32) {
                atomicAdd(&dst_b[d], act * bf16_to_f32(w_down[static_cast<int64_t>(d) * d_ff + j]));
            }
        }
        __syncthreads();
    }
}

void launch_hy4_mono_latent_moe_bf16_decode_w32(
    const uint16_t* x_latent, const int32_t* topk_ids, const float* topk_weights,
    const uint16_t* w13_bf16, const uint16_t* w2_bf16, float* out_latent_f32,
    int batch_size, int top_k, int d_latent, int d_ff, hipStream_t stream
) {
    const int tasks = batch_size * top_k;
    if (tasks <= 0) return;
    const int grid_x = (tasks < HY4_PERSISTENT_CTAS) ? tasks : HY4_PERSISTENT_CTAS;
    const size_t shmem = static_cast<size_t>(d_latent) * sizeof(float);
    hipLaunchKernelGGL(
        hy4_mono_latent_moe_bf16_decode_w32_kernel,
        dim3(grid_x), dim3(256), shmem, stream,
        x_latent, topk_ids, topk_weights, w13_bf16, w2_bf16, out_latent_f32,
        batch_size, top_k, d_latent, d_ff
    );
}

}  // namespace hy4_rdna4
