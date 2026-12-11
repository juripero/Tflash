// Item 2: Native AMD RDNA4 (gfx1200 / gfx1201) Wave32 Fused MoE Decode Kernels
// for DeepSeek-V4.1-Flash (384 routed experts / top-6, DSpark 128 / top-3, TP8 inter_real=288).
//
// Highlights:
//   - Supports BOTH MXFP4 (packed OCP E2M1 nibbles + per-32 E8M0 scales) AND FP8 (E4M3FN +
//     all 5 scale layouts) directly on row-major GPU weights (zero preshuffle, zero VRAM copy).
//   - Skips TP8 zero-padded columns (`inter_real = 288` vs `inter_stride = 384`), saving 25%
//     of all routed-expert GDDR6 traffic on Radeon AI PRO R9700.
//   - Zero host syncs, static HIP-graph-safe grids, <= 4 KB LDS/CTA.
//   - Stage 1 fuses Gate + Up + SwiGLU-with-Clamp (`limit = 10.0`), batching repeated experts
//     across tokens when M > 1 via a 1-CTA device-side grouping kernel.
//   - Stage 2 fuses Down projection + routing-weight multiply + deterministic top-k sum with
//     zero atomic contention.

#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include "dsv41_e8m0_3d_loader.cuh"
#include "dsv41_mono_decode.cuh"

namespace dsv41_rdna4_p2 {

__device__ __forceinline__ float dsv41_moe_wave32_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor(v, off, 32);
    }
    return v;
}

// ---------------------------------------------------------------------------
// Kernel 0: Device-Side Expert Grouping (1 CTA, zero host sync, P <= 640)
//   Supports concurrency up to 16 x next_n=6 (P = 576 <= 640).
//   - Fast O(P + E) parallel LDS histogram + CSR scatter when num_experts <= 512
//     (covers target E=384, draft E=128, and paged slot banks S<=512).
//   - Clean in-LDS fallback when num_experts > 512.
//   LDS: s_ids[640] (2.56 KB) + s_counts[512] (2 KB) + s_cursor[512] (2 KB) = 6.56 KB.
// ---------------------------------------------------------------------------
constexpr int DSV41_MOE_HIST_MAX_EXPERTS = 512;

__global__ void __launch_bounds__(256, 1)
dsv41_moe_group_picks_w32_kernel(
    const int32_t* __restrict__ topk_ids,      // [P]
    int32_t* __restrict__ unique_experts,      // [P]
    int32_t* __restrict__ expert_offsets,      // [P + 1]
    int32_t* __restrict__ sorted_picks,        // [P]
    int32_t* __restrict__ num_unique_out,      // [1]
    int P,
    int num_experts
) {
    __shared__ int32_t s_ids[DSV41_MOE_GROUP_MAX_PICKS];
    __shared__ int32_t s_counts[DSV41_MOE_HIST_MAX_EXPERTS];
    __shared__ int32_t s_cursor[DSV41_MOE_HIST_MAX_EXPERTS];

    const int tid = threadIdx.x;
    for (int i = tid; i < P; i += 256) {
        s_ids[i] = topk_ids[i];
    }

    if (num_experts <= DSV41_MOE_HIST_MAX_EXPERTS) {
        for (int e = tid; e < num_experts; e += 256) {
            s_counts[e] = 0;
        }
        __syncthreads();

        // Parallel histogram over P picks
        for (int i = tid; i < P; i += 256) {
            const int32_t e = s_ids[i];
            if (e >= 0 && e < num_experts) {
                atomicAdd(&s_counts[e], 1);
            }
        }
        __syncthreads();

        // Build compact unique_experts & CSR offsets in O(E) (E <= 512 -> <0.5 us)
        if (tid == 0) {
            int u_cnt = 0;
            int out_pos = 0;
            expert_offsets[0] = 0;
            for (int e = 0; e < num_experts; ++e) {
                const int cnt = s_counts[e];
                if (cnt > 0) {
                    unique_experts[u_cnt] = e;
                    s_cursor[e] = out_pos;
                    out_pos += cnt;
                    u_cnt += 1;
                    expert_offsets[u_cnt] = out_pos;
                }
            }
            num_unique_out[0] = u_cnt;
        }
        __syncthreads();

        // Parallel scatter of pick indices into their expert's CSR span
        for (int i = tid; i < P; i += 256) {
            const int32_t e = s_ids[i];
            if (e >= 0 && e < num_experts) {
                const int pos = atomicAdd(&s_cursor[e], 1);
                sorted_picks[pos] = i;
            }
        }
        return;
    }

    __syncthreads();
    if (tid == 0) {
        int u_cnt = 0;
        int out_pos = 0;
        expert_offsets[0] = 0;
        uint8_t visited[DSV41_MOE_GROUP_MAX_PICKS];
        for (int i = 0; i < P; ++i) visited[i] = 0u;
        for (int i = 0; i < P; ++i) {
            if (visited[i]) continue;
            const int32_t e = s_ids[i];
            visited[i] = 1u;
            if (e < 0 || e >= num_experts) continue;
            unique_experts[u_cnt] = e;
            sorted_picks[out_pos++] = i;
            for (int j = i + 1; j < P; ++j) {
                if (!visited[j] && s_ids[j] == e) {
                    visited[j] = 1u;
                    sorted_picks[out_pos++] = j;
                }
            }
            u_cnt += 1;
            expert_offsets[u_cnt] = out_pos;
        }
        num_unique_out[0] = u_cnt;
    }
}

// ---------------------------------------------------------------------------
// Kernel 1A (Direct, M == 1): Stage 1 MXFP4 Fused Gate + Up + SwiGLU-Clamp
//   Grid:  (cdiv(inter_real, 8), topk)
//   Block: 256 threads (8 Wave32 waves -> 1 intermediate row per wave)
//   LDS:   s_X[256] = 1,024 B
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 2)
dsv41_moe_stage1_mxfp4_direct_w32_kernel(
    const uint16_t* __restrict__ x_bf16,       // [M, K]
    const uint8_t* __restrict__ w13_u8,        // [E, 2 * inter_stride, K / 2] packed FP4
    const uint8_t* __restrict__ w13_scale_u8,  // [E, 2 * inter_stride, K / 32] E8M0
    const int32_t* __restrict__ topk_ids,      // [P]
    float* __restrict__ mid_f32,               // [P, inter_real]
    int P,
    int topk,
    int K,
    int inter_real,
    int inter_stride,
    int num_experts,
    int64_t x_stride_m,
    int64_t w13_stride_e,
    int64_t w13_stride_row,
    int64_t s13_stride_e,
    int64_t s13_stride_row,
    float swiglu_limit,
    bool gate_up_interleaved
) {
    constexpr int K_TILE = 256;
    const int tid = threadIdx.x;
    const int wave_id = tid >> 5;   // 0..7
    const int lane = tid & 31;      // 0..31 -> 8 K elems (4 bytes) per lane
    const int r = blockIdx.x * 8 + wave_id;
    const int p = blockIdx.y;
    if (p >= P) return;

    const int32_t e = topk_ids[p];
    const bool valid_row = (r < inter_real) && (e >= 0) && (e < num_experts);
    const int t = p / topk;

    __shared__ float s_X[K_TILE];

    float acc_g = 0.0f;
    float acc_u = 0.0f;

    const uint8_t* x_row_base = nullptr;
    (void)x_row_base;
    const uint16_t* x_tok = x_bf16 + static_cast<int64_t>(t) * x_stride_m;
    const int64_t g_row = gate_up_interleaved ? (static_cast<int64_t>(r) * 2) : static_cast<int64_t>(r);
    const int64_t u_row = gate_up_interleaved ? (g_row + 1) : static_cast<int64_t>(inter_stride + r);
    const uint8_t* wg_row = valid_row ? (w13_u8 + static_cast<int64_t>(e) * w13_stride_e + g_row * w13_stride_row) : nullptr;
    const uint8_t* wu_row = valid_row ? (w13_u8 + static_cast<int64_t>(e) * w13_stride_e + u_row * w13_stride_row) : nullptr;
    const uint8_t* sg_row = valid_row ? (w13_scale_u8 + static_cast<int64_t>(e) * s13_stride_e + g_row * s13_stride_row) : nullptr;
    const uint8_t* su_row = valid_row ? (w13_scale_u8 + static_cast<int64_t>(e) * s13_stride_e + u_row * s13_stride_row) : nullptr;

    const int k_lane_off = lane * 8;
    const int byte_lane_off = lane * 4;

    for (int k_base = 0; k_base < K; k_base += K_TILE) {
        const int gk_load = k_base + tid;
        s_X[tid] = (gk_load < K) ? bf16_bits_to_f32(x_tok[gk_load]) : 0.0f;
        __syncthreads();

        if (valid_row) {
            const int gk = k_base + k_lane_off;
            if (gk + 8 <= K) {
                const int byte_off = (k_base >> 1) + byte_lane_off;
                const int blk32 = gk >> 5;
                uint32_t pg4, pu4;
                std::memcpy(&pg4, wg_row + byte_off, sizeof(uint32_t));
                std::memcpy(&pu4, wu_row + byte_off, sizeof(uint32_t));
                const float sc_g = decode_e8m0_scale(sg_row[blk32]);
                const float sc_u = decode_e8m0_scale(su_row[blk32]);

                float dg = 0.0f;
                float du = 0.0f;
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const uint8_t bg = static_cast<uint8_t>((pg4 >> (b * 8)) & 0xFFu);
                    const uint8_t bu = static_cast<uint8_t>((pu4 >> (b * 8)) & 0xFFu);
                    const float x0 = s_X[k_lane_off + 2 * b];
                    const float x1 = s_X[k_lane_off + 2 * b + 1];
                    dg = fmaf(fp4_e2m1_to_f32(bg & 0x0Fu), x0, dg);
                    dg = fmaf(fp4_e2m1_to_f32(bg >> 4),    x1, dg);
                    du = fmaf(fp4_e2m1_to_f32(bu & 0x0Fu), x0, du);
                    du = fmaf(fp4_e2m1_to_f32(bu >> 4),    x1, du);
                }
                acc_g = fmaf(dg, sc_g, acc_g);
                acc_u = fmaf(du, sc_u, acc_u);
            } else if (gk < K) {
                const int blk32 = gk >> 5;
                const float sc_g = decode_e8m0_scale(sg_row[blk32]);
                const float sc_u = decode_e8m0_scale(su_row[blk32]);
                float dg = 0.0f, du = 0.0f;
                for (int b = 0; b < 4 && (gk + 2 * b) < K; ++b) {
                    const int byte_idx = (gk >> 1) + b;
                    const uint8_t bg = wg_row[byte_idx];
                    const uint8_t bu = wu_row[byte_idx];
                    const float x0 = s_X[k_lane_off + 2 * b];
                    dg = fmaf(fp4_e2m1_to_f32(bg & 0x0Fu), x0, dg);
                    du = fmaf(fp4_e2m1_to_f32(bu & 0x0Fu), x0, du);
                    if (gk + 2 * b + 1 < K) {
                        const float x1 = s_X[k_lane_off + 2 * b + 1];
                        dg = fmaf(fp4_e2m1_to_f32(bg >> 4), x1, dg);
                        du = fmaf(fp4_e2m1_to_f32(bu >> 4), x1, du);
                    }
                }
                acc_g = fmaf(dg, sc_g, acc_g);
                acc_u = fmaf(du, sc_u, acc_u);
            }
        }
        __syncthreads();
    }

    if (r < inter_real) {
        const float g_sum = dsv41_moe_wave32_sum(acc_g);
        const float u_sum = dsv41_moe_wave32_sum(acc_u);
        if (lane == 0) {
            mid_f32[static_cast<int64_t>(p) * inter_real + r] =
                valid_row ? dsv41_swiglu_clamp(g_sum, u_sum, swiglu_limit) : 0.0f;
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 1A (Grouped, M > 1): Stage 1 MXFP4 Fused Gate + Up + SwiGLU-Clamp
//   Fixed HIP-graph-safe grid: (cdiv(inter_real, 8), P)
//   Reuses w13[e] across up to MAX_GRP=4 tokens per expert chunk (4 KB LDS)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 2)
dsv41_moe_stage1_mxfp4_grouped_w32_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ w13_u8,
    const uint8_t* __restrict__ w13_scale_u8,
    const int32_t* __restrict__ unique_experts,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_picks,
    const int32_t* __restrict__ num_unique,
    float* __restrict__ mid_f32,
    int topk,
    int K,
    int inter_real,
    int inter_stride,
    int64_t x_stride_m,
    int64_t w13_stride_e,
    int64_t w13_stride_row,
    int64_t s13_stride_e,
    int64_t s13_stride_row,
    float swiglu_limit,
    bool gate_up_interleaved
) {
    constexpr int K_TILE = 256;
    constexpr int MAX_GRP = 4;
    const int u = blockIdx.y;
    if (u >= num_unique[0]) return;

    const int tid = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane = tid & 31;
    const int r = blockIdx.x * 8 + wave_id;
    const bool valid_row = (r < inter_real);

    const int32_t e = unique_experts[u];
    const int p_beg = expert_offsets[u];
    const int p_end = expert_offsets[u + 1];

    __shared__ float s_X[MAX_GRP][K_TILE];
    __shared__ int32_t s_picks[MAX_GRP];

    const int64_t g_row = gate_up_interleaved ? (static_cast<int64_t>(r) * 2) : static_cast<int64_t>(r);
    const int64_t u_row = gate_up_interleaved ? (g_row + 1) : static_cast<int64_t>(inter_stride + r);
    const uint8_t* wg_row = valid_row ? (w13_u8 + static_cast<int64_t>(e) * w13_stride_e + g_row * w13_stride_row) : nullptr;
    const uint8_t* wu_row = valid_row ? (w13_u8 + static_cast<int64_t>(e) * w13_stride_e + u_row * w13_stride_row) : nullptr;
    const uint8_t* sg_row = valid_row ? (w13_scale_u8 + static_cast<int64_t>(e) * s13_stride_e + g_row * s13_stride_row) : nullptr;
    const uint8_t* su_row = valid_row ? (w13_scale_u8 + static_cast<int64_t>(e) * s13_stride_e + u_row * s13_stride_row) : nullptr;

    const int k_lane_off = lane * 8;
    const int byte_lane_off = lane * 4;

    for (int g_beg = p_beg; g_beg < p_end; g_beg += MAX_GRP) {
        const int cnt = min(MAX_GRP, p_end - g_beg);
        if (tid < cnt) {
            s_picks[tid] = sorted_picks[g_beg + tid];
        }
        __syncthreads();

        float acc_g[MAX_GRP];
        float acc_u[MAX_GRP];
        #pragma unroll
        for (int c = 0; c < MAX_GRP; ++c) {
            acc_g[c] = 0.0f;
            acc_u[c] = 0.0f;
        }

        for (int k_base = 0; k_base < K; k_base += K_TILE) {
            const int gk_load = k_base + tid;
            #pragma unroll
            for (int c = 0; c < MAX_GRP; ++c) {
                if (c < cnt) {
                    const int tok = s_picks[c] / topk;
                    s_X[c][tid] = (gk_load < K)
                        ? bf16_bits_to_f32(x_bf16[static_cast<int64_t>(tok) * x_stride_m + gk_load])
                        : 0.0f;
                }
            }
            __syncthreads();

            if (valid_row) {
                const int gk = k_base + k_lane_off;
                if (gk + 8 <= K) {
                    const int byte_off = (k_base >> 1) + byte_lane_off;
                    const int blk32 = gk >> 5;
                    uint32_t pg4, pu4;
                    std::memcpy(&pg4, wg_row + byte_off, sizeof(uint32_t));
                    std::memcpy(&pu4, wu_row + byte_off, sizeof(uint32_t));
                    const float sc_g = decode_e8m0_scale(sg_row[blk32]);
                    const float sc_u = decode_e8m0_scale(su_row[blk32]);

                    float wg_v[8], wu_v[8];
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        const uint8_t bg = static_cast<uint8_t>((pg4 >> (b * 8)) & 0xFFu);
                        const uint8_t bu = static_cast<uint8_t>((pu4 >> (b * 8)) & 0xFFu);
                        wg_v[2 * b]     = fp4_e2m1_to_f32(bg & 0x0Fu) * sc_g;
                        wg_v[2 * b + 1] = fp4_e2m1_to_f32(bg >> 4)    * sc_g;
                        wu_v[2 * b]     = fp4_e2m1_to_f32(bu & 0x0Fu) * sc_u;
                        wu_v[2 * b + 1] = fp4_e2m1_to_f32(bu >> 4)    * sc_u;
                    }
                    #pragma unroll
                    for (int c = 0; c < MAX_GRP; ++c) {
                        if (c < cnt) {
                            #pragma unroll
                            for (int j = 0; j < 8; ++j) {
                                const float xv = s_X[c][k_lane_off + j];
                                acc_g[c] = fmaf(wg_v[j], xv, acc_g[c]);
                                acc_u[c] = fmaf(wu_v[j], xv, acc_u[c]);
                            }
                        }
                    }
                } else if (gk < K) {
                    const int blk32 = gk >> 5;
                    const float sc_g = decode_e8m0_scale(sg_row[blk32]);
                    const float sc_u = decode_e8m0_scale(su_row[blk32]);
                    for (int b = 0; b < 4 && (gk + 2 * b) < K; ++b) {
                        const int byte_idx = (gk >> 1) + b;
                        const uint8_t bg = wg_row[byte_idx];
                        const uint8_t bu = wu_row[byte_idx];
                        const float g0 = fp4_e2m1_to_f32(bg & 0x0Fu) * sc_g;
                        const float u0 = fp4_e2m1_to_f32(bu & 0x0Fu) * sc_u;
                        const bool has1 = (gk + 2 * b + 1) < K;
                        const float g1 = has1 ? (fp4_e2m1_to_f32(bg >> 4) * sc_g) : 0.0f;
                        const float u1 = has1 ? (fp4_e2m1_to_f32(bu >> 4) * sc_u) : 0.0f;
                        #pragma unroll
                        for (int c = 0; c < MAX_GRP; ++c) {
                            if (c < cnt) {
                                const float x0 = s_X[c][k_lane_off + 2 * b];
                                acc_g[c] = fmaf(g0, x0, acc_g[c]);
                                acc_u[c] = fmaf(u0, x0, acc_u[c]);
                                if (has1) {
                                    const float x1 = s_X[c][k_lane_off + 2 * b + 1];
                                    acc_g[c] = fmaf(g1, x1, acc_g[c]);
                                    acc_u[c] = fmaf(u1, x1, acc_u[c]);
                                }
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }

        if (valid_row) {
            #pragma unroll
            for (int c = 0; c < MAX_GRP; ++c) {
                if (c < cnt) {
                    const float g_sum = dsv41_moe_wave32_sum(acc_g[c]);
                    const float u_sum = dsv41_moe_wave32_sum(acc_u[c]);
                    if (lane == 0) {
                        mid_f32[static_cast<int64_t>(s_picks[c]) * inter_real + r] =
                            dsv41_swiglu_clamp(g_sum, u_sum, swiglu_limit);
                    }
                }
            }
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// Kernel 1B: Stage 1 FP8 Fused Gate + Up + SwiGLU-Clamp (Direct & Grouped)
//   K_TILE = 128 (4 FP8 bytes/lane = 128 B coalesced/wave, 2 KB LDS)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 2)
dsv41_moe_stage1_fp8_w32_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ w13_fp8,
    const void* __restrict__ w13_scale,
    const int32_t* __restrict__ topk_ids,          // used when grouped == false
    const int32_t* __restrict__ unique_experts,    // used when grouped == true
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_picks,
    const int32_t* __restrict__ num_unique,
    float* __restrict__ mid_f32,
    int P,
    int topk,
    int K,
    int inter_real,
    int inter_stride,
    int num_experts,
    int64_t x_stride_m,
    int64_t w13_stride_e,
    int64_t w13_stride_row,
    int64_t s13_stride_e,
    int64_t s13_stride_row,
    int scale_mode,
    bool grouped,
    float swiglu_limit,
    bool gate_up_interleaved
) {
    constexpr int K_TILE = 128;
    constexpr int MAX_GRP = 4;
    const int tid = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane = tid & 31;
    const int r = blockIdx.x * 8 + wave_id;
    const int by = blockIdx.y;

    int32_t e;
    int p_beg, p_end;
    if (grouped) {
        if (by >= num_unique[0]) return;
        e = unique_experts[by];
        p_beg = expert_offsets[by];
        p_end = expert_offsets[by + 1];
    } else {
        if (by >= P) return;
        e = topk_ids[by];
        p_beg = by;
        p_end = by + 1;
    }

    const bool valid_row = (r < inter_real) && (e >= 0) && (e < num_experts);

    __shared__ float s_X[MAX_GRP][K_TILE];
    __shared__ int32_t s_picks[MAX_GRP];

    const int g_row = gate_up_interleaved ? (r * 2) : r;
    const int u_row = gate_up_interleaved ? (r * 2 + 1) : (inter_stride + r);
    const uint8_t* wg_row = valid_row ? (w13_fp8 + static_cast<int64_t>(e) * w13_stride_e + static_cast<int64_t>(g_row) * w13_stride_row) : nullptr;
    const uint8_t* wu_row = valid_row ? (w13_fp8 + static_cast<int64_t>(e) * w13_stride_e + static_cast<int64_t>(u_row) * w13_stride_row) : nullptr;
    const int k_lane_off = lane * 4;

    for (int g_beg = p_beg; g_beg < p_end; g_beg += MAX_GRP) {
        const int cnt = min(MAX_GRP, p_end - g_beg);
        if (tid < cnt) {
            s_picks[tid] = grouped ? sorted_picks[g_beg + tid] : (g_beg + tid);
        }
        __syncthreads();

        float acc_g[MAX_GRP], acc_u[MAX_GRP];
        #pragma unroll
        for (int c = 0; c < MAX_GRP; ++c) {
            acc_g[c] = 0.0f;
            acc_u[c] = 0.0f;
        }

        for (int k_base = 0; k_base < K; k_base += K_TILE) {
            const int total_x = cnt * K_TILE;
            for (int idx = tid; idx < total_x; idx += 256) {
                const int c = idx >> 7;
                const int dk = idx & 127;
                const int gk = k_base + dk;
                const int tok = s_picks[c] / topk;
                s_X[c][dk] = (gk < K) ? bf16_bits_to_f32(x_bf16[static_cast<int64_t>(tok) * x_stride_m + gk]) : 0.0f;
            }
            __syncthreads();

            if (valid_row) {
                const int gk = k_base + k_lane_off;
                if (gk + 4 <= K) {
                    uint32_t pg4, pu4;
                    std::memcpy(&pg4, wg_row + gk, sizeof(uint32_t));
                    std::memcpy(&pu4, wu_row + gk, sizeof(uint32_t));
                    float g0, g1, g2, g3, u0, u1, u2, u3;
                    fp8x2_e4m3fn_to_f32x2(static_cast<uint16_t>(pg4 & 0xFFFFu), g0, g1);
                    fp8x2_e4m3fn_to_f32x2(static_cast<uint16_t>(pg4 >> 16),     g2, g3);
                    fp8x2_e4m3fn_to_f32x2(static_cast<uint16_t>(pu4 & 0xFFFFu), u0, u1);
                    fp8x2_e4m3fn_to_f32x2(static_cast<uint16_t>(pu4 >> 16),     u2, u3);
                    const float sc_g = load_fp8_expert_scale_f32(w13_scale, e, g_row, gk, s13_stride_e, s13_stride_row, scale_mode, inter_stride);
                    const float sc_u = load_fp8_expert_scale_f32(w13_scale, e, u_row, gk, s13_stride_e, s13_stride_row, scale_mode, inter_stride);
                    g0 *= sc_g; g1 *= sc_g; g2 *= sc_g; g3 *= sc_g;
                    u0 *= sc_u; u1 *= sc_u; u2 *= sc_u; u3 *= sc_u;
                    #pragma unroll
                    for (int c = 0; c < MAX_GRP; ++c) {
                        if (c < cnt) {
                            acc_g[c] = fmaf(g0, s_X[c][k_lane_off + 0], acc_g[c]);
                            acc_g[c] = fmaf(g1, s_X[c][k_lane_off + 1], acc_g[c]);
                            acc_g[c] = fmaf(g2, s_X[c][k_lane_off + 2], acc_g[c]);
                            acc_g[c] = fmaf(g3, s_X[c][k_lane_off + 3], acc_g[c]);
                            acc_u[c] = fmaf(u0, s_X[c][k_lane_off + 0], acc_u[c]);
                            acc_u[c] = fmaf(u1, s_X[c][k_lane_off + 1], acc_u[c]);
                            acc_u[c] = fmaf(u2, s_X[c][k_lane_off + 2], acc_u[c]);
                            acc_u[c] = fmaf(u3, s_X[c][k_lane_off + 3], acc_u[c]);
                        }
                    }
                } else if (gk < K) {
                    const float sc_g = load_fp8_expert_scale_f32(w13_scale, e, g_row, gk, s13_stride_e, s13_stride_row, scale_mode, inter_stride);
                    const float sc_u = load_fp8_expert_scale_f32(w13_scale, e, u_row, gk, s13_stride_e, s13_stride_row, scale_mode, inter_stride);
                    for (int j = 0; j < 4 && (gk + j) < K; ++j) {
                        const float gf = fp8_e4m3fn_to_f32(wg_row[gk + j]) * sc_g;
                        const float uf = fp8_e4m3fn_to_f32(wu_row[gk + j]) * sc_u;
                        #pragma unroll
                        for (int c = 0; c < MAX_GRP; ++c) {
                            if (c < cnt) {
                                const float xv = s_X[c][k_lane_off + j];
                                acc_g[c] = fmaf(gf, xv, acc_g[c]);
                                acc_u[c] = fmaf(uf, xv, acc_u[c]);
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }

        if (r < inter_real) {
            #pragma unroll
            for (int c = 0; c < MAX_GRP; ++c) {
                if (c < cnt) {
                    const float g_sum = dsv41_moe_wave32_sum(acc_g[c]);
                    const float u_sum = dsv41_moe_wave32_sum(acc_u[c]);
                    if (lane == 0) {
                        mid_f32[static_cast<int64_t>(s_picks[c]) * inter_real + r] =
                            valid_row ? dsv41_swiglu_clamp(g_sum, u_sum, swiglu_limit) : 0.0f;
                    }
                }
            }
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// Kernel 2A: Stage 2 MXFP4 Fused Down Projection + Weighted Top-K Combine
//   Grid:  (cdiv(H, 8), M) -> 640 CTAs @ H=5120, M=1 (10 CTAs/CU on R9700!)
//   Block: 256 threads (8 Wave32 waves -> 8 hidden dims/CTA)
//   LDS:   s_Mid[256] = 1,024 B (works for ANY inter_real: 288, 576, 1152, 2304)
//   Zero atomics, exact top-k summation order, skips padded columns >= inter_real!
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 2)
dsv41_moe_stage2_mxfp4_w32_kernel(
    const float* __restrict__ mid_f32,          // [M * topk, inter_real]
    const uint8_t* __restrict__ w2_u8,          // [E, H, inter_stride / 2] packed FP4
    const uint8_t* __restrict__ w2_scale_u8,    // [E, H, inter_stride / 32] E8M0
    const int32_t* __restrict__ topk_ids,       // [M, topk]
    const float* __restrict__ topk_weights,     // [M, topk]
    uint16_t* __restrict__ out_bf16,            // [M, H]
    int M,
    int H,
    int topk,
    int inter_real,
    int num_experts,
    int64_t w2_stride_e,
    int64_t w2_stride_row,
    int64_t s2_stride_e,
    int64_t s2_stride_row,
    int64_t out_stride_m
) {
    constexpr int K_TILE = 256;
    const int tid = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane = tid & 31;
    const int h = blockIdx.x * 8 + wave_id;
    const int t = blockIdx.y;
    if (t >= M) return;
    const bool valid_h = (h < H);

    __shared__ float s_Mid[K_TILE];

    float total_out = 0.0f;
    const int k_lane_off = lane * 8;
    const int byte_lane_off = lane * 4;

    for (int k_idx = 0; k_idx < topk; ++k_idx) {
        const int p = t * topk + k_idx;
        const int32_t e = topk_ids[p];
        const float rw = topk_weights[p];
        const bool valid_e = valid_h && (e >= 0) && (e < num_experts);

        const float* mid_row = mid_f32 + static_cast<int64_t>(p) * inter_real;
        const uint8_t* w2_row = valid_e ? (w2_u8 + static_cast<int64_t>(e) * w2_stride_e + static_cast<int64_t>(h) * w2_stride_row) : nullptr;
        const uint8_t* s2_row = valid_e ? (w2_scale_u8 + static_cast<int64_t>(e) * s2_stride_e + static_cast<int64_t>(h) * s2_stride_row) : nullptr;

        float acc = 0.0f;
        for (int k_base = 0; k_base < inter_real; k_base += K_TILE) {
            const int gk_load = k_base + tid;
            s_Mid[tid] = (gk_load < inter_real) ? mid_row[gk_load] : 0.0f;
            __syncthreads();

            if (valid_e) {
                const int gk = k_base + k_lane_off;
                if (gk + 8 <= inter_real) {
                    const int byte_off = (k_base >> 1) + byte_lane_off;
                    const int blk32 = gk >> 5;
                    uint32_t p4;
                    std::memcpy(&p4, w2_row + byte_off, sizeof(uint32_t));
                    const float sc = decode_e8m0_scale(s2_row[blk32]);
                    float d = 0.0f;
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        const uint8_t bv = static_cast<uint8_t>((p4 >> (b * 8)) & 0xFFu);
                        d = fmaf(fp4_e2m1_to_f32(bv & 0x0Fu), s_Mid[k_lane_off + 2 * b],     d);
                        d = fmaf(fp4_e2m1_to_f32(bv >> 4),    s_Mid[k_lane_off + 2 * b + 1], d);
                    }
                    acc = fmaf(d, sc, acc);
                } else if (gk < inter_real) {
                    const int blk32 = gk >> 5;
                    const float sc = decode_e8m0_scale(s2_row[blk32]);
                    float d = 0.0f;
                    for (int b = 0; b < 4 && (gk + 2 * b) < inter_real; ++b) {
                        const uint8_t bv = w2_row[(gk >> 1) + b];
                        d = fmaf(fp4_e2m1_to_f32(bv & 0x0Fu), s_Mid[k_lane_off + 2 * b], d);
                        if (gk + 2 * b + 1 < inter_real) {
                            d = fmaf(fp4_e2m1_to_f32(bv >> 4), s_Mid[k_lane_off + 2 * b + 1], d);
                        }
                    }
                    acc = fmaf(d, sc, acc);
                }
            }
            __syncthreads();
        }

        if (valid_e) {
            const float dot = dsv41_moe_wave32_sum(acc);
            if (lane == 0) {
                total_out = fmaf(rw, dot, total_out);
            }
        }
    }

    if (valid_h && lane == 0) {
        out_bf16[static_cast<int64_t>(t) * out_stride_m + h] = f32_to_bf16_bits_rne(total_out);
    }
}

// ---------------------------------------------------------------------------
// Kernel 2B: Stage 2 FP8 Fused Down Projection + Weighted Top-K Combine
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 2)
dsv41_moe_stage2_fp8_w32_kernel(
    const float* __restrict__ mid_f32,
    const uint8_t* __restrict__ w2_fp8,
    const void* __restrict__ w2_scale,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    uint16_t* __restrict__ out_bf16,
    int M,
    int H,
    int topk,
    int inter_real,
    int num_experts,
    int64_t w2_stride_e,
    int64_t w2_stride_row,
    int64_t s2_stride_e,
    int64_t s2_stride_row,
    int64_t out_stride_m,
    int scale_mode
) {
    constexpr int K_TILE = 128;
    const int tid = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane = tid & 31;
    const int h = blockIdx.x * 8 + wave_id;
    const int t = blockIdx.y;
    if (t >= M) return;
    const bool valid_h = (h < H);

    __shared__ float s_Mid[K_TILE];

    float total_out = 0.0f;
    const int k_lane_off = lane * 4;

    for (int k_idx = 0; k_idx < topk; ++k_idx) {
        const int p = t * topk + k_idx;
        const int32_t e = topk_ids[p];
        const float rw = topk_weights[p];
        const bool valid_e = valid_h && (e >= 0) && (e < num_experts);

        const float* mid_row = mid_f32 + static_cast<int64_t>(p) * inter_real;
        const uint8_t* w2_row = valid_e ? (w2_fp8 + static_cast<int64_t>(e) * w2_stride_e + static_cast<int64_t>(h) * w2_stride_row) : nullptr;

        float acc = 0.0f;
        for (int k_base = 0; k_base < inter_real; k_base += K_TILE) {
            if (tid < K_TILE) {
                const int gk_load = k_base + tid;
                s_Mid[tid] = (gk_load < inter_real) ? mid_row[gk_load] : 0.0f;
            }
            __syncthreads();

            if (valid_e) {
                const int gk = k_base + k_lane_off;
                if (gk + 4 <= inter_real) {
                    uint32_t p4;
                    std::memcpy(&p4, w2_row + gk, sizeof(uint32_t));
                    float w0, w1, w2, w3;
                    fp8x2_e4m3fn_to_f32x2(static_cast<uint16_t>(p4 & 0xFFFFu), w0, w1);
                    fp8x2_e4m3fn_to_f32x2(static_cast<uint16_t>(p4 >> 16),     w2, w3);
                    const float sc = load_fp8_expert_scale_f32(w2_scale, e, h, gk, s2_stride_e, s2_stride_row, (scale_mode == DSV41_FP8_SCALE_BLOCK_128_SPLIT_F32) ? DSV41_FP8_SCALE_BLOCK_128_F32 : scale_mode);
                    acc = fmaf(w0 * sc, s_Mid[k_lane_off + 0], acc);
                    acc = fmaf(w1 * sc, s_Mid[k_lane_off + 1], acc);
                    acc = fmaf(w2 * sc, s_Mid[k_lane_off + 2], acc);
                    acc = fmaf(w3 * sc, s_Mid[k_lane_off + 3], acc);
                } else if (gk < inter_real) {
                    const float sc = load_fp8_expert_scale_f32(w2_scale, e, h, gk, s2_stride_e, s2_stride_row, (scale_mode == DSV41_FP8_SCALE_BLOCK_128_SPLIT_F32) ? DSV41_FP8_SCALE_BLOCK_128_F32 : scale_mode);
                    for (int j = 0; j < 4 && (gk + j) < inter_real; ++j) {
                        acc = fmaf(fp8_e4m3fn_to_f32(w2_row[gk + j]) * sc, s_Mid[k_lane_off + j], acc);
                    }
                }
            }
            __syncthreads();
        }

        if (valid_e) {
            const float dot = dsv41_moe_wave32_sum(acc);
            if (lane == 0) {
                total_out = fmaf(rw, dot, total_out);
            }
        }
    }

    if (valid_h && lane == 0) {
        out_bf16[static_cast<int64_t>(t) * out_stride_m + h] = f32_to_bf16_bits_rne(total_out);
    }
}

// ---------------------------------------------------------------------------
// Host Launchers (MXFP4 & FP8)
// ---------------------------------------------------------------------------
void launch_dsv41_moe_mxfp4_decode_w32(
    const uint16_t* x_bf16,
    const uint8_t* w13_u8, const uint8_t* w13_scale_u8,
    const uint8_t* w2_u8,  const uint8_t* w2_scale_u8,
    const int32_t* topk_ids, const float* topk_weights,
    float* mid_f32,
    int32_t* unique_experts, int32_t* expert_offsets, int32_t* sorted_picks, int32_t* num_unique,
    uint16_t* out_bf16,
    int M, int H, int topk, int inter_real, int inter_stride, int num_experts,
    int64_t x_stride_m,
    int64_t w13_stride_e, int64_t w13_stride_row, int64_t s13_stride_e, int64_t s13_stride_row,
    int64_t w2_stride_e,  int64_t w2_stride_row,  int64_t s2_stride_e,  int64_t s2_stride_row,
    int64_t out_stride_m, float swiglu_limit, bool gate_up_interleaved, hipStream_t stream
) {
    if (M <= 0 || H <= 0 || topk <= 0 || inter_real <= 0) return;
    const int P = M * topk;
    const dim3 grid1((inter_real + 7) / 8, P);
    const dim3 block(256);

    if (M == 1 || P > DSV41_MOE_GROUP_MAX_PICKS) {
        hipLaunchKernelGGL(
            dsv41_moe_stage1_mxfp4_direct_w32_kernel, grid1, block, 0, stream,
            x_bf16, w13_u8, w13_scale_u8, topk_ids, mid_f32,
            P, topk, H, inter_real, inter_stride, num_experts,
            x_stride_m, w13_stride_e, w13_stride_row, s13_stride_e, s13_stride_row, swiglu_limit, gate_up_interleaved
        );
    } else {
        hipLaunchKernelGGL(
            dsv41_moe_group_picks_w32_kernel, dim3(1), dim3(256), 0, stream,
            topk_ids, unique_experts, expert_offsets, sorted_picks, num_unique, P, num_experts
        );
        hipLaunchKernelGGL(
            dsv41_moe_stage1_mxfp4_grouped_w32_kernel, grid1, block, 0, stream,
            x_bf16, w13_u8, w13_scale_u8,
            unique_experts, expert_offsets, sorted_picks, num_unique, mid_f32,
            topk, H, inter_real, inter_stride,
            x_stride_m, w13_stride_e, w13_stride_row, s13_stride_e, s13_stride_row, swiglu_limit, gate_up_interleaved
        );
    }

    const dim3 grid2((H + 7) / 8, M);
    hipLaunchKernelGGL(
        dsv41_moe_stage2_mxfp4_w32_kernel, grid2, block, 0, stream,
        mid_f32, w2_u8, w2_scale_u8, topk_ids, topk_weights, out_bf16,
        M, H, topk, inter_real, num_experts,
        w2_stride_e, w2_stride_row, s2_stride_e, s2_stride_row, out_stride_m
    );
}

void launch_dsv41_moe_fp8_decode_w32(
    const uint16_t* x_bf16,
    const uint8_t* w13_fp8, const void* w13_scale,
    const uint8_t* w2_fp8,  const void* w2_scale,
    const int32_t* topk_ids, const float* topk_weights,
    float* mid_f32,
    int32_t* unique_experts, int32_t* expert_offsets, int32_t* sorted_picks, int32_t* num_unique,
    uint16_t* out_bf16,
    int M, int H, int topk, int inter_real, int inter_stride, int num_experts,
    int64_t x_stride_m,
    int64_t w13_stride_e, int64_t w13_stride_row, int64_t s13_stride_e, int64_t s13_stride_row,
    int64_t w2_stride_e,  int64_t w2_stride_row,  int64_t s2_stride_e,  int64_t s2_stride_row,
    int64_t out_stride_m, int scale_mode, float swiglu_limit, bool gate_up_interleaved, hipStream_t stream
) {
    if (M <= 0 || H <= 0 || topk <= 0 || inter_real <= 0) return;
    const int P = M * topk;
    const bool use_grouped = (M > 1 && P <= DSV41_MOE_GROUP_MAX_PICKS);
    if (use_grouped) {
        hipLaunchKernelGGL(
            dsv41_moe_group_picks_w32_kernel, dim3(1), dim3(256), 0, stream,
            topk_ids, unique_experts, expert_offsets, sorted_picks, num_unique, P, num_experts
        );
    }

    const dim3 grid1((inter_real + 7) / 8, P);
    const dim3 block(256);
    hipLaunchKernelGGL(
        dsv41_moe_stage1_fp8_w32_kernel, grid1, block, 0, stream,
        x_bf16, w13_fp8, w13_scale,
        topk_ids, unique_experts, expert_offsets, sorted_picks, num_unique, mid_f32,
        P, topk, H, inter_real, inter_stride, num_experts,
        x_stride_m, w13_stride_e, w13_stride_row, s13_stride_e, s13_stride_row,
        scale_mode, use_grouped, swiglu_limit, gate_up_interleaved
    );

    const dim3 grid2((H + 7) / 8, M);
    hipLaunchKernelGGL(
        dsv41_moe_stage2_fp8_w32_kernel, grid2, block, 0, stream,
        mid_f32, w2_fp8, w2_scale, topk_ids, topk_weights, out_bf16,
        M, H, topk, inter_real, num_experts,
        w2_stride_e, w2_stride_row, s2_stride_e, s2_stride_row, out_stride_m, scale_mode
    );
}


void launch_dsv41_moe_stage1_mxfp4_only_w32(
    const uint16_t* x_bf16, const uint8_t* w13_u8, const uint8_t* w13_scale_u8,
    const int32_t* topk_ids, float* mid_f32,
    int32_t* unique_experts, int32_t* expert_offsets, int32_t* sorted_picks, int32_t* num_unique,
    int M, int H, int topk, int inter_real, int inter_stride, int num_experts,
    int64_t x_stride_m, int64_t w13_stride_e, int64_t w13_stride_row,
    int64_t s13_stride_e, int64_t s13_stride_row, float swiglu_limit, bool gate_up_interleaved, hipStream_t stream
) {
    const int P = M * topk;
    const dim3 grid1((inter_real + 7) / 8, P);
    const dim3 block(256);
    if (M == 1 || P > DSV41_MOE_GROUP_MAX_PICKS) {
        hipLaunchKernelGGL(
            dsv41_moe_stage1_mxfp4_direct_w32_kernel, grid1, block, 0, stream,
            x_bf16, w13_u8, w13_scale_u8, topk_ids, mid_f32,
            P, topk, H, inter_real, inter_stride, num_experts,
            x_stride_m, w13_stride_e, w13_stride_row, s13_stride_e, s13_stride_row, swiglu_limit, gate_up_interleaved
        );
    } else {
        hipLaunchKernelGGL(
            dsv41_moe_group_picks_w32_kernel, dim3(1), dim3(256), 0, stream,
            topk_ids, unique_experts, expert_offsets, sorted_picks, num_unique, P, num_experts
        );
        hipLaunchKernelGGL(
            dsv41_moe_stage1_mxfp4_grouped_w32_kernel, grid1, block, 0, stream,
            x_bf16, w13_u8, w13_scale_u8,
            unique_experts, expert_offsets, sorted_picks, num_unique, mid_f32,
            topk, H, inter_real, inter_stride,
            x_stride_m, w13_stride_e, w13_stride_row, s13_stride_e, s13_stride_row, swiglu_limit, gate_up_interleaved
        );
    }
}

void launch_dsv41_moe_stage1_fp8_only_w32(
    const uint16_t* x_bf16, const uint8_t* w13_fp8, const void* w13_scale,
    const int32_t* topk_ids, float* mid_f32,
    int32_t* unique_experts, int32_t* expert_offsets, int32_t* sorted_picks, int32_t* num_unique,
    int M, int H, int topk, int inter_real, int inter_stride, int num_experts,
    int64_t x_stride_m, int64_t w13_stride_e, int64_t w13_stride_row,
    int64_t s13_stride_e, int64_t s13_stride_row, int scale_mode, float swiglu_limit, bool gate_up_interleaved, hipStream_t stream
) {
    const int P = M * topk;
    const bool use_grouped = (M > 1 && P <= DSV41_MOE_GROUP_MAX_PICKS);
    if (use_grouped) {
        hipLaunchKernelGGL(
            dsv41_moe_group_picks_w32_kernel, dim3(1), dim3(256), 0, stream,
            topk_ids, unique_experts, expert_offsets, sorted_picks, num_unique, P, num_experts
        );
    }
    const dim3 grid1((inter_real + 7) / 8, P);
    const dim3 block(256);
    hipLaunchKernelGGL(
        dsv41_moe_stage1_fp8_w32_kernel, grid1, block, 0, stream,
        x_bf16, w13_fp8, w13_scale,
        topk_ids, unique_experts, expert_offsets, sorted_picks, num_unique, mid_f32,
        P, topk, H, inter_real, inter_stride, num_experts,
        x_stride_m, w13_stride_e, w13_stride_row, s13_stride_e, s13_stride_row,
        scale_mode, use_grouped, swiglu_limit, gate_up_interleaved
    );
}

}  // namespace dsv41_rdna4_p2
