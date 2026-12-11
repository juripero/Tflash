// Item 3: Native AMD RDNA4 (gfx1200 / gfx1201) Block-Scaled FP8 / MXFP8 Linear Kernels
// for DeepSeek-V4.1-Flash Dense Projections (`fused_wqa_wkv`, `wo_b`, `wq_b`, `indexer.wq_b`).
//
// Reads vLLM's row-major `[N, K]` OCP FP8 (E4M3FN) weights directly (zero preshuffle, zero VRAM copy)
// and supports all 5 checkpoint scale formats uniformly:
//   - Mode 0: Block-128x128 FP32 (`[cdiv(N,128), cdiv(K,128)]` fp32)
//   - Mode 1: MXFP8 32x32 E8M0   (`[cdiv(N,32),  cdiv(K,32)]`  uint8 E8M0)
//   - Mode 2: MXFP8 1x32  E8M0   (`[N,           cdiv(K,32)]`  uint8 E8M0)
//   - Mode 3: Per-channel FP32   (`[N]`                        fp32)
//   - Mode 4: Per-tensor  FP32   (`[1]`                        fp32)
//
// Two kernels:
//   1. `dsv41_fp8_gemv_w32_kernel<MAX_M>` (Decode, M <= 16):
//      256 threads (8 Wave32 waves -> 8 output rows/CTA), K_TILE = 128 (4 FP8 B/lane = 128 B
//      coalesced cache-line read/wave), 1 scale lookup per lane per K-tile, HW `v_cvt_pk_f32_fp8`,
//      512 B .. 8 KB LDS -> saturates R9700 640 GB/s GDDR6 at 1 byte/weight.
//   2. `dsv41_fp8_gemm_wmma_gfx12_kernel` (Prefill, M > 16):
//      256 threads (4x2 Wave32 waves -> 64x64 output tile), BK = 128 (4 groups of 32),
//      fused 4-lane-per-32-group dynamic FP8 activation quant -> native
//      `__builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12` (~325 TFLOP/s), 18,432 B LDS/CTA.

#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include "dsv41_e8m0_3d_loader.cuh"
#include "dsv41_rdna4_wmma.cuh"

namespace dsv41_rdna4_p2 {

__device__ __forceinline__ float dsv41_fp8_wave32_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor(v, off, 32);
    }
    return v;
}

// ---------------------------------------------------------------------------
// Kernel 1: Wave32 Skinny Block-Scaled FP8 / MXFP8 GEMV (M <= 16)
//   Grid:  (cdiv(N, 8), 1)
//   Block: 256 threads (8 Wave32 waves -> 1 output row per wave)
//   LDS:   MAX_M * 128 * 4 B (0.5 KB for M=1, 8 KB for M=16)
// ---------------------------------------------------------------------------
template <int MAX_M>
__global__ void __launch_bounds__(256, 2)
dsv41_fp8_gemv_w32_kernel(
    const uint16_t* __restrict__ x_bf16,      // [M, K]
    const uint8_t* __restrict__ w_fp8,        // [N, K] row-major OCP FP8 E4M3FN
    const void* __restrict__ w_scale,         // fp32 or uint8 E8M0
    const uint16_t* __restrict__ bias_bf16,   // [N] or nullptr
    uint16_t* __restrict__ out_bf16,          // [M, N]
    int M,
    int N,
    int K,
    int64_t x_stride_m,
    int64_t w_stride_n,
    int64_t scale_stride_row,
    int64_t out_stride_m,
    int scale_mode
) {
    constexpr int K_TILE = 128;
    const int tid = threadIdx.x;        // 0..255
    const int wave_id = tid >> 5;       // 0..7
    const int lane = tid & 31;          // 0..31 -> 4 K elements/lane
    const int row_n = blockIdx.x * 8 + wave_id;
    const bool valid_n = (row_n < N);

    __shared__ float s_X[MAX_M][K_TILE];

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    const uint8_t* w_row = valid_n ? (w_fp8 + static_cast<int64_t>(row_n) * w_stride_n) : nullptr;
    const int k_lane_off = lane * 4;

    for (int k_base = 0; k_base < K; k_base += K_TILE) {
        // Cooperatively load [M, K_TILE] BF16 -> FP32 into LDS
        const int total_x = M * K_TILE;
        for (int idx = tid; idx < total_x; idx += 256) {
            const int m = idx >> 7;
            const int dk = idx & 127;
            const int gk = k_base + dk;
            s_X[m][dk] = (gk < K) ? bf16_bits_to_f32(x_bf16[static_cast<int64_t>(m) * x_stride_m + gk]) : 0.0f;
        }
        __syncthreads();

        if (valid_n) {
            const int gk = k_base + k_lane_off;
            if (gk + 4 <= K) {
                uint32_t packed4;
                std::memcpy(&packed4, w_row + gk, sizeof(uint32_t));
                float w0, w1, w2, w3;
                fp8x2_e4m3fn_to_f32x2(static_cast<uint16_t>(packed4 & 0xFFFFu), w0, w1);
                fp8x2_e4m3fn_to_f32x2(static_cast<uint16_t>(packed4 >> 16), w2, w3);
                // All 4 elements (k_base + 4*lane + 0..3) lie in the exact same 32-elem AND 128-elem block!
                const float sc = load_fp8_linear_scale_f32(w_scale, row_n, gk, scale_stride_row, scale_mode, N >> 1);
                w0 *= sc;
                w1 *= sc;
                w2 *= sc;
                w3 *= sc;

                #pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m < M) {
                        acc[m] = fmaf(w0, s_X[m][k_lane_off + 0], acc[m]);
                        acc[m] = fmaf(w1, s_X[m][k_lane_off + 1], acc[m]);
                        acc[m] = fmaf(w2, s_X[m][k_lane_off + 2], acc[m]);
                        acc[m] = fmaf(w3, s_X[m][k_lane_off + 3], acc[m]);
                    }
                }
            } else if (gk < K) {
                const float sc = load_fp8_linear_scale_f32(w_scale, row_n, gk, scale_stride_row, scale_mode, N >> 1);
                for (int j = 0; j < 4 && (gk + j) < K; ++j) {
                    const float wf = fp8_e4m3fn_to_f32(w_row[gk + j]) * sc;
                    #pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (m < M) acc[m] = fmaf(wf, s_X[m][k_lane_off + j], acc[m]);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (valid_n) {
        const float b_val = (bias_bf16 != nullptr) ? bf16_bits_to_f32(bias_bf16[row_n]) : 0.0f;
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                float sum = dsv41_fp8_wave32_sum(acc[m]) + b_val;
                if (lane == 0) {
                    out_bf16[static_cast<int64_t>(m) * out_stride_m + row_n] = f32_to_bf16_bits_rne(sum);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 2: Native gfx12 Block-Scaled FP8 / MXFP8 WMMA GEMM (Prefill, M > 16)
//   Tile:  BM = 64, BN = 64, BK = 128 (4 x 32-element scale groups)
//   Block: 256 threads = 8 Wave32 waves arranged (4 in M) x (2 in N)
//          -> each wave owns a 16 x 32 output tile (2 x 16x16 WMMA accumulators)
//   LDS:   s_A_fp8[64][128] (8 KB) + s_B_fp8[64][128] (8 KB) +
//          s_A_scale[64][4] (1 KB) + s_B_scale[64][4] (1 KB) = 18,432 B (<< 65,536 B!)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 2)
dsv41_fp8_gemm_wmma_gfx12_kernel(
    const uint16_t* __restrict__ x_bf16,      // [M, K]
    const uint8_t* __restrict__ w_fp8,        // [N, K] row-major OCP FP8 E4M3FN
    const void* __restrict__ w_scale,         // fp32 or uint8 E8M0
    const uint16_t* __restrict__ bias_bf16,   // [N] or nullptr
    uint16_t* __restrict__ out_bf16,          // [M, N]
    int M,
    int N,
    int K,
    int64_t x_stride_m,
    int64_t w_stride_n,
    int64_t scale_stride_row,
    int64_t out_stride_m,
    int scale_mode
) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 128;
    constexpr int BK_PAD = 144;
    constexpr int K_GROUPS = 4;  // 128 / 32 = 4 groups

    const int m_block = blockIdx.x * BM;
    const int n_block = blockIdx.y * BN;
    const int tid = threadIdx.x;    // 0..255
    const int wave_id = tid >> 5;   // 0..7
    const int lane_id = tid & 31;   // 0..31
    const int w_m = wave_id >> 1;   // 0..3 -> 16 rows/wave
    const int w_n = wave_id & 1;    // 0..1 -> 32 cols/wave (2 x 16)

    __shared__ uint8_t s_A_fp8[BM][BK_PAD];
    __shared__ uint8_t s_B_fp8[BN][BK_PAD];
    __shared__ float   s_A_scale[BM][K_GROUPS];
    __shared__ float   s_B_scale[BN][K_GROUPS];

    f32x8_t c_acc[2];
    c_acc[0] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    c_acc[1] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    // Thread coordinates for coalesced 4-lane-per-32-group activation quant:
    //   16 threads cover 1 row of 128 elements (8 elems/thread); 256 threads = 16 rows/pass x 4 passes = 64 rows
    const int a_row_off = tid >> 4;        // 0..15
    const int a_col_slot = tid & 15;       // 0..15 -> k_off = a_col_slot * 8
    const int a_grp = a_col_slot >> 2;     // 0..3  (4 adjacent lanes share one 32-elem group)
    const int a_k_off = a_col_slot * 8;

    // Thread coordinates for coalesced 16-byte B load:
    //   8 threads cover 1 row of 128 FP8 bytes (16 B/thread); 256 threads = 32 rows/pass x 2 passes = 64 rows
    const int b_row_off = tid >> 3;        // 0..31
    const int b_k_off = (tid & 7) * 16;    // 0, 16, ..., 112

    for (int k_base = 0; k_base < K; k_base += BK) {
        // 1. Fused coalesced BF16 -> per-32 dynamic OCP FP8 activation quant into s_A_fp8 + s_A_scale
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int r = pass * 16 + a_row_off;
            const int gm = m_block + r;
            float vals[8];
            float local_amax = 0.0f;
            if (gm < M) {
                const uint16_t* x_ptr = x_bf16 + static_cast<int64_t>(gm) * x_stride_m + k_base + a_k_off;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float fv = ((k_base + a_k_off + j) < K) ? bf16_bits_to_f32(x_ptr[j]) : 0.0f;
                    vals[j] = fv;
                    local_amax = fmaxf(local_amax, fabsf(fv));
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) vals[j] = 0.0f;
            }
            // 4-lane subgroup max-abs reduction within the Wave32
            local_amax = fmaxf(local_amax, __shfl_xor(local_amax, 1, 32));
            local_amax = fmaxf(local_amax, __shfl_xor(local_amax, 2, 32));
            const float a_sc = (local_amax > 1e-12f) ? (local_amax / DSV41_FP8_E4M3_MAX) : 0.0f;
            const float inv_sc = (a_sc > 0.0f) ? (1.0f / a_sc) : 0.0f;

            uint16_t p0 = f32x2_to_fp8x2_e4m3fn(vals[0] * inv_sc, vals[1] * inv_sc);
            uint16_t p1 = f32x2_to_fp8x2_e4m3fn(vals[2] * inv_sc, vals[3] * inv_sc);
            uint16_t p2 = f32x2_to_fp8x2_e4m3fn(vals[4] * inv_sc, vals[5] * inv_sc);
            uint16_t p3 = f32x2_to_fp8x2_e4m3fn(vals[6] * inv_sc, vals[7] * inv_sc);
            uint32_t w_lo = static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
            uint32_t w_hi = static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16);
            std::memcpy(&s_A_fp8[r][a_k_off], &w_lo, sizeof(uint32_t));
            std::memcpy(&s_A_fp8[r][a_k_off + 4], &w_hi, sizeof(uint32_t));
            if ((a_col_slot & 3) == 0) {
                s_A_scale[r][a_grp] = a_sc;
            }
        }

        // 2. Coalesced 16-byte FP8 weight load into s_B_fp8
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int r = pass * 32 + b_row_off;
            const int gn = n_block + r;
            const int gk = k_base + b_k_off;
            if (gn < N && gk + 16 <= K) {
                uint4 v16;
                std::memcpy(&v16, w_fp8 + static_cast<int64_t>(gn) * w_stride_n + gk, sizeof(uint4));
                std::memcpy(&s_B_fp8[r][b_k_off], &v16, sizeof(uint4));
            } else {
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    s_B_fp8[r][b_k_off + j] = (gn < N && (gk + j) < K)
                        ? w_fp8[static_cast<int64_t>(gn) * w_stride_n + gk + j]
                        : 0u;
                }
            }
        }

        // 3. Load 64 x 4 = 256 weight scales (1 thread per (row, 32-group))
        {
            const int r = tid >> 2;      // 0..63
            const int g = tid & 3;       // 0..3
            const int gn = n_block + r;
            const int gk = k_base + g * 32;
            s_B_scale[r][g] = (gn < N && gk < K)
                ? load_fp8_linear_scale_f32(w_scale, gn, gk, scale_stride_row, scale_mode, N >> 1)
                : 0.0f;
        }
        __syncthreads();

        // 4. Native gfx12 FP8 WMMA over 4 groups of 32 (2 x 16x16x16 WMMA per group)
        const int my_m_base = w_m * 16;
        const int my_n_base = w_n * 32;
        const int col = lane_id & 15;
        const int rb = (lane_id >> 4) * 8;

        #pragma unroll
        for (int g = 0; g < K_GROUPS; ++g) {
            const int k_off0 = g * 32;
            const int k_off1 = k_off0 + 16;
            fp8x8_t a0 = load_wmma_a_fp8_gfx12(&s_A_fp8[my_m_base][k_off0], BK_PAD, lane_id);
            fp8x8_t a1 = load_wmma_a_fp8_gfx12(&s_A_fp8[my_m_base][k_off1], BK_PAD, lane_id);

            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const int n_tile = my_n_base + ni * 16;
                fp8x8_t b0 = load_wmma_b_nt_fp8_gfx12(&s_B_fp8[n_tile][k_off0], BK_PAD, lane_id);
                fp8x8_t b1 = load_wmma_b_nt_fp8_gfx12(&s_B_fp8[n_tile][k_off1], BK_PAD, lane_id);

                f32x8_t grp_acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                grp_acc = wmma_f32_16x16x16_fp8_fp8_w32(a0, b0, grp_acc);
                grp_acc = wmma_f32_16x16x16_fp8_fp8_w32(a1, b1, grp_acc);

                const float b_sc = s_B_scale[n_tile + col][g];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    c_acc[ni][i] = fmaf(grp_acc[i], s_A_scale[my_m_base + rb + i][g] * b_sc, c_acc[ni][i]);
                }
            }
        }
        __syncthreads();
    }

    // 5. Epilogue: add optional bias and store BF16 output [M, N]
    const int my_m_base = w_m * 16;
    const int my_n_base = w_n * 32;
    const int col = lane_id & 15;
    const int rb = (lane_id >> 4) * 8;

    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        const int gn = n_block + my_n_base + ni * 16 + col;
        if (gn < N) {
            const float b_val = (bias_bf16 != nullptr) ? bf16_bits_to_f32(bias_bf16[gn]) : 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int gm = m_block + my_m_base + rb + i;
                if (gm < M) {
                    out_bf16[static_cast<int64_t>(gm) * out_stride_m + gn] =
                        f32_to_bf16_bits_rne(c_acc[ni][i] + b_val);
                }
            }
        }
    }
}


__global__ void __launch_bounds__(256, 4)
dsv41_quant_bf16_to_fp8_128_w32_kernel(
    const uint16_t* __restrict__ x_bf16,
    uint8_t* __restrict__ out_fp8,
    float* __restrict__ out_scale,
    int M, int K, int64_t x_stride_m, int k_blocks
) {
    const int wave_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (wave_global >= M * k_blocks) return;

    const int m = wave_global / k_blocks;
    const int kb = wave_global % k_blocks;
    const int k0 = kb * 128 + lane * 4;
    const uint16_t* src = x_bf16 + static_cast<int64_t>(m) * x_stride_m + k0;

    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    if (k0 + 4 <= K) {
        uint2 raw4;
        std::memcpy(&raw4, src, sizeof(uint2));
        v0 = bf16_bits_to_f32(static_cast<uint16_t>(raw4.x & 0xFFFFu));
        v1 = bf16_bits_to_f32(static_cast<uint16_t>(raw4.x >> 16));
        v2 = bf16_bits_to_f32(static_cast<uint16_t>(raw4.y & 0xFFFFu));
        v3 = bf16_bits_to_f32(static_cast<uint16_t>(raw4.y >> 16));
    } else {
        if (k0 + 0 < K) v0 = bf16_bits_to_f32(src[0]);
        if (k0 + 1 < K) v1 = bf16_bits_to_f32(src[1]);
        if (k0 + 2 < K) v2 = bf16_bits_to_f32(src[2]);
        if (k0 + 3 < K) v3 = bf16_bits_to_f32(src[3]);
    }
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
    const float sc = (amax > 1e-12f) ? (amax / DSV41_FP8_E4M3_MAX) : 0.0f;
    const float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;

    uint16_t p0 = f32x2_to_fp8x2_e4m3fn(v0 * inv_sc, v1 * inv_sc);
    uint16_t p1 = f32x2_to_fp8x2_e4m3fn(v2 * inv_sc, v3 * inv_sc);
    uint32_t packed = static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
    uint8_t* dst = out_fp8 + static_cast<int64_t>(m) * K + k0;
    if (k0 + 4 <= K) {
        std::memcpy(dst, &packed, sizeof(uint32_t));
    } else {
        for (int j = 0; j < 4 && (k0 + j) < K; ++j) dst[j] = static_cast<uint8_t>((packed >> (j * 8)) & 0xFFu);
    }
    if (lane == 0) out_scale[static_cast<int64_t>(m) * k_blocks + kb] = sc;
}

void launch_dsv41_quant_bf16_to_fp8_128_w32(
    const uint16_t* x_bf16, uint8_t* out_fp8, float* out_scale,
    int M, int K, int64_t x_stride_m, hipStream_t stream
) {
    if (M <= 0 || K <= 0) return;
    const int k_blocks = (K + 127) / 128;
    const int total_groups = M * k_blocks;
    hipLaunchKernelGGL(
        dsv41_quant_bf16_to_fp8_128_w32_kernel, dim3((total_groups + 7) / 8), dim3(256), 0, stream,
        x_bf16, out_fp8, out_scale, M, K, x_stride_m, k_blocks
    );
}

__global__ void __launch_bounds__(256, 1)
dsv41_fp8_gemm_wmma_128x128_gfx12_kernel(
    const uint8_t* __restrict__ a_fp8, const float* __restrict__ a_scale,
    const uint8_t* __restrict__ w_fp8, const void* __restrict__ w_scale,
    const uint16_t* __restrict__ bias_bf16, uint16_t* __restrict__ out_bf16,
    int M, int N, int K,
    int64_t w_stride_n, int64_t scale_stride_row, int64_t out_stride_m, int scale_mode
) {
    constexpr int BM = 128, BN = 128, BK = 128, BK_PAD = 144;
    const int k_blocks = (K + 127) >> 7;
    const int m_block = blockIdx.x * BM, n_block = blockIdx.y * BN;
    const int tid = threadIdx.x, wave_id = tid >> 5, lane_id = tid & 31;
    const int w_m = wave_id >> 1, w_n = wave_id & 1;

    __shared__ uint8_t s_A[BM][BK_PAD];
    __shared__ uint8_t s_B[BN][BK_PAD];
    __shared__ float   s_A_sc[BM];
    __shared__ float   s_B_sc[BN];

    f32x8_t c_acc[2][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) c_acc[mi][ni] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const int ld_row_off = tid >> 3, ld_k_off = (tid & 7) * 16;
    const int my_m_base = w_m * 32, my_n_base = w_n * 64;
    const int col = lane_id & 15, rb = (lane_id >> 4) * 8;

    for (int kb = 0; kb < k_blocks; ++kb) {
        const int k_base = kb * BK, gk = k_base + ld_k_off;
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int r = pass * 32 + ld_row_off, gm = m_block + r;
            if (gm < M && gk + 16 <= K) {
                uint4 v16; std::memcpy(&v16, a_fp8 + static_cast<int64_t>(gm) * K + gk, sizeof(uint4));
                std::memcpy(&s_A[r][ld_k_off], &v16, sizeof(uint4));
            } else {
                #pragma unroll
                for (int j = 0; j < 16; ++j)
                    s_A[r][ld_k_off + j] = (gm < M && (gk + j) < K) ? a_fp8[static_cast<int64_t>(gm) * K + gk + j] : 0u;
            }
        }
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int r = pass * 32 + ld_row_off, gn = n_block + r;
            if (gn < N && gk + 16 <= K) {
                uint4 v16; std::memcpy(&v16, w_fp8 + static_cast<int64_t>(gn) * w_stride_n + gk, sizeof(uint4));
                std::memcpy(&s_B[r][ld_k_off], &v16, sizeof(uint4));
            } else {
                #pragma unroll
                for (int j = 0; j < 16; ++j)
                    s_B[r][ld_k_off + j] = (gn < N && (gk + j) < K) ? w_fp8[static_cast<int64_t>(gn) * w_stride_n + gk + j] : 0u;
            }
        }
        if (tid < BM) {
            const int gm = m_block + tid;
            s_A_sc[tid] = (gm < M) ? a_scale[static_cast<int64_t>(gm) * k_blocks + kb] : 0.0f;
        } else {
            const int r = tid - BM, gn = n_block + r;
            s_B_sc[r] = (gn < N) ? load_fp8_linear_scale_f32(w_scale, gn, k_base, scale_stride_row, scale_mode, N >> 1) : 0.0f;
        }
        __syncthreads();

        f32x8_t blk_acc[2][4];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi)
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) blk_acc[mi][ni] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        #pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            const int k_off = kt * 16;
            fp8x8_t af0 = load_wmma_a_fp8_gfx12(&s_A[my_m_base + 0][k_off], BK_PAD, lane_id);
            fp8x8_t af1 = load_wmma_a_fp8_gfx12(&s_A[my_m_base + 16][k_off], BK_PAD, lane_id);
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                fp8x8_t bf = load_wmma_b_nt_fp8_gfx12(&s_B[my_n_base + ni * 16][k_off], BK_PAD, lane_id);
                blk_acc[0][ni] = wmma_f32_16x16x16_fp8_fp8_w32(af0, bf, blk_acc[0][ni]);
                blk_acc[1][ni] = wmma_f32_16x16x16_fp8_fp8_w32(af1, bf, blk_acc[1][ni]);
            }
        }
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            float a_s[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) a_s[i] = s_A_sc[my_m_base + mi * 16 + rb + i];
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const float b_s = s_B_sc[my_n_base + ni * 16 + col];
                #pragma unroll
                for (int i = 0; i < 8; ++i) c_acc[mi][ni][i] = fmaf(blk_acc[mi][ni][i], a_s[i] * b_s, c_acc[mi][ni][i]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const int gn = n_block + my_n_base + ni * 16 + col;
        if (gn < N) {
            const float b_val = (bias_bf16 != nullptr) ? bf16_bits_to_f32(bias_bf16[gn]) : 0.0f;
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int gm = m_block + my_m_base + mi * 16 + rb + i;
                    if (gm < M) out_bf16[static_cast<int64_t>(gm) * out_stride_m + gn] = f32_to_bf16_bits_rne(c_acc[mi][ni][i] + b_val);
                }
            }
        }
    }
}

void launch_dsv41_fp8_gemm_wmma_128x128_gfx12(
    const uint8_t* a_fp8, const float* a_scale,
    const uint8_t* w_fp8, const void* w_scale, const uint16_t* bias_bf16, uint16_t* out_bf16,
    int M, int N, int K, int64_t w_stride_n, int64_t scale_stride_row, int64_t out_stride_m,
    int scale_mode, hipStream_t stream
) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    hipLaunchKernelGGL(
        dsv41_fp8_gemm_wmma_128x128_gfx12_kernel, dim3((M + 127) / 128, (N + 127) / 128), dim3(256), 0, stream,
        a_fp8, a_scale, w_fp8, w_scale, bias_bf16, out_bf16,
        M, N, K, w_stride_n, scale_stride_row, out_stride_m, scale_mode
    );
}

void launch_dsv41_fp8_gemv_w32(
    const uint16_t* x_bf16,
    const uint8_t* w_fp8,
    const void* w_scale,
    const uint16_t* bias_bf16,
    uint16_t* out_bf16,
    int M, int N, int K,
    int64_t x_stride_m, int64_t w_stride_n, int64_t scale_stride_row, int64_t out_stride_m,
    int scale_mode, hipStream_t stream
) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    const dim3 grid((N + 7) / 8, 1);
    const dim3 block(256);
    if (M == 1) {
        hipLaunchKernelGGL((dsv41_fp8_gemv_w32_kernel<1>), grid, block, 0, stream,
                           x_bf16, w_fp8, w_scale, bias_bf16, out_bf16,
                           M, N, K, x_stride_m, w_stride_n, scale_stride_row, out_stride_m, scale_mode);
    } else if (M <= 4) {
        hipLaunchKernelGGL((dsv41_fp8_gemv_w32_kernel<4>), grid, block, 0, stream,
                           x_bf16, w_fp8, w_scale, bias_bf16, out_bf16,
                           M, N, K, x_stride_m, w_stride_n, scale_stride_row, out_stride_m, scale_mode);
    } else if (M <= 8) {
        hipLaunchKernelGGL((dsv41_fp8_gemv_w32_kernel<8>), grid, block, 0, stream,
                           x_bf16, w_fp8, w_scale, bias_bf16, out_bf16,
                           M, N, K, x_stride_m, w_stride_n, scale_stride_row, out_stride_m, scale_mode);
    } else {
        hipLaunchKernelGGL((dsv41_fp8_gemv_w32_kernel<16>), grid, block, 0, stream,
                           x_bf16, w_fp8, w_scale, bias_bf16, out_bf16,
                           M, N, K, x_stride_m, w_stride_n, scale_stride_row, out_stride_m, scale_mode);
    }
}

void launch_dsv41_fp8_gemm_wmma_gfx12(
    const uint16_t* x_bf16,
    const uint8_t* w_fp8,
    const void* w_scale,
    const uint16_t* bias_bf16,
    uint16_t* out_bf16,
    int M, int N, int K,
    int64_t x_stride_m, int64_t w_stride_n, int64_t scale_stride_row, int64_t out_stride_m,
    int scale_mode, hipStream_t stream
) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    const dim3 grid((M + 63) / 64, (N + 63) / 64);
    const dim3 block(256);
    hipLaunchKernelGGL(dsv41_fp8_gemm_wmma_gfx12_kernel, grid, block, 0, stream,
                       x_bf16, w_fp8, w_scale, bias_bf16, out_bf16,
                       M, N, K, x_stride_m, w_stride_n, scale_stride_row, out_stride_m, scale_mode);
}

void launch_dsv41_fp8_linear_gfx12(
    const uint16_t* x_bf16,
    const uint8_t* w_fp8,
    const void* w_scale,
    const uint16_t* bias_bf16,
    uint16_t* out_bf16,
    int M, int N, int K,
    int64_t x_stride_m, int64_t w_stride_n, int64_t scale_stride_row, int64_t out_stride_m,
    int scale_mode, int gemv_max_m, hipStream_t stream
) {
    const int cap = (gemv_max_m > 16) ? 16 : gemv_max_m;
    if (M <= cap) {
        launch_dsv41_fp8_gemv_w32(
            x_bf16, w_fp8, w_scale, bias_bf16, out_bf16,
            M, N, K, x_stride_m, w_stride_n, scale_stride_row, out_stride_m, scale_mode, stream
        );
    } else {
        launch_dsv41_fp8_gemm_wmma_gfx12(
            x_bf16, w_fp8, w_scale, bias_bf16, out_bf16,
            M, N, K, x_stride_m, w_stride_n, scale_stride_row, out_stride_m, scale_mode, stream
        );
    }
}

}  // namespace dsv41_rdna4_p2
