#pragma once

#include <cstdint>
#include "hy4_rdna4_common.cuh"

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#endif

namespace hy4_rdna4 {

#if defined(__clang__) || defined(__HIPCC__)
using bf16x8_t = short __attribute__((ext_vector_type(8)));
using fp8x8_t  = int __attribute__((ext_vector_type(2)));
using f32x8_t  = float __attribute__((ext_vector_type(8)));
#endif

#if defined(__HIPCC__) && (defined(__gfx1200__) || defined(__gfx1201__))
#define HY4_HAS_GFX12_WMMA 1
#else
#define HY4_HAS_GFX12_WMMA 0
#endif

#if defined(__HIPCC__)

__device__ __forceinline__ bf16x8_t load_wmma_a_bf16_gfx12(
    const uint16_t* __restrict__ lds_a, int lds_stride, int lane_id
) {
    const uint16_t* ptr = lds_a + (lane_id & 15) * lds_stride + (lane_id >> 4) * 8;
    bf16x8_t frag;
    #pragma unroll
    for (int i = 0; i < 8; ++i) frag[i] = static_cast<short>(ptr[i]);
    return frag;
}

__device__ __forceinline__ bf16x8_t load_wmma_b_nt_bf16_gfx12(
    const uint16_t* __restrict__ lds_b_nk, int lds_stride, int lane_id
) {
    return load_wmma_a_bf16_gfx12(lds_b_nk, lds_stride, lane_id);
}

__device__ __forceinline__ bf16x8_t load_wmma_b_nn_bf16_gfx12(
    const uint16_t* __restrict__ lds_b_kn, int lds_stride, int lane_id
) {
    const int n_idx = lane_id & 15;
    const int k_base = (lane_id >> 4) * 8;
    bf16x8_t frag;
    #pragma unroll
    for (int i = 0; i < 8; ++i) frag[i] = static_cast<short>(lds_b_kn[(k_base + i) * lds_stride + n_idx]);
    return frag;
}

__device__ __forceinline__ fp8x8_t load_wmma_a_fp8_gfx12(
    const uint8_t* __restrict__ lds_a, int lds_stride, int lane_id
) {
    const uint8_t* p = lds_a + (lane_id & 15) * lds_stride + (lane_id >> 4) * 8;
    uint32_t lo = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
                  (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
    uint32_t hi = static_cast<uint32_t>(p[4]) | (static_cast<uint32_t>(p[5]) << 8) |
                  (static_cast<uint32_t>(p[6]) << 16) | (static_cast<uint32_t>(p[7]) << 24);
    fp8x8_t frag;
    frag[0] = static_cast<int>(lo);
    frag[1] = static_cast<int>(hi);
    return frag;
}

__device__ __forceinline__ fp8x8_t load_wmma_b_nt_fp8_gfx12(
    const uint8_t* __restrict__ lds_b_nk, int lds_stride, int lane_id
) {
    return load_wmma_a_fp8_gfx12(lds_b_nk, lds_stride, lane_id);
}

__device__ __forceinline__ f32x8_t wmma_f32_16x16x16_bf16_w32(bf16x8_t a, bf16x8_t b, f32x8_t c) {
#if HY4_HAS_GFX12_WMMA
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
#else
    const int lane = __lane_id();
    const int col = lane & 15;
    const int rb = (lane >> 4) * 8;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float sum = c[i];
        #pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            int la = (rb + i) + kh * 16;
            int lb = col + kh * 16;
            #pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                uint16_t ab = static_cast<uint16_t>(__shfl(static_cast<int>(a[kk]), la, 32));
                uint16_t bb = static_cast<uint16_t>(__shfl(static_cast<int>(b[kk]), lb, 32));
                sum += bf16_to_f32(ab) * bf16_to_f32(bb);
            }
        }
        c[i] = sum;
    }
    return c;
#endif
}

__device__ __forceinline__ f32x8_t wmma_f32_16x16x16_fp8_fp8_w32(fp8x8_t a, fp8x8_t b, f32x8_t c) {
#if HY4_HAS_GFX12_WMMA
    return __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, c);
#else
    const int lane = __lane_id();
    const int col = lane & 15;
    const int rb = (lane >> 4) * 8;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float sum = c[i];
        #pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            int la = (rb + i) + kh * 16;
            int lb = col + kh * 16;
            uint32_t a0 = static_cast<uint32_t>(__shfl(a[0], la, 32));
            uint32_t a1 = static_cast<uint32_t>(__shfl(a[1], la, 32));
            uint32_t b0 = static_cast<uint32_t>(__shfl(b[0], lb, 32));
            uint32_t b1 = static_cast<uint32_t>(__shfl(b[1], lb, 32));
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                sum += fp8_e4m3fn_to_f32((a0 >> (kk * 8)) & 0xFFu) * fp8_e4m3fn_to_f32((b0 >> (kk * 8)) & 0xFFu);
                sum += fp8_e4m3fn_to_f32((a1 >> (kk * 8)) & 0xFFu) * fp8_e4m3fn_to_f32((b1 >> (kk * 8)) & 0xFFu);
            }
        }
        c[i] = sum;
    }
    return c;
#endif
}


// Native RDNA4 Mixed BF8 (E5M2) x FP8 (E4M3) WMMA (~325 TFLOP/s with FP16 exponent range for P!)
__device__ __forceinline__ f32x8_t wmma_f32_16x16x16_bf8_fp8_w32(fp8x8_t a_e5m2, fp8x8_t b_e4m3, f32x8_t c) {
#if HY4_HAS_GFX12_WMMA
    return __builtin_amdgcn_wmma_f32_16x16x16_bf8_fp8_w32_gfx12(a_e5m2, b_e4m3, c);
#else
    const int lane = __lane_id();
    const int col = lane & 15;
    const int rb = (lane >> 4) * 8;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float sum = c[i];
        #pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            int la = (rb + i) + kh * 16;
            int lb = col + kh * 16;
            uint32_t a0 = static_cast<uint32_t>(__shfl(a_e5m2[0], la, 32));
            uint32_t a1 = static_cast<uint32_t>(__shfl(a_e5m2[1], la, 32));
            uint32_t b0 = static_cast<uint32_t>(__shfl(b_e4m3[0], lb, 32));
            uint32_t b1 = static_cast<uint32_t>(__shfl(b_e4m3[1], lb, 32));
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                sum += fp8_e5m2_to_f32_sw((a0 >> (kk * 8)) & 0xFFu) * fp8_e4m3fn_to_f32((b0 >> (kk * 8)) & 0xFFu);
                sum += fp8_e5m2_to_f32_sw((a1 >> (kk * 8)) & 0xFFu) * fp8_e4m3fn_to_f32((b1 >> (kk * 8)) & 0xFFu);
            }
        }
        c[i] = sum;
    }
    return c;
#endif
}

#endif  // __HIPCC__

inline void host_emulate_gfx12_fp8_wmma(
    const uint8_t A[16][16], const uint8_t B_nk[16][16], float C_out[16][16]
) {
    uint32_t a_l[32][2], b_l[32][2];
    for (int l = 0; l < 32; ++l) {
        int mn = l & 15, kb = (l >> 4) * 8;
        a_l[l][0] = static_cast<uint32_t>(A[mn][kb]) | (static_cast<uint32_t>(A[mn][kb + 1]) << 8) |
                    (static_cast<uint32_t>(A[mn][kb + 2]) << 16) | (static_cast<uint32_t>(A[mn][kb + 3]) << 24);
        a_l[l][1] = static_cast<uint32_t>(A[mn][kb + 4]) | (static_cast<uint32_t>(A[mn][kb + 5]) << 8) |
                    (static_cast<uint32_t>(A[mn][kb + 6]) << 16) | (static_cast<uint32_t>(A[mn][kb + 7]) << 24);
        b_l[l][0] = static_cast<uint32_t>(B_nk[mn][kb]) | (static_cast<uint32_t>(B_nk[mn][kb + 1]) << 8) |
                    (static_cast<uint32_t>(B_nk[mn][kb + 2]) << 16) | (static_cast<uint32_t>(B_nk[mn][kb + 3]) << 24);
        b_l[l][1] = static_cast<uint32_t>(B_nk[mn][kb + 4]) | (static_cast<uint32_t>(B_nk[mn][kb + 5]) << 8) |
                    (static_cast<uint32_t>(B_nk[mn][kb + 6]) << 16) | (static_cast<uint32_t>(B_nk[mn][kb + 7]) << 24);
    }
    for (int l = 0; l < 32; ++l) {
        int col = l & 15, rb = (l >> 4) * 8;
        for (int i = 0; i < 8; ++i) {
            float acc = 0.0f;
            for (int kh = 0; kh < 2; ++kh) {
                int la = (rb + i) + kh * 16, lb = col + kh * 16;
                for (int kk = 0; kk < 4; ++kk) {
                    acc += fp8_e4m3fn_to_f32((a_l[la][0] >> (kk * 8)) & 0xFFu) * fp8_e4m3fn_to_f32((b_l[lb][0] >> (kk * 8)) & 0xFFu);
                    acc += fp8_e4m3fn_to_f32((a_l[la][1] >> (kk * 8)) & 0xFFu) * fp8_e4m3fn_to_f32((b_l[lb][1] >> (kk * 8)) & 0xFFu);
                }
            }
            C_out[rb + i][col] = acc;
        }
    }
}

}  // namespace hy4_rdna4
