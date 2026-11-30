#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#if defined(__gfx1200__) || defined(__gfx1201__)
#include <hip/hip_fp8.h>
#define HY4_HAS_GFX12_FP8_CVT 1
#else
#define HY4_HAS_GFX12_FP8_CVT 0
#endif
#define HY4_RDNA4_HD __host__ __device__ __forceinline__
#else
#define HY4_HAS_GFX12_FP8_CVT 0
#define HY4_RDNA4_HD inline
#endif

namespace hy4_rdna4 {

// Verified vLLM `vllm/models/hy_v4_flash/amd/` ground-truth constants:
//   - Sparse MLA geometry: 512 NoPE (kv_lora_rank) + 64 RoPE = 576 head_dim
//   - Supported FP8 KV cache layouts with learnable attention sinks:
//       * Layout 0 (E8M0 per-64, 648 B/slot):
//           bytes [0   : 512] -> 512 x OCP float8_e4m3fn NoPE (8 groups of 64)
//           bytes [512 : 640] -> 64  x BF16 RoPE (128 bytes)
//           bytes [640 : 648] -> 8   x uint8 E8M0 per-64 scales
//       * Layout 1 (FP32 per-128, 656 B/slot — vLLM standard fp8_ds_mla for 512+64):
//           bytes [0   : 512] -> 512 x OCP float8_e4m3fn NoPE (4 tiles of 128)
//           bytes [512 : 528] -> 4   x float32 per-128 scales (16 bytes)
//           bytes [528 : 656] -> 64  x BF16 RoPE (128 bytes)
constexpr int HY4_MLA_NOPE_DIM = 512;
constexpr int HY4_MLA_ROPE_DIM = 64;
constexpr int HY4_MLA_HEAD_DIM = 576;
constexpr int HY4_INDEX_DIM = 128;
constexpr float HY4_FP8_E4M3_MAX = 448.0f;
constexpr float HY4_FP8_E5M2_MAX = 57344.0f;

constexpr int HY4_FP8_KV_LAYOUT_E8M0_648 = 0;
constexpr int HY4_FP8_KV_LAYOUT_FP32_656 = 1;
constexpr int HY4_FP8_KV_E8M0_BYTES = 648;
constexpr int HY4_FP8_KV_FP32_BYTES = 656;

// FP8 weight scale layout modes for LatentMoE & Skinny-GEMV
constexpr int FP8_SCALE_PER_TENSOR = 0;        // scalar [1] fp32
constexpr int FP8_SCALE_PER_CHANNEL = 1;       // [N] fp32 (or [E, N])
constexpr int FP8_SCALE_BLOCK_128x128 = 2;     // [cdiv(N,128), cdiv(K,128)] fp32
constexpr int FP8_SCALE_E8M0_BLOCK_128 = 3;    // [cdiv(N,128), cdiv(K,128)] uint8 E8M0

// Persistent RDNA4 (Radeon AI PRO R9700 / gfx1201) MonoKernel parameters
constexpr int HY4_PERSISTENT_CTAS = 64;
constexpr int HY4_MONO_THREADS = 256;

// ---------------------------------------------------------------------------
// Portable BF16 / E8M0 / OCP FP8 (E4M3FN) Conversions + Native gfx12 HW v_cvt
// ---------------------------------------------------------------------------
HY4_RDNA4_HD float bf16_to_f32(uint16_t h) {
    uint32_t u = static_cast<uint32_t>(h) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

HY4_RDNA4_HD uint16_t f32_to_bf16_rne(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(uint32_t));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    uint32_t bias = 0x00007FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + bias) >> 16);
}

// Exact mirror of vLLM's `_decode_e8m0_scales_triton`: enc==0 -> 2^-127, else (enc << 23)
HY4_RDNA4_HD float decode_e8m0_scale(uint8_t enc) {
    uint32_t bits = (enc == 0u) ? (1u << 22) : (static_cast<uint32_t>(enc) << 23);
    float f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
}

// Portable bit-exact software OCP FP8 E4M3FN (used on CPU host & non-gfx12 fallback)
HY4_RDNA4_HD float fp8_e4m3fn_to_f32_sw(uint8_t v) {
    const uint8_t sign = v & 0x80u;
    const uint8_t exp = (v >> 3) & 0x0Fu;
    const uint8_t man = v & 0x07u;
    if (exp == 0x0Fu && man == 0x07u) return NAN;
    float mag = (exp == 0u)
                    ? (static_cast<float>(man) * (1.0f / 512.0f))
                    : ((1.0f + static_cast<float>(man) * 0.125f) *
                       std::ldexp(1.0f, static_cast<int>(exp) - 7));
    return sign ? -mag : mag;
}

HY4_RDNA4_HD uint8_t f32_to_fp8_e4m3fn_sw(float x) {
    if (std::isnan(x)) return 0x7Fu;
    const uint8_t sign = (x < 0.0f) ? 0x80u : 0x00u;
    float ax = (x < 0.0f) ? -x : x;
    if (ax >= 448.0f) return static_cast<uint8_t>(sign | 0x7Eu);
    if (ax < 1.953125e-3f) {
        int q = static_cast<int>(std::nearbyintf(ax * 512.0f));
        if (q <= 0) return sign;
        if (q >= 8) return static_cast<uint8_t>(sign | 0x08u);
        return static_cast<uint8_t>(sign | static_cast<uint8_t>(q));
    }
    uint32_t bits;
    std::memcpy(&bits, &ax, sizeof(uint32_t));
    int exp_unbiased = static_cast<int>((bits >> 23) & 0xFFu) - 127;
    uint32_t mant23 = bits & 0x7FFFFFu;
    if (exp_unbiased < -6) {
        int q = static_cast<int>(std::nearbyintf(ax * 512.0f));
        if (q >= 8) return static_cast<uint8_t>(sign | 0x08u);
        return static_cast<uint8_t>(sign | static_cast<uint8_t>(q));
    }
    int e4 = exp_unbiased + 7;
    uint32_t top3 = mant23 >> 20;
    uint32_t rem = mant23 & 0xFFFFFu;
    if (rem > 0x80000u || (rem == 0x80000u && (top3 & 1u))) {
        top3 += 1u;
        if (top3 == 8u) { top3 = 0u; e4 += 1; }
    }
    if (e4 > 15 || (e4 == 15 && top3 == 7u)) return static_cast<uint8_t>(sign | 0x7Eu);
    return static_cast<uint8_t>(sign | (static_cast<uint8_t>(e4) << 3) | static_cast<uint8_t>(top3));
}

// Fast OCP FP8 E4M3FN scalar & packed-x2 converters:
// On RDNA4 (gfx1200/gfx1201) HIP device code, lowers directly to hardware
// `v_cvt_pk_fp8_f32` and `v_cvt_pk_f32_fp8` instructions via `<hip/hip_fp8.h>`!
HY4_RDNA4_HD float fp8_e4m3fn_to_f32(uint8_t v) {
#if HY4_HAS_GFX12_FP8_CVT && defined(__HIP_DEVICE_COMPILE__)
    __hip_fp8_e4m3 fp8_val;
    fp8_val.__x = v;
    return static_cast<float>(fp8_val);
#else
    return fp8_e4m3fn_to_f32_sw(v);
#endif
}

HY4_RDNA4_HD uint8_t f32_to_fp8_e4m3fn(float x) {
#if HY4_HAS_GFX12_FP8_CVT && defined(__HIP_DEVICE_COMPILE__)
    return __hip_cvt_float_to_fp8(x, __HIP_SATFINITE, __HIP_E4M3);
#else
    return f32_to_fp8_e4m3fn_sw(x);
#endif
}

HY4_RDNA4_HD void fp8x2_e4m3fn_to_f32x2(uint16_t packed, float& lo, float& hi) {
#if HY4_HAS_GFX12_FP8_CVT && defined(__HIP_DEVICE_COMPILE__)
    __hip_fp8x2_e4m3 p;
    p.__x = packed;
    float2 f2 = static_cast<float2>(p);
    lo = f2.x;
    hi = f2.y;
#else
    lo = fp8_e4m3fn_to_f32_sw(static_cast<uint8_t>(packed & 0xFFu));
    hi = fp8_e4m3fn_to_f32_sw(static_cast<uint8_t>(packed >> 8));
#endif
}

HY4_RDNA4_HD uint16_t f32x2_to_fp8x2_e4m3fn(float lo, float hi) {
#if HY4_HAS_GFX12_FP8_CVT && defined(__HIP_DEVICE_COMPILE__)
    float2 f2 = make_float2(lo, hi);
    return __hip_cvt_float2_to_fp8x2(f2, __HIP_SATFINITE, __HIP_E4M3);
#else
    return static_cast<uint16_t>(f32_to_fp8_e4m3fn_sw(lo)) |
           (static_cast<uint16_t>(f32_to_fp8_e4m3fn_sw(hi)) << 8);
#endif
}


// Software OCP FP8 E5M2 (BF8: 1 sign, 5 exp bias=15, 2 mantissa — full FP16 exponent range!)
HY4_RDNA4_HD float fp8_e5m2_to_f32_sw(uint8_t v) {
    const uint8_t sign = v & 0x80u;
    const uint8_t exp = (v >> 2) & 0x1Fu;
    const uint8_t man = v & 0x03u;
    if (exp == 0x1Fu) return (man == 0u) ? (sign ? -INFINITY : INFINITY) : NAN;
    float mag = (exp == 0u)
                    ? (static_cast<float>(man) * (1.0f / 65536.0f))
                    : ((1.0f + static_cast<float>(man) * 0.25f) *
                       std::ldexp(1.0f, static_cast<int>(exp) - 15));
    return sign ? -mag : mag;
}

HY4_RDNA4_HD uint8_t f32_to_fp8_e5m2_sw(float x) {
    if (std::isnan(x)) return 0x7Fu;
    const uint8_t sign = (x < 0.0f) ? 0x80u : 0x00u;
    float ax = (x < 0.0f) ? -x : x;
    if (ax >= 57344.0f) return static_cast<uint8_t>(sign | 0x7Bu);
    if (ax < 1.5258789e-5f) {
        int q = static_cast<int>(std::nearbyintf(ax * 65536.0f));
        if (q <= 0) return sign;
        if (q >= 4) return static_cast<uint8_t>(sign | 0x04u);
        return static_cast<uint8_t>(sign | static_cast<uint8_t>(q));
    }
    uint32_t bits;
    std::memcpy(&bits, &ax, sizeof(uint32_t));
    int exp_unbiased = static_cast<int>((bits >> 23) & 0xFFu) - 127;
    uint32_t mant23 = bits & 0x7FFFFFu;
    if (exp_unbiased < -14) {
        int q = static_cast<int>(std::nearbyintf(ax * 65536.0f));
        if (q >= 4) return static_cast<uint8_t>(sign | 0x04u);
        return static_cast<uint8_t>(sign | static_cast<uint8_t>(q));
    }
    int e5 = exp_unbiased + 15;
    uint32_t top2 = mant23 >> 21;
    uint32_t rem = mant23 & 0x1FFFFFu;
    if (rem > 0x100000u || (rem == 0x100000u && (top2 & 1u))) {
        top2 += 1u;
        if (top2 == 4u) { top2 = 0u; e5 += 1; }
    }
    if (e5 >= 31) return static_cast<uint8_t>(sign | 0x7Bu);
    return static_cast<uint8_t>(sign | (static_cast<uint8_t>(e5) << 2) | static_cast<uint8_t>(top2));
}

HY4_RDNA4_HD uint16_t f32x2_to_fp8x2_e5m2(float lo, float hi) {
#if HY4_HAS_GFX12_FP8_CVT && defined(__HIP_DEVICE_COMPILE__)
    return __hip_cvt_float2_to_fp8x2(make_float2(lo, hi), __HIP_SATFINITE, __HIP_E5M2);
#else
    return static_cast<uint16_t>(f32_to_fp8_e5m2_sw(lo)) |
           (static_cast<uint16_t>(f32_to_fp8_e5m2_sw(hi)) << 8);
#endif
}

// Order-preserving full 32-bit IEEE-754 float -> uint32 radix key
HY4_RDNA4_HD uint32_t f32_to_ordered_u32(float x) {
    if (!std::isfinite(x)) return 0u;
    if (x == 0.0f) x = 0.0f;
    uint32_t u;
    std::memcpy(&u, &x, sizeof(uint32_t));
    uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

// ---------------------------------------------------------------------------
// Zero-copy 64-bit 3D/2D strided KV & IndexPool address helpers
// ---------------------------------------------------------------------------
template <typename T>
HY4_RDNA4_HD const T* kv_3d_token_ptr(
    const T* base,
    int64_t slot,
    int64_t block_size,
    int64_t stride_blk,
    int64_t stride_tok
) {
    if (block_size <= 1) {
        return base + slot * stride_blk;
    }
    const int64_t blk_id = slot / block_size;
    const int64_t blk_off = slot % block_size;
    return base + blk_id * stride_blk + blk_off * stride_tok;
}

HY4_RDNA4_HD const uint8_t* indexpool_quant_ptr(
    const uint8_t* cache_base,
    int64_t phys_page,
    int64_t row_in_page,
    int64_t page_stride_bytes
) {
    return cache_base + phys_page * page_stride_bytes + row_in_page * HY4_INDEX_DIM;
}

HY4_RDNA4_HD float indexpool_load_scale(
    const uint8_t* cache_base,
    int64_t phys_page,
    int64_t row_in_page,
    int64_t page_size,
    int64_t page_stride_bytes
) {
    const uint8_t* sp =
        cache_base + phys_page * page_stride_bytes + page_size * HY4_INDEX_DIM + row_in_page * 4;
    float sc;
    std::memcpy(&sc, sp, sizeof(float));
    return sc;
}

// Decode element `d` in [0..575] from a 648B (E8M0 per-64) or 656B (FP32 per-128) FP8 KV row
HY4_RDNA4_HD float decode_hy4_fp8_kv_elem_f32(
    const uint8_t* row_u8,
    int d,
    int kv_layout
) {
    if (d < HY4_MLA_NOPE_DIM) {
        const float xf = fp8_e4m3fn_to_f32(row_u8[d]);
        if (kv_layout == HY4_FP8_KV_LAYOUT_E8M0_648) {
            return xf * decode_e8m0_scale(row_u8[640 + (d >> 6)]);
        } else {
            float sc;
            std::memcpy(&sc, row_u8 + 512 + (d >> 7) * 4, sizeof(float));
            return xf * sc;
        }
    }
    const int rope_byte_off = (kv_layout == HY4_FP8_KV_LAYOUT_E8M0_648) ? 512 : 528;
    const uint16_t* rope_u16 = reinterpret_cast<const uint16_t*>(row_u8 + rope_byte_off);
    return bf16_to_f32(rope_u16[d - HY4_MLA_NOPE_DIM]);
}

// Load FP8 weight scale for (row=n, col=k) across all 4 supported checkpoint scale formats
HY4_RDNA4_HD float load_fp8_weight_scale(
    const void* scale_ptr,
    int n,
    int k,
    int n_blocks_stride,  // cdiv(K, 128) for 2D block scales
    int scale_mode
) {
    if (scale_mode == FP8_SCALE_PER_TENSOR) {
        return static_cast<const float*>(scale_ptr)[0];
    } else if (scale_mode == FP8_SCALE_PER_CHANNEL) {
        return static_cast<const float*>(scale_ptr)[n];
    } else if (scale_mode == FP8_SCALE_BLOCK_128x128) {
        const int64_t idx = static_cast<int64_t>(n >> 7) * n_blocks_stride + (k >> 7);
        return static_cast<const float*>(scale_ptr)[idx];
    } else {
        const int64_t idx = static_cast<int64_t>(n >> 7) * n_blocks_stride + (k >> 7);
        return decode_e8m0_scale(static_cast<const uint8_t*>(scale_ptr)[idx]);
    }
}

// ---------------------------------------------------------------------------
// Exact Host C++17 Emulators (for strict -Wall -Wextra -Werror verification)
// ---------------------------------------------------------------------------
inline void host_fwht128_quantize_row(const float in[128], uint8_t out_q[128], float& out_scale) {
    float x[128];
    for (int i = 0; i < 128; ++i) x[i] = in[i];
    for (int stride = 1; stride < 128; stride <<= 1) {
        for (int base = 0; base < 128; base += (stride << 1)) {
            for (int j = 0; j < stride; ++j) {
                float a = x[base + j], b = x[base + j + stride];
                x[base + j]          = a + b;
                x[base + j + stride] = a - b;
            }
        }
    }
    const float inv_sqrt128 = 1.0f / std::sqrt(128.0f);
    float amax = 1e-4f;
    for (int i = 0; i < 128; ++i) {
        x[i] *= inv_sqrt128;
        amax = std::max(amax, std::fabs(x[i]));
    }
    float scale = std::exp2(std::ceil(std::log2(amax / HY4_FP8_E4M3_MAX)));
    out_scale = scale;
    const float inv_scale = 1.0f / scale;
    for (int i = 0; i < 128; ++i) {
        float v = std::max(-HY4_FP8_E4M3_MAX, std::min(HY4_FP8_E4M3_MAX, x[i] * inv_scale));
        out_q[i] = f32_to_fp8_e4m3fn(v);
    }
}

inline void host_select_and_expand_groups_row(
    const float* logits, int width, int upper, int group_budget,
    int logical_pos, int ratio, bool active, int32_t* out_row
) {
    const int out_width = (group_budget + 1) * ratio;
    const bool live = active && (logical_pos >= 0);
    if (!live) {
        for (int j = 0; j < out_width; ++j) out_row[j] = -1;
        return;
    }
    const int valid_cols = std::min(std::max(upper, 0), width);
    std::vector<int32_t> selected;
    if (valid_cols > 0 && group_budget > 0) {
        int count = std::min(group_budget, valid_cols);
        std::vector<std::pair<uint32_t, int32_t>> fin;
        fin.reserve(valid_cols);
        for (int c = 0; c < valid_cols; ++c) {
            if (std::isfinite(logits[c])) fin.emplace_back(f32_to_ordered_u32(logits[c]), c);
        }
        int take = std::min(count, static_cast<int>(fin.size()));
        if (take > 0) {
            std::nth_element(
                fin.begin(), fin.begin() + take, fin.end(),
                [](const auto& a, const auto& b) {
                    return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                }
            );
            selected.reserve(take);
            for (int i = 0; i < take; ++i) selected.push_back(fin[i].second);
            std::sort(selected.begin(), selected.end());
        }
    }
    int w = 0;
    for (int32_t g : selected)
        for (int o = 0; o < ratio; ++o) out_row[w++] = g * ratio + o;
    const int tail_group = logical_pos / ratio;
    for (int o = 0; o < ratio; ++o) {
        int tok = tail_group * ratio + o;
        if (tok <= logical_pos) out_row[w++] = tok;
    }
    while (w < out_width) out_row[w++] = -1;
}

}  // namespace hy4_rdna4
