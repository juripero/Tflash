#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#if defined(__gfx1200__) || defined(__gfx1201__)
#include <hip/hip_fp8.h>
#define DSV41_P2_HAS_GFX12_FP8_CVT 1
#else
#define DSV41_P2_HAS_GFX12_FP8_CVT 0
#endif
#define DSV41_P2_HD __host__ __device__ __forceinline__
#else
#define DSV41_P2_HAS_GFX12_FP8_CVT 0
#define DSV41_P2_HD inline
#endif

namespace dsv41_rdna4_p2 {

// Verified vLLM v0.34 DeepSeek-V4.1 sparse MLA constants:
//   head_dim = 512 = 448 NoPE + 64 RoPE
//   packed uint8 fp8_ds_mla row = 448 FP8 NoPE + 128 BF16 RoPE + 7 E8M0 scales + 1 pad = 584 B
constexpr int DSV41_HEAD_DIM = 512;
constexpr int DSV41_NOPE_DIM = 448;
constexpr int DSV41_ROPE_DIM = 64;
constexpr int DSV41_E8M0_GROUPS = 7;          // 448 / 64 = 7
constexpr int DSV41_FP8_DS_SCALE_OFF = 576;   // 448 + 64 * 2
constexpr int DSV41_FP8_DS_ROW_BYTES = 584;   // 576 + 7 + 1 pad
constexpr float DSV41_FP8_E4M3_MAX = 448.0f;

// Inverse RoPE mode enum (auto-probed at runtime against vLLM's rocm_inverse_rope_rows_)
constexpr int INV_ROPE_NONE = 0;
constexpr int INV_ROPE_NEOX = 1;
constexpr int INV_ROPE_INTERLEAVED = 2;

// Supported FP8 / MXFP8 linear weight scale layout modes for RDNA4 dense projections
constexpr int DSV41_FP8_SCALE_BLOCK_128_F32 = 0;     // [cdiv(N,128), cdiv(K,128)] fp32
constexpr int DSV41_FP8_SCALE_MXFP8_32x32_E8M0 = 1;  // [cdiv(N,32),  cdiv(K,32)]  uint8 E8M0
constexpr int DSV41_FP8_SCALE_MXFP8_1x32_E8M0 = 2;   // [N,           cdiv(K,32)]  uint8 E8M0
constexpr int DSV41_FP8_SCALE_PER_CHANNEL_F32 = 3;   // [N]                        fp32
constexpr int DSV41_FP8_SCALE_PER_TENSOR_F32 = 4;    // [1]                        fp32
constexpr int DSV41_FP8_SCALE_BLOCK_128_SPLIT_F32 = 5; // [2*cdiv(N/2,128), cdiv(K,128)] fp32 (TP8 inter=288!)

// ---------------------------------------------------------------------------
// Portable BF16 / FP8 / E8M0 bit conversions + Native gfx12 HW v_cvt_pk_fp8
// ---------------------------------------------------------------------------
DSV41_P2_HD float bf16_bits_to_f32(uint16_t h) {
    uint32_t u = static_cast<uint32_t>(h) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

DSV41_P2_HD uint16_t f32_to_bf16_bits_rne(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(uint32_t));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    uint32_t bias = 0x00007FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + bias) >> 16);
}

// Exact mirror of vLLM's `_decode_e8m0_scales_triton`:
//   enc == 0 -> 2^-127 (0x00400000 = 1 << 22), else (enc << 23)
DSV41_P2_HD float decode_e8m0_scale(uint8_t enc) {
    uint32_t bits = (enc == 0u) ? (1u << 22) : (static_cast<uint32_t>(enc) << 23);
    float f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
}

// Portable software OCP FP8 (E4M3FN: 1 sign, 4 exp bias=7, 3 mantissa, max=448.0, no Inf)
DSV41_P2_HD float fp8_e4m3fn_to_f32_sw(uint8_t v) {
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

DSV41_P2_HD uint8_t f32_to_fp8_e4m3fn_sw(float x) {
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

DSV41_P2_HD float fp8_e4m3fn_to_f32(uint8_t v) {
#if DSV41_P2_HAS_GFX12_FP8_CVT && defined(__HIP_DEVICE_COMPILE__)
    __hip_fp8_e4m3 fp8_val;
    fp8_val.__x = v;
    return static_cast<float>(fp8_val);
#else
    return fp8_e4m3fn_to_f32_sw(v);
#endif
}

DSV41_P2_HD uint8_t f32_to_fp8_e4m3fn(float x) {
#if DSV41_P2_HAS_GFX12_FP8_CVT && defined(__HIP_DEVICE_COMPILE__)
    return __hip_cvt_float_to_fp8(x, __HIP_SATFINITE, __HIP_E4M3);
#else
    return f32_to_fp8_e4m3fn_sw(x);
#endif
}

DSV41_P2_HD void fp8x2_e4m3fn_to_f32x2(uint16_t packed, float& lo, float& hi) {
#if DSV41_P2_HAS_GFX12_FP8_CVT && defined(__HIP_DEVICE_COMPILE__)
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

DSV41_P2_HD uint16_t f32x2_to_fp8x2_e4m3fn(float lo, float hi) {
#if DSV41_P2_HAS_GFX12_FP8_CVT && defined(__HIP_DEVICE_COMPILE__)
    return __hip_cvt_float2_to_fp8x2(make_float2(lo, hi), __HIP_SATFINITE, __HIP_E4M3);
#else
    return static_cast<uint16_t>(f32_to_fp8_e4m3fn_sw(lo)) |
           (static_cast<uint16_t>(f32_to_fp8_e4m3fn_sw(hi)) << 8);
#endif
}

// FNUZ FP8 (E4M3FNUZ: bias=8, 0x80 is NaN, used only on gfx942 if ever tested)
DSV41_P2_HD float fp8_e4m3fnuz_to_f32(uint8_t v) {
    if (v == 0x80u) return NAN;
    const uint8_t sign = v & 0x80u;
    const uint8_t exp = (v >> 3) & 0x0Fu;
    const uint8_t man = v & 0x07u;
    float mag = (exp == 0u)
                    ? (static_cast<float>(man) * (1.0f / 1024.0f))
                    : ((1.0f + static_cast<float>(man) * 0.125f) *
                       std::ldexp(1.0f, static_cast<int>(exp) - 8));
    return sign ? -mag : mag;
}

// Unified scale loader for all 5 FP8 / MXFP8 linear weight scale formats
DSV41_P2_HD float load_fp8_linear_scale_f32(
    const void* scale_ptr,
    int n,
    int k,
    int64_t scale_stride_row,
    int scale_mode,
    int split_half_n = 0
) {
    if (scale_mode == DSV41_FP8_SCALE_BLOCK_128_F32) {
        const int64_t idx = static_cast<int64_t>(n >> 7) * scale_stride_row + (k >> 7);
        return static_cast<const float*>(scale_ptr)[idx];
    } else if (scale_mode == DSV41_FP8_SCALE_BLOCK_128_SPLIT_F32) {
        const int half_blocks = (split_half_n + 127) >> 7;
        const int row_blk = (n < split_half_n) ? (n >> 7) : (half_blocks + ((n - split_half_n) >> 7));
        const int64_t idx = static_cast<int64_t>(row_blk) * scale_stride_row + (k >> 7);
        return static_cast<const float*>(scale_ptr)[idx];
    } else if (scale_mode == DSV41_FP8_SCALE_MXFP8_32x32_E8M0) {
        const int64_t idx = static_cast<int64_t>(n >> 5) * scale_stride_row + (k >> 5);
        return decode_e8m0_scale(static_cast<const uint8_t*>(scale_ptr)[idx]);
    } else if (scale_mode == DSV41_FP8_SCALE_MXFP8_1x32_E8M0) {
        const int64_t idx = static_cast<int64_t>(n) * scale_stride_row + (k >> 5);
        return decode_e8m0_scale(static_cast<const uint8_t*>(scale_ptr)[idx]);
    } else if (scale_mode == DSV41_FP8_SCALE_PER_CHANNEL_F32) {
        return static_cast<const float*>(scale_ptr)[n];
    } else {
        return static_cast<const float*>(scale_ptr)[0];
    }
}

// ---------------------------------------------------------------------------
// Zero-copy 64-bit 3D strided row pointer computation for >4 GB hybrid KV slabs
//   NEVER flattens or clones the KV cache!
// ---------------------------------------------------------------------------
template <typename T>
DSV41_P2_HD const T* kv_3d_token_ptr(
    const T* base,
    int64_t slot,
    int64_t block_size,
    int64_t stride_blk,
    int64_t stride_tok
) {
    const int64_t blk_id = slot / block_size;
    const int64_t blk_off = slot % block_size;
    return base + blk_id * stride_blk + blk_off * stride_tok;
}

template <typename T>
DSV41_P2_HD T* kv_3d_token_ptr_mut(
    T* base,
    int64_t slot,
    int64_t block_size,
    int64_t stride_blk,
    int64_t stride_tok
) {
    const int64_t blk_id = slot / block_size;
    const int64_t blk_off = slot % block_size;
    return base + blk_id * stride_blk + blk_off * stride_tok;
}

// Decode one element `d` in [0..511] from a 584-byte E8M0 fp8_ds_mla token row
DSV41_P2_HD uint16_t decode_fp8_ds_mla_elem_to_bf16(
    const uint8_t* row_u8,
    int d,
    int scale_offset,
    bool is_fnuz
) {
    if (d < DSV41_NOPE_DIM) {
        const float xf = is_fnuz ? fp8_e4m3fnuz_to_f32(row_u8[d]) : fp8_e4m3fn_to_f32(row_u8[d]);
        const float sc = decode_e8m0_scale(row_u8[scale_offset + (d >> 6)]);
        return f32_to_bf16_bits_rne(xf * sc);
    }
    const uint16_t* rope_u16 = reinterpret_cast<const uint16_t*>(row_u8 + DSV41_NOPE_DIM);
    return rope_u16[d - DSV41_NOPE_DIM];
}

// Apply 64-dim Inverse RoPE in-place to a float[64] RoPE tail vector.
DSV41_P2_HD void apply_inv_rope64_f32(
    float rope[DSV41_ROPE_DIM],
    const float* cos_sin_row,
    int inv_rope_mode
) {
    if (inv_rope_mode == INV_ROPE_NEOX) {
        #if defined(__HIPCC__) || defined(__clang__)
        #pragma unroll
        #endif
        for (int i = 0; i < 32; ++i) {
            const float c = cos_sin_row[i];
            const float s = cos_sin_row[32 + i];
            const float x0 = rope[i];
            const float x1 = rope[32 + i];
            rope[i]      = x0 * c + x1 * s;
            rope[32 + i] = x1 * c - x0 * s;
        }
    } else if (inv_rope_mode == INV_ROPE_INTERLEAVED) {
        #if defined(__HIPCC__) || defined(__clang__)
        #pragma unroll
        #endif
        for (int i = 0; i < 32; ++i) {
            const float c = cos_sin_row[i];
            const float s = cos_sin_row[32 + i];
            const float x0 = rope[2 * i];
            const float x1 = rope[2 * i + 1];
            rope[2 * i]     = x0 * c + x1 * s;
            rope[2 * i + 1] = x1 * c - x0 * s;
        }
    }
}

// Host-verifiable reference for indexer K-cache row quantization (128 dims -> 128B FP8 + 4B fp32 scale)
DSV41_P2_HD void quantize_indexer_k128_row_host(
    const float in[128],
    uint8_t* dst_row,
    bool ue8m0_scale
) {
    float amax = 1e-12f;
    for (int i = 0; i < 128; ++i) {
        float ax = std::fabs(in[i]);
        if (ax > amax) amax = ax;
    }
    float scale = amax / DSV41_FP8_E4M3_MAX;
    if (ue8m0_scale) {
        scale = std::exp2(std::ceil(std::log2(scale)));
    }
    const float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
    for (int i = 0; i < 128; ++i) {
        dst_row[i] = f32_to_fp8_e4m3fn(in[i] * inv_scale);
    }
    std::memcpy(dst_row + 128, &scale, sizeof(float));
}


// ---------------------------------------------------------------------------
// Item 2: OCP MXFP4 (E2M1) In-Register LUT + SwiGLU-Clamp + 3D Expert Scales
// ---------------------------------------------------------------------------
// Exact OCP MXFP4 E2M1 (1 sign, 2 exp bias=1, 1 mantissa):
//   0..7 -> {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}, bit 3 = sign
DSV41_P2_HD float fp4_e2m1_to_f32(uint8_t nib) {
    constexpr float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float v = kMag[nib & 0x07u];
    return (nib & 0x08u) ? -v : v;
}

DSV41_P2_HD uint8_t f32_to_fp4_e2m1_host(float x) {
    const uint8_t sign = (x < 0.0f) ? 0x08u : 0x00u;
    const float ax = std::fabs(x);
    constexpr float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    uint8_t best = 0u;
    float best_err = std::fabs(ax - kMag[0]);
    for (uint8_t i = 1u; i < 8u; ++i) {
        float err = std::fabs(ax - kMag[i]);
        if (err < best_err) {
            best_err = err;
            best = i;
        }
    }
    return static_cast<uint8_t>(sign | best);
}

// DeepSeek-V4.1 SwiGLU with optional clamp (`limit = 10.0` in backbone; <= 0 disables clamp)
DSV41_P2_HD float dsv41_swiglu_clamp(float gate, float up, float limit) {
    if (limit > 0.0f) {
#if defined(__HIP_DEVICE_COMPILE__)
        gate = fminf(gate, limit);
        up   = fmaxf(fminf(up, limit), -limit);
#else
        gate = (gate < limit) ? gate : limit;
        up   = (up < limit) ? ((up > -limit) ? up : -limit) : limit;
#endif
    }
#if defined(__HIP_DEVICE_COMPILE__)
    const float sig = 1.0f / (1.0f + expf(-gate));
#else
    const float sig = 1.0f / (1.0f + std::exp(-gate));
#endif
    return gate * sig * up;
}

// 3D expert FP8 scale loader (expert `e`, output row `n`, input col `k`) across all 5 scale modes
DSV41_P2_HD float load_fp8_expert_scale_f32(
    const void* scale_ptr,
    int e,
    int n,
    int k,
    int64_t scale_stride_e,
    int64_t scale_stride_row,
    int scale_mode,
    int split_half_n = 0
) {
    if (scale_mode == DSV41_FP8_SCALE_BLOCK_128_F32) {
        const int64_t idx = static_cast<int64_t>(e) * scale_stride_e
                          + static_cast<int64_t>(n >> 7) * scale_stride_row + (k >> 7);
        return static_cast<const float*>(scale_ptr)[idx];
    } else if (scale_mode == DSV41_FP8_SCALE_BLOCK_128_SPLIT_F32) {
        const int half_blocks = (split_half_n + 127) >> 7;
        const int row_blk = (n < split_half_n) ? (n >> 7) : (half_blocks + ((n - split_half_n) >> 7));
        const int64_t idx = static_cast<int64_t>(e) * scale_stride_e
                          + static_cast<int64_t>(row_blk) * scale_stride_row + (k >> 7);
        return static_cast<const float*>(scale_ptr)[idx];
    } else if (scale_mode == DSV41_FP8_SCALE_MXFP8_32x32_E8M0) {
        const int64_t idx = static_cast<int64_t>(e) * scale_stride_e
                          + static_cast<int64_t>(n >> 5) * scale_stride_row + (k >> 5);
        return decode_e8m0_scale(static_cast<const uint8_t*>(scale_ptr)[idx]);
    } else if (scale_mode == DSV41_FP8_SCALE_MXFP8_1x32_E8M0) {
        const int64_t idx = static_cast<int64_t>(e) * scale_stride_e
                          + static_cast<int64_t>(n) * scale_stride_row + (k >> 5);
        return decode_e8m0_scale(static_cast<const uint8_t*>(scale_ptr)[idx]);
    } else if (scale_mode == DSV41_FP8_SCALE_PER_CHANNEL_F32) {
        const int64_t idx = static_cast<int64_t>(e) * scale_stride_e + static_cast<int64_t>(n);
        return static_cast<const float*>(scale_ptr)[idx];
    } else {
        // Per-expert scalar or single global scalar (`scale_stride_e == 0` for global)
        const int64_t idx = static_cast<int64_t>(e) * scale_stride_e;
        return static_cast<const float*>(scale_ptr)[idx];
    }
}


// Round positive float32 scale UP to nearest representable BF16 so |x / sc| <= 448.0
DSV41_P2_HD uint16_t f32_to_bf16_bits_ceil_pos(float f) {
    if (f <= 0.0f) return 0u;
    uint32_t u;
    std::memcpy(&u, &f, sizeof(uint32_t));
    if ((u & 0xFFFFu) != 0u && ((u & 0x7FFFFFFFu) < 0x7F7F0000u)) {
        u = (u & 0xFFFF0000u) + 0x00010000u;
    }
    return static_cast<uint16_t>(u >> 16);
}


// Exact causal row end for DSpark / MTP speculative decoding (`next_n >= 1`, 1D or 2D `seq_lens`).
// Mirrors `topk512_gfx942.cu:rowEndOf` & `cand_logits.py:137-141`.
DSV41_P2_HD int dsv41_indexer_row_end(
    const int32_t* seq_lens,
    int row,
    int next_n,
    bool seq_lens_is_2d
) {
    const int nn = (next_n > 1) ? next_n : 1;
    const int raw = seq_lens_is_2d
                        ? seq_lens[row]
                        : (seq_lens[row / nn] - nn + (row % nn) + 1);
    return (raw > 0) ? raw : 0;
}


// Bit-exact OCP FP4 E2M1 nibble -> OCP FP8 E4M3FN byte conversion (ZERO rounding error!).
// Every FP4 E2M1 value {0, 0.5, 1, 1.5, 2, 3, 4, 6} x {+1, -1} is exactly representable in E4M3FN.
DSV41_P2_HD uint8_t fp4_e2m1_to_fp8_e4m3fn(uint8_t nibble) {
    static constexpr uint8_t kMagLut[8] = {
        0x00u,  // 0.0
        0x30u,  // 0.5  (exp=6, man=0 -> 2^-1)
        0x38u,  // 1.0  (exp=7, man=0 -> 2^0)
        0x3Cu,  // 1.5  (exp=7, man=4 -> 1.5)
        0x40u,  // 2.0  (exp=8, man=0 -> 2^1)
        0x44u,  // 3.0  (exp=8, man=4 -> 3.0)
        0x48u,  // 4.0  (exp=9, man=0 -> 2^2)
        0x4Cu,  // 6.0  (exp=9, man=4 -> 6.0)
    };
    const uint8_t mag = kMagLut[nibble & 0x07u];
    return (nibble & 0x08u) ? static_cast<uint8_t>(mag | 0x80u) : mag;
}

DSV41_P2_HD uint16_t fp4x2_e2m1_to_fp8x2_e4m3fn(uint8_t packed_byte) {
    const uint16_t lo = static_cast<uint16_t>(fp4_e2m1_to_fp8_e4m3fn(packed_byte & 0x0Fu));
    const uint16_t hi = static_cast<uint16_t>(fp4_e2m1_to_fp8_e4m3fn(packed_byte >> 4));
    return lo | static_cast<uint16_t>(hi << 8);
}

}  // namespace dsv41_rdna4_p2
