// Item 1: Zero-Copy 3D Strided Wave32 FP8 Indexer K-Cache Quantize & Insert for RDNA4 (gfx1200/gfx1201)
//
// Enables `RDNA4SparseAttnIndexer` to handle `skip_k_cache_insert=False` decode layers natively
// on gfx12 without falling through to `rocm_aiter_sparse_attn_indexer` / `fp8_paged_mqa_logits_torch`.
//
// Layout written (exact match to `dsv41_indexer_wmma_gfx12.hip` & vLLM FP8 indexer cache):
//   - bytes [0   : 128] -> 128 x OCP FP8 E4M3FN values
//   - bytes [128 : 132] -> 1 x float32 scale (exact `amax / 448.0f`, or `ue8m0` pow2 when requested)
//
// Wave32 geometry: 1 Wave32 (32 threads) per token, 4 elements/lane -> 0 LDS, zero host syncs!

#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include "dsv41_e8m0_3d_loader.cuh"

namespace dsv41_rdna4_p2 {

__device__ __forceinline__ float dsv41_wave32_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor(v, off, 32));
    }
    return v;
}

template <bool INPUT_IS_F32, bool UE8M0_SCALE>
__global__ void __launch_bounds__(128, 4)
dsv41_indexer_k_quant_and_cache_w32_kernel(
    const void* __restrict__ k_in,          // [num_tokens, 128] bf16 (uint16_t) or fp32
    uint8_t* __restrict__ k_cache_u8,       // 3D strided [num_blocks, block_size, row_bytes]
    const int64_t* __restrict__ slot_map,   // [num_tokens] physical token slots (<0 skipped)
    int num_tokens,
    int64_t k_stride_tok_in,
    int64_t k_num_slots,
    int64_t k_block_size,
    int64_t k_stride_blk,
    int64_t k_stride_tok
) {
    const int wave_in_blk = threadIdx.x >> 5;  // 0..3 (4 tokens per CTA)
    const int lane = threadIdx.x & 31;         // 0..31 -> 4 elements per lane = 128 dims
    const int tok = blockIdx.x * 4 + wave_in_blk;
    if (tok >= num_tokens) return;

    const int64_t slot = slot_map[tok];
    if (slot < 0 || slot >= k_num_slots) return;

    const int d0 = lane * 4;
    float v[4];
    if constexpr (INPUT_IS_F32) {
        const float* src = static_cast<const float*>(k_in) + static_cast<int64_t>(tok) * k_stride_tok_in + d0;
        v[0] = src[0];
        v[1] = src[1];
        v[2] = src[2];
        v[3] = src[3];
    } else {
        const uint16_t* src = static_cast<const uint16_t*>(k_in) + static_cast<int64_t>(tok) * k_stride_tok_in + d0;
        v[0] = bf16_bits_to_f32(src[0]);
        v[1] = bf16_bits_to_f32(src[1]);
        v[2] = bf16_bits_to_f32(src[2]);
        v[3] = bf16_bits_to_f32(src[3]);
    }

    float local_amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    float amax = fmaxf(dsv41_wave32_max(local_amax), 1e-12f);
    float scale = amax / DSV41_FP8_E4M3_MAX;
    if constexpr (UE8M0_SCALE) {
        scale = exp2f(ceilf(log2f(scale)));
    }
    const float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;

    uint16_t p01 = f32x2_to_fp8x2_e4m3fn(v[0] * inv_scale, v[1] * inv_scale);
    uint16_t p23 = f32x2_to_fp8x2_e4m3fn(v[2] * inv_scale, v[3] * inv_scale);
    uint32_t packed4 = static_cast<uint32_t>(p01) | (static_cast<uint32_t>(p23) << 16);

    uint8_t* dst_row = kv_3d_token_ptr_mut(k_cache_u8, slot, k_block_size, k_stride_blk, k_stride_tok);
    std::memcpy(dst_row + d0, &packed4, sizeof(uint32_t));
    if (lane == 0) {
        std::memcpy(dst_row + 128, &scale, sizeof(float));
    }
}

void launch_dsv41_indexer_k_quant_and_cache_w32(
    const void* k_in,
    uint8_t* k_cache_u8,
    const int64_t* slot_map,
    int num_tokens,
    int64_t k_stride_tok_in,
    int64_t k_num_blocks,
    int64_t k_block_size,
    int64_t k_stride_blk,
    int64_t k_stride_tok,
    bool input_is_f32,
    bool ue8m0_scale,
    hipStream_t stream
) {
    if (num_tokens <= 0) return;
    const int64_t k_num_slots = k_num_blocks * k_block_size;
    const dim3 grid((num_tokens + 3) / 4);
    const dim3 block(128);
    if (input_is_f32) {
        if (ue8m0_scale) {
            hipLaunchKernelGGL((dsv41_indexer_k_quant_and_cache_w32_kernel<true, true>), grid, block, 0, stream,
                               k_in, k_cache_u8, slot_map, num_tokens, k_stride_tok_in,
                               k_num_slots, k_block_size, k_stride_blk, k_stride_tok);
        } else {
            hipLaunchKernelGGL((dsv41_indexer_k_quant_and_cache_w32_kernel<true, false>), grid, block, 0, stream,
                               k_in, k_cache_u8, slot_map, num_tokens, k_stride_tok_in,
                               k_num_slots, k_block_size, k_stride_blk, k_stride_tok);
        }
    } else {
        if (ue8m0_scale) {
            hipLaunchKernelGGL((dsv41_indexer_k_quant_and_cache_w32_kernel<false, true>), grid, block, 0, stream,
                               k_in, k_cache_u8, slot_map, num_tokens, k_stride_tok_in,
                               k_num_slots, k_block_size, k_stride_blk, k_stride_tok);
        } else {
            hipLaunchKernelGGL((dsv41_indexer_k_quant_and_cache_w32_kernel<false, false>), grid, block, 0, stream,
                               k_in, k_cache_u8, slot_map, num_tokens, k_stride_tok_in,
                               k_num_slots, k_block_size, k_stride_blk, k_stride_tok);
        }
    }
}

}  // namespace dsv41_rdna4_p2
