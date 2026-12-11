// Design A (Option 1 + Option 4): Persistent 64-CTA 1-Shot IPC All-Reduce & Fused Epilogues
// for 8x AMD Radeon AI PRO R9700 (gfx1201, full 8x8 P2P).
//
// Zero-deadlock guarantee:
//   - Grid is strictly fixed at 64 CTAs (1 resident CTA per CU on R9700).
//   - CTA `b` synchronizes ONLY with CTA `b` across ranks `0..tp_size-1` via 4-slot ring
//     buffers in `hipDeviceMallocUncached` peer memory + device-resident per-CTA epoch counter
//     (100% HIP-graph capture safe!).
//   - All PCIe posted writes are flushed with `__threadfence_system()` before `__ATOMIC_RELEASE`
//     at `__HIP_MEMORY_SCOPE_SYSTEM` and polled with `__ATOMIC_ACQUIRE` at `__HIP_MEMORY_SCOPE_SYSTEM`.
//   - Coalesced 16-byte (`uint4`, 8 BF16) PCIe pushes are overlapped across tiles while computing
//     subsequent tiles, and final reduction sums peers in deterministic rank order `0..tp_size-1`
//     in FP32 -> BF16 (bit-identical across all 8 GPUs!).

#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include "dsv41_e8m0_3d_loader.cuh"
#include "dsv41_ipc_ar_common.cuh"

namespace dsv41_rdna4_p2 {

__device__ __forceinline__ float dsv41_ipc_wave32_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor(v, off, 32);
    }
    return v;
}

__device__ __forceinline__ uint32_t dsv41_ipc_next_epoch(uint32_t* cta_epochs, int tid) {
    __shared__ uint32_t s_ep;
    if (tid == 0) {
        uint32_t ep = cta_epochs[blockIdx.x] + 1u;
        cta_epochs[blockIdx.x] = ep;
        s_ep = ep;
    }
    __syncthreads();
    return s_ep;
}

__device__ __forceinline__ void dsv41_ipc_signal_and_wait(
    uint8_t* const peer_bases[DSV41_AR_MAX_RANKS],
    int rank,
    int tp_size,
    int64_t flag_offset_bytes,
    int slot,
    uint32_t ep,
    int tid
) {
    // Flush every wave's PCIe posted writes to system scope before wave 0 signals peers.
    __threadfence_system();
    __syncthreads();

    if (tid < tp_size) {
        uint32_t* dst_flag = ipc_ar_flag_ptr(peer_bases[tid], flag_offset_bytes, slot, blockIdx.x, rank);
        __hip_atomic_store(dst_flag, ep, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
    if (tid < tp_size) {
        uint32_t* my_flag = ipc_ar_flag_ptr(peer_bases[rank], flag_offset_bytes, slot, blockIdx.x, tid);
        while (static_cast<int32_t>(
                   __hip_atomic_load(my_flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) - ep) < 0) {
            // Spin-wait at SYSTEM scope until peer `tid` has written CTA `blockIdx.x` for epoch `ep`.
        }
    }
    __syncthreads();
}

// Coalesced deterministic rank-order FP32 -> BF16 reduction over all 8-element tiles owned by CTA `b`
__device__ __forceinline__ void dsv41_ipc_reduce_cta_tiles(
    uint8_t* local_base,
    const uint16_t* __restrict__ bias_bf16,
    uint16_t* __restrict__ out_bf16,
    int M,
    int N,
    int64_t out_stride_m,
    int tp_size,
    int64_t slot_elems,
    int slot,
    int tid
) {
    const int total_tiles = (N + 7) >> 3;
    const int cta = blockIdx.x;
    const int num_my_tiles = (cta < total_tiles) ? (((total_tiles - 1 - cta) / DSV41_AR_CTAS) + 1) : 0;
    const int total_pairs = num_my_tiles * M * 4;  // 4 bf16x2 pairs per 8-element tile

    for (int idx = tid; idx < total_pairs; idx += DSV41_AR_THREADS) {
        const int pj = idx & 3;
        const int tm = idx >> 2;
        const int m = tm % M;
        const int it = tm / M;
        const int tile_idx = it * DSV41_AR_CTAS + cta;
        const int h0 = tile_idx * 8 + pj * 2;
        if (h0 >= N) continue;

        const int64_t elem_off = static_cast<int64_t>(m) * N + h0;
        if (h0 + 1 < N) {
            float acc0 = 0.0f;
            float acc1 = 0.0f;
            for (int p = 0; p < tp_size; ++p) {
                const uint16_t* src = ipc_ar_data_ptr(local_base, slot, p, tp_size, slot_elems) + elem_off;
                uint32_t pair_bits;
                std::memcpy(&pair_bits, src, sizeof(uint32_t));
                acc0 += bf16_bits_to_f32(static_cast<uint16_t>(pair_bits & 0xFFFFu));
                acc1 += bf16_bits_to_f32(static_cast<uint16_t>(pair_bits >> 16));
            }
            if (bias_bf16 != nullptr) {
                acc0 += bf16_bits_to_f32(bias_bf16[h0]);
                acc1 += bf16_bits_to_f32(bias_bf16[h0 + 1]);
            }
            uint32_t out_pair = static_cast<uint32_t>(f32_to_bf16_bits_rne(acc0))
                              | (static_cast<uint32_t>(f32_to_bf16_bits_rne(acc1)) << 16);
            std::memcpy(out_bf16 + static_cast<int64_t>(m) * out_stride_m + h0, &out_pair, sizeof(uint32_t));
        } else {
            float acc0 = 0.0f;
            for (int p = 0; p < tp_size; ++p) {
                const uint16_t* src = ipc_ar_data_ptr(local_base, slot, p, tp_size, slot_elems) + elem_off;
                acc0 += bf16_bits_to_f32(src[0]);
            }
            if (bias_bf16 != nullptr) {
                acc0 += bf16_bits_to_f32(bias_bf16[h0]);
            }
            out_bf16[static_cast<int64_t>(m) * out_stride_m + h0] = f32_to_bf16_bits_rne(acc0);
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 1: Standalone Persistent 64-CTA 1-Shot IPC All-Reduce (BF16 [M, N])
//   Safe for in-place (`out_bf16 == in_bf16`) and arbitrary `M * N <= slot_elems`.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 1)
dsv41_ipc_allreduce_bf16_w32_kernel(
    const uint16_t* __restrict__ in_bf16,
    uint16_t* __restrict__ out_bf16,
    const int64_t* __restrict__ peer_ptrs,
    uint32_t* __restrict__ cta_epochs,
    int M,
    int N,
    int64_t in_stride_m,
    int64_t out_stride_m,
    int rank,
    int tp_size,
    int64_t slot_elems,
    int64_t flag_offset_bytes
) {
    const int tid = threadIdx.x;
    uint8_t* peer_bases[DSV41_AR_MAX_RANKS];
    #pragma unroll
    for (int p = 0; p < DSV41_AR_MAX_RANKS; ++p) {
        peer_bases[p] = (p < tp_size) ? reinterpret_cast<uint8_t*>(peer_ptrs[p]) : nullptr;
    }

    const uint32_t ep = dsv41_ipc_next_epoch(cta_epochs, tid);
    const int slot = static_cast<int>(ep & (DSV41_AR_SLOTS - 1));

    const int total_tiles = (N + 7) >> 3;
    const int cta = blockIdx.x;
    const int num_my_tiles = (cta < total_tiles) ? (((total_tiles - 1 - cta) / DSV41_AR_CTAS) + 1) : 0;

    // Coalesced 16-byte pushes across (tile, m, peer)
    const int total_pushes = num_my_tiles * M * tp_size;
    for (int idx = tid; idx < total_pushes; idx += DSV41_AR_THREADS) {
        const int p = (rank + (idx % tp_size)) % tp_size;
        const int tm = idx / tp_size;
        const int m = tm % M;
        const int it = tm / M;
        const int h0 = (it * DSV41_AR_CTAS + cta) * 8;
        const uint16_t* src = in_bf16 + static_cast<int64_t>(m) * in_stride_m + h0;
        uint16_t* dst = ipc_ar_data_ptr(peer_bases[p], slot, rank, tp_size, slot_elems)
                      + static_cast<int64_t>(m) * N + h0;
        if (h0 + 8 <= N) {
            uint4 v16;
            std::memcpy(&v16, src, sizeof(uint4));
            std::memcpy(dst, &v16, sizeof(uint4));
        } else {
            for (int j = 0; j < 8 && (h0 + j) < N; ++j) {
                dst[j] = src[j];
            }
        }
    }

    dsv41_ipc_signal_and_wait(peer_bases, rank, tp_size, flag_offset_bytes, slot, ep, tid);
    dsv41_ipc_reduce_cta_tiles(
        peer_bases[rank], nullptr, out_bf16, M, N, out_stride_m, tp_size, slot_elems, slot, tid
    );
}

// ---------------------------------------------------------------------------
// Kernel 2: Persistent 64-CTA Fused wo_b FP8/MXFP8 GEMV + 1-Shot IPC All-Reduce
//   Grid:  64 CTAs x 256 threads (100% CU-resident on R9700 -> deadlock-free!)
//   LDS:   s_X[MAX_M][128] (0.5..8 KB) + s_tile[MAX_M][8] (16..256 B) <= 8.5 KB
//   Overlaps 16-byte PCIe pushes of completed 8-row tiles with compute of later tiles!
// ---------------------------------------------------------------------------
template <int MAX_M>
__global__ void __launch_bounds__(256, 1)
dsv41_fp8_gemv_ipc_allreduce_w32_kernel(
    const uint16_t* __restrict__ x_bf16,      // [M, K]
    const uint8_t* __restrict__ w_fp8,        // [N, K] row-major OCP FP8 E4M3FN
    const void* __restrict__ w_scale,         // fp32 or uint8 E8M0 (all 5 modes)
    const uint16_t* __restrict__ bias_bf16,   // [N] or nullptr (applied ONCE post-AR!)
    uint16_t* __restrict__ out_bf16,          // [M, N]
    const int64_t* __restrict__ peer_ptrs,
    uint32_t* __restrict__ cta_epochs,
    int M,
    int N,
    int K,
    int64_t x_stride_m,
    int64_t w_stride_n,
    int64_t scale_stride_row,
    int64_t out_stride_m,
    int scale_mode,
    int rank,
    int tp_size,
    int64_t slot_elems,
    int64_t flag_offset_bytes
) {
    constexpr int K_TILE = 128;
    const int tid = threadIdx.x;
    const int wave_id = tid >> 5;  // 0..7
    const int lane = tid & 31;     // 0..31 -> 4 K elements/lane
    const int k_lane_off = lane * 4;

    uint8_t* peer_bases[DSV41_AR_MAX_RANKS];
    #pragma unroll
    for (int p = 0; p < DSV41_AR_MAX_RANKS; ++p) {
        peer_bases[p] = (p < tp_size) ? reinterpret_cast<uint8_t*>(peer_ptrs[p]) : nullptr;
    }

    const uint32_t ep = dsv41_ipc_next_epoch(cta_epochs, tid);
    const int slot = static_cast<int>(ep & (DSV41_AR_SLOTS - 1));

    __shared__ float    s_X[MAX_M][K_TILE];
    __shared__ uint16_t s_tile[MAX_M][8];

    const int total_tiles = (N + 7) >> 3;
    const int total_x_tile = M * K_TILE;
    const int total_pushes = M * tp_size;

    for (int tile_idx = blockIdx.x; tile_idx < total_tiles; tile_idx += DSV41_AR_CTAS) {
        const int tile_base = tile_idx * 8;
        const int row_n = tile_base + wave_id;
        const bool valid_n = (row_n < N);
        const uint8_t* w_row = valid_n ? (w_fp8 + static_cast<int64_t>(row_n) * w_stride_n) : nullptr;

        float acc[MAX_M];
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

        for (int k_base = 0; k_base < K; k_base += K_TILE) {
            for (int idx = tid; idx < total_x_tile; idx += DSV41_AR_THREADS) {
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
                    fp8x2_e4m3fn_to_f32x2(static_cast<uint16_t>(packed4 >> 16),     w2, w3);
                    const float sc = load_fp8_linear_scale_f32(w_scale, row_n, gk, scale_stride_row, scale_mode, N >> 1);
                    w0 *= sc; w1 *= sc; w2 *= sc; w3 *= sc;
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

        // Reduce within each Wave32 and stage into s_tile[m][0..7]
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                float sum = valid_n ? dsv41_ipc_wave32_sum(acc[m]) : 0.0f;
                if (lane == 0) {
                    s_tile[m][wave_id] = valid_n ? f32_to_bf16_bits_rne(sum) : 0u;
                }
            }
        }
        __syncthreads();

        // Coalesced 16-byte PCIe push of this 8-element tile to all peers (overlapped with next tile!)
        for (int idx = tid; idx < total_pushes; idx += DSV41_AR_THREADS) {
            const int p = (rank + (idx % tp_size)) % tp_size;
            const int m = idx / tp_size;
            uint16_t* dst = ipc_ar_data_ptr(peer_bases[p], slot, rank, tp_size, slot_elems)
                          + static_cast<int64_t>(m) * N + tile_base;
            if (tile_base + 8 <= N) {
                uint4 v16;
                std::memcpy(&v16, &s_tile[m][0], sizeof(uint4));
                std::memcpy(dst, &v16, sizeof(uint4));
            } else {
                for (int j = 0; j < 8 && (tile_base + j) < N; ++j) {
                    dst[j] = s_tile[m][j];
                }
            }
        }
        __syncthreads();
    }

    dsv41_ipc_signal_and_wait(peer_bases, rank, tp_size, flag_offset_bytes, slot, ep, tid);
    dsv41_ipc_reduce_cta_tiles(
        peer_bases[rank], bias_bf16, out_bf16, M, N, out_stride_m, tp_size, slot_elems, slot, tid
    );
}

// ---------------------------------------------------------------------------
// Kernel 3A: Persistent 64-CTA Fused MoE Stage-2 MXFP4 + shared_out Add + 1-Shot IPC AR
//   Grid:  64 CTAs x 256 threads
//   LDS:   s_Mid[256] (1 KB) + s_tile[16][8] (256 B) = 1.25 KB
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 1)
dsv41_moe_stage2_mxfp4_ipc_w32_kernel(
    const float* __restrict__ mid_f32,          // [M * topk, inter_real]
    const uint8_t* __restrict__ w2_u8,          // [E, H, inter_stride / 2]
    const uint8_t* __restrict__ w2_scale_u8,    // [E, H, inter_stride / 32]
    const int32_t* __restrict__ topk_ids,       // [M, topk]
    const float* __restrict__ topk_weights,     // [M, topk]
    const uint16_t* __restrict__ shared_out,    // [M, H] optional unreduced shared_experts partial
    uint16_t* __restrict__ out_bf16,            // [M, H] final reduced FFN output
    const int64_t* __restrict__ peer_ptrs,
    uint32_t* __restrict__ cta_epochs,
    int M,
    int H,
    int topk,
    int inter_real,
    int num_experts,
    int64_t w2_stride_e,
    int64_t w2_stride_row,
    int64_t s2_stride_e,
    int64_t s2_stride_row,
    int64_t shared_stride_m,
    int64_t out_stride_m,
    int rank,
    int tp_size,
    int64_t slot_elems,
    int64_t flag_offset_bytes
) {
    constexpr int K_TILE = 256;
    const int tid = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane = tid & 31;
    const int k_lane_off = lane * 8;
    const int byte_lane_off = lane * 4;

    uint8_t* peer_bases[DSV41_AR_MAX_RANKS];
    #pragma unroll
    for (int p = 0; p < DSV41_AR_MAX_RANKS; ++p) {
        peer_bases[p] = (p < tp_size) ? reinterpret_cast<uint8_t*>(peer_ptrs[p]) : nullptr;
    }

    const uint32_t ep = dsv41_ipc_next_epoch(cta_epochs, tid);
    const int slot = static_cast<int>(ep & (DSV41_AR_SLOTS - 1));

    __shared__ float    s_Mid[K_TILE];
    __shared__ uint16_t s_tile[DSV41_AR_MAX_M][8];

    const int total_tiles = (H + 7) >> 3;
    const int total_pushes = M * tp_size;

    for (int tile_idx = blockIdx.x; tile_idx < total_tiles; tile_idx += DSV41_AR_CTAS) {
        const int tile_base = tile_idx * 8;
        const int h = tile_base + wave_id;
        const bool valid_h = (h < H);

        for (int t = 0; t < M; ++t) {
            float total_out = (valid_h && shared_out != nullptr && lane == 0)
                ? bf16_bits_to_f32(shared_out[static_cast<int64_t>(t) * shared_stride_m + h])
                : 0.0f;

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
                    const float dot = dsv41_ipc_wave32_sum(acc);
                    if (lane == 0) {
                        total_out = fmaf(rw, dot, total_out);
                    }
                }
            }

            if (lane == 0) {
                s_tile[t][wave_id] = valid_h ? f32_to_bf16_bits_rne(total_out) : 0u;
            }
        }
        __syncthreads();

        // Coalesced 16-byte PCIe push of [M, 8] partial to all peers
        for (int idx = tid; idx < total_pushes; idx += DSV41_AR_THREADS) {
            const int p = (rank + (idx % tp_size)) % tp_size;
            const int m = idx / tp_size;
            uint16_t* dst = ipc_ar_data_ptr(peer_bases[p], slot, rank, tp_size, slot_elems)
                          + static_cast<int64_t>(m) * H + tile_base;
            if (tile_base + 8 <= H) {
                uint4 v16;
                std::memcpy(&v16, &s_tile[m][0], sizeof(uint4));
                std::memcpy(dst, &v16, sizeof(uint4));
            } else {
                for (int j = 0; j < 8 && (tile_base + j) < H; ++j) {
                    dst[j] = s_tile[m][j];
                }
            }
        }
        __syncthreads();
    }

    dsv41_ipc_signal_and_wait(peer_bases, rank, tp_size, flag_offset_bytes, slot, ep, tid);
    dsv41_ipc_reduce_cta_tiles(
        peer_bases[rank], nullptr, out_bf16, M, H, out_stride_m, tp_size, slot_elems, slot, tid
    );
}

// ---------------------------------------------------------------------------
// Kernel 3B: Persistent 64-CTA Fused MoE Stage-2 FP8 + shared_out Add + 1-Shot IPC AR
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 1)
dsv41_moe_stage2_fp8_ipc_w32_kernel(
    const float* __restrict__ mid_f32,
    const uint8_t* __restrict__ w2_fp8,
    const void* __restrict__ w2_scale,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const uint16_t* __restrict__ shared_out,
    uint16_t* __restrict__ out_bf16,
    const int64_t* __restrict__ peer_ptrs,
    uint32_t* __restrict__ cta_epochs,
    int M,
    int H,
    int topk,
    int inter_real,
    int num_experts,
    int64_t w2_stride_e,
    int64_t w2_stride_row,
    int64_t s2_stride_e,
    int64_t s2_stride_row,
    int64_t shared_stride_m,
    int64_t out_stride_m,
    int scale_mode,
    int rank,
    int tp_size,
    int64_t slot_elems,
    int64_t flag_offset_bytes
) {
    constexpr int K_TILE = 128;
    const int tid = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane = tid & 31;
    const int k_lane_off = lane * 4;

    uint8_t* peer_bases[DSV41_AR_MAX_RANKS];
    #pragma unroll
    for (int p = 0; p < DSV41_AR_MAX_RANKS; ++p) {
        peer_bases[p] = (p < tp_size) ? reinterpret_cast<uint8_t*>(peer_ptrs[p]) : nullptr;
    }

    const uint32_t ep = dsv41_ipc_next_epoch(cta_epochs, tid);
    const int slot = static_cast<int>(ep & (DSV41_AR_SLOTS - 1));

    __shared__ float    s_Mid[K_TILE];
    __shared__ uint16_t s_tile[DSV41_AR_MAX_M][8];

    const int total_tiles = (H + 7) >> 3;
    const int total_pushes = M * tp_size;

    for (int tile_idx = blockIdx.x; tile_idx < total_tiles; tile_idx += DSV41_AR_CTAS) {
        const int tile_base = tile_idx * 8;
        const int h = tile_base + wave_id;
        const bool valid_h = (h < H);

        for (int t = 0; t < M; ++t) {
            float total_out = (valid_h && shared_out != nullptr && lane == 0)
                ? bf16_bits_to_f32(shared_out[static_cast<int64_t>(t) * shared_stride_m + h])
                : 0.0f;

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
                    const float dot = dsv41_ipc_wave32_sum(acc);
                    if (lane == 0) {
                        total_out = fmaf(rw, dot, total_out);
                    }
                }
            }

            if (lane == 0) {
                s_tile[t][wave_id] = valid_h ? f32_to_bf16_bits_rne(total_out) : 0u;
            }
        }
        __syncthreads();

        for (int idx = tid; idx < total_pushes; idx += DSV41_AR_THREADS) {
            const int p = (rank + (idx % tp_size)) % tp_size;
            const int m = idx / tp_size;
            uint16_t* dst = ipc_ar_data_ptr(peer_bases[p], slot, rank, tp_size, slot_elems)
                          + static_cast<int64_t>(m) * H + tile_base;
            if (tile_base + 8 <= H) {
                uint4 v16;
                std::memcpy(&v16, &s_tile[m][0], sizeof(uint4));
                std::memcpy(dst, &v16, sizeof(uint4));
            } else {
                for (int j = 0; j < 8 && (tile_base + j) < H; ++j) {
                    dst[j] = s_tile[m][j];
                }
            }
        }
        __syncthreads();
    }

    dsv41_ipc_signal_and_wait(peer_bases, rank, tp_size, flag_offset_bytes, slot, ep, tid);
    dsv41_ipc_reduce_cta_tiles(
        peer_bases[rank], nullptr, out_bf16, M, H, out_stride_m, tp_size, slot_elems, slot, tid
    );
}

// ---------------------------------------------------------------------------
// Host Launchers + Raw HIP IPC Memory Helpers
// ---------------------------------------------------------------------------
void launch_dsv41_ipc_allreduce_bf16_w32(
    const uint16_t* in_bf16, uint16_t* out_bf16,
    const int64_t* peer_ptrs, uint32_t* cta_epochs,
    int M, int N, int64_t in_stride_m, int64_t out_stride_m,
    int rank, int tp_size, int64_t slot_elems, int64_t flag_offset_bytes,
    hipStream_t stream
) {
    if (M <= 0 || N <= 0) return;
    hipLaunchKernelGGL(
        dsv41_ipc_allreduce_bf16_w32_kernel,
        dim3(DSV41_AR_CTAS), dim3(DSV41_AR_THREADS), 0, stream,
        in_bf16, out_bf16, peer_ptrs, cta_epochs,
        M, N, in_stride_m, out_stride_m, rank, tp_size, slot_elems, flag_offset_bytes
    );
}

void launch_dsv41_fp8_gemv_ipc_allreduce_w32(
    const uint16_t* x_bf16, const uint8_t* w_fp8, const void* w_scale,
    const uint16_t* bias_bf16, uint16_t* out_bf16,
    const int64_t* peer_ptrs, uint32_t* cta_epochs,
    int M, int N, int K,
    int64_t x_stride_m, int64_t w_stride_n, int64_t scale_stride_row, int64_t out_stride_m,
    int scale_mode, int rank, int tp_size, int64_t slot_elems, int64_t flag_offset_bytes,
    hipStream_t stream
) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    const dim3 grid(DSV41_AR_CTAS);
    const dim3 block(DSV41_AR_THREADS);
    if (M == 1) {
        hipLaunchKernelGGL((dsv41_fp8_gemv_ipc_allreduce_w32_kernel<1>), grid, block, 0, stream,
                           x_bf16, w_fp8, w_scale, bias_bf16, out_bf16, peer_ptrs, cta_epochs,
                           M, N, K, x_stride_m, w_stride_n, scale_stride_row, out_stride_m,
                           scale_mode, rank, tp_size, slot_elems, flag_offset_bytes);
    } else if (M <= 4) {
        hipLaunchKernelGGL((dsv41_fp8_gemv_ipc_allreduce_w32_kernel<4>), grid, block, 0, stream,
                           x_bf16, w_fp8, w_scale, bias_bf16, out_bf16, peer_ptrs, cta_epochs,
                           M, N, K, x_stride_m, w_stride_n, scale_stride_row, out_stride_m,
                           scale_mode, rank, tp_size, slot_elems, flag_offset_bytes);
    } else if (M <= 8) {
        hipLaunchKernelGGL((dsv41_fp8_gemv_ipc_allreduce_w32_kernel<8>), grid, block, 0, stream,
                           x_bf16, w_fp8, w_scale, bias_bf16, out_bf16, peer_ptrs, cta_epochs,
                           M, N, K, x_stride_m, w_stride_n, scale_stride_row, out_stride_m,
                           scale_mode, rank, tp_size, slot_elems, flag_offset_bytes);
    } else {
        hipLaunchKernelGGL((dsv41_fp8_gemv_ipc_allreduce_w32_kernel<16>), grid, block, 0, stream,
                           x_bf16, w_fp8, w_scale, bias_bf16, out_bf16, peer_ptrs, cta_epochs,
                           M, N, K, x_stride_m, w_stride_n, scale_stride_row, out_stride_m,
                           scale_mode, rank, tp_size, slot_elems, flag_offset_bytes);
    }
}

// External declarations of Stage 1 launchers from dsv41_moe_decode_w32.hip
void launch_dsv41_moe_stage1_mxfp4_only_w32(
    const uint16_t* x_bf16, const uint8_t* w13_u8, const uint8_t* w13_scale_u8,
    const int32_t* topk_ids, float* mid_f32,
    int32_t* unique_experts, int32_t* expert_offsets, int32_t* sorted_picks, int32_t* num_unique,
    int M, int H, int topk, int inter_real, int inter_stride, int num_experts,
    int64_t x_stride_m, int64_t w13_stride_e, int64_t w13_stride_row,
    int64_t s13_stride_e, int64_t s13_stride_row, float swiglu_limit, bool gate_up_interleaved, hipStream_t stream
);

void launch_dsv41_moe_stage1_fp8_only_w32(
    const uint16_t* x_bf16, const uint8_t* w13_fp8, const void* w13_scale,
    const int32_t* topk_ids, float* mid_f32,
    int32_t* unique_experts, int32_t* expert_offsets, int32_t* sorted_picks, int32_t* num_unique,
    int M, int H, int topk, int inter_real, int inter_stride, int num_experts,
    int64_t x_stride_m, int64_t w13_stride_e, int64_t w13_stride_row,
    int64_t s13_stride_e, int64_t s13_stride_row, int scale_mode, float swiglu_limit, bool gate_up_interleaved, hipStream_t stream
);

void launch_dsv41_moe_mxfp4_ipc_decode_w32(
    const uint16_t* x_bf16,
    const uint8_t* w13_u8, const uint8_t* w13_scale_u8,
    const uint8_t* w2_u8,  const uint8_t* w2_scale_u8,
    const int32_t* topk_ids, const float* topk_weights,
    const uint16_t* shared_out,
    float* mid_f32,
    int32_t* unique_experts, int32_t* expert_offsets, int32_t* sorted_picks, int32_t* num_unique,
    uint16_t* out_bf16,
    const int64_t* peer_ptrs, uint32_t* cta_epochs,
    int M, int H, int topk, int inter_real, int inter_stride, int num_experts,
    int64_t x_stride_m,
    int64_t w13_stride_e, int64_t w13_stride_row, int64_t s13_stride_e, int64_t s13_stride_row,
    int64_t w2_stride_e,  int64_t w2_stride_row,  int64_t s2_stride_e,  int64_t s2_stride_row,
    int64_t shared_stride_m, int64_t out_stride_m, float swiglu_limit, bool gate_up_interleaved,
    int rank, int tp_size, int64_t slot_elems, int64_t flag_offset_bytes, hipStream_t stream
) {
    if (M <= 0 || H <= 0 || topk <= 0 || inter_real <= 0) return;
    launch_dsv41_moe_stage1_mxfp4_only_w32(
        x_bf16, w13_u8, w13_scale_u8, topk_ids, mid_f32,
        unique_experts, expert_offsets, sorted_picks, num_unique,
        M, H, topk, inter_real, inter_stride, num_experts,
        x_stride_m, w13_stride_e, w13_stride_row, s13_stride_e, s13_stride_row,
        swiglu_limit, gate_up_interleaved, stream
    );
    hipLaunchKernelGGL(
        dsv41_moe_stage2_mxfp4_ipc_w32_kernel,
        dim3(DSV41_AR_CTAS), dim3(DSV41_AR_THREADS), 0, stream,
        mid_f32, w2_u8, w2_scale_u8, topk_ids, topk_weights, shared_out, out_bf16,
        peer_ptrs, cta_epochs,
        M, H, topk, inter_real, num_experts,
        w2_stride_e, w2_stride_row, s2_stride_e, s2_stride_row, shared_stride_m, out_stride_m,
        rank, tp_size, slot_elems, flag_offset_bytes
    );
}

void launch_dsv41_moe_fp8_ipc_decode_w32(
    const uint16_t* x_bf16,
    const uint8_t* w13_fp8, const void* w13_scale,
    const uint8_t* w2_fp8,  const void* w2_scale,
    const int32_t* topk_ids, const float* topk_weights,
    const uint16_t* shared_out,
    float* mid_f32,
    int32_t* unique_experts, int32_t* expert_offsets, int32_t* sorted_picks, int32_t* num_unique,
    uint16_t* out_bf16,
    const int64_t* peer_ptrs, uint32_t* cta_epochs,
    int M, int H, int topk, int inter_real, int inter_stride, int num_experts,
    int64_t x_stride_m,
    int64_t w13_stride_e, int64_t w13_stride_row, int64_t s13_stride_e, int64_t s13_stride_row,
    int64_t w2_stride_e,  int64_t w2_stride_row,  int64_t s2_stride_e,  int64_t s2_stride_row,
    int64_t shared_stride_m, int64_t out_stride_m, int scale_mode, float swiglu_limit, bool gate_up_interleaved,
    int rank, int tp_size, int64_t slot_elems, int64_t flag_offset_bytes, hipStream_t stream
) {
    if (M <= 0 || H <= 0 || topk <= 0 || inter_real <= 0) return;
    launch_dsv41_moe_stage1_fp8_only_w32(
        x_bf16, w13_fp8, w13_scale, topk_ids, mid_f32,
        unique_experts, expert_offsets, sorted_picks, num_unique,
        M, H, topk, inter_real, inter_stride, num_experts,
        x_stride_m, w13_stride_e, w13_stride_row, s13_stride_e, s13_stride_row,
        scale_mode, swiglu_limit, gate_up_interleaved, stream
    );
    hipLaunchKernelGGL(
        dsv41_moe_stage2_fp8_ipc_w32_kernel,
        dim3(DSV41_AR_CTAS), dim3(DSV41_AR_THREADS), 0, stream,
        mid_f32, w2_fp8, w2_scale, topk_ids, topk_weights, shared_out, out_bf16,
        peer_ptrs, cta_epochs,
        M, H, topk, inter_real, num_experts,
        w2_stride_e, w2_stride_row, s2_stride_e, s2_stride_row, shared_stride_m, out_stride_m,
        scale_mode, rank, tp_size, slot_elems, flag_offset_bytes
    );
}


// ---------------------------------------------------------------------------
// Kernel 4: Chunked 2-Level Hierarchical (4 + 4) Push-Based 2-Shot IPC All-Reduce (Prefill)
//   Topology: Two 4-GPU PCIe switches (`island_peers[0..3]` + 1 paired `bridge_peer`).
//             Also supports single-switch TP4 (`has_bridge == false`, skipping Hop 2).
//   Traffic:  0.75 N intra-switch RS4 + 0.25 N 1:1 cross-bridge + 0.75 N intra-switch AG4
//             = 1.75 N total/GPU (theoretical lower bound!), 4x less cross-switch traffic!
//   Grid:     Persistent 64 CTAs x 256 threads (1 CTA/CU -> deadlock-free!).
//   Memory:   100% unit-stride coalesced 16-byte (`uint4`) posted PCIe writes (zero remote reads!).
//             Safe for in-place (`out_bf16 == in_bf16`) and arbitrary `total_elems >= 1`.
// ---------------------------------------------------------------------------
__device__ __forceinline__ void dsv41_hier_copy_vec8(
    const uint16_t* __restrict__ src,
    uint16_t* __restrict__ dst,
    int64_t q_len,
    int64_t v8_beg,
    int64_t v8_end,
    int tid
) {
    for (int64_t v = v8_beg + tid; v < v8_end; v += DSV41_AR_THREADS) {
        const int64_t off = v * 8;
        if (off + 8 <= q_len) {
            uint4 pkt;
            std::memcpy(&pkt, src + off, sizeof(uint4));
            std::memcpy(dst + off, &pkt, sizeof(uint4));
        } else {
            for (int64_t j = 0; j < 8 && (off + j) < q_len; ++j) {
                dst[off + j] = src[off + j];
            }
        }
    }
}

__global__ void __launch_bounds__(256, 1)
dsv41_ipc_allreduce_hier_4x2_bf16_w32_kernel(
    const uint16_t* __restrict__ in_bf16,       // [total_elems] contiguous BF16
    uint16_t* __restrict__ out_bf16,            // [total_elems] contiguous BF16 (may alias in_bf16!)
    const int64_t* __restrict__ hier_peer_ptrs, // [5]: [island_0, island_1, island_2, island_3, bridge_peer]
    uint32_t* __restrict__ hier_cta_epochs,     // [64] device-resident monotonic epoch per CTA
    int64_t total_elems,
    int island_id,                              // 0 or 1
    int local_r,                                // 0..3 within this 4-GPU switch island
    bool has_bridge,                            // true for TP8 (4+4), false for TP4 (4-way 2-shot)
    int64_t hier_chunk_elems,
    int64_t hier_quarter_elems,
    int64_t hier_rs4_off,
    int64_t hier_bridge_off,
    int64_t hier_ag4_off,
    int64_t hier_flag_off
) {
    const int tid = threadIdx.x;
    const int cta = blockIdx.x;

    uint8_t* island_bases[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        island_bases[i] = reinterpret_cast<uint8_t*>(hier_peer_ptrs[i]);
    }
    uint8_t* my_base = island_bases[local_r];
    uint8_t* bridge_base = has_bridge ? reinterpret_cast<uint8_t*>(hier_peer_ptrs[4]) : nullptr;

    for (int64_t chunk_base = 0; chunk_base < total_elems; chunk_base += hier_chunk_elems) {
        const int64_t chunk_elems = min(hier_chunk_elems, total_elems - chunk_base);
        const uint32_t ep = dsv41_ipc_next_epoch(hier_cta_epochs, tid);
        const int slot = static_cast<int>(ep & (DSV41_AR_SLOTS - 1));

        int64_t q_start[4], q_len[4];
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            ipc_hier_quarter_bounds(chunk_elems, q, q_start[q], q_len[q]);
        }

        // ===================================================================
        // HOP 1: Intra-Switch 4-GPU Reduce-Scatter (staggered, zero self-copy)
        // ===================================================================
        #pragma unroll
        for (int step = 1; step <= 3; ++step) {
            const int q = (local_r + step) & 3;
            const int64_t len_q = q_len[q];
            if (len_q > 0) {
                const int64_t total_v8 = (len_q + 7) >> 3;
                const int64_t v8_beg = (total_v8 * cta) / DSV41_AR_CTAS;
                const int64_t v8_end = (total_v8 * (cta + 1)) / DSV41_AR_CTAS;
                const uint16_t* src = in_bf16 + chunk_base + q_start[q];
                uint16_t* dst = ipc_hier_rs4_ptr(island_bases[q], hier_rs4_off, slot, local_r, hier_quarter_elems);
                dsv41_hier_copy_vec8(src, dst, len_q, v8_beg, v8_end, tid);
            }
        }

        __threadfence_system();
        __syncthreads();

        // Signal 3 intra-switch peers & wait for their RS4 pushes
        if (tid < 3) {
            const int peer_lr = (local_r + 1 + tid) & 3;
            uint32_t* dst_flag = ipc_hier_flag_ptr(
                island_bases[peer_lr], hier_flag_off, slot, cta, DSV41_HIER_FLAG_RS4_BASE + local_r
            );
            __hip_atomic_store(dst_flag, ep, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
        if (tid < 3) {
            const int src_lr = (local_r + 1 + tid) & 3;
            uint32_t* my_flag = ipc_hier_flag_ptr(
                my_base, hier_flag_off, slot, cta, DSV41_HIER_FLAG_RS4_BASE + src_lr
            );
            while (static_cast<int32_t>(
                       __hip_atomic_load(my_flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) - ep) < 0) {
            }
        }
        __syncthreads();

        // Reduce owned quarter `local_r` across the 4 island ranks in deterministic order 0..3
        const int64_t my_q_start = q_start[local_r];
        const int64_t my_q_len = q_len[local_r];
        const int64_t my_total_v8 = (my_q_len + 7) >> 3;
        const int64_t my_v8_beg = (my_total_v8 * cta) / DSV41_AR_CTAS;
        const int64_t my_v8_end = (my_total_v8 * (cta + 1)) / DSV41_AR_CTAS;

        if (my_q_len > 0) {
            const uint16_t* rs_ptrs[4];
            #pragma unroll
            for (int src_lr = 0; src_lr < 4; ++src_lr) {
                rs_ptrs[src_lr] = (src_lr == local_r)
                    ? (in_bf16 + chunk_base + my_q_start)
                    : ipc_hier_rs4_ptr(my_base, hier_rs4_off, slot, src_lr, hier_quarter_elems);
            }

            // Private local storage for island sum (`RS4[slot][local_r]` is never written by peers!)
            uint16_t* my_island_save = ipc_hier_rs4_ptr(my_base, hier_rs4_off, slot, local_r, hier_quarter_elems);
            uint16_t* bridge_dst = has_bridge
                ? ipc_hier_bridge_ptr(bridge_base, hier_bridge_off, slot, hier_quarter_elems)
                : nullptr;

            for (int64_t v = my_v8_beg + tid; v < my_v8_end; v += DSV41_AR_THREADS) {
                const int64_t off = v * 8;
                if (off + 8 <= my_q_len) {
                    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                    #pragma unroll
                    for (int src_lr = 0; src_lr < 4; ++src_lr) {
                        uint4 pkt;
                        std::memcpy(&pkt, rs_ptrs[src_lr] + off, sizeof(uint4));
                        uint16_t h8[8];
                        std::memcpy(h8, &pkt, sizeof(h8));
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) acc[j] += bf16_bits_to_f32(h8[j]);
                    }
                    uint16_t res8[8];
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) res8[j] = f32_to_bf16_bits_rne(acc[j]);
                    uint4 out_pkt;
                    std::memcpy(&out_pkt, res8, sizeof(uint4));

                    if (has_bridge) {
                        // Fused Hop-1 reduce -> save locally & push 1:1 across PCIe bridge!
                        std::memcpy(my_island_save + off, &out_pkt, sizeof(uint4));
                        std::memcpy(bridge_dst + off, &out_pkt, sizeof(uint4));
                    } else {
                        // TP4 single-island: write final output locally & push staggered to 3 peers' AG4
                        std::memcpy(out_bf16 + chunk_base + my_q_start + off, &out_pkt, sizeof(uint4));
                        #pragma unroll
                        for (int step = 1; step <= 3; ++step) {
                            const int dst_lr = (local_r + step) & 3;
                            uint16_t* ag_dst = ipc_hier_ag4_ptr(island_bases[dst_lr], hier_ag4_off, slot, local_r, hier_quarter_elems);
                            std::memcpy(ag_dst + off, &out_pkt, sizeof(uint4));
                        }
                    }
                } else {
                    for (int64_t j = 0; j < 8 && (off + j) < my_q_len; ++j) {
                        float acc = 0.0f;
                        #pragma unroll
                        for (int src_lr = 0; src_lr < 4; ++src_lr) {
                            acc += bf16_bits_to_f32(rs_ptrs[src_lr][off + j]);
                        }
                        uint16_t res = f32_to_bf16_bits_rne(acc);
                        if (has_bridge) {
                            my_island_save[off + j] = res;
                            bridge_dst[off + j] = res;
                        } else {
                            out_bf16[chunk_base + my_q_start + off + j] = res;
                            #pragma unroll
                            for (int step = 1; step <= 3; ++step) {
                                const int dst_lr = (local_r + step) & 3;
                                ipc_hier_ag4_ptr(island_bases[dst_lr], hier_ag4_off, slot, local_r, hier_quarter_elems)[off + j] = res;
                            }
                        }
                    }
                }
            }
        }

        // ===================================================================
        // HOP 2: Paired Cross-Bridge Reduce (0<->4, 1<->5, 2<->6, 3<->7)
        //        Fused with Hop-3 intra-switch AG4 push!
        // ===================================================================
        if (has_bridge) {
            __threadfence_system();
            __syncthreads();

            if (tid == 0) {
                uint32_t* dst_bflag = ipc_hier_flag_ptr(bridge_base, hier_flag_off, slot, cta, DSV41_HIER_FLAG_BRIDGE);
                __hip_atomic_store(dst_bflag, ep, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                uint32_t* my_bflag = ipc_hier_flag_ptr(my_base, hier_flag_off, slot, cta, DSV41_HIER_FLAG_BRIDGE);
                while (static_cast<int32_t>(
                           __hip_atomic_load(my_bflag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) - ep) < 0) {
                }
            }
            __syncthreads();

            if (my_q_len > 0) {
                const uint16_t* own_isl = ipc_hier_rs4_ptr(my_base, hier_rs4_off, slot, local_r, hier_quarter_elems);
                const uint16_t* peer_isl = ipc_hier_bridge_ptr(my_base, hier_bridge_off, slot, hier_quarter_elems);
                // Deterministic island order (island 0 + island 1) guarantees bit-identical results on all 8 GPUs
                const uint16_t* p0 = (island_id == 0) ? own_isl : peer_isl;
                const uint16_t* p1 = (island_id == 0) ? peer_isl : own_isl;

                for (int64_t v = my_v8_beg + tid; v < my_v8_end; v += DSV41_AR_THREADS) {
                    const int64_t off = v * 8;
                    if (off + 8 <= my_q_len) {
                        uint4 pkt0, pkt1;
                        std::memcpy(&pkt0, p0 + off, sizeof(uint4));
                        std::memcpy(&pkt1, p1 + off, sizeof(uint4));
                        uint16_t a8[8], b8[8], c8[8];
                        std::memcpy(a8, &pkt0, sizeof(a8));
                        std::memcpy(b8, &pkt1, sizeof(b8));
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            c8[j] = f32_to_bf16_bits_rne(bf16_bits_to_f32(a8[j]) + bf16_bits_to_f32(b8[j]));
                        }
                        uint4 out_pkt;
                        std::memcpy(&out_pkt, c8, sizeof(uint4));

                        // Write final reduced quarter locally + push staggered to 3 intra-switch peers' AG4
                        std::memcpy(out_bf16 + chunk_base + my_q_start + off, &out_pkt, sizeof(uint4));
                        #pragma unroll
                        for (int step = 1; step <= 3; ++step) {
                            const int dst_lr = (local_r + step) & 3;
                            uint16_t* ag_dst = ipc_hier_ag4_ptr(island_bases[dst_lr], hier_ag4_off, slot, local_r, hier_quarter_elems);
                            std::memcpy(ag_dst + off, &out_pkt, sizeof(uint4));
                        }
                    } else {
                        for (int64_t j = 0; j < 8 && (off + j) < my_q_len; ++j) {
                            uint16_t res = f32_to_bf16_bits_rne(
                                bf16_bits_to_f32(p0[off + j]) + bf16_bits_to_f32(p1[off + j])
                            );
                            out_bf16[chunk_base + my_q_start + off + j] = res;
                            #pragma unroll
                            for (int step = 1; step <= 3; ++step) {
                                const int dst_lr = (local_r + step) & 3;
                                ipc_hier_ag4_ptr(island_bases[dst_lr], hier_ag4_off, slot, local_r, hier_quarter_elems)[off + j] = res;
                            }
                        }
                    }
                }
            }
        }

        // ===================================================================
        // HOP 3: Intra-Switch 4-GPU All-Gather (local copy of 3 peer quarters)
        // ===================================================================
        __threadfence_system();
        __syncthreads();

        if (tid < 3) {
            const int peer_lr = (local_r + 1 + tid) & 3;
            uint32_t* dst_flag = ipc_hier_flag_ptr(
                island_bases[peer_lr], hier_flag_off, slot, cta, DSV41_HIER_FLAG_AG4_BASE + local_r
            );
            __hip_atomic_store(dst_flag, ep, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
        if (tid < 3) {
            const int src_lr = (local_r + 1 + tid) & 3;
            uint32_t* my_flag = ipc_hier_flag_ptr(
                my_base, hier_flag_off, slot, cta, DSV41_HIER_FLAG_AG4_BASE + src_lr
            );
            while (static_cast<int32_t>(
                       __hip_atomic_load(my_flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) - ep) < 0) {
            }
        }
        __syncthreads();

        #pragma unroll
        for (int step = 1; step <= 3; ++step) {
            const int src_lr = (local_r + step) & 3;
            const int64_t len_q = q_len[src_lr];
            if (len_q > 0) {
                const int64_t total_v8 = (len_q + 7) >> 3;
                const int64_t v8_beg = (total_v8 * cta) / DSV41_AR_CTAS;
                const int64_t v8_end = (total_v8 * (cta + 1)) / DSV41_AR_CTAS;
                const uint16_t* src = ipc_hier_ag4_ptr(my_base, hier_ag4_off, slot, src_lr, hier_quarter_elems);
                uint16_t* dst = out_bf16 + chunk_base + q_start[src_lr];
                dsv41_hier_copy_vec8(src, dst, len_q, v8_beg, v8_end, tid);
            }
        }
        __syncthreads();
    }
}

void launch_dsv41_ipc_allreduce_hier_4x2_bf16_w32(
    const uint16_t* in_bf16, uint16_t* out_bf16,
    const int64_t* hier_peer_ptrs, uint32_t* hier_cta_epochs,
    int64_t total_elems, int island_id, int local_r, bool has_bridge,
    int64_t hier_chunk_elems, int64_t hier_quarter_elems,
    int64_t hier_rs4_off, int64_t hier_bridge_off, int64_t hier_ag4_off, int64_t hier_flag_off,
    hipStream_t stream
) {
    if (total_elems <= 0) return;
    hipLaunchKernelGGL(
        dsv41_ipc_allreduce_hier_4x2_bf16_w32_kernel,
        dim3(DSV41_AR_CTAS), dim3(DSV41_AR_THREADS), 0, stream,
        in_bf16, out_bf16, hier_peer_ptrs, hier_cta_epochs,
        total_elems, island_id, local_r, has_bridge,
        hier_chunk_elems, hier_quarter_elems,
        hier_rs4_off, hier_bridge_off, hier_ag4_off, hier_flag_off
    );
}


// ---------------------------------------------------------------------------
// Kernel 5A: 2-Stage Chunk-Pipelined Flat 8-Way Staggered 2-Shot IPC All-Reduce (BF16 Lossless)
//   Topology: Single non-blocking 8-GPU PCIe Gen5 switch (full 8x8 P2P).
//   Traffic:  0.875 N RS8 + 0.875 N AG8 = 1.75 N total/GPU, 2 sync hops/chunk, 1 BF16 rounding.
//   Pipeline: Chunk `c` Phase-1 RS8 posted writes overlap with Chunk `c-1` AG8 flag wait & copy!
//   Safety:   Persistent 64 CTAs (1/CU), 4-slot ring, race-free in-place (`out == in`), bit-identical 8x8.
// ---------------------------------------------------------------------------
__device__ __forceinline__ void dsv41_flat8_signal7(
    uint8_t* const peer_bases[DSV41_AR_MAX_RANKS],
    int rank,
    int64_t flag_off,
    int slot,
    int flag_base,
    uint32_t ep,
    int tid
) {
    if (tid < 7) {
        const int dst_r = (rank + 1 + tid) & 7;
        uint32_t* f = ipc_hier_flag_ptr(peer_bases[dst_r], flag_off, slot, blockIdx.x, flag_base + rank);
        __hip_atomic_store(f, ep, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

__device__ __forceinline__ void dsv41_flat8_wait7(
    uint8_t* my_base,
    int rank,
    int64_t flag_off,
    int slot,
    int flag_base,
    uint32_t ep,
    int tid
) {
    if (tid < 7) {
        const int src_r = (rank + 1 + tid) & 7;
        uint32_t* f = ipc_hier_flag_ptr(my_base, flag_off, slot, blockIdx.x, flag_base + src_r);
        while (static_cast<int32_t>(
                   __hip_atomic_load(f, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) - ep) < 0) {
        }
    }
    __syncthreads();
}

__global__ void __launch_bounds__(256, 1)
dsv41_ipc_allreduce_flat8_bf16_w32_kernel(
    const uint16_t* __restrict__ in_bf16,
    uint16_t* __restrict__ out_bf16,
    const int64_t* __restrict__ peer_ptrs,      // [8]
    uint32_t* __restrict__ flat8_cta_epochs,    // [64]
    int64_t total_elems,
    int rank,
    int64_t chunk_elems_cap,
    int64_t eighth_elems,
    int64_t rs8_off,
    int64_t ag8_off,
    int64_t flag_off
) {
    const int tid = threadIdx.x;
    const int cta = blockIdx.x;

    uint8_t* peer_bases[DSV41_AR_MAX_RANKS];
    #pragma unroll
    for (int p = 0; p < DSV41_AR_MAX_RANKS; ++p) {
        peer_bases[p] = reinterpret_cast<uint8_t*>(peer_ptrs[p]);
    }
    uint8_t* my_base = peer_bases[rank];

    bool has_prev = false;
    int64_t prev_base = 0;
    uint32_t prev_ep = 0;
    int prev_slot = 0;
    int64_t prev_start[8], prev_len[8];

    for (int64_t chunk_base = 0; chunk_base < total_elems; chunk_base += chunk_elems_cap) {
        const int64_t chunk_elems = min(chunk_elems_cap, total_elems - chunk_base);
        const uint32_t ep = dsv41_ipc_next_epoch(flat8_cta_epochs, tid);
        const int slot = static_cast<int>(ep & (DSV41_AR_SLOTS - 1));

        int64_t e_start[8], e_len[8];
        #pragma unroll
        for (int q = 0; q < 8; ++q) {
            ipc_flat8_eighth_bounds(chunk_elems, q, e_start[q], e_len[q]);
        }

        // Phase 1: Staggered 8-way Reduce-Scatter push (7 remote eighths, 1:1 switch permutation)
        #pragma unroll
        for (int step = 1; step <= 7; ++step) {
            const int q = (rank + step) & 7;
            const int64_t len_q = e_len[q];
            if (len_q > 0) {
                const int64_t tv8 = (len_q + 7) >> 3;
                const int64_t vb = (tv8 * cta) / DSV41_AR_CTAS;
                const int64_t ve = (tv8 * (cta + 1)) / DSV41_AR_CTAS;
                const uint16_t* src = in_bf16 + chunk_base + e_start[q];
                uint16_t* dst = ipc_flat8_bf16_ptr(peer_bases[q], rs8_off, slot, rank, eighth_elems);
                dsv41_hier_copy_vec8(src, dst, len_q, vb, ve, tid);
            }
        }
        __threadfence_system();
        __syncthreads();
        dsv41_flat8_signal7(peer_bases, rank, flag_off, slot, DSV41_FLAT8_FLAG_RS8_BASE, ep, tid);

        // 2-Stage Pipeline: Complete previous chunk's AG8 wait + local copy while current RS8 is in flight!
        if (has_prev) {
            dsv41_flat8_wait7(my_base, rank, flag_off, prev_slot, DSV41_FLAT8_FLAG_AG8_BASE, prev_ep, tid);
            #pragma unroll
            for (int step = 1; step <= 7; ++step) {
                const int src_r = (rank + step) & 7;
                const int64_t len_q = prev_len[src_r];
                if (len_q > 0) {
                    const int64_t tv8 = (len_q + 7) >> 3;
                    const int64_t vb = (tv8 * cta) / DSV41_AR_CTAS;
                    const int64_t ve = (tv8 * (cta + 1)) / DSV41_AR_CTAS;
                    const uint16_t* src = ipc_flat8_bf16_ptr(my_base, ag8_off, prev_slot, src_r, eighth_elems);
                    uint16_t* dst = out_bf16 + prev_base + prev_start[src_r];
                    dsv41_hier_copy_vec8(src, dst, len_q, vb, ve, tid);
                }
            }
            __syncthreads();
        }

        // Wait on current chunk's 7 incoming RS8 pushes
        dsv41_flat8_wait7(my_base, rank, flag_off, slot, DSV41_FLAT8_FLAG_RS8_BASE, ep, tid);

        // Fused deterministic FP32 -> BF16 Reduce (rank order 0..7) + staggered AG8 push
        const int64_t my_start = e_start[rank];
        const int64_t my_len = e_len[rank];
        if (my_len > 0) {
            const int64_t tv8 = (my_len + 7) >> 3;
            const int64_t vb = (tv8 * cta) / DSV41_AR_CTAS;
            const int64_t ve = (tv8 * (cta + 1)) / DSV41_AR_CTAS;
            const uint16_t* rs_ptrs[8];
            #pragma unroll
            for (int src_r = 0; src_r < 8; ++src_r) {
                rs_ptrs[src_r] = (src_r == rank)
                    ? (in_bf16 + chunk_base + my_start)
                    : ipc_flat8_bf16_ptr(my_base, rs8_off, slot, src_r, eighth_elems);
            }

            for (int64_t v = vb + tid; v < ve; v += DSV41_AR_THREADS) {
                const int64_t off = v * 8;
                if (off + 8 <= my_len) {
                    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                    #pragma unroll
                    for (int src_r = 0; src_r < 8; ++src_r) {
                        uint4 pkt;
                        std::memcpy(&pkt, rs_ptrs[src_r] + off, sizeof(uint4));
                        uint16_t h8[8];
                        std::memcpy(h8, &pkt, sizeof(h8));
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) acc[j] += bf16_bits_to_f32(h8[j]);
                    }
                    uint16_t res8[8];
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) res8[j] = f32_to_bf16_bits_rne(acc[j]);
                    uint4 out_pkt;
                    std::memcpy(&out_pkt, res8, sizeof(uint4));
                    std::memcpy(out_bf16 + chunk_base + my_start + off, &out_pkt, sizeof(uint4));
                    #pragma unroll
                    for (int step = 1; step <= 7; ++step) {
                        const int dst_r = (rank + step) & 7;
                        uint16_t* ag_dst = ipc_flat8_bf16_ptr(peer_bases[dst_r], ag8_off, slot, rank, eighth_elems);
                        std::memcpy(ag_dst + off, &out_pkt, sizeof(uint4));
                    }
                } else {
                    for (int64_t j = 0; j < 8 && (off + j) < my_len; ++j) {
                        float acc = 0.0f;
                        #pragma unroll
                        for (int src_r = 0; src_r < 8; ++src_r) {
                            acc += bf16_bits_to_f32(rs_ptrs[src_r][off + j]);
                        }
                        uint16_t res = f32_to_bf16_bits_rne(acc);
                        out_bf16[chunk_base + my_start + off + j] = res;
                        #pragma unroll
                        for (int step = 1; step <= 7; ++step) {
                            const int dst_r = (rank + step) & 7;
                            ipc_flat8_bf16_ptr(peer_bases[dst_r], ag8_off, slot, rank, eighth_elems)[off + j] = res;
                        }
                    }
                }
            }
        }
        __threadfence_system();
        __syncthreads();
        dsv41_flat8_signal7(peer_bases, rank, flag_off, slot, DSV41_FLAT8_FLAG_AG8_BASE, ep, tid);

        has_prev = true;
        prev_base = chunk_base;
        prev_ep = ep;
        prev_slot = slot;
        #pragma unroll
        for (int q = 0; q < 8; ++q) {
            prev_start[q] = e_start[q];
            prev_len[q] = e_len[q];
        }
    }

    // Drain final chunk's AG8
    if (has_prev) {
        dsv41_flat8_wait7(my_base, rank, flag_off, prev_slot, DSV41_FLAT8_FLAG_AG8_BASE, prev_ep, tid);
        #pragma unroll
        for (int step = 1; step <= 7; ++step) {
            const int src_r = (rank + step) & 7;
            const int64_t len_q = prev_len[src_r];
            if (len_q > 0) {
                const int64_t tv8 = (len_q + 7) >> 3;
                const int64_t vb = (tv8 * cta) / DSV41_AR_CTAS;
                const int64_t ve = (tv8 * (cta + 1)) / DSV41_AR_CTAS;
                const uint16_t* src = ipc_flat8_bf16_ptr(my_base, ag8_off, prev_slot, src_r, eighth_elems);
                uint16_t* dst = out_bf16 + prev_base + prev_start[src_r];
                dsv41_hier_copy_vec8(src, dst, len_q, vb, ve, tid);
            }
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// Kernel 5B: 2-Stage Chunk-Pipelined Flat 8-Way Block-32 OCP FP8-on-the-Wire All-Reduce
//   Designed specifically for FP8-only DeepSeek-V4.1 on single-switch 8x R9700 (gfx1201)!
//   Wire Format: Per-32-element block -> 32B OCP FP8 E4M3FN + 2B ceil-BF16 scale = 34B vs 64B BF16
//                -> 1.88x PCIe bandwidth savings (~0.93 N effective BF16 traffic vs 1.75 N)!
//   Hardware:    1 Wave32 (32 lanes) per 32-element block -> zero LDS, HW v_cvt_pk_fp8_f32!
//   Exactness:   Owner writes identical dequantized BF16 locally -> bit-identical across all 8 GPUs!
// ---------------------------------------------------------------------------
__device__ __forceinline__ float dsv41_flat8_wave32_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor(v, off, 32));
    }
    return v;
}

__device__ __forceinline__ void dsv41_flat8_quant32_push(
    const uint16_t* __restrict__ src_bf16,
    uint8_t* __restrict__ dst_fp8,
    uint16_t* __restrict__ dst_sc,
    int64_t len_q,
    int64_t blk_beg,
    int64_t blk_end,
    int wave_id,
    int lane
) {
    constexpr int NUM_WAVES = DSV41_AR_THREADS / 32;  // 8 waves/CTA
    for (int64_t b = blk_beg + wave_id; b < blk_end; b += NUM_WAVES) {
        const int64_t off = b * 32 + lane;
        const float val = (off < len_q) ? bf16_bits_to_f32(src_bf16[off]) : 0.0f;
        const float amax = dsv41_flat8_wave32_max(fabsf(val));
        const uint16_t sc_bf16 = (amax > 1e-12f) ? f32_to_bf16_bits_ceil_pos(amax / DSV41_FP8_E4M3_MAX) : 0u;
        const float sc = bf16_bits_to_f32(sc_bf16);
        const float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        const uint8_t q8 = (off < len_q && sc > 0.0f) ? f32_to_fp8_e4m3fn(val * inv_sc) : 0u;
        // Coalesced 32-byte wave write across 32 lanes (1 byte/lane contiguous in L2/WC buffer)
        dst_fp8[b * 32 + lane] = q8;
        if (lane == 0) {
            dst_sc[b] = sc_bf16;
        }
    }
}

__device__ __forceinline__ void dsv41_flat8_dequant32_copy(
    const uint8_t* __restrict__ src_fp8,
    const uint16_t* __restrict__ src_sc,
    uint16_t* __restrict__ dst_bf16,
    int64_t len_q,
    int64_t blk_beg,
    int64_t blk_end,
    int wave_id,
    int lane
) {
    constexpr int NUM_WAVES = DSV41_AR_THREADS / 32;
    for (int64_t b = blk_beg + wave_id; b < blk_end; b += NUM_WAVES) {
        const int64_t off = b * 32 + lane;
        if (off < len_q) {
            const float sc = bf16_bits_to_f32(src_sc[b]);
            const float v = fp8_e4m3fn_to_f32(src_fp8[b * 32 + lane]) * sc;
            dst_bf16[off] = f32_to_bf16_bits_rne(v);
        }
    }
}

__global__ void __launch_bounds__(256, 1)
dsv41_ipc_allreduce_flat8_fp8_w32_kernel(
    const uint16_t* __restrict__ in_bf16,
    uint16_t* __restrict__ out_bf16,
    const int64_t* __restrict__ peer_ptrs,
    uint32_t* __restrict__ flat8_cta_epochs,
    int64_t total_elems,
    int rank,
    int64_t chunk_elems_cap,
    int64_t eighth_elems,
    int64_t rs8_off,
    int64_t ag8_off,
    int64_t flag_off
) {
    const int tid = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane = tid & 31;
    const int cta = blockIdx.x;
    constexpr int NUM_WAVES = DSV41_AR_THREADS / 32;

    uint8_t* peer_bases[DSV41_AR_MAX_RANKS];
    #pragma unroll
    for (int p = 0; p < DSV41_AR_MAX_RANKS; ++p) {
        peer_bases[p] = reinterpret_cast<uint8_t*>(peer_ptrs[p]);
    }
    uint8_t* my_base = peer_bases[rank];

    bool has_prev = false;
    int64_t prev_base = 0;
    uint32_t prev_ep = 0;
    int prev_slot = 0;
    int64_t prev_start[8], prev_len[8];

    for (int64_t chunk_base = 0; chunk_base < total_elems; chunk_base += chunk_elems_cap) {
        const int64_t chunk_elems = min(chunk_elems_cap, total_elems - chunk_base);
        const uint32_t ep = dsv41_ipc_next_epoch(flat8_cta_epochs, tid);
        const int slot = static_cast<int>(ep & (DSV41_AR_SLOTS - 1));

        int64_t e_start[8], e_len[8];
        #pragma unroll
        for (int q = 0; q < 8; ++q) {
            ipc_flat8_eighth_bounds(chunk_elems, q, e_start[q], e_len[q]);
        }

        // Phase 1: Quantize to Block-32 OCP FP8 + BF16 scale and push staggered across switch
        #pragma unroll
        for (int step = 1; step <= 7; ++step) {
            const int q = (rank + step) & 7;
            const int64_t len_q = e_len[q];
            if (len_q > 0) {
                const int64_t nblk = (len_q + 31) >> 5;
                const int64_t bb = (nblk * cta) / DSV41_AR_CTAS;
                const int64_t be = (nblk * (cta + 1)) / DSV41_AR_CTAS;
                dsv41_flat8_quant32_push(
                    in_bf16 + chunk_base + e_start[q],
                    ipc_flat8_fp8_data_ptr(peer_bases[q], rs8_off, slot, rank, eighth_elems),
                    ipc_flat8_fp8_scale_ptr(peer_bases[q], rs8_off, slot, rank, eighth_elems),
                    len_q, bb, be, wave_id, lane
                );
            }
        }
        __threadfence_system();
        __syncthreads();
        dsv41_flat8_signal7(peer_bases, rank, flag_off, slot, DSV41_FLAT8_FLAG_RS8_BASE, ep, tid);

        // 2-Stage Pipeline: Dequantize & copy previous chunk's AG8 while current RS8 is in flight!
        if (has_prev) {
            dsv41_flat8_wait7(my_base, rank, flag_off, prev_slot, DSV41_FLAT8_FLAG_AG8_BASE, prev_ep, tid);
            #pragma unroll
            for (int step = 1; step <= 7; ++step) {
                const int src_r = (rank + step) & 7;
                const int64_t len_q = prev_len[src_r];
                if (len_q > 0) {
                    const int64_t nblk = (len_q + 31) >> 5;
                    const int64_t bb = (nblk * cta) / DSV41_AR_CTAS;
                    const int64_t be = (nblk * (cta + 1)) / DSV41_AR_CTAS;
                    dsv41_flat8_dequant32_copy(
                        ipc_flat8_fp8_data_ptr(my_base, ag8_off, prev_slot, src_r, eighth_elems),
                        ipc_flat8_fp8_scale_ptr(my_base, ag8_off, prev_slot, src_r, eighth_elems),
                        out_bf16 + prev_base + prev_start[src_r],
                        len_q, bb, be, wave_id, lane
                    );
                }
            }
            __syncthreads();
        }

        // Wait on current chunk's 7 incoming FP8 RS8 pushes
        dsv41_flat8_wait7(my_base, rank, flag_off, slot, DSV41_FLAT8_FLAG_RS8_BASE, ep, tid);

        // Fused Dequant-Reduce (rank order 0..7 in FP32) + Block-32 FP8 Requant + Staggered AG8 Push
        const int64_t my_start = e_start[rank];
        const int64_t my_len = e_len[rank];
        if (my_len > 0) {
            const int64_t nblk = (my_len + 31) >> 5;
            const int64_t bb = (nblk * cta) / DSV41_AR_CTAS;
            const int64_t be = (nblk * (cta + 1)) / DSV41_AR_CTAS;

            const uint8_t* rs_fp8[8];
            const uint16_t* rs_sc[8];
            #pragma unroll
            for (int src_r = 0; src_r < 8; ++src_r) {
                rs_fp8[src_r] = ipc_flat8_fp8_data_ptr(my_base, rs8_off, slot, src_r, eighth_elems);
                rs_sc[src_r]  = ipc_flat8_fp8_scale_ptr(my_base, rs8_off, slot, src_r, eighth_elems);
            }

            for (int64_t b = bb + wave_id; b < be; b += NUM_WAVES) {
                const int64_t off = b * 32 + lane;
                float sum = 0.0f;
                if (off < my_len) {
                    #pragma unroll
                    for (int src_r = 0; src_r < 8; ++src_r) {
                        if (src_r == rank) {
                            sum += bf16_bits_to_f32(in_bf16[chunk_base + my_start + off]);
                        } else {
                            const float sc = bf16_bits_to_f32(rs_sc[src_r][b]);
                            sum += fp8_e4m3fn_to_f32(rs_fp8[src_r][b * 32 + lane]) * sc;
                        }
                    }
                }
                const float amax = dsv41_flat8_wave32_max(fabsf(sum));
                const uint16_t out_sc_bf16 = (amax > 1e-12f) ? f32_to_bf16_bits_ceil_pos(amax / DSV41_FP8_E4M3_MAX) : 0u;
                const float out_sc = bf16_bits_to_f32(out_sc_bf16);
                const float inv_sc = (out_sc > 0.0f) ? (1.0f / out_sc) : 0.0f;
                const uint8_t q8 = (off < my_len && out_sc > 0.0f) ? f32_to_fp8_e4m3fn(sum * inv_sc) : 0u;

                // Owner writes exact same dequantized BF16 locally -> bit-identical on all 8 GPUs!
                if (off < my_len) {
                    out_bf16[chunk_base + my_start + off] = f32_to_bf16_bits_rne(fp8_e4m3fn_to_f32(q8) * out_sc);
                }
                #pragma unroll
                for (int step = 1; step <= 7; ++step) {
                    const int dst_r = (rank + step) & 7;
                    ipc_flat8_fp8_data_ptr(peer_bases[dst_r], ag8_off, slot, rank, eighth_elems)[b * 32 + lane] = q8;
                    if (lane == 0) {
                        ipc_flat8_fp8_scale_ptr(peer_bases[dst_r], ag8_off, slot, rank, eighth_elems)[b] = out_sc_bf16;
                    }
                }
            }
        }
        __threadfence_system();
        __syncthreads();
        dsv41_flat8_signal7(peer_bases, rank, flag_off, slot, DSV41_FLAT8_FLAG_AG8_BASE, ep, tid);

        has_prev = true;
        prev_base = chunk_base;
        prev_ep = ep;
        prev_slot = slot;
        #pragma unroll
        for (int q = 0; q < 8; ++q) {
            prev_start[q] = e_start[q];
            prev_len[q] = e_len[q];
        }
    }

    // Drain final chunk's FP8 AG8
    if (has_prev) {
        dsv41_flat8_wait7(my_base, rank, flag_off, prev_slot, DSV41_FLAT8_FLAG_AG8_BASE, prev_ep, tid);
        #pragma unroll
        for (int step = 1; step <= 7; ++step) {
            const int src_r = (rank + step) & 7;
            const int64_t len_q = prev_len[src_r];
            if (len_q > 0) {
                const int64_t nblk = (len_q + 31) >> 5;
                const int64_t bb = (nblk * cta) / DSV41_AR_CTAS;
                const int64_t be = (nblk * (cta + 1)) / DSV41_AR_CTAS;
                dsv41_flat8_dequant32_copy(
                    ipc_flat8_fp8_data_ptr(my_base, ag8_off, prev_slot, src_r, eighth_elems),
                    ipc_flat8_fp8_scale_ptr(my_base, ag8_off, prev_slot, src_r, eighth_elems),
                    out_bf16 + prev_base + prev_start[src_r],
                    len_q, bb, be, wave_id, lane
                );
            }
        }
        __syncthreads();
    }
}

void launch_dsv41_ipc_allreduce_flat8_bf16_w32(
    const uint16_t* in_bf16, uint16_t* out_bf16,
    const int64_t* peer_ptrs, uint32_t* flat8_cta_epochs,
    int64_t total_elems, int rank,
    int64_t chunk_elems_cap, int64_t eighth_elems,
    int64_t rs8_off, int64_t ag8_off, int64_t flag_off,
    hipStream_t stream
) {
    if (total_elems <= 0) return;
    hipLaunchKernelGGL(
        dsv41_ipc_allreduce_flat8_bf16_w32_kernel,
        dim3(DSV41_AR_CTAS), dim3(DSV41_AR_THREADS), 0, stream,
        in_bf16, out_bf16, peer_ptrs, flat8_cta_epochs,
        total_elems, rank, chunk_elems_cap, eighth_elems, rs8_off, ag8_off, flag_off
    );
}

void launch_dsv41_ipc_allreduce_flat8_fp8_w32(
    const uint16_t* in_bf16, uint16_t* out_bf16,
    const int64_t* peer_ptrs, uint32_t* flat8_cta_epochs,
    int64_t total_elems, int rank,
    int64_t chunk_elems_cap, int64_t eighth_elems,
    int64_t rs8_off, int64_t ag8_off, int64_t flag_off,
    hipStream_t stream
) {
    if (total_elems <= 0) return;
    hipLaunchKernelGGL(
        dsv41_ipc_allreduce_flat8_fp8_w32_kernel,
        dim3(DSV41_AR_CTAS), dim3(DSV41_AR_THREADS), 0, stream,
        in_bf16, out_bf16, peer_ptrs, flat8_cta_epochs,
        total_elems, rank, chunk_elems_cap, eighth_elems, rs8_off, ag8_off, flag_off
    );
}


// ---------------------------------------------------------------------------
// Kernel 6: Persistent 64-CTA 1-Shot Staggered IPC All-Gather (BF16, Zero Extra VRAM)
//   - `gather_dim == 0` (dim=0):  `in [R, C]` -> `out [tp_size * R, C]`
//   - `gather_dim == 1` (dim=-1): `in [M, C]` -> `out [M, tp_size * C]`
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 1)
dsv41_ipc_allgather_bf16_w32_kernel(
    const uint16_t* __restrict__ in_bf16,
    uint16_t* __restrict__ out_bf16,
    const int64_t* __restrict__ peer_ptrs,
    uint32_t* __restrict__ ag_cta_epochs,
    int64_t M,
    int64_t C,
    int gather_dim,
    int rank,
    int tp_size,
    int64_t ag_base_off,
    int64_t per_rank_slot_elems,
    int64_t flag_off
) {
    const int tid = threadIdx.x;
    const int cta = blockIdx.x;

    uint8_t* peer_bases[DSV41_AR_MAX_RANKS];
    #pragma unroll
    for (int p = 0; p < DSV41_AR_MAX_RANKS; ++p) {
        peer_bases[p] = (p < tp_size) ? reinterpret_cast<uint8_t*>(peer_ptrs[p]) : nullptr;
    }
    uint8_t* my_base = peer_bases[rank];
    const int num_remote = tp_size - 1;

    if (gather_dim == 0) {
        const int64_t n_local = M * C;
        for (int64_t base = 0; base < n_local; base += per_rank_slot_elems) {
            const int64_t clen = min(per_rank_slot_elems, n_local - base);
            const uint32_t ep = dsv41_ipc_next_epoch(ag_cta_epochs, tid);
            const int slot = static_cast<int>(ep & (DSV41_AR_SLOTS - 1));
            const int64_t tv8 = (clen + 7) >> 3;
            const int64_t vb = (tv8 * cta) / DSV41_AR_CTAS;
            const int64_t ve = (tv8 * (cta + 1)) / DSV41_AR_CTAS;

            dsv41_hier_copy_vec8(
                in_bf16 + base,
                out_bf16 + static_cast<int64_t>(rank) * n_local + base,
                clen, vb, ve, tid
            );

            for (int step = 1; step < tp_size; ++step) {
                const int dst_r = (rank + step) % tp_size;
                uint16_t* dst = ipc_ag_slot_ptr(peer_bases[dst_r], ag_base_off, slot, rank, tp_size, per_rank_slot_elems);
                dsv41_hier_copy_vec8(in_bf16 + base, dst, clen, vb, ve, tid);
            }
            __threadfence_system();
            __syncthreads();

            if (tid < num_remote) {
                const int dst_r = (rank + 1 + tid) % tp_size;
                uint32_t* f = ipc_hier_flag_ptr(peer_bases[dst_r], flag_off, slot, cta, DSV41_FLAT8_FLAG_RS8_BASE + rank);
                __hip_atomic_store(f, ep, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            }
            if (tid < num_remote) {
                const int src_r = (rank + 1 + tid) % tp_size;
                uint32_t* f = ipc_hier_flag_ptr(my_base, flag_off, slot, cta, DSV41_FLAT8_FLAG_RS8_BASE + src_r);
                while (static_cast<int32_t>(
                           __hip_atomic_load(f, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) - ep) < 0) {
                }
            }
            __syncthreads();

            for (int step = 1; step < tp_size; ++step) {
                const int src_r = (rank + step) % tp_size;
                const uint16_t* src = ipc_ag_slot_ptr(my_base, ag_base_off, slot, src_r, tp_size, per_rank_slot_elems);
                dsv41_hier_copy_vec8(
                    src,
                    out_bf16 + static_cast<int64_t>(src_r) * n_local + base,
                    clen, vb, ve, tid
                );
            }
            __syncthreads();
        }
        return;
    }

    const int64_t out_C = static_cast<int64_t>(tp_size) * C;
    const int64_t chunk_m = (C <= per_rank_slot_elems) ? max(static_cast<int64_t>(1), per_rank_slot_elems / C) : 1;
    const int64_t chunk_c = min(C, per_rank_slot_elems);

    for (int64_t m_base = 0; m_base < M; m_base += chunk_m) {
        const int64_t cur_m = min(chunk_m, M - m_base);
        for (int64_t c_base = 0; c_base < C; c_base += chunk_c) {
            const int64_t cur_c = min(chunk_c, C - c_base);
            const uint32_t ep = dsv41_ipc_next_epoch(ag_cta_epochs, tid);
            const int slot = static_cast<int>(ep & (DSV41_AR_SLOTS - 1));

            const int64_t row_v8 = (cur_c + 7) >> 3;
            const int64_t total_v8 = cur_m * row_v8;
            const int64_t vb = (total_v8 * cta) / DSV41_AR_CTAS;
            const int64_t ve = (total_v8 * (cta + 1)) / DSV41_AR_CTAS;

            for (int64_t v = vb + tid; v < ve; v += DSV41_AR_THREADS) {
                const int64_t r = v / row_v8;
                const int64_t col_off = (v % row_v8) * 8;
                const uint16_t* src = in_bf16 + (m_base + r) * C + c_base + col_off;
                uint16_t* local_out = out_bf16 + (m_base + r) * out_C + static_cast<int64_t>(rank) * C + c_base + col_off;
                const int64_t slot_off = r * cur_c + col_off;

                if (col_off + 8 <= cur_c) {
                    uint4 pkt;
                    std::memcpy(&pkt, src, sizeof(uint4));
                    std::memcpy(local_out, &pkt, sizeof(uint4));
                    for (int step = 1; step < tp_size; ++step) {
                        const int dst_r = (rank + step) % tp_size;
                        uint16_t* dst = ipc_ag_slot_ptr(peer_bases[dst_r], ag_base_off, slot, rank, tp_size, per_rank_slot_elems) + slot_off;
                        std::memcpy(dst, &pkt, sizeof(uint4));
                    }
                } else {
                    for (int64_t j = 0; j < 8 && (col_off + j) < cur_c; ++j) {
                        const uint16_t val = src[j];
                        local_out[j] = val;
                        for (int step = 1; step < tp_size; ++step) {
                            const int dst_r = (rank + step) % tp_size;
                            ipc_ag_slot_ptr(peer_bases[dst_r], ag_base_off, slot, rank, tp_size, per_rank_slot_elems)[slot_off + j] = val;
                        }
                    }
                }
            }

            __threadfence_system();
            __syncthreads();

            if (tid < num_remote) {
                const int dst_r = (rank + 1 + tid) % tp_size;
                uint32_t* f = ipc_hier_flag_ptr(peer_bases[dst_r], flag_off, slot, cta, DSV41_FLAT8_FLAG_RS8_BASE + rank);
                __hip_atomic_store(f, ep, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            }
            if (tid < num_remote) {
                const int src_r = (rank + 1 + tid) % tp_size;
                uint32_t* f = ipc_hier_flag_ptr(my_base, flag_off, slot, cta, DSV41_FLAT8_FLAG_RS8_BASE + src_r);
                while (static_cast<int32_t>(
                           __hip_atomic_load(f, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) - ep) < 0) {
                }
            }
            __syncthreads();

            for (int step = 1; step < tp_size; ++step) {
                const int src_r = (rank + step) % tp_size;
                const uint16_t* src_base = ipc_ag_slot_ptr(my_base, ag_base_off, slot, src_r, tp_size, per_rank_slot_elems);
                for (int64_t v = vb + tid; v < ve; v += DSV41_AR_THREADS) {
                    const int64_t r = v / row_v8;
                    const int64_t col_off = (v % row_v8) * 8;
                    const uint16_t* s_ptr = src_base + r * cur_c + col_off;
                    uint16_t* d_ptr = out_bf16 + (m_base + r) * out_C + static_cast<int64_t>(src_r) * C + c_base + col_off;
                    if (col_off + 8 <= cur_c) {
                        uint4 pkt;
                        std::memcpy(&pkt, s_ptr, sizeof(uint4));
                        std::memcpy(d_ptr, &pkt, sizeof(uint4));
                    } else {
                        for (int64_t j = 0; j < 8 && (col_off + j) < cur_c; ++j) {
                            d_ptr[j] = s_ptr[j];
                        }
                    }
                }
            }
            __syncthreads();
        }
    }
}

void launch_dsv41_ipc_allgather_bf16_w32(
    const uint16_t* in_bf16, uint16_t* out_bf16,
    const int64_t* peer_ptrs, uint32_t* ag_cta_epochs,
    int64_t M, int64_t C, int gather_dim, int rank, int tp_size,
    int64_t ag_base_off, int64_t per_rank_slot_elems, int64_t flag_off,
    hipStream_t stream
) {
    if (M <= 0 || C <= 0) return;
    hipLaunchKernelGGL(
        dsv41_ipc_allgather_bf16_w32_kernel,
        dim3(DSV41_AR_CTAS), dim3(DSV41_AR_THREADS), 0, stream,
        in_bf16, out_bf16, peer_ptrs, ag_cta_epochs,
        M, C, gather_dim, rank, tp_size, ag_base_off, per_rank_slot_elems, flag_off
    );
}

// Raw HIP IPC runtime helpers (zero AITER dependency!)
int ipc_alloc_uncached_raw(int64_t nbytes, int64_t& out_ptr, uint8_t out_handle[64]) {
    void* ptr = nullptr;
    hipError_t err = hipExtMallocWithFlags(&ptr, static_cast<size_t>(nbytes), hipDeviceMallocUncached);
    if (err != hipSuccess || ptr == nullptr) {
        return static_cast<int>(err == hipSuccess ? hipErrorOutOfMemory : err);
    }
    err = hipMemset(ptr, 0, static_cast<size_t>(nbytes));
    if (err != hipSuccess) {
        (void)hipFree(ptr);
        return static_cast<int>(err);
    }
    err = hipDeviceSynchronize();
    if (err != hipSuccess) {
        (void)hipFree(ptr);
        return static_cast<int>(err);
    }
    hipIpcMemHandle_t handle{};
    err = hipIpcGetMemHandle(&handle, ptr);
    if (err != hipSuccess) {
        (void)hipFree(ptr);
        return static_cast<int>(err);
    }
    static_assert(sizeof(hipIpcMemHandle_t) == 64, "Expected 64-byte hipIpcMemHandle_t");
    std::memcpy(out_handle, &handle, 64);
    out_ptr = reinterpret_cast<int64_t>(ptr);
    return 0;
}

int ipc_open_handle_raw(const uint8_t in_handle[64], int64_t& out_peer_ptr) {
    hipIpcMemHandle_t handle{};
    std::memcpy(&handle, in_handle, 64);
    void* peer_ptr = nullptr;
    hipError_t err = hipIpcOpenMemHandle(&peer_ptr, handle, hipIpcMemLazyEnablePeerAccess);
    if (err != hipSuccess || peer_ptr == nullptr) {
        return static_cast<int>(err == hipSuccess ? hipErrorInvalidValue : err);
    }
    out_peer_ptr = reinterpret_cast<int64_t>(peer_ptr);
    return 0;
}

int ipc_enable_p2p_raw(int peer_device) {
    int cur = -1;
    hipError_t err = hipGetDevice(&cur);
    if (err != hipSuccess) return static_cast<int>(err);
    if (cur == peer_device) return 0;
    int can = 0;
    err = hipDeviceCanAccessPeer(&can, cur, peer_device);
    if (err != hipSuccess || !can) return -1;
    err = hipDeviceEnablePeerAccess(peer_device, 0);
    if (err == hipErrorPeerAccessAlreadyEnabled) {
        (void)hipGetLastError();
        return 0;
    }
    return static_cast<int>(err);
}

void ipc_close_handle_raw(int64_t peer_ptr) {
    if (peer_ptr != 0) {
        (void)hipIpcCloseMemHandle(reinterpret_cast<void*>(peer_ptr));
    }
}

void ipc_free_uncached_raw(int64_t local_ptr) {
    if (local_ptr != 0) {
        (void)hipFree(reinterpret_cast<void*>(local_ptr));
    }
}

}  // namespace dsv41_rdna4_p2
