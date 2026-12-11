#pragma once

#include <cstdint>
#include <cstring>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define DSV41_AR_HD __host__ __device__ __forceinline__
#else
#define DSV41_AR_HD inline
#endif

namespace dsv41_rdna4_p2 {

// Persistent 64-CTA IPC All-Reduce geometry for 8x Radeon AI PRO R9700 (gfx1201)
// Supports BOTH:
//   - Two 4-GPU PCIe switches (`hier4x2`: 3-hop 4+4, 0.25 N cross-bridge)
//   - Single non-blocking 8-GPU PCIe Gen5 switch (`flat8`: 2-stage chunk-pipelined
//     RS8 + AG8 in BF16 lossless OR Block-32 OCP FP8-on-the-wire @ 1.88x less traffic!)
constexpr int DSV41_AR_MAX_RANKS = 8;
constexpr int DSV41_AR_ISLAND_SIZE = 4;
constexpr int DSV41_AR_SLOTS = 4;      // 4 ring slots (ep & 3) -> race-free for 2-stage pipelining
constexpr int DSV41_AR_CTAS = 64;      // 1 resident CTA per CU on R9700 (64 CUs) -> deadlock-free
constexpr int DSV41_AR_THREADS = 256;  // 8 Wave32 waves per CTA
constexpr int DSV41_AR_MAX_M = 16;     // Max fused 1-shot decode batch size (default crossover = 8)

// Region B per-(slot, cta) flag layout — 16 uint32 words per CTA per slot:
//   hier4x2: [0..3] RS4, [4] BRIDGE, [5..8] AG4
//   flat8:   [0..7] RS8, [8..15] AG8
constexpr int DSV41_HIER_FLAG_WORDS_PER_CTA = 16;
constexpr int DSV41_HIER_FLAG_RS4_BASE = 0;
constexpr int DSV41_HIER_FLAG_BRIDGE = 4;
constexpr int DSV41_HIER_FLAG_AG4_BASE = 5;
constexpr int DSV41_FLAT8_FLAG_RS8_BASE = 0;
constexpr int DSV41_FLAT8_FLAG_AG8_BASE = 8;

DSV41_AR_HD int64_t ipc_ar_align_up(int64_t val, int64_t align) {
    return ((val + align - 1) / align) * align;
}

struct IpcArUnifiedLayout {
    // Region A: 1-Shot Decode (offset 0)
    int64_t one_shot_slot_elems;
    int64_t one_shot_flag_off;
    // Region B: Shared Prefill Ring (reused by both `hier4x2` and `flat8` BF16/FP8!)
    int64_t hier_chunk_elems;     // multiple of 256 (8 eighths x 32-elem FP8 block)
    int64_t hier_quarter_elems;   // >= hier_chunk_elems / 4, multiple of 64
    int64_t flat8_eighth_elems;   // >= hier_chunk_elems / 8, multiple of 32 (<= hier_quarter_elems / 2)
    int64_t hier_base_off;
    int64_t hier_rs4_off;         // also Flat-8 RS8 base (4 x 8 x eighth_elems x 2B == 5.00 MiB)
    int64_t hier_bridge_off;      // used by hier4x2 only
    int64_t hier_ag4_off;         // also Flat-8 AG8 base (4 x 8 x eighth_elems x 2B == 5.00 MiB)
    int64_t hier_flag_off;        // 16 uint32 words per (slot, cta) -> 16 KiB
    int64_t total_bytes;
};

DSV41_AR_HD IpcArUnifiedLayout ipc_ar_compute_unified_layout(
    int tp_size,
    int64_t one_shot_max_elems,
    int64_t hier_chunk_elems_req
) {
    IpcArUnifiedLayout L{};
    // Region A: 1-Shot Decode
    L.one_shot_slot_elems = ipc_ar_align_up(one_shot_max_elems, 64);
    int64_t os_data_bytes = static_cast<int64_t>(DSV41_AR_SLOTS) * tp_size * L.one_shot_slot_elems * 2;
    L.one_shot_flag_off = ipc_ar_align_up(os_data_bytes, 4096);
    int64_t os_flag_bytes = static_cast<int64_t>(DSV41_AR_SLOTS) * DSV41_AR_CTAS * DSV41_AR_MAX_RANKS * 4;
    L.hier_base_off = ipc_ar_align_up(L.one_shot_flag_off + os_flag_bytes, 4096);

    // Region B: Prefill Ring (256-elem aligned chunk -> exact 8x32 eighths & 4x64 quarters)
    L.hier_chunk_elems = ipc_ar_align_up(hier_chunk_elems_req, 256);
    L.hier_quarter_elems = ipc_ar_align_up(L.hier_chunk_elems / DSV41_AR_ISLAND_SIZE, 64);
    L.flat8_eighth_elems = L.hier_quarter_elems / 2;  // exact half -> 8 * eighth == 4 * quarter!

    int64_t rs_bytes     = static_cast<int64_t>(DSV41_AR_SLOTS) * DSV41_AR_ISLAND_SIZE * L.hier_quarter_elems * 2;
    int64_t bridge_bytes = static_cast<int64_t>(DSV41_AR_SLOTS) * L.hier_quarter_elems * 2;
    int64_t ag_bytes     = static_cast<int64_t>(DSV41_AR_SLOTS) * DSV41_AR_ISLAND_SIZE * L.hier_quarter_elems * 2;
    int64_t hflag_bytes  = static_cast<int64_t>(DSV41_AR_SLOTS) * DSV41_AR_CTAS * DSV41_HIER_FLAG_WORDS_PER_CTA * 4;

    L.hier_rs4_off    = L.hier_base_off;
    L.hier_bridge_off = ipc_ar_align_up(L.hier_rs4_off + rs_bytes, 4096);
    L.hier_ag4_off    = ipc_ar_align_up(L.hier_bridge_off + bridge_bytes, 4096);
    L.hier_flag_off   = ipc_ar_align_up(L.hier_ag4_off + ag_bytes, 4096);
    L.total_bytes     = ipc_ar_align_up(L.hier_flag_off + hflag_bytes, 4096);
    return L;
}

DSV41_AR_HD void ipc_ar_compute_layout(
    int tp_size,
    int64_t max_elems,
    int64_t& out_slot_elems,
    int64_t& out_flag_offset_bytes,
    int64_t& out_total_bytes
) {
    IpcArUnifiedLayout L = ipc_ar_compute_unified_layout(tp_size, max_elems, 128LL * 5120LL);
    out_slot_elems = L.one_shot_slot_elems;
    out_flag_offset_bytes = L.one_shot_flag_off;
    out_total_bytes = L.total_bytes;
}

// Region A (1-Shot) pointer helpers
DSV41_AR_HD uint16_t* ipc_ar_data_ptr(
    uint8_t* peer_base, int slot, int src_rank, int tp_size, int64_t slot_elems
) {
    return reinterpret_cast<uint16_t*>(peer_base)
         + (static_cast<int64_t>(slot) * tp_size + src_rank) * slot_elems;
}

DSV41_AR_HD uint32_t* ipc_ar_flag_ptr(
    uint8_t* peer_base, int64_t flag_offset_bytes, int slot, int cta_id, int src_rank
) {
    return reinterpret_cast<uint32_t*>(peer_base + flag_offset_bytes)
         + ((static_cast<int64_t>(slot) * DSV41_AR_CTAS + cta_id) * DSV41_AR_MAX_RANKS + src_rank);
}

// Region B (Hierarchical 4+4) pointer helpers
DSV41_AR_HD uint16_t* ipc_hier_rs4_ptr(
    uint8_t* peer_base, int64_t rs4_off, int slot, int src_local_r, int64_t q_elems
) {
    return reinterpret_cast<uint16_t*>(peer_base + rs4_off)
         + (static_cast<int64_t>(slot) * DSV41_AR_ISLAND_SIZE + src_local_r) * q_elems;
}

DSV41_AR_HD uint16_t* ipc_hier_bridge_ptr(
    uint8_t* peer_base, int64_t bridge_off, int slot, int64_t q_elems
) {
    return reinterpret_cast<uint16_t*>(peer_base + bridge_off)
         + static_cast<int64_t>(slot) * q_elems;
}

DSV41_AR_HD uint16_t* ipc_hier_ag4_ptr(
    uint8_t* peer_base, int64_t ag4_off, int slot, int src_local_r, int64_t q_elems
) {
    return reinterpret_cast<uint16_t*>(peer_base + ag4_off)
         + (static_cast<int64_t>(slot) * DSV41_AR_ISLAND_SIZE + src_local_r) * q_elems;
}

DSV41_AR_HD uint32_t* ipc_hier_flag_ptr(
    uint8_t* peer_base, int64_t hier_flag_off, int slot, int cta_id, int flag_idx
) {
    return reinterpret_cast<uint32_t*>(peer_base + hier_flag_off)
         + ((static_cast<int64_t>(slot) * DSV41_AR_CTAS + cta_id) * DSV41_HIER_FLAG_WORDS_PER_CTA + flag_idx);
}

DSV41_AR_HD void ipc_hier_quarter_bounds(
    int64_t chunk_elems, int q, int64_t& out_start, int64_t& out_len
) {
    int64_t q_step = ipc_ar_align_up((chunk_elems + 3) / 4, 8);
    int64_t s = static_cast<int64_t>(q) * q_step;
    int64_t e = s + q_step;
    if (s > chunk_elems) s = chunk_elems;
    if (e > chunk_elems) e = chunk_elems;
    out_start = s;
    out_len = e - s;
}

// Region B (Flat 8-Way) pointer helpers — exact overlay on RS/AG buffers (zero extra VRAM!)
DSV41_AR_HD uint16_t* ipc_flat8_bf16_ptr(
    uint8_t* peer_base, int64_t region_off, int slot, int src_rank, int64_t eighth_elems
) {
    return reinterpret_cast<uint16_t*>(peer_base + region_off)
         + (static_cast<int64_t>(slot) * DSV41_AR_MAX_RANKS + src_rank) * eighth_elems;
}

// Flat-8 Block-32 OCP FP8 sub-slot layout inside each `2 * eighth_elems`-byte entry:
//   [0 .. eighth_elems)                                 -> FP8 E4M3FN bytes (32B aligned)
//   [eighth_elems .. eighth_elems + 2*(eighth_elems/32)) -> BF16 per-32 scales (2B aligned)
DSV41_AR_HD uint8_t* ipc_flat8_fp8_data_ptr(
    uint8_t* peer_base, int64_t region_off, int slot, int src_rank, int64_t eighth_elems
) {
    return peer_base + region_off
         + (static_cast<int64_t>(slot) * DSV41_AR_MAX_RANKS + src_rank) * (eighth_elems * 2);
}

DSV41_AR_HD uint16_t* ipc_flat8_fp8_scale_ptr(
    uint8_t* peer_base, int64_t region_off, int slot, int src_rank, int64_t eighth_elems
) {
    return reinterpret_cast<uint16_t*>(
        ipc_flat8_fp8_data_ptr(peer_base, region_off, slot, src_rank, eighth_elems) + eighth_elems
    );
}

// 32-element aligned eighth partition (1 Wave32 FP8 block / 4 uint4 packets)
DSV41_AR_HD void ipc_flat8_eighth_bounds(
    int64_t chunk_elems, int q, int64_t& out_start, int64_t& out_len
) {
    int64_t e_step = ipc_ar_align_up((chunk_elems + 7) / 8, 32);
    int64_t s = static_cast<int64_t>(q) * e_step;
    int64_t e = s + e_step;
    if (s > chunk_elems) s = chunk_elems;
    if (e > chunk_elems) e = chunk_elems;
    out_start = s;
    out_len = e - s;
}


// Region B All-Gather overlay helpers (zero extra VRAM!):
//   Uses Region B data span `[hier_rs4_off .. hier_flag_off)` (~11.25 MiB at TP8)
//   split into 4 ring slots x tp_size ranks -> 184,320 BF16/rank/slot at TP8!
DSV41_AR_HD int64_t ipc_ag_per_rank_slot_elems(
    int tp_size,
    int64_t hier_rs4_off,
    int64_t hier_flag_off
) {
    const int64_t avail_bytes = hier_flag_off - hier_rs4_off;
    const int64_t raw_elems = avail_bytes / (static_cast<int64_t>(DSV41_AR_SLOTS) * tp_size * 2);
    return (raw_elems / 64) * 64;
}

DSV41_AR_HD uint16_t* ipc_ag_slot_ptr(
    uint8_t* peer_base,
    int64_t ag_base_off,
    int slot,
    int src_rank,
    int tp_size,
    int64_t per_rank_slot_elems
) {
    return reinterpret_cast<uint16_t*>(peer_base + ag_base_off)
         + (static_cast<int64_t>(slot) * tp_size + src_rank) * per_rank_slot_elems;
}

}  // namespace dsv41_rdna4_p2
