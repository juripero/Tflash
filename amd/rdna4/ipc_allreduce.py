"""Unified Uncached HIP IPC All-Reduce Runtime for 8x AMD RDNA4 (gfx1201).

Supports BOTH physical 8-GPU PCIe Gen5 topologies over ONE shared uncached IPC buffer
(~16.3 MiB/GPU, zero extra data VRAM):

  1. Decode (`M <= ar_max_m`, default 8, <= 80 KiB):
       - Staggered Fused Persistent 64-CTA 1-Shot IPC Epilogues (`wo_b`, `moe_stage2 + shared_out`),
         or standalone staggered 1-shot IPC all-reduce (`ipc_allreduce_bf16_w32`).
  2. Prefill on Single 8-GPU PCIe Switch (`VLLM_DSV41_RDNA4_AR_TOPO=flat8` or auto-detected):
       - 2-Stage Chunk-Pipelined Flat 8-Way Staggered 2-Shot (`RS8 + AG8`) IPC All-Reduce:
           * `VLLM_DSV41_RDNA4_AR_WIRE_DTYPE=fp8` (default for FP8-only DeepSeek-V4.1):
             Block-32 OCP FP8 E4M3FN + BF16 ceil-scale (`34 B / 64 B` -> **1.88x PCIe BW savings**,
             ~0.93 N effective BF16 wire traffic, bit-identical across all 8 GPUs!).
           * `VLLM_DSV41_RDNA4_AR_WIRE_DTYPE=bf16`:
             Lossless BF16 2-shot (`1.75 N` traffic, 2 sync hops, 1 BF16 rounding, bit-identical 8x8).
  3. Prefill on Two 4-GPU PCIe Switches (`VLLM_DSV41_RDNA4_AR_TOPO=hier4x2` or auto-detected):
       - Chunked 2-Level Hierarchical (4+4) Push-Based 2-Shot IPC All-Reduce (`0.25 N` cross-bridge,
         4x lower inter-switch traffic than flat 2-shot).

Also hooks `get_tp_group().all_reduce` so every prefill & decode BF16 collective uses the
selected RDNA4 IPC kernel transparently without modifying vLLM core.
"""

from __future__ import annotations

import atexit
import logging
import os
from pathlib import Path
from typing import Any, Optional

import torch
import torch.distributed as dist

from . import is_rdna4_dsv41_arch
from .hip_ops import get_dsv41_hip_extension

logger = logging.getLogger(__name__)

DSV41_AR_MAX_RANKS = 8
DSV41_AR_ISLAND_SIZE = 4
DSV41_AR_SLOTS = 4
DSV41_AR_CTAS = 64
DSV41_HIER_FLAG_WORDS_PER_CTA = 16


def _align_up(val: int, align: int) -> int:
    return ((val + align - 1) // align) * align


def compute_ipc_ar_unified_layout(
    tp_size: int,
    one_shot_max_elems: int,
    hier_chunk_elems_req: int = 128 * 5120,
) -> dict[str, int]:
    """Exact mirror of `ipc_ar_compute_unified_layout` in `dsv41_ipc_ar_common.cuh`."""
    one_shot_slot_elems = _align_up(one_shot_max_elems, 64)
    os_data_bytes = DSV41_AR_SLOTS * tp_size * one_shot_slot_elems * 2
    one_shot_flag_off = _align_up(os_data_bytes, 4096)
    os_flag_bytes = DSV41_AR_SLOTS * DSV41_AR_CTAS * DSV41_AR_MAX_RANKS * 4
    hier_base_off = _align_up(one_shot_flag_off + os_flag_bytes, 4096)

    hier_chunk_elems = _align_up(hier_chunk_elems_req, 256)
    hier_quarter_elems = _align_up(hier_chunk_elems // DSV41_AR_ISLAND_SIZE, 64)
    flat8_eighth_elems = hier_quarter_elems // 2

    rs4_bytes = DSV41_AR_SLOTS * DSV41_AR_ISLAND_SIZE * hier_quarter_elems * 2
    bridge_bytes = DSV41_AR_SLOTS * hier_quarter_elems * 2
    ag4_bytes = DSV41_AR_SLOTS * DSV41_AR_ISLAND_SIZE * hier_quarter_elems * 2
    hflag_bytes = DSV41_AR_SLOTS * DSV41_AR_CTAS * DSV41_HIER_FLAG_WORDS_PER_CTA * 4

    hier_rs4_off = hier_base_off
    hier_bridge_off = _align_up(hier_rs4_off + rs4_bytes, 4096)
    hier_ag4_off = _align_up(hier_bridge_off + bridge_bytes, 4096)
    hier_flag_off = _align_up(hier_ag4_off + ag4_bytes, 4096)
    total_bytes = _align_up(hier_flag_off + hflag_bytes, 4096)

    ag_avail_bytes = hier_flag_off - hier_rs4_off
    ag_per_rank_slot_elems = (ag_avail_bytes // (DSV41_AR_SLOTS * tp_size * 2) // 64) * 64
    return {
        "one_shot_slot_elems": one_shot_slot_elems,
        "one_shot_flag_off": one_shot_flag_off,
        "hier_chunk_elems": hier_chunk_elems,
        "hier_quarter_elems": hier_quarter_elems,
        "flat8_eighth_elems": flat8_eighth_elems,
        "hier_base_off": hier_base_off,
        "hier_rs4_off": hier_rs4_off,
        "hier_bridge_off": hier_bridge_off,
        "hier_ag4_off": hier_ag4_off,
        "hier_flag_off": hier_flag_off,
        "ag_per_rank_slot_elems": ag_per_rank_slot_elems,
        "total_bytes": total_bytes,
    }


def compute_ipc_ar_layout(tp_size: int, max_elems: int) -> tuple[int, int, int]:
    """Backwards-compatible helper returning `(one_shot_slot_elems, one_shot_flag_off, total_bytes)`."""
    L = compute_ipc_ar_unified_layout(tp_size, max_elems)
    return L["one_shot_slot_elems"], L["one_shot_flag_off"], L["total_bytes"]


def parse_switch_islands(tp_size: int, env_value: Optional[str] = None) -> Optional[list[list[int]]]:
    """Parse 4-GPU switch island topology for TP8 (`[4, 4]`) or TP4 (`[4]`)."""
    if tp_size == 2:
        return None
    raw = (
        env_value
        if env_value is not None
        else os.environ.get("VLLM_DSV41_RDNA4_SWITCH_ISLANDS", "")
    ).strip()
    if not raw:
        if tp_size == 8:
            return [[0, 1, 2, 3], [4, 5, 6, 7]]
        if tp_size == 4:
            return [[0, 1, 2, 3]]
        return None

    islands: list[list[int]] = []
    for grp in raw.split(";"):
        grp = grp.strip()
        if not grp:
            continue
        islands.append([int(tok.strip()) for tok in grp.split(",") if tok.strip()])

    expected_num = tp_size // 4
    if len(islands) != expected_num or any(len(isl) != 4 for isl in islands):
        raise ValueError(
            f"VLLM_DSV41_RDNA4_SWITCH_ISLANDS={raw!r} must specify {expected_num} island(s) of 4 ranks for TP={tp_size}"
        )
    flat = [r for isl in islands for r in isl]
    if sorted(flat) != list(range(tp_size)):
        raise ValueError(
            f"VLLM_DSV41_RDNA4_SWITCH_ISLANDS={raw!r} must be a permutation of 0..{tp_size - 1}"
        )
    return islands


def resolve_rank_island(rank: int, islands: Optional[list[list[int]]]) -> tuple[int, int, list[int], Optional[int]]:
    """Return `(island_id, local_r, island_ranks[4], bridge_rank_or_None)` for `rank`."""
    if not islands:
        return 0, 0, [], None
    for isl_id, isl in enumerate(islands):
        if rank in isl:
            lr = isl.index(rank)
            bridge = islands[1 - isl_id][lr] if len(islands) == 2 else None
            return isl_id, lr, list(isl), bridge
    raise ValueError(f"Rank {rank} not present in switch islands {islands}")


def classify_8gpu_link_matrix(weights: list[list[int]]) -> tuple[str, list[list[int]]]:
    """Classify an 8x8 symmetric P2P hop/weight matrix into `flat8` vs `hier4x2` + islands.

    - If all 28 off-diagonal GPU pairs share the same minimum weight -> `('flat8', [[0..3],[4..7]])`.
    - If minimum-weight neighbors partition the 8 GPUs into exactly two 4-GPU cliques ->
      `('hier4x2', [island_0, island_1])`.
    - Otherwise defaults conservatively to `('hier4x2', [[0..3],[4..7]])`.
    """
    if len(weights) != 8 or any(len(row) != 8 for row in weights):
        return "hier4x2", [[0, 1, 2, 3], [4, 5, 6, 7]]

    off_diag = [weights[i][j] for i in range(8) for j in range(i + 1, 8) if weights[i][j] > 0]
    if not off_diag:
        return "hier4x2", [[0, 1, 2, 3], [4, 5, 6, 7]]
    min_w = min(off_diag)
    max_w = max(off_diag)
    if min_w == max_w:
        return "flat8", [[0, 1, 2, 3], [4, 5, 6, 7]]

    # Connected components over minimum-weight (same-switch) links
    visited = [False] * 8
    comps: list[list[int]] = []
    for i in range(8):
        if visited[i]:
            continue
        comp = []
        stack = [i]
        visited[i] = True
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in range(8):
                if not visited[v] and weights[u][v] == min_w:
                    visited[v] = True
                    stack.append(v)
        comps.append(sorted(comp))
    if len(comps) == 2 and len(comps[0]) == 4 and len(comps[1]) == 4:
        comps.sort(key=lambda c: c[0])
        return "hier4x2", comps
    return "hier4x2", [[0, 1, 2, 3], [4, 5, 6, 7]]


def _read_kfd_gpu_link_matrix(tp_size: int, kfd_nodes_dir: Path = Path("/sys/class/kfd/kfd/topology/nodes")) -> Optional[list[list[int]]]:
    """Read pairwise KFD GPU io_link weights from Linux sysfs (best-effort, zero dependencies)."""
    if not kfd_nodes_dir.is_dir():
        return None
    gpu_nodes: list[tuple[int, Path]] = []
    try:
        for node_dir in sorted(kfd_nodes_dir.iterdir(), key=lambda p: int(p.name) if p.name.isdigit() else 999999):
            props_p = node_dir / "properties"
            if not props_p.is_file():
                continue
            props: dict[str, int] = {}
            for line in props_p.read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = line.split()
                if len(parts) == 2 and parts[1].isdigit():
                    props[parts[0]] = int(parts[1])
            if props.get("simd_count", 0) > 0:
                gpu_nodes.append((int(node_dir.name), node_dir))
    except Exception:
        return None

    if len(gpu_nodes) < tp_size:
        return None
    gpu_nodes = gpu_nodes[:tp_size]
    node_to_rank = {nid: r for r, (nid, _) in enumerate(gpu_nodes)}
    mat = [[0] * tp_size for _ in range(tp_size)]
    try:
        for r, (_, node_dir) in enumerate(gpu_nodes):
            links_dir = node_dir / "io_links"
            if not links_dir.is_dir():
                continue
            for ldir in links_dir.iterdir():
                if not ldir.is_dir():
                    continue
                lprops: dict[str, int] = {}
                for line in (ldir / "properties").read_text(encoding="utf-8", errors="ignore").splitlines():
                    parts = line.split()
                    if len(parts) == 2 and parts[1].isdigit():
                        lprops[parts[0]] = int(parts[1])
                dst_node = lprops.get("node_to", -1)
                if dst_node in node_to_rank:
                    dst_r = node_to_rank[dst_node]
                    w = lprops.get("weight", 0)
                    if w > 0:
                        mat[r][dst_r] = w
                        mat[dst_r][r] = w
    except Exception:
        return None
    return mat


def resolve_ar_topology_and_wire(
    tp_size: int,
    topo_env: Optional[str] = None,
    wire_env: Optional[str] = None,
    islands_env: Optional[str] = None,
    kfd_nodes_dir: Path = Path("/sys/class/kfd/kfd/topology/nodes"),
) -> tuple[str, str, Optional[list[list[int]]]]:
    """Resolve `(prefill_topo, wire_dtype, islands)` for TP2 / TP4 / TP8.

    - `VLLM_DSV41_RDNA4_AR_TOPO`: `auto` (default) | `flat8` | `hier4x2`
    - `VLLM_DSV41_RDNA4_AR_WIRE_DTYPE`: `auto` | `fp8` | `bf16`
      (`auto` selects `fp8` for `flat8` — optimized for FP8-only DeepSeek-V4.1 — and `bf16` for `hier4x2`).
    """
    raw_topo = (
        topo_env if topo_env is not None else os.environ.get("VLLM_DSV41_RDNA4_AR_TOPO", "auto")
    ).strip().lower()
    raw_wire = (
        wire_env if wire_env is not None else os.environ.get("VLLM_DSV41_RDNA4_AR_WIRE_DTYPE", "auto")
    ).strip().lower()
    raw_isl = (
        islands_env if islands_env is not None else os.environ.get("VLLM_DSV41_RDNA4_SWITCH_ISLANDS", "")
    ).strip()

    if tp_size == 2:
        return "oneshot", "bf16", None
    if tp_size == 4:
        return "hier4x2", "bf16", parse_switch_islands(4, raw_isl)
    if tp_size != 8:
        return "oneshot", "bf16", None

    if raw_topo == "flat8":
        topo = "flat8"
        islands = parse_switch_islands(8, raw_isl)
    elif raw_topo == "hier4x2":
        topo = "hier4x2"
        islands = parse_switch_islands(8, raw_isl)
    else:
        # `auto`: respect explicit SWITCH_ISLANDS if user specified two 4-GPU switches;
        # otherwise probe KFD io_links to distinguish single-switch (`flat8`) vs 2-switch (`hier4x2`).
        if raw_isl:
            topo = "hier4x2"
            islands = parse_switch_islands(8, raw_isl)
        else:
            mat = _read_kfd_gpu_link_matrix(8, kfd_nodes_dir=kfd_nodes_dir)
            if mat is not None:
                topo, islands = classify_8gpu_link_matrix(mat)
            else:
                topo, islands = "hier4x2", [[0, 1, 2, 3], [4, 5, 6, 7]]

    if raw_wire in ("fp8", "bf16"):
        wire = raw_wire
    else:
        wire = "fp8" if topo == "flat8" else "bf16"
    return topo, wire, islands


def _tp_consensus(ok: bool, cpu_group: Any) -> bool:
    if cpu_group is None:
        return ok
    flag = torch.tensor([1 if ok else 0], dtype=torch.int32)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=cpu_group)
    return bool(flag.item())


def _is_stream_capturing() -> bool:
    try:
        return bool(torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())
    except Exception:
        return False


def _is_torch_compiling() -> bool:
    try:
        compiler = getattr(torch, "compiler", None)
        return bool(compiler is not None and compiler.is_compiling())
    except Exception:
        return False


class RDNA4IpcAllReduce:
    """Per-rank unified HIP IPC All-Reduce descriptor (1-shot decode + flat8/hier4x2 prefill)."""

    def __init__(
        self,
        rank: int,
        tp_size: int,
        device: torch.device,
        max_m: int,
        max_h: int,
        ext: Any,
        peer_ptrs: torch.Tensor,
        cta_epochs: torch.Tensor,
        local_ptr: int,
        opened_ptrs: list[int],
        slot_elems: int,
        flag_offset_bytes: int,
        hier_peer_ptrs: Optional[torch.Tensor] = None,
        hier_cta_epochs: Optional[torch.Tensor] = None,
        island_id: int = 0,
        local_r: int = 0,
        has_bridge: bool = False,
        hier_layout: Optional[dict[str, int]] = None,
        prefill_max_elems: int = 64 * 1024 * 1024,
        prefill_topo: str = "hier4x2",
        wire_dtype: str = "bf16",
        fp8_wire_min_m: int = 128,
        ag_max_elems: int = 4 * 1024 * 1024,
        tp_group_id: Optional[int] = None,
    ):
        self.rank = rank
        self.tp_size = tp_size
        self.device = device
        self.max_m = max_m
        self.max_h = max_h
        self.one_shot_max_elems = max_m * max_h
        self.prefill_max_elems = prefill_max_elems
        self.ext = ext
        self.peer_ptrs = peer_ptrs
        self.cta_epochs = cta_epochs
        self._local_ptr = local_ptr
        self._opened_ptrs = opened_ptrs
        self.slot_elems = slot_elems
        self.flag_offset_bytes = flag_offset_bytes

        # Region B: shared between `flat8` (single 8-GPU switch) and `hier4x2` (two 4-GPU switches)
        self.hier_peer_ptrs = hier_peer_ptrs
        self.hier_cta_epochs = hier_cta_epochs
        self.island_id = island_id
        self.local_r = local_r
        self.has_bridge = has_bridge
        self.hier_layout = hier_layout or compute_ipc_ar_unified_layout(tp_size, slot_elems)
        self.prefill_topo = prefill_topo
        self.wire_dtype = wire_dtype
        self.fp8_wire_min_m = fp8_wire_min_m
        self.fp8_wire_min_elems = max(int(fp8_wire_min_m), 0) * max_h
        self.ag_max_elems = ag_max_elems
        self.tp_group_id = tp_group_id
        self._closed = False
        atexit.register(self.close)

    def matches_active_tp_group(self, tp_group: Any = None) -> bool:
        """Guard against TP-group mismatch (e.g. if draft TP != target TP under DSpark)."""
        if self._closed:
            return False
        if tp_group is not None and self.tp_group_id is not None:
            return id(tp_group) == self.tp_group_id
        try:
            from vllm.distributed import (
                get_tensor_model_parallel_world_size,
                get_tp_group,
            )

            if int(get_tensor_model_parallel_world_size()) != self.tp_size:
                return False
            if self.tp_group_id is not None and id(get_tp_group()) != self.tp_group_id:
                return False
        except Exception:
            return True
        return True

    def can_reduce(self, m: int, n: int) -> bool:
        """True when `[m, n]` fits in the low-latency 1-shot decode IPC regime."""
        return (
            not self._closed
            and m > 0
            and n > 0
            and m <= self.max_m
            and (m * n) <= self.slot_elems
        )

    def can_flat8_reduce(self, num_elems: int, wire_dtype: Optional[str] = None) -> bool:
        """True when `num_elems` can use the 2-stage pipelined Flat-8 kernel (BF16 or Block-32 FP8)."""
        w = (wire_dtype or self.wire_dtype).lower()
        sym = "ipc_allreduce_flat8_fp8_w32" if w == "fp8" else "ipc_allreduce_flat8_bf16_w32"
        return (
            not self._closed
            and self.tp_size == 8
            and num_elems > 0
            and num_elems <= self.prefill_max_elems
            and self.hier_cta_epochs is not None
            and os.environ.get("VLLM_DSV41_RDNA4_USE_PREFILL_IPC_AR", "1") != "0"
            and hasattr(self.ext, sym)
        )

    def can_hier_reduce(self, num_elems: int) -> bool:
        """True when `num_elems` can use the chunked Hierarchical 4+4 (or 4-way 2-shot) prefill kernel."""
        return (
            not self._closed
            and num_elems > 0
            and num_elems <= self.prefill_max_elems
            and self.hier_peer_ptrs is not None
            and self.hier_cta_epochs is not None
            and os.environ.get("VLLM_DSV41_RDNA4_USE_PREFILL_IPC_AR", "1") != "0"
            and hasattr(self.ext, "ipc_allreduce_hier_4x2_bf16_w32")
        )

    def can_reduce_any(self, x: torch.Tensor) -> bool:
        """True when tensor `x` is eligible for either 1-shot decode OR flat8/hier4x2 prefill."""
        if self._closed or x.dtype != torch.bfloat16 or not x.is_contiguous():
            return False
        n = int(x.numel())
        if n <= 0:
            return False
        if n <= self.one_shot_max_elems and n <= self.slot_elems:
            return hasattr(self.ext, "ipc_allreduce_bf16_w32")
        if self.prefill_topo == "flat8" and self.can_flat8_reduce(n):
            return True
        return self.can_hier_reduce(n)

    def all_reduce_one_shot(self, x: torch.Tensor, inplace: bool = False) -> Optional[torch.Tensor]:
        n = int(x.numel())
        if self._closed or n <= 0 or n > self.slot_elems or not hasattr(self.ext, "ipc_allreduce_bf16_w32"):
            return None
        out = self.ext.ipc_allreduce_bf16_w32(
            x, self.peer_ptrs, self.cta_epochs,
            int(self.rank), int(self.tp_size), int(self.slot_elems),
            int(self.flag_offset_bytes), bool(inplace),
        )
        return out if out.dtype == x.dtype else out.to(x.dtype)

    def all_reduce_flat8(
        self, x: torch.Tensor, inplace: bool = True, wire_dtype: Optional[str] = None
    ) -> Optional[torch.Tensor]:
        n = int(x.numel())
        w = (wire_dtype or self.wire_dtype).lower()
        if not self.can_flat8_reduce(n, wire_dtype=w):
            return None
        L = self.hier_layout
        fn = self.ext.ipc_allreduce_flat8_fp8_w32 if w == "fp8" else self.ext.ipc_allreduce_flat8_bf16_w32
        out = fn(
            x, self.peer_ptrs, self.hier_cta_epochs,
            int(self.rank),
            int(L["hier_chunk_elems"]),
            int(L["flat8_eighth_elems"]),
            int(L["hier_rs4_off"]),
            int(L["hier_ag4_off"]),
            int(L["hier_flag_off"]),
            bool(inplace),
        )
        return out if out.dtype == x.dtype else out.to(x.dtype)

    def all_reduce_hier(self, x: torch.Tensor, inplace: bool = True) -> Optional[torch.Tensor]:
        n = int(x.numel())
        if not self.can_hier_reduce(n):
            return None
        L = self.hier_layout
        out = self.ext.ipc_allreduce_hier_4x2_bf16_w32(
            x, self.hier_peer_ptrs, self.hier_cta_epochs,
            int(self.island_id), int(self.local_r), bool(self.has_bridge),
            int(L["hier_chunk_elems"]), int(L["hier_quarter_elems"]),
            int(L["hier_rs4_off"]), int(L["hier_bridge_off"]),
            int(L["hier_ag4_off"]), int(L["hier_flag_off"]),
            bool(inplace),
        )
        return out if out.dtype == x.dtype else out.to(x.dtype)

    def _effective_flat8_wire(self, num_elems: int) -> str:
        """3-regime FP8 wire gate: keep DSpark verification (`M < fp8_wire_min_m`) lossless BF16!"""
        if self.wire_dtype == "fp8" and num_elems >= self.fp8_wire_min_elems:
            return "fp8"
        return "bf16"

    def all_reduce(self, x: torch.Tensor, inplace: bool = False) -> Optional[torch.Tensor]:
        """3-regime topology-aware dispatch:
          - `n <= one_shot_max_elems` (`M <= 8`): 1-shot BF16
          - `one_shot_max_elems < n < fp8_wire_min_elems` (`8 < M < 64`, DSpark verify): Flat-8 lossless BF16 / Hier 4+4
          - `n >= fp8_wire_min_elems` (`M >= 64`, long prefill): Flat-8 Block-32 FP8 (if enabled) / Hier 4+4.
        """
        if self._closed or x.dtype != torch.bfloat16 or not x.is_contiguous():
            return None
        n = int(x.numel())
        if n <= 0:
            return None
        if n <= self.one_shot_max_elems and n <= self.slot_elems:
            return self.all_reduce_one_shot(x, inplace=inplace)
        if self.prefill_topo == "flat8":
            eff_wire = self._effective_flat8_wire(n)
            if self.can_flat8_reduce(n, wire_dtype=eff_wire):
                return self.all_reduce_flat8(x, inplace=inplace, wire_dtype=eff_wire)
            if eff_wire != "bf16" and self.can_flat8_reduce(n, wire_dtype="bf16"):
                return self.all_reduce_flat8(x, inplace=inplace, wire_dtype="bf16")
        if self.can_hier_reduce(n):
            return self.all_reduce_hier(x, inplace=inplace)
        if self.tp_size == 2 and hasattr(self.ext, "ipc_allreduce_bf16_w32") and n <= self.prefill_max_elems:
            flat = x.view(-1)
            out_flat = flat if inplace else torch.empty_like(flat)
            step = self.slot_elems
            for off in range(0, n, step):
                sl = flat[off : min(off + step, n)]
                res = self.all_reduce_one_shot(sl, inplace=inplace)
                if res is None:
                    return None
                if not inplace:
                    out_flat[off : min(off + step, n)].copy_(res)
            return x if inplace else out_flat.view_as(x)
        return None

    def can_all_gather(self, x: torch.Tensor, dim: int = -1) -> bool:
        """True when BF16 contiguous tensor `x` can use zero-VRAM IPC all-gather (`dim=0` or `dim=-1`)."""
        if (
            self._closed
            or x.dtype != torch.bfloat16
            or not x.is_contiguous()
            or x.ndim < 1
            or self.hier_cta_epochs is None
            or os.environ.get("VLLM_DSV41_RDNA4_USE_IPC_AG", "1") == "0"
            or not hasattr(self.ext, "ipc_allgather_bf16_w32")
        ):
            return False
        norm_dim = dim if dim >= 0 else (dim + x.ndim)
        if norm_dim not in (0, x.ndim - 1):
            return False
        n_local = int(x.numel())
        if n_local <= 0 or (n_local * self.tp_size) > self.ag_max_elems:
            return False
        return int(self.hier_layout.get("ag_per_rank_slot_elems", 0)) > 0

    def all_gather(self, x: torch.Tensor, dim: int = -1) -> Optional[torch.Tensor]:
        """Execute persistent 64-CTA 1-shot staggered IPC all-gather (dim=0 or dim=-1, zero extra VRAM)."""
        if not self.can_all_gather(x, dim=dim):
            return None
        norm_dim = dim if dim >= 0 else (dim + x.ndim)
        gather_dim = 0 if norm_dim == 0 else 1
        L = self.hier_layout
        return self.ext.ipc_allgather_bf16_w32(
            x,
            self.peer_ptrs,
            self.hier_cta_epochs,
            int(gather_dim),
            int(self.rank),
            int(self.tp_size),
            int(L["hier_rs4_off"]),
            int(L["ag_per_rank_slot_elems"]),
            int(L["hier_flag_off"]),
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            for p in self._opened_ptrs:
                if p and hasattr(self.ext, "ipc_close_handle"):
                    self.ext.ipc_close_handle(int(p))
            self._opened_ptrs.clear()
            if self._local_ptr and hasattr(self.ext, "ipc_free_uncached"):
                self.ext.ipc_free_uncached(int(self._local_ptr))
                self._local_ptr = 0
        except Exception:
            pass


_IPC_SINGLETON: Optional[RDNA4IpcAllReduce] = None
_IPC_INIT_ATTEMPTED: bool = False


def reset_rdna4_ipc_allreduce_for_testing() -> None:
    global _IPC_SINGLETON, _IPC_INIT_ATTEMPTED
    if _IPC_SINGLETON is not None:
        _IPC_SINGLETON.close()
    _IPC_SINGLETON = None
    _IPC_INIT_ATTEMPTED = False


def set_rdna4_ipc_allreduce_for_testing(handle: Optional[RDNA4IpcAllReduce]) -> None:
    global _IPC_SINGLETON, _IPC_INIT_ATTEMPTED
    _IPC_SINGLETON = handle
    _IPC_INIT_ATTEMPTED = True


def get_rdna4_ipc_allreduce(
    device: Optional[torch.device] = None,
    max_h: int = 5120,
) -> Optional[RDNA4IpcAllReduce]:
    """Return active unified HIP IPC All-Reduce handle, lazily initialized eagerly across TP ranks."""
    global _IPC_SINGLETON, _IPC_INIT_ATTEMPTED
    if _IPC_INIT_ATTEMPTED:
        return _IPC_SINGLETON

    if os.environ.get("VLLM_DSV41_RDNA4_USE_IPC_AR", "1") == "0":
        _IPC_INIT_ATTEMPTED = True
        return None
    if not is_rdna4_dsv41_arch():
        _IPC_INIT_ATTEMPTED = True
        return None
    if _is_stream_capturing() or _is_torch_compiling():
        return None

    ext = get_dsv41_hip_extension()
    if ext is None or not all(
        hasattr(ext, fn)
        for fn in (
            "ipc_alloc_uncached", "ipc_open_handle", "ipc_enable_p2p",
            "ipc_close_handle", "ipc_free_uncached", "ipc_allreduce_bf16_w32",
        )
    ):
        _IPC_INIT_ATTEMPTED = True
        return None

    try:
        from vllm.distributed import (
            get_tensor_model_parallel_rank,
            get_tensor_model_parallel_world_size,
            get_tp_group,
        )

        tp_size = int(get_tensor_model_parallel_world_size())
        rank = int(get_tensor_model_parallel_rank())
        tp_group = get_tp_group()
        cpu_group = getattr(tp_group, "cpu_group", None)
    except Exception:
        _IPC_INIT_ATTEMPTED = True
        return None

    if tp_size not in (2, 4, 8):
        _IPC_INIT_ATTEMPTED = True
        return None

    _IPC_INIT_ATTEMPTED = True
    max_m = min(int(os.environ.get("VLLM_DSV41_RDNA4_AR_MAX_M", "8")), 16)
    max_h = max(int(max_h), int(os.environ.get("VLLM_DSV41_RDNA4_AR_MAX_H", "5120")))
    chunk_tokens = max(int(os.environ.get("VLLM_DSV41_RDNA4_PREFILL_AR_CHUNK_TOKENS", "128")), 16)
    prefill_max_elems = int(os.environ.get("VLLM_DSV41_RDNA4_PREFILL_AR_MAX_ELEMS", str(64 * 1024 * 1024)))
    fp8_wire_min_m = max(int(os.environ.get("VLLM_DSV41_RDNA4_FP8_WIRE_MIN_M", "128")), 0)
    ag_max_elems = int(os.environ.get("VLLM_DSV41_RDNA4_IPC_AG_MAX_ELEMS", str(4 * 1024 * 1024)))

    layout = compute_ipc_ar_unified_layout(
        tp_size=tp_size,
        one_shot_max_elems=max(max_m, 16) * max_h,
        hier_chunk_elems_req=chunk_tokens * max_h,
    )

    if device is None:
        device = torch.device("cuda", torch.cuda.current_device())
    dev_idx = int(device.index) if device.index is not None else int(torch.cuda.current_device())

    # Resolve topology on Rank 0 and broadcast over cpu_group so all TP ranks agree 100%!
    topo_ok = True
    prefill_topo, wire_dtype, islands = "hier4x2", "bf16", None
    try:
        if cpu_group is not None:
            payload = [resolve_ar_topology_and_wire(tp_size)] if rank == 0 else [None]
            dist.broadcast_object_list(payload, src=0, group=cpu_group)
            prefill_topo, wire_dtype, islands = payload[0]
        else:
            prefill_topo, wire_dtype, islands = resolve_ar_topology_and_wire(tp_size)
        island_id, local_r, island_ranks, bridge_rank = resolve_rank_island(rank, islands)
    except Exception as exc:
        logger.warning("[RDNA4 IPC AR] rank %d topology resolution failed: %s", rank, exc)
        island_id, local_r, island_ranks, bridge_rank = 0, 0, [], None
        topo_ok = False

    if not _tp_consensus(topo_ok, cpu_group):
        return None

    local_ptr = 0
    opened_ptrs: list[int] = []
    local_ok = False
    handle_bytes = b""
    try:
        local_ptr, handle_bytes = ext.ipc_alloc_uncached(int(layout["total_bytes"]))
        local_ok = local_ptr != 0 and len(handle_bytes) == 64
    except Exception as exc:
        logger.warning("[RDNA4 IPC AR] rank %d uncached alloc failed: %s", rank, exc)
        local_ok = False

    if not _tp_consensus(local_ok, cpu_group):
        if local_ptr:
            ext.ipc_free_uncached(int(local_ptr))
        return None

    gathered: list[Any] = [None] * tp_size
    dist.all_gather_object(gathered, (dev_idx, handle_bytes), group=cpu_group)

    peer_addrs: list[int] = [0] * tp_size
    open_ok = True
    try:
        for p, item in enumerate(gathered):
            peer_dev, peer_handle = item
            if p == rank:
                peer_addrs[p] = int(local_ptr)
            else:
                if not ext.ipc_enable_p2p(int(peer_dev)):
                    raise RuntimeError(f"P2P disabled between dev {dev_idx} and dev {peer_dev}")
                peer_ptr = int(ext.ipc_open_handle(peer_handle))
                peer_addrs[p] = peer_ptr
                opened_ptrs.append(peer_ptr)
    except Exception as exc:
        logger.warning("[RDNA4 IPC AR] rank %d P2P/IPC open failed: %s", rank, exc)
        open_ok = False

    if not _tp_consensus(open_ok, cpu_group):
        for p in opened_ptrs:
            ext.ipc_close_handle(int(p))
        if local_ptr:
            ext.ipc_free_uncached(int(local_ptr))
        return None

    peer_ptrs_t = torch.tensor(peer_addrs, dtype=torch.int64, device=device)
    cta_epochs_t = torch.zeros((DSV41_AR_CTAS,), dtype=torch.int32, device=device)

    hier_peer_ptrs_t = None
    hier_cta_epochs_t = torch.zeros((DSV41_AR_CTAS,), dtype=torch.int32, device=device)
    has_bridge = bridge_rank is not None
    if islands is not None and len(island_ranks) == 4:
        h_addrs = [peer_addrs[r] for r in island_ranks] + [
            peer_addrs[bridge_rank] if bridge_rank is not None else 0
        ]
        hier_peer_ptrs_t = torch.tensor(h_addrs, dtype=torch.int64, device=device)

    inst = RDNA4IpcAllReduce(
        rank=rank, tp_size=tp_size, device=device, max_m=max_m, max_h=max_h,
        ext=ext, peer_ptrs=peer_ptrs_t, cta_epochs=cta_epochs_t,
        local_ptr=int(local_ptr), opened_ptrs=opened_ptrs,
        slot_elems=layout["one_shot_slot_elems"], flag_offset_bytes=layout["one_shot_flag_off"],
        hier_peer_ptrs=hier_peer_ptrs_t, hier_cta_epochs=hier_cta_epochs_t,
        island_id=island_id, local_r=local_r, has_bridge=has_bridge,
        hier_layout=layout, prefill_max_elems=prefill_max_elems,
        prefill_topo=prefill_topo, wire_dtype=wire_dtype,
        fp8_wire_min_m=fp8_wire_min_m, ag_max_elems=ag_max_elems,
        tp_group_id=id(tp_group),
    )

    test_ok = True
    if os.environ.get("VLLM_DSV41_RDNA4_AR_SKIP_SELFTEST", "0") != "1":
        try:
            expected = float(tp_size * (tp_size + 1) // 2)
            # 1) Validate 1-shot decode
            p1 = torch.full((2, 64), float(rank + 1), dtype=torch.bfloat16, device=device)
            o1 = inst.all_reduce_one_shot(p1, inplace=False)
            torch.cuda.synchronize(device)
            if o1 is None or float((o1.float() - expected).abs().max().item()) > 1e-2:
                raise RuntimeError(f"1-shot self-test mismatch: expected {expected}")
            # 2) Validate active prefill topology (flat8 BF16 + FP8, or hier4x2)
            if prefill_topo == "flat8" and inst.can_flat8_reduce(32 * 256, wire_dtype="bf16"):
                for wd in ("bf16", "fp8"):
                    if not inst.can_flat8_reduce(32 * 256, wire_dtype=wd):
                        continue
                    p2 = torch.full((32, 256), float(rank + 1), dtype=torch.bfloat16, device=device)
                    o2 = inst.all_reduce_flat8(p2, inplace=True, wire_dtype=wd)
                    torch.cuda.synchronize(device)
                    if o2 is None or float((p2.float() - expected).abs().max().item()) > 1e-2:
                        raise RuntimeError(f"flat8({wd}) self-test mismatch: expected {expected}")
            elif inst.can_hier_reduce(32 * 256):
                p2 = torch.full((32, 256), float(rank + 1), dtype=torch.bfloat16, device=device)
                o2 = inst.all_reduce_hier(p2, inplace=True)
                torch.cuda.synchronize(device)
                if o2 is None or float((p2.float() - expected).abs().max().item()) > 1e-2:
                    raise RuntimeError(f"hier4x2 self-test mismatch: expected {expected}")
            # 3) Validate IPC all_gather (dim=-1, ParallelLMHead pattern)
            if inst.can_all_gather(p1, dim=-1):
                ag_in = torch.full((2, 64), float(rank + 1), dtype=torch.bfloat16, device=device)
                ag_out = inst.all_gather(ag_in, dim=-1)
                torch.cuda.synchronize(device)
                if ag_out is None or tuple(ag_out.shape) != (2, 64 * tp_size):
                    raise RuntimeError("ipc_allgather shape mismatch in startup self-test")
                for pr in range(tp_size):
                    sl = ag_out[:, pr * 64 : (pr + 1) * 64].float()
                    if float((sl - float(pr + 1)).abs().max().item()) > 1e-2:
                        raise RuntimeError(f"ipc_allgather value mismatch on peer {pr}")
        except Exception as exc:
            logger.warning("[RDNA4 IPC AR] rank %d startup self-test failed: %s", rank, exc)
            test_ok = False

    if not _tp_consensus(test_ok, cpu_group):
        inst.close()
        return None

    _IPC_SINGLETON = inst
    logger.info(
        "[RDNA4 IPC AR] Ready: TP=%d rank=%d topo=%s wire=%s island=%d local_r=%d bridge=%s "
        "(%.2f MiB uncached/GPU; decode 1-shot M<=%d, prefill chunk=%d toks)",
        tp_size, rank, prefill_topo, wire_dtype, island_id, local_r, bridge_rank,
        layout["total_bytes"] / (1024.0 * 1024.0), max_m, chunk_tokens,
    )
    return _IPC_SINGLETON


def install_rdna4_tp_allreduce_hook(tp_group: Any = None) -> bool:
    """Install the universal vLLM prefill + decode TP all-reduce hook on `get_tp_group().all_reduce`."""
    if os.environ.get("VLLM_DSV41_RDNA4_USE_IPC_AR", "1") == "0":
        return False
    if os.environ.get("VLLM_DSV41_RDNA4_HOOK_TP_AR", "1") == "0":
        return False
    if not is_rdna4_dsv41_arch():
        return False

    if tp_group is None:
        try:
            from vllm.distributed import get_tp_group
            tp_group = get_tp_group()
        except Exception:
            return False

    if tp_group is None or getattr(tp_group, "_rdna4_ipc_ar_hooked", False):
        return bool(tp_group is not None and getattr(tp_group, "_rdna4_ipc_ar_hooked", False))

    orig_all_reduce = getattr(tp_group, "all_reduce", None)
    if not callable(orig_all_reduce):
        return False

    def _rdna4_tp_all_reduce(input_: torch.Tensor) -> torch.Tensor:
        if (
            isinstance(input_, torch.Tensor)
            and input_.dtype == torch.bfloat16
            and input_.is_contiguous()
            and input_.numel() > 0
            and not _is_torch_compiling()
        ):
            ipc_ar = _IPC_SINGLETON if _IPC_INIT_ATTEMPTED else get_rdna4_ipc_allreduce(device=input_.device)
            if (
                ipc_ar is not None
                and ipc_ar.matches_active_tp_group(tp_group)
                and (input_.is_cuda or bool(getattr(ipc_ar.ext, "_allow_cpu_mock", False)))
            ):
                if ipc_ar.can_reduce_any(input_):
                    res = ipc_ar.all_reduce(input_, inplace=True)
                    if res is not None:
                        return res
        return orig_all_reduce(input_)

    tp_group.all_reduce = _rdna4_tp_all_reduce
    tp_group._rdna4_orig_all_reduce = orig_all_reduce

    # Fix 3: Also hook tp_group.all_gather for ParallelLMHead (dim=-1) & sp_all_gather (dim=0)!
    orig_all_gather = getattr(tp_group, "all_gather", None)
    hooked_ag = False
    if callable(orig_all_gather) and os.environ.get("VLLM_DSV41_RDNA4_USE_IPC_AG", "1") != "0":
        def _rdna4_tp_all_gather(input_: torch.Tensor, dim: int = -1) -> torch.Tensor:
            if (
                isinstance(input_, torch.Tensor)
                and input_.dtype == torch.bfloat16
                and input_.is_contiguous()
                and input_.numel() > 0
                and not _is_torch_compiling()
            ):
                ipc_ar = _IPC_SINGLETON if _IPC_INIT_ATTEMPTED else get_rdna4_ipc_allreduce(device=input_.device)
                if (
                    ipc_ar is not None
                    and ipc_ar.matches_active_tp_group(tp_group)
                    and (input_.is_cuda or bool(getattr(ipc_ar.ext, "_allow_cpu_mock", False)))
                    and ipc_ar.can_all_gather(input_, dim=dim)
                ):
                    res = ipc_ar.all_gather(input_, dim=dim)
                    if res is not None:
                        return res
            return orig_all_gather(input_, dim=dim)

        tp_group.all_gather = _rdna4_tp_all_gather
        tp_group._rdna4_orig_all_gather = orig_all_gather
        hooked_ag = True

    tp_group._rdna4_ipc_ar_hooked = True
    logger.info(
        "[RDNA4 IPC AR] Hooked vLLM tp_group.all_reduce%s (flat8/hier4x2 prefill + 1-shot decode)",
        " + all_gather" if hooked_ag else "",
    )
    return True
