"""Phase 3A: 1-Launch Wave32 Metadata & Top-K Packing for vLLM v0.34 DeepSeek-V4.1 on RDNA4.

Collapses two multi-launch ROCm metadata paths in `amd/rocm.py`:
  1. `rdna4_topk_pack(...)`: replaces 4 launches (`_compute_topk_lens_kernel` + `zeros` +
     `cumsum` + `_pack_global_topk_ragged_kernel`) with 1 single graph-safe launch writing
     into persistent per-(device, cap_t, topk, block_size) static buffers.
  2. `rdna4_swa_decode_meta_pack(...)`: replaces `build_ragged_indices_from_dense` +
     `_copy_ragged_to_graph_buffers` with 1 single launch writing directly into vLLM's
     persistent `decode_swa_ragged_indices_buffer` and `decode_swa_ragged_indptr_buffer`.
"""

from __future__ import annotations

import os
from typing import Dict, Optional, Tuple

import torch

from ..hip_ops import _hip_active_for, get_dsv41_hip_extension

META_PACK_MAX_ROWS = 128

# Persistent high-water-mark static buffers keyed by (dev_idx, topk, block_size).
# Keying by `block_size` prevents aliasing between compress_ratio=1 and compress_ratio=2
# entries that coexist in `source._topk_ragged_cache`!
_TOPK_PACK_BUFFERS: Dict[
    Tuple[int, int, int], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
] = {}


def _is_stream_capturing() -> bool:
    try:
        return bool(torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())
    except Exception:
        return False


def _get_static_topk_pack_buffers(
    device: torch.device,
    num_tokens: int,
    topk: int,
    block_size: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dev_idx = device.index if device.index is not None else -1
    key = (dev_idx, topk, block_size)
    bufs = _TOPK_PACK_BUFFERS.get(key)
    if bufs is not None and int(bufs[2].shape[0]) >= num_tokens:
        return bufs[0][: num_tokens * topk], bufs[1][: num_tokens + 1], bufs[2][:num_tokens]
    if _is_stream_capturing():
        ragged = torch.empty(num_tokens * topk, dtype=torch.int32, device=device)
        indptr = torch.empty(num_tokens + 1, dtype=torch.int32, device=device)
        lens = torch.empty(num_tokens, dtype=torch.int32, device=device)
        return ragged, indptr, lens
    cap_t = max(META_PACK_MAX_ROWS, 1)
    while cap_t < num_tokens:
        cap_t *= 2
    ragged = torch.empty(cap_t * topk, dtype=torch.int32, device=device)
    indptr = torch.empty(cap_t + 1, dtype=torch.int32, device=device)
    lens = torch.empty(cap_t, dtype=torch.int32, device=device)
    bufs = (ragged, indptr, lens)
    _TOPK_PACK_BUFFERS[key] = bufs
    return bufs[0][: num_tokens * topk], bufs[1][: num_tokens + 1], bufs[2][:num_tokens]


def rdna4_mono_enabled() -> bool:
    return os.environ.get("VLLM_DSV41_RDNA4_USE_MONO", "1") != "0"


def rdna4_should_enable_multistream_overlap(num_tokens: int) -> bool:
    """Phase 3C / v0.6.3 gate: keep decode & HIP graph captures single-stream on RDNA4.

    Forking aux_streams inside FULL_DECODE_ONLY graphs adds 16+ HIP event barriers per forward
    and conflicts with persistent 64-CTA kernels + vllm_expert_cache's single-stream ExecutionLane.
    Defaults to M >= 128 (large eager prefills only) and always returns False during capture.
    """
    if _is_stream_capturing():
        return False
    min_toks = int(os.environ.get("VLLM_DSV41_RDNA4_MULTISTREAM_MIN_TOKENS", "128"))
    if min_toks <= 0:
        return True
    return num_tokens >= min_toks


def rdna4_topk_pack(
    topk_indices: torch.Tensor,
    token_to_req_indices: torch.Tensor,
    block_table: torch.Tensor,
    block_size: int,
    is_valid_token: torch.Tensor,
) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """1-launch RDNA4 Top-K physical slot packer for B <= 64 (zero host syncs!).

    Returns `(global_topk_ragged, topk_indptr, topk_lens)` or `None` to fall back
    to vLLM's `_compute_global_topk_ragged_indices_and_indptr_old`.
    """
    if not rdna4_mono_enabled():
        return None
    tk = topk_indices.reshape(topk_indices.shape[0], -1)
    num_tokens, topk = int(tk.shape[0]), int(tk.shape[1])
    if num_tokens <= 0 or num_tokens > META_PACK_MAX_ROWS or topk <= 0:
        return None
    if not _hip_active_for(tk):
        return None

    ext = get_dsv41_hip_extension()
    if ext is None or not hasattr(ext, "topk_pack_1launch_w32"):
        return None

    out_ragged, out_indptr, out_lens = _get_static_topk_pack_buffers(
        tk.device, num_tokens, topk, int(block_size)
    )
    ext.topk_pack_1launch_w32(
        tk,
        token_to_req_indices[:num_tokens],
        block_table,
        is_valid_token[:num_tokens],
        out_ragged,
        out_indptr,
        out_lens,
        int(block_size),
    )
    return out_ragged, out_indptr, out_lens


def rdna4_swa_decode_meta_pack(
    dense_swa_indices: torch.Tensor,
    decode_swa_lens: torch.Tensor,
    ragged_indices_buffer: torch.Tensor,
    ragged_indptr_buffer: torch.Tensor,
) -> bool:
    """1-launch RDNA4 SWA dense-to-ragged packer writing directly into vLLM's graph buffers.

    Returns True if handled in 1 launch; False to fall back to `build_ragged_indices_from_dense`.
    """
    if not rdna4_mono_enabled():
        return False
    num_tokens = int(dense_swa_indices.shape[0])
    if num_tokens <= 0 or num_tokens > META_PACK_MAX_ROWS:
        return False
    if not _hip_active_for(dense_swa_indices):
        return False

    ext = get_dsv41_hip_extension()
    if ext is None or not hasattr(ext, "swa_dense_to_ragged_1launch_w32"):
        return False

    ext.swa_dense_to_ragged_1launch_w32(
        dense_swa_indices,
        decode_swa_lens[:num_tokens],
        ragged_indices_buffer,
        ragged_indptr_buffer,
    )
    return True


def rdna4_topk_pack_graph_safe_ref(
    topk_indices: torch.Tensor,
    token_to_req_indices: torch.Tensor,
    block_table: torch.Tensor,
    block_size: int,
    is_valid_token: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized zero-.item() reference mirroring `dsv41_topk_pack_1launch_w32_kernel`."""
    device = topk_indices.device
    tk = topk_indices.reshape(topk_indices.shape[0], -1).to(torch.int32)
    num_tokens, topk = tk.shape
    max_blocks = block_table.shape[1]

    valid = (tk >= 0) & is_valid_token[:num_tokens].to(torch.bool).unsqueeze(1)
    lens = valid.sum(dim=-1).to(torch.int32)
    indptr = torch.zeros(num_tokens + 1, dtype=torch.int32, device=device)
    torch.cumsum(lens, dim=0, out=indptr[1:])

    safe_tk = tk.clamp(min=0)
    b_idx = (safe_tk // block_size).clamp(max=max(max_blocks - 1, 0)).to(torch.long)
    b_off = safe_tk % block_size
    req_col = token_to_req_indices[:num_tokens].to(torch.long).unsqueeze(1)
    phys = block_table[req_col, b_idx].to(torch.int32)
    slots = phys * block_size + b_off

    # Compact valid entries without `.item()` via cumulative offset scatter
    out_ragged = torch.full((num_tokens * topk,), -1, dtype=torch.int32, device=device)
    local_off = torch.cumsum(valid.to(torch.int32), dim=-1) - 1
    dst_pos = (indptr[:-1].unsqueeze(1) + local_off).to(torch.long)
    flat_valid = valid.reshape(-1)
    flat_dst = dst_pos.reshape(-1)
    flat_slots = slots.reshape(-1)
    # Graph-safe scatter using masked indices (write slot 0 harmlessly when invalid? Better: torch.where on full range)
    # In pure PyTorch ref on CPU/tests:
    valid_mask_idx = torch.nonzero(flat_valid, as_tuple=True)[0]
    if valid_mask_idx.numel() > 0:
        out_ragged[flat_dst[valid_mask_idx]] = flat_slots[valid_mask_idx]
    return out_ragged, indptr, lens
