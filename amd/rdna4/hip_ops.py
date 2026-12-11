"""Runtime loader & dispatcher for vLLM v0.34 DeepSeek-V4.1 RDNA4 Phase 2A + 2B HIP kernels.

Loads the compiled `_dsv41_rdna4_hip` ROCm extension (`--offload-arch=gfx1200,gfx1201`)
and provides zero-copy 3D strided wrappers for:
  - Phase 2A: `unified_mla_prefill_wmma` (gfx12 BF16 WMMA, 448+64=512, 584B E8M0 + fused inv-RoPE)
  - Phase 2B: `indexer_dense_paged_wmma_fp8` (gfx12 FP8 WMMA, zero-copy 3D strided)
  - Phase 2B: `indexer_candidate_paged_wmma_fp8` (layers 24..36, 8x reduction at 128K context)
  - Phase 2B: `radix_top512_w32` (zero-(-inf)-contention Adaptive Exact 32-bit Wave32 Radix Top-512)
  - Phase 2B: `select_candidate_blocks_w32` (anchor layer 20 coarse 2048 block selector)
"""

from __future__ import annotations

import importlib
import os
from typing import Any, Optional, Tuple

import torch

from .triton_kernels.unified_mla_splitkv_w32 import (
    INV_ROPE_NONE,
    inspect_kv_cache_zero_copy,
)

_HIP_EXT: Optional[Any] = None
_HIP_CHECKED: bool = False


def get_dsv41_hip_extension() -> Optional[Any]:
    global _HIP_EXT, _HIP_CHECKED
    if _HIP_CHECKED:
        return _HIP_EXT
    _HIP_CHECKED = True

    if os.environ.get("VLLM_DSV41_RDNA4_USE_HIP", "1") == "0":
        return None
    if os.environ.get("VLLM_DSV41_RDNA4_FORCE_REF", "0") == "1":
        return None

    for mod_name in (
        "vllm.models.deepseek_v41.amd.rdna4._dsv41_rdna4_hip",
        "_dsv41_rdna4_hip",
    ):
        try:
            _HIP_EXT = importlib.import_module(mod_name)
            return _HIP_EXT
        except ImportError:
            continue
    return None


def set_dsv41_hip_extension_for_testing(mock_ext: Optional[Any]) -> None:
    global _HIP_EXT, _HIP_CHECKED
    _HIP_EXT = mock_ext
    _HIP_CHECKED = mock_ext is not None


def is_dsv41_hip_available() -> bool:
    return get_dsv41_hip_extension() is not None


def _hip_active_for(tensor: torch.Tensor) -> bool:
    if os.environ.get("VLLM_DSV41_RDNA4_USE_HIP", "1") == "0":
        return False
    if os.environ.get("VLLM_DSV41_RDNA4_FORCE_REF", "0") == "1":
        return False
    ext = get_dsv41_hip_extension()
    if ext is None:
        return False
    return tensor.is_cuda or bool(getattr(ext, "_allow_cpu_mock", False))


def inspect_indexer_k_cache_zero_copy(k_cache: torch.Tensor, head_dim: int = 128) -> Tuple[torch.Tensor, int, int, int, int]:
    """Zero-copy descriptor for vLLM's 3D/4D FP8 indexer k_cache (NEVER clones!).

    Returns:
      (cache_view, num_blocks, block_size, stride_blk, stride_tok)
    """
    c = k_cache
    if c.ndim == 4 and c.shape[2] == 1:
        c = c.squeeze(2)
    if c.ndim == 3:
        num_blocks, block_size, row_bytes = int(c.shape[0]), int(c.shape[1]), int(c.shape[2])
        stride_blk, stride_tok = int(c.stride(0)), int(c.stride(1))
    else:
        raise ValueError(f"Expected 3D or [B, BS, 1, D] indexer k_cache, got shape={tuple(k_cache.shape)}")
    assert c.stride(-1) == 1, f"Indexer k_cache last dim must be contiguous, got strides={c.stride()}"
    assert row_bytes >= head_dim + 4, (
        f"Expected FP8 indexer k_cache row_bytes >= {head_dim + 4} (data+fp32 scale), got {row_bytes}"
    )
    return c, num_blocks, block_size, stride_blk, stride_tok


def try_unified_mla_prefill_hip_wmma(
    q: torch.Tensor,
    kv_cache: Optional[torch.Tensor],
    swa_k_cache: torch.Tensor,
    swa_only: bool,
    swa_ragged_indices: torch.Tensor,
    swa_ragged_indptr: torch.Tensor,
    topk_ragged_indices: Optional[torch.Tensor],
    topk_ragged_indptr: Optional[torch.Tensor],
    attn_sink: Optional[torch.Tensor],
    scale: float,
    head_dim: int,
    nope_head_dim: int,
    rope_head_dim: int,
    write_buf: torch.Tensor,
    swa_is_fnuz: bool,
    inv_rope_positions: Optional[torch.Tensor],
    inv_rope_cos_sin_cache: Optional[torch.Tensor],
    inv_rope_mode: int,
    hip_min_tokens: int = 8,
) -> Optional[bool]:
    """Attempt Phase 2A native gfx12 HIP BF16 WMMA prefill.

    Returns:
      - `True` if HIP executed AND applied fused 64-dim Inverse RoPE
      - `False` if HIP executed WITHOUT applying Inverse RoPE
      - `None` if HIP extension is unavailable or shape is ineligible (caller falls back to Triton)
    """
    num_tokens, h_q, _ = q.shape
    if (
        num_tokens < hip_min_tokens
        or nope_head_dim != 448
        or rope_head_dim != 64
        or head_dim != 512
        or h_q > 64
        or write_buf.dtype != torch.bfloat16
        or write_buf.stride(-1) != 1
        or not _hip_active_for(q)
    ):
        return None

    ext = get_dsv41_hip_extension()
    if not hasattr(ext, "unified_mla_prefill_wmma"):
        return None

    swa_view, swa_is_fp8_ds, swa_nblk, swa_bs, swa_sblk, swa_stok, swa_scale_off = (
        inspect_kv_cache_zero_copy(swa_k_cache, head_dim, nope_head_dim, rope_head_dim)
    )
    has_extra = (not swa_only) and (kv_cache is not None) and (topk_ragged_indices is not None)
    if has_extra:
        assert kv_cache is not None and topk_ragged_indices is not None and topk_ragged_indptr is not None
        ex_view, ex_is_fp8_ds, ex_nblk, ex_bs, ex_sblk, ex_stok, ex_scale_off = (
            inspect_kv_cache_zero_copy(kv_cache, head_dim, nope_head_dim, rope_head_dim)
        )
    else:
        ex_view, ex_is_fp8_ds = None, swa_is_fp8_ds
        ex_nblk, ex_bs, ex_sblk, ex_stok, ex_scale_off = (
            swa_nblk, swa_bs, swa_sblk, swa_stok, swa_scale_off
        )

    do_inv_rope = (
        inv_rope_mode != INV_ROPE_NONE
        and inv_rope_positions is not None
        and inv_rope_cos_sin_cache is not None
    )
    rope_mode_arg = inv_rope_mode if do_inv_rope else INV_ROPE_NONE

    ext.unified_mla_prefill_wmma(
        q,
        swa_view,
        swa_ragged_indices,
        swa_ragged_indptr,
        ex_view if has_extra else None,
        topk_ragged_indices if has_extra else None,
        topk_ragged_indptr if has_extra else None,
        attn_sink[:h_q] if attn_sink is not None else None,
        inv_rope_positions if do_inv_rope else None,
        inv_rope_cos_sin_cache if do_inv_rope else None,
        write_buf,
        float(scale),
        int(swa_nblk),
        int(swa_bs),
        int(swa_sblk),
        int(swa_stok),
        int(swa_scale_off),
        bool(swa_is_fp8_ds),
        bool(swa_is_fnuz),
        int(ex_nblk),
        int(ex_bs),
        int(ex_sblk),
        int(ex_stok),
        int(ex_scale_off),
        bool(ex_is_fp8_ds),
        int(rope_mode_arg),
    )
    return do_inv_rope


def _f32_to_ordered_u32_torch(logits: torch.Tensor) -> torch.Tensor:
    f = logits.to(torch.float32).contiguous()
    f = torch.where(f == 0.0, torch.zeros_like(f), f)
    u = f.view(torch.int32)
    mask = torch.where(
        u < 0,
        torch.tensor(-1, dtype=torch.int32, device=f.device),
        torch.tensor(-2147483648, dtype=torch.int32, device=f.device),
    )
    return (u ^ mask).to(torch.int64) & 0xFFFFFFFF


def _find_thresh_desc(hist: torch.Tensor, rem_k: torch.Tensor):
    hist_desc = torch.flip(hist, dims=[-1])
    cum_incl = torch.cumsum(hist_desc, dim=-1)
    cum_excl = cum_incl - hist_desc
    tk = rem_k.unsqueeze(1)
    hit = (cum_excl < tk) & (cum_incl >= tk)
    desc_idx = torch.argmax(hit.to(torch.int32), dim=-1)
    tb = (255 - desc_idx).to(torch.int32)
    gt = torch.gather(cum_excl, dim=-1, index=desc_idx.unsqueeze(1)).squeeze(1).to(torch.int32)
    bc = torch.gather(hist_desc, dim=-1, index=desc_idx.unsqueeze(1)).squeeze(1).to(torch.int32)
    z = rem_k <= 0
    return (
        torch.where(z, torch.zeros_like(tb), tb),
        torch.where(z, torch.zeros_like(gt), gt),
        torch.where(z, torch.zeros_like(bc), bc),
    )


def radix_top512_w32_ref(
    logits: torch.Tensor,
    out_indices: torch.Tensor,
    k: int,
    tok_id_map: Optional[torch.Tensor] = None,
    seq_lens: Optional[torch.Tensor] = None,
    next_n: int = 1,
) -> None:
    """Bit-faithful Zero-(-inf)-Contention Adaptive Exact 32-bit Radix Top-K fallback."""
    device = logits.device
    num_rows, num_items = logits.shape
    f = logits.to(torch.float32)
    if seq_lens is not None:
        nn = max(int(next_n), 1)
        if seq_lens.ndim == 2:
            row_lens = seq_lens.reshape(-1)[:num_rows].to(device=device, dtype=torch.int32).clamp(min=0)
        else:
            req_ids = torch.arange(num_rows, device=device, dtype=torch.long) // nn
            q_offs = torch.arange(num_rows, device=device, dtype=torch.int32) % nn
            base_lens = seq_lens.reshape(-1).to(device=device, dtype=torch.int32)[req_ids]
            row_lens = (base_lens - nn + q_offs + 1).clamp(min=0)
        cols = torch.arange(num_items, dtype=torch.int32, device=device).unsqueeze(0)
        is_fin = torch.isfinite(f) & (cols < row_lens.unsqueeze(1))
    else:
        is_fin = torch.isfinite(f)

    keys = _f32_to_ordered_u32_torch(f)
    target_k = torch.clamp(is_fin.sum(dim=-1).to(torch.int32), max=k)

    prefix = torch.zeros((num_rows,), dtype=torch.int64, device=device)
    pmask = torch.zeros((num_rows,), dtype=torch.int64, device=device)
    gt_total = torch.zeros((num_rows,), dtype=torch.int32, device=device)
    tie_budget = torch.zeros((num_rows,), dtype=torch.int32, device=device)
    unresolved = target_k > 0

    for pass_idx in range(4):
        if not unresolved.any():
            break
        shift = 24 - pass_idx * 8
        bmask = 0xFF << shift
        in_p = is_fin & ((keys & pmask.unsqueeze(1)) == prefix.unsqueeze(1)) & unresolved.unsqueeze(1)
        buckets = ((keys >> shift) & 0xFF).to(torch.long)
        hist = torch.zeros((num_rows, 256), dtype=torch.int32, device=device)
        hist.scatter_add_(1, buckets, in_p.to(torch.int32))
        rem = torch.where(unresolved, (target_k - gt_total).clamp(min=0), torch.zeros_like(target_k))
        tb, gtp, bcnt = _find_thresh_desc(hist, rem)
        gt_total = torch.where(unresolved, gt_total + gtp, gt_total)
        prefix = torch.where(unresolved, prefix | (tb.to(torch.int64) << shift), prefix)
        pmask = torch.where(unresolved, pmask | bmask, pmask)
        tie_budget = torch.where(unresolved, (target_k - gt_total).clamp(min=0), tie_budget)
        unresolved = unresolved & (bcnt > tie_budget)

    mkeys = keys & pmask.unsqueeze(1)
    is_gt = is_fin & (mkeys > prefix.unsqueeze(1))
    is_eq = is_fin & (mkeys == prefix.unsqueeze(1))
    eq_rank = torch.cumsum(is_eq.to(torch.int32), dim=-1)
    take = is_gt | (is_eq & (eq_rank <= tie_budget.unsqueeze(1)))
    wpos = torch.cumsum(take.to(torch.int32), dim=-1) - 1
    valid_w = take & (wpos >= 0) & (wpos < k)

    out_indices[:, :k].fill_(-1)
    src_ids = (
        tok_id_map.to(torch.int32)
        if tok_id_map is not None
        else torch.arange(num_items, dtype=torch.int32, device=device).unsqueeze(0).expand(num_rows, -1)
    )
    r_idx, c_idx = torch.nonzero(valid_w, as_tuple=True)
    if r_idx.numel() > 0:
        out_indices[r_idx, wpos[r_idx, c_idx].to(torch.long)] = src_ids[r_idx, c_idx]


def run_indexer_candidate_wmma_and_topk(
    q_fp8: torch.Tensor,          # [num_rows, H_idx, D_idx]
    k_cache_u8: torch.Tensor,     # 3D/4D strided uint8 FP8 indexer cache
    weights: torch.Tensor,        # [num_rows, H_idx]
    block_table: torch.Tensor,    # [batch_size, max_blocks]
    seq_lens: torch.Tensor,       # [batch_size]
    cand_blocks: torch.Tensor,    # [num_rows, num_cand_blocks]
    out_topk: torch.Tensor,       # [num_rows, topk_tokens] int32 (written in place)
    next_n: int,
    cand_block_size: int,
    topk_tokens: int,
) -> bool:
    """Phase 2B Candidate-Only FP8 WMMA + Zero-(-inf)-Contention Wave32 Radix Top-512 (Layers 24..36).

    Returns True if executed via native gfx12 HIP kernels; False to fall back.
    """
    num_rows, h_idx, d_idx = q_fp8.shape
    if (h_idx, d_idx) not in ((64, 128), (32, 128)) or not _hip_active_for(q_fp8):
        return False
    ext = get_dsv41_hip_extension()
    if not (hasattr(ext, "indexer_candidate_paged_wmma_fp8") and hasattr(ext, "radix_top512_w32")):
        return False

    c_view, k_nblk, k_bs, k_sblk, k_stok = inspect_indexer_k_cache_zero_copy(k_cache_u8, head_dim=d_idx)
    compact_logits, compact_tok_ids = ext.indexer_candidate_paged_wmma_fp8(
        q_fp8, c_view, weights, block_table, seq_lens, cand_blocks,
        int(next_n), int(cand_block_size), int(k_nblk), int(k_bs), int(k_sblk), int(k_stok),
    )
    ext.radix_top512_w32(compact_logits, compact_tok_ids, None, out_topk, int(next_n), int(topk_tokens))
    return True


def run_indexer_dense_wmma_and_topk(
    q_fp8: torch.Tensor,
    k_cache_u8: torch.Tensor,
    weights: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    out_topk: torch.Tensor,
    next_n: int,
    max_seq_len: int,
    topk_tokens: int,
    out_cand_blocks: Optional[torch.Tensor] = None,
    cand_block_size: int = 8,
) -> bool:
    """Phase 2B Dense FP8 WMMA + optional Layer-20 Candidate Selection + Radix Top-512.

    Returns True if executed via native gfx12 HIP kernels; False to fall back.
    """
    num_rows, h_idx, d_idx = q_fp8.shape
    if (h_idx, d_idx) not in ((64, 128), (32, 128)) or not _hip_active_for(q_fp8):
        return False
    ext = get_dsv41_hip_extension()
    if not (hasattr(ext, "indexer_dense_paged_wmma_fp8") and hasattr(ext, "radix_top512_w32")):
        return False

    c_view, k_nblk, k_bs, k_sblk, k_stok = inspect_indexer_k_cache_zero_copy(k_cache_u8, head_dim=d_idx)
    logits = ext.indexer_dense_paged_wmma_fp8(
        q_fp8, c_view, weights, block_table, seq_lens,
        int(next_n), int(max_seq_len), int(k_nblk), int(k_bs), int(k_sblk), int(k_stok),
    )
    if out_cand_blocks is not None and cand_block_size > 0 and hasattr(ext, "select_candidate_blocks_w32"):
        ext.select_candidate_blocks_w32(logits, seq_lens, out_cand_blocks, int(next_n), int(cand_block_size))

    ext.radix_top512_w32(logits, None, seq_lens, out_topk, int(next_n), int(topk_tokens))
    return True


def run_indexer_prefill_wmma_and_topk(
    q_fp8: torch.Tensor,
    k_cache_u8: torch.Tensor,
    weights: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    cu_seqlen_ks: torch.Tensor,
    cu_seqlen_ke: torch.Tensor,
    out_topk: torch.Tensor,
    max_k_len: int,
    topk_tokens: int = 512,
) -> bool:
    """v0.6.4 Priority 1B: Native gfx12 FP8 WMMA causal prefill indexer + Radix Top-512."""
    if os.environ.get("VLLM_DSV41_RDNA4_USE_HIP_PREFILL_INDEXER", "1") == "0":
        return False
    ext = get_dsv41_hip_extension()
    if ext is None or not hasattr(ext, "indexer_prefill_paged_wmma_fp8") or not hasattr(ext, "radix_top512_w32"):
        return False
    if not _hip_active_for(q_fp8) or int(q_fp8.shape[0]) <= 0 or max_k_len <= 0:
        return False
    if int(q_fp8.shape[1]) not in (32, 64) or int(q_fp8.shape[2]) != 128:
        return False

    c_view, k_nblk, k_bs, k_sblk, k_stok = inspect_indexer_k_cache_zero_copy(k_cache_u8, head_dim=128)
    logits = ext.indexer_prefill_paged_wmma_fp8(
        q_fp8, c_view, weights, block_table, token_to_req, cu_seqlen_ks, cu_seqlen_ke,
        int(max_k_len), int(k_nblk), int(k_bs), int(k_sblk), int(k_stok),
    )
    ext.radix_top512_w32(logits, None, None, out_topk, 1, int(topk_tokens))
    return True


# ---------------------------------------------------------------------------
# Phase 3B: Persistent 64-CTA Wave32 MonoKernel Dispatchers (B in [1, 16])
# ---------------------------------------------------------------------------
def _is_stream_capturing() -> bool:
    try:
        return bool(torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())
    except Exception:
        return False


# High-water-mark scratch cache keyed by (dev_idx, num_cands). Never caches graph-private tensors!
_MONO_INDEXER_SCRATCH_CACHE: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}


def _get_mono_indexer_scratch(
    device: torch.device, num_rows: int, num_cands: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """High-water-mark static scratch buffers for 1-launch fused candidate indexer + Radix Top-512."""
    dev_idx = device.index if device.index is not None else -1
    key = (dev_idx, num_cands)
    bufs = _MONO_INDEXER_SCRATCH_CACHE.get(key)
    if bufs is not None and int(bufs[0].shape[0]) >= num_rows:
        return bufs[0][:num_rows], bufs[1][:num_rows]
    if _is_stream_capturing():
        s_logits = torch.empty((num_rows, num_cands), dtype=torch.float32, device=device)
        s_toks = torch.empty((num_rows, num_cands), dtype=torch.int32, device=device)
        return s_logits, s_toks
    cap_r = max(int(os.environ.get("VLLM_DSV41_RDNA4_PREALLOC_MAX_TOKENS", "96")), num_rows, 1)
    s_logits = torch.empty((cap_r, num_cands), dtype=torch.float32, device=device)
    s_toks = torch.empty((cap_r, num_cands), dtype=torch.int32, device=device)
    bufs = (s_logits, s_toks)
    _MONO_INDEXER_SCRATCH_CACHE[key] = bufs
    return bufs[0][:num_rows], bufs[1][:num_rows]


def try_mono_attn_decode_hip(
    q: torch.Tensor,
    kv_cache: Optional[torch.Tensor],
    swa_k_cache: torch.Tensor,
    swa_only: bool,
    swa_ragged_indices: torch.Tensor,
    swa_ragged_indptr: torch.Tensor,
    topk_ragged_indices: Optional[torch.Tensor],
    topk_ragged_indptr: Optional[torch.Tensor],
    attn_sink: Optional[torch.Tensor],
    scale: float,
    head_dim: int,
    nope_head_dim: int,
    rope_head_dim: int,
    write_buf: torch.Tensor,
    swa_is_fnuz: bool,
    inv_rope_positions: Optional[torch.Tensor],
    inv_rope_cos_sin_cache: Optional[torch.Tensor],
    inv_rope_mode: int,
    num_splits: int,
    mono_max_batch: int = 96,
) -> Optional[bool]:
    """Phase 3B Persistent 64-CTA Wave32 Unified Attention Decode MonoKernel.

    Returns:
      - `True` if executed with fused 64-dim Inverse RoPE
      - `False` if executed without Inverse RoPE
      - `None` if ineligible or extension unavailable (caller falls back to Triton Split-KV)
    """
    if os.environ.get("VLLM_DSV41_RDNA4_USE_MONO", "1") == "0":
        return None
    batch_size, h_q, _ = q.shape
    if (
        batch_size <= 0
        or batch_size > mono_max_batch
        or nope_head_dim != 448
        or rope_head_dim != 64
        or head_dim != 512
        or write_buf.dtype != torch.bfloat16
        or write_buf.stride(-1) != 1
        or not _hip_active_for(q)
    ):
        return None

    ext = get_dsv41_hip_extension()
    if ext is None or not hasattr(ext, "mono_attn_decode_persistent_w32"):
        return None

    from .triton_kernels.unified_mla_splitkv_w32 import _get_split_kv_workspace

    swa_view, swa_is_fp8_ds, swa_nblk, swa_bs, swa_sblk, swa_stok, swa_scale_off = (
        inspect_kv_cache_zero_copy(swa_k_cache, head_dim, nope_head_dim, rope_head_dim)
    )
    has_extra = (not swa_only) and (kv_cache is not None) and (topk_ragged_indices is not None)
    if has_extra:
        assert kv_cache is not None and topk_ragged_indices is not None and topk_ragged_indptr is not None
        ex_view, ex_is_fp8_ds, ex_nblk, ex_bs, ex_sblk, ex_stok, ex_scale_off = (
            inspect_kv_cache_zero_copy(kv_cache, head_dim, nope_head_dim, rope_head_dim)
        )
    else:
        ex_view, ex_is_fp8_ds = None, swa_is_fp8_ds
        ex_nblk, ex_bs, ex_sblk, ex_stok, ex_scale_off = (
            swa_nblk, swa_bs, swa_sblk, swa_stok, swa_scale_off
        )

    do_inv_rope = (
        inv_rope_mode != INV_ROPE_NONE
        and inv_rope_positions is not None
        and inv_rope_cos_sin_cache is not None
    )
    rope_mode_arg = inv_rope_mode if do_inv_rope else INV_ROPE_NONE

    p_out, p_lse = (
        _get_split_kv_workspace(q.device, batch_size, num_splits, h_q, head_dim)
        if num_splits > 1
        else (None, None)
    )

    ext.mono_attn_decode_persistent_w32(
        q,
        swa_view,
        swa_ragged_indices,
        swa_ragged_indptr,
        ex_view if has_extra else None,
        topk_ragged_indices if has_extra else None,
        topk_ragged_indptr if has_extra else None,
        attn_sink[:h_q] if attn_sink is not None else None,
        inv_rope_positions if do_inv_rope else None,
        inv_rope_cos_sin_cache if do_inv_rope else None,
        p_out,
        p_lse,
        write_buf,
        float(scale),
        int(num_splits),
        int(swa_nblk),
        int(swa_bs),
        int(swa_sblk),
        int(swa_stok),
        int(swa_scale_off),
        bool(swa_is_fp8_ds),
        bool(swa_is_fnuz),
        int(ex_nblk),
        int(ex_bs),
        int(ex_sblk),
        int(ex_stok),
        int(ex_scale_off),
        bool(ex_is_fp8_ds),
        int(rope_mode_arg),
    )
    return do_inv_rope


def run_mono_cand_indexer_top512(
    q_fp8: torch.Tensor,
    k_cache_u8: torch.Tensor,
    weights: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    cand_blocks: torch.Tensor,
    out_topk: torch.Tensor,
    next_n: int,
    cand_block_size: int,
    topk_tokens: int,
    mono_max_rows: int = 96,
) -> bool:
    """Phase 3B 1-launch Fused Candidate FP8 WMMA + Zero-(-inf) Radix Top-512 MonoKernel."""
    if os.environ.get("VLLM_DSV41_RDNA4_USE_MONO", "1") == "0":
        return False
    num_rows, h_idx, d_idx = q_fp8.shape
    if (
        num_rows <= 0
        or num_rows > mono_max_rows
        or (h_idx, d_idx) not in ((64, 128), (32, 128))
        or not _hip_active_for(q_fp8)
    ):
        return False

    ext = get_dsv41_hip_extension()
    if ext is None or not hasattr(ext, "mono_cand_indexer_top512_w32"):
        return False

    c_view, k_nblk, k_bs, k_sblk, k_stok = inspect_indexer_k_cache_zero_copy(k_cache_u8, head_dim=d_idx)
    num_cands = int(cand_blocks.shape[1]) * int(cand_block_size)
    s_logits, s_toks = _get_mono_indexer_scratch(q_fp8.device, num_rows, num_cands)

    ext.mono_cand_indexer_top512_w32(
        q_fp8,
        c_view,
        weights,
        block_table,
        seq_lens,
        cand_blocks,
        s_logits,
        s_toks,
        out_topk,
        int(next_n),
        int(cand_block_size),
        int(k_nblk),
        int(k_bs),
        int(k_sblk),
        int(k_stok),
        int(topk_tokens),
    )
    return True


# ---------------------------------------------------------------------------
# Item 1: Zero-Copy 3D Strided Wave32 FP8 Indexer K-Cache Quantize & Insert
# ---------------------------------------------------------------------------
def run_indexer_k_quant_and_cache(
    k: torch.Tensor,
    k_cache_u8: torch.Tensor,
    slot_mapping: torch.Tensor,
    quant_block_size: int = 128,
    scale_fmt: Optional[str] = None,
) -> bool:
    """Quantize & insert [T, 128] indexer K rows into vLLM's 3D/4D strided FP8 cache.

    Prefers native zero-copy 3D strided `ext.indexer_k_quant_and_cache_w32` on RDNA4
    (zero host syncs, HIP-graph safe), with clean fallback to vLLM's
    `torch.ops._C_cache_ops.indexer_k_quant_and_cache`.
    """
    if k.ndim != 2 or int(k.shape[1]) != 128 or quant_block_size != 128:
        return False
    fmt = (scale_fmt or "fp32").strip().lower()
    if fmt not in ("fp32", "ue8m0", ""):
        return False
    ue8m0 = fmt == "ue8m0"

    use_hip_k = os.environ.get("VLLM_DSV41_RDNA4_USE_HIP_K_INSERT", "1") != "0"
    if use_hip_k and _hip_active_for(k):
        ext = get_dsv41_hip_extension()
        if ext is not None and hasattr(ext, "indexer_k_quant_and_cache_w32"):
            c_view, k_nblk, k_bs, k_sblk, k_stok = inspect_indexer_k_cache_zero_copy(
                k_cache_u8, head_dim=128
            )
            ext.indexer_k_quant_and_cache_w32(
                k,
                c_view,
                slot_mapping[: k.shape[0]],
                int(k_nblk),
                int(k_bs),
                int(k_sblk),
                int(k_stok),
                bool(ue8m0),
            )
            return True

    # Fallback: vLLM's built-in cache op (requires contiguous cache view)
    try:
        cache_op = getattr(getattr(torch.ops, "_C_cache_ops", None), "indexer_k_quant_and_cache", None)
        if cache_op is not None and k_cache_u8.is_contiguous():
            cache_op(k, k_cache_u8, slot_mapping[: k.shape[0]], quant_block_size, scale_fmt)
            return True
    except Exception:
        pass
    return False


# ---------------------------------------------------------------------------
# Item 3: Native gfx12 Block-Scaled FP8 / MXFP8 Linear (Decode GEMV + Prefill WMMA)
# ---------------------------------------------------------------------------
FP8_SCALE_BLOCK_128_F32 = 0
FP8_SCALE_MXFP8_32x32_E8M0 = 1
FP8_SCALE_MXFP8_1x32_E8M0 = 2
FP8_SCALE_PER_CHANNEL_F32 = 3
FP8_SCALE_PER_TENSOR_F32 = 4
FP8_SCALE_BLOCK_128_SPLIT_F32 = 5


class FP8LinearDescriptor:
    """Zero-copy descriptor for a row-major [N, K] OCP FP8 linear weight & its scale layout."""

    __slots__ = ("weight", "weight_scale", "bias", "scale_mode", "weight_ptr", "n", "k")

    def __init__(
        self,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        bias: Optional[torch.Tensor],
        scale_mode: int,
    ):
        self.weight = weight
        self.weight_scale = weight_scale
        self.bias = bias
        self.scale_mode = scale_mode
        self.weight_ptr = int(weight.data_ptr())
        self.n = int(weight.shape[0])
        self.k = int(weight.shape[1])


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def _is_e8m0_tensor(t: torch.Tensor) -> bool:
    if t.dtype == torch.uint8:
        return True
    e8m0_dt = getattr(torch, "float8_e8m0fnu", None)
    return e8m0_dt is not None and t.dtype == e8m0_dt


def _is_fp8_e4m3fn_tensor(t: torch.Tensor) -> bool:
    e4m3_dt = getattr(torch, "float8_e4m3fn", None)
    return (e4m3_dt is not None and t.dtype == e4m3_dt) or t.dtype == torch.uint8


def inspect_fp8_linear_for_rdna4(linear: Any) -> Optional[FP8LinearDescriptor]:
    """Inspect a vLLM Linear module and build a zero-copy RDNA4 FP8/MXFP8 descriptor.

    Returns None cleanly for BF16/FP16/unquantized weights or unsupported layouts so
    callers fall back transparently to vLLM's standard linear path.
    """
    if linear is None:
        return None
    w = getattr(linear, "weight", None)
    if not isinstance(w, torch.Tensor) or w.ndim != 2 or not _is_fp8_e4m3fn_tensor(w):
        return None
    if w.stride(-1) != 1:
        return None

    ws = getattr(linear, "weight_scale_inv", None)
    if ws is None:
        ws = getattr(linear, "weight_scale", None)
    if not isinstance(ws, torch.Tensor):
        return None

    # Ignore weights that look like BF16/FP16 stored as something else (must be 1-byte FP8)
    if w.element_size() != 1:
        return None

    N, K = int(w.shape[0]), int(w.shape[1])
    if N <= 0 or K <= 0:
        return None

    bias = getattr(linear, "bias", None)
    if bias is not None and not isinstance(bias, torch.Tensor):
        bias = None

    # Auto-detect exact scale format from (shape, dtype)
    if _is_e8m0_tensor(ws):
        ws_u8 = ws.view(torch.uint8)
        if ws_u8.ndim == 2 and tuple(ws_u8.shape) == (_cdiv(N, 32), _cdiv(K, 32)):
            return FP8LinearDescriptor(w, ws_u8, bias, FP8_SCALE_MXFP8_32x32_E8M0)
        if ws_u8.ndim == 2 and tuple(ws_u8.shape) == (N, _cdiv(K, 32)):
            return FP8LinearDescriptor(w, ws_u8, bias, FP8_SCALE_MXFP8_1x32_E8M0)
        return None

    if not ws.is_floating_point():
        return None

    ws_f32 = ws if ws.dtype == torch.float32 else ws.to(torch.float32)
    if ws_f32.numel() == 1:
        return FP8LinearDescriptor(w, ws_f32.reshape(1), bias, FP8_SCALE_PER_TENSOR_F32)
    if (ws_f32.ndim == 1 and int(ws_f32.shape[0]) == N) or (
        ws_f32.ndim == 2 and tuple(ws_f32.shape) == (N, 1)
    ):
        return FP8LinearDescriptor(w, ws_f32.reshape(N), bias, FP8_SCALE_PER_CHANNEL_F32)
    if ws_f32.ndim == 2 and tuple(ws_f32.shape) == (_cdiv(N, 128), _cdiv(K, 128)):
        return FP8LinearDescriptor(w, ws_f32, bias, FP8_SCALE_BLOCK_128_F32)
    if (
        ws_f32.ndim == 2
        and N % 2 == 0
        and (N // 2) % 128 != 0
        and tuple(ws_f32.shape) == (2 * _cdiv(N // 2, 128), _cdiv(K, 128))
    ):
        return FP8LinearDescriptor(w, ws_f32, bias, FP8_SCALE_BLOCK_128_SPLIT_F32)
    return None


# High-water-mark capture-safe FP8 pre-quantization workspace keyed by (dev_idx, K)
_FP8_PREQUANT_CACHE: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}


def _get_fp8_prequant_scratch(device: torch.device, M: int, K: int) -> tuple[torch.Tensor, torch.Tensor]:
    k_blocks = _cdiv(K, 128)
    dev_idx = device.index if device.index is not None else -1
    key = (dev_idx, K)
    bufs = _FP8_PREQUANT_CACHE.get(key)
    if bufs is not None and int(bufs[0].shape[0]) >= M:
        return bufs[0][:M], bufs[1][:M]
    prealloc_cap = max(int(os.environ.get("VLLM_DSV41_RDNA4_PREALLOC_MAX_TOKENS", "96")), 96)
    if _is_stream_capturing() or M > prealloc_cap:
        return (
            torch.empty((M, K), dtype=torch.uint8, device=device),
            torch.empty((M, k_blocks), dtype=torch.float32, device=device),
        )
    cap_m = max(prealloc_cap, M)
    a_fp8 = torch.empty((cap_m, K), dtype=torch.uint8, device=device)
    a_sc = torch.empty((cap_m, k_blocks), dtype=torch.float32, device=device)
    _FP8_PREQUANT_CACHE[key] = (a_fp8, a_sc)
    return a_fp8[:M], a_sc[:M]


def _run_fp8_linear_core(
    ext: Any,
    x: torch.Tensor,
    desc: FP8LinearDescriptor,
    bias: Optional[torch.Tensor],
    gemv_max_m: int,
) -> torch.Tensor:
    """Dispatch Wave32 GEMV (M<=16), 128x128x128 pre-quantized FP8 WMMA (M>=32 Block-128), or 64x64 WMMA."""
    M = int(x.shape[0])
    gemm128_min_m = int(os.environ.get("VLLM_DSV41_RDNA4_FP8_GEMM128_MIN_M", "32"))
    is_block128_family = desc.scale_mode in (
        FP8_SCALE_BLOCK_128_F32,
        FP8_SCALE_PER_CHANNEL_F32,
        FP8_SCALE_PER_TENSOR_F32,
        FP8_SCALE_BLOCK_128_SPLIT_F32,
    )
    if (
        M >= gemm128_min_m
        and is_block128_family
        and os.environ.get("VLLM_DSV41_RDNA4_USE_FP8_GEMM128", "1") != "0"
        and hasattr(ext, "fp8_linear_prefill_128x128_gfx12")
    ):
        a_fp8, a_sc = _get_fp8_prequant_scratch(x.device, M, desc.k)
        return ext.fp8_linear_prefill_128x128_gfx12(
            x, desc.weight, desc.weight_scale, bias, a_fp8, a_sc, int(desc.scale_mode)
        )
    return ext.fp8_linear_gfx12(
        x, desc.weight, desc.weight_scale, bias, int(desc.scale_mode), int(gemv_max_m)
    )


def try_rdna4_fp8_linear(
    x: torch.Tensor,
    desc: Optional[FP8LinearDescriptor],
    reduce_tp: bool = False,
) -> Optional[torch.Tensor]:
    """Execute native gfx12 block-scaled FP8/MXFP8 linear with Design A fused 1-shot IPC AR.

    When `reduce_tp=True` and 8x8 P2P IPC all-reduce is active for `M <= min(gemv_max_m, ar_max_m)`,
    fuses GEMV + 16B coalesced peer push + poll + FP32 reduction + post-AR bias into ONE
    persistent 64-CTA launch (`fp8_gemv_ipc_allreduce_w32`).
    """
    if desc is None or x.ndim != 2 or x.shape[0] <= 0:
        return None
    if os.environ.get("VLLM_DSV41_RDNA4_USE_FP8_LINEAR", "1") == "0":
        return None
    if int(x.shape[1]) != desc.k or not _hip_active_for(x):
        return None

    ext = get_dsv41_hip_extension()
    if ext is None or not hasattr(ext, "fp8_linear_gfx12"):
        return None

    M = int(x.shape[0])
    gemv_max_m = min(int(os.environ.get("VLLM_DSV41_RDNA4_FP8_GEMV_MAX_M", "16")), 16)

    if reduce_tp:
        from .ipc_allreduce import get_rdna4_ipc_allreduce

        ipc_ar = get_rdna4_ipc_allreduce(device=x.device, max_h=desc.n)
        if (
            ipc_ar is not None
            and ipc_ar.matches_active_tp_group()
            and M <= gemv_max_m
            and ipc_ar.can_reduce(M, desc.n)
            and hasattr(ext, "fp8_gemv_ipc_allreduce_w32")
            and os.environ.get("VLLM_DSV41_RDNA4_FUSE_AR_EPILOGUE", "1") != "0"
        ):
            out = ext.fp8_gemv_ipc_allreduce_w32(
                x,
                desc.weight,
                desc.weight_scale,
                desc.bias,
                ipc_ar.peer_ptrs,
                ipc_ar.cta_epochs,
                int(desc.scale_mode),
                int(ipc_ar.rank),
                int(ipc_ar.tp_size),
                int(ipc_ar.slot_elems),
                int(ipc_ar.flag_offset_bytes),
            )
            return out if out.dtype == x.dtype else out.to(x.dtype)

        # Unfused path: apply bias AFTER TP all-reduce so it is never multiplied by tp_size!
        out = _run_fp8_linear_core(ext, x, desc, None, gemv_max_m)
        if out.dtype != x.dtype:
            out = out.to(x.dtype)
        if ipc_ar is not None and ipc_ar.matches_active_tp_group() and ipc_ar.can_reduce_any(out):
            reduced = ipc_ar.all_reduce(out, inplace=True)
            if reduced is not None:
                out = reduced
            else:
                from vllm.distributed import (
                    get_tensor_model_parallel_world_size,
                    tensor_model_parallel_all_reduce,
                )
                if get_tensor_model_parallel_world_size() > 1:
                    out = tensor_model_parallel_all_reduce(out)
        else:
            from vllm.distributed import (
                get_tensor_model_parallel_world_size,
                tensor_model_parallel_all_reduce,
            )
            if get_tensor_model_parallel_world_size() > 1:
                out = tensor_model_parallel_all_reduce(out)
        if desc.bias is not None:
            out = out + desc.bias.to(dtype=out.dtype)
        return out

    out = _run_fp8_linear_core(ext, x, desc, desc.bias, gemv_max_m)
    return out if out.dtype == x.dtype else out.to(x.dtype)


# ---------------------------------------------------------------------------
# Item 2: Native gfx12 Wave32 Fused MoE Decode (MXFP4 E2M1 + FP8 E4M3)
# ---------------------------------------------------------------------------
MOE_FMT_MXFP4 = 0
MOE_FMT_FP8 = 1


class RDNA4MoEDescriptor:
    """Zero-copy descriptor for row-major 3D routed-expert weights (MXFP4 or FP8)."""

    __slots__ = (
        "fmt",
        "w13",
        "w13_scale",
        "w2",
        "w2_scale",
        "num_experts",
        "hidden_size",
        "inter_real",
        "inter_stride",
        "scale_mode",
        "gate_up_interleaved",
        "w13_ptr",
        "w2_ptr",
    )

    def __init__(
        self,
        fmt: int,
        w13: torch.Tensor,
        w13_scale: torch.Tensor,
        w2: torch.Tensor,
        w2_scale: torch.Tensor,
        num_experts: int,
        hidden_size: int,
        inter_real: int,
        inter_stride: int,
        scale_mode: int,
        gate_up_interleaved: bool = False,
    ):
        self.fmt = fmt
        self.w13 = w13
        self.w13_scale = w13_scale
        self.w2 = w2
        self.w2_scale = w2_scale
        self.num_experts = num_experts
        self.hidden_size = hidden_size
        self.inter_real = inter_real
        self.inter_stride = inter_stride
        self.scale_mode = scale_mode
        self.gate_up_interleaved = gate_up_interleaved
        self.w13_ptr = int(w13.data_ptr())
        self.w2_ptr = int(w2.data_ptr())


# High-water-mark MoE scratch cache keyed by (dev_idx, inter_real). Never caches graph-private tensors!
_MOE_SCRATCH_CACHE: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _get_moe_decode_scratch(
    device: torch.device, num_picks: int, inter_real: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """High-water-mark HIP-graph-safe GPU scratch buffers for Stage-1 mid + device expert grouping."""
    dev_idx = device.index if device.index is not None else -1
    key = (dev_idx, inter_real)
    bufs = _MOE_SCRATCH_CACHE.get(key)
    if bufs is not None and int(bufs[0].shape[0]) >= num_picks:
        return (
            bufs[0][:num_picks],
            bufs[1][:num_picks],
            bufs[2][: num_picks + 1],
            bufs[3][:num_picks],
            bufs[4],
        )
    if _is_stream_capturing():
        p = max(num_picks, 1)
        return (
            torch.empty((p, inter_real), dtype=torch.float32, device=device),
            torch.empty((p,), dtype=torch.int32, device=device),
            torch.empty((p + 1,), dtype=torch.int32, device=device),
            torch.empty((p,), dtype=torch.int32, device=device),
            torch.empty((1,), dtype=torch.int32, device=device),
        )
    cap_p = max(640, num_picks, 1)
    mid_f32 = torch.empty((cap_p, inter_real), dtype=torch.float32, device=device)
    uniq = torch.empty((cap_p,), dtype=torch.int32, device=device)
    offs = torch.empty((cap_p + 1,), dtype=torch.int32, device=device)
    spicks = torch.empty((cap_p,), dtype=torch.int32, device=device)
    num_u = torch.empty((1,), dtype=torch.int32, device=device)
    bufs = (mid_f32, uniq, offs, spicks, num_u)
    _MOE_SCRATCH_CACHE[key] = bufs
    return (
        bufs[0][:num_picks],
        bufs[1][:num_picks],
        bufs[2][: num_picks + 1],
        bufs[3][:num_picks],
        bufs[4],
    )


def _detect_3d_fp8_scale_mode(
    ws: torch.Tensor, num_experts: int, rows: int, cols: int
) -> Optional[int]:
    if _is_e8m0_tensor(ws):
        ws_u8 = ws.view(torch.uint8)
        if ws_u8.ndim == 3 and tuple(ws_u8.shape) == (num_experts, _cdiv(rows, 32), _cdiv(cols, 32)):
            return FP8_SCALE_MXFP8_32x32_E8M0
        if ws_u8.ndim == 3 and tuple(ws_u8.shape) == (num_experts, rows, _cdiv(cols, 32)):
            return FP8_SCALE_MXFP8_1x32_E8M0
        return None
    if not ws.is_floating_point():
        return None
    if ws.numel() == 1 or (ws.ndim == 1 and int(ws.shape[0]) == num_experts) or (
        ws.ndim == 2 and tuple(ws.shape) == (num_experts, 1)
    ) or (ws.ndim == 3 and tuple(ws.shape) == (num_experts, 1, 1)):
        return FP8_SCALE_PER_TENSOR_F32
    if (ws.ndim == 2 and tuple(ws.shape) == (num_experts, rows)) or (
        ws.ndim == 3 and tuple(ws.shape) == (num_experts, rows, 1)
    ):
        return FP8_SCALE_PER_CHANNEL_F32
    if ws.ndim == 3 and tuple(ws.shape) == (num_experts, _cdiv(rows, 128), _cdiv(cols, 128)):
        return FP8_SCALE_BLOCK_128_F32
    if (
        ws.ndim == 3
        and rows % 2 == 0
        and (rows // 2) % 128 != 0
        and tuple(ws.shape) == (num_experts, 2 * _cdiv(rows // 2, 128), _cdiv(cols, 128))
    ):
        return FP8_SCALE_BLOCK_128_SPLIT_F32
    return None


def _normalize_expert_3d_zero_copy(t: torch.Tensor) -> Optional[torch.Tensor]:
    """Ensure inner dim -1 has unit stride without copying (supports OAI Triton StridedLayout)."""
    if not isinstance(t, torch.Tensor) or t.ndim != 3:
        return None
    if t.stride(2) == 1:
        return t
    if t.stride(1) == 1:
        return t.transpose(1, 2)
    return None


def _detect_gate_up_interleaved(routed_experts: Any) -> bool:
    """Detect whether w13 rows are interleaved [g0, u0, g1, u1, ...] vs split [g..., u...]."""
    env = os.environ.get("VLLM_DSV41_RDNA4_MOE_GATE_UP_INTERLEAVED", "auto").strip().lower()
    if env in ("1", "true", "yes"):
        return True
    if env in ("0", "false", "no"):
        return False
    if routed_experts is None:
        return False
    qm = getattr(routed_experts, "quant_method", None)
    moe_kernel = getattr(qm, "moe_kernel", None) if qm is not None else None
    fused = getattr(moe_kernel, "fused_experts", None) if moe_kernel is not None else None
    for obj in (routed_experts, qm, fused):
        if obj is None:
            continue
        for attr in ("w13_interleaved", "is_gate_up_interleaved", "interleaved_gate_up"):
            val = getattr(obj, attr, None)
            if isinstance(val, bool):
                return val
    act = str(getattr(routed_experts, "activation", "")).lower()
    if "swigluoai" in act:
        return True
    return False


def _verify_zero_padded_inter(
    w13: torch.Tensor,
    w2: torch.Tensor,
    inter_real: int,
    inter_stride: int,
    is_fp4: bool,
    gate_up_interleaved: bool = False,
) -> bool:
    """Confirm trailing padded intermediate columns [inter_real..inter_stride) are zero."""
    if inter_real <= 0 or inter_real >= inter_stride:
        return False
    div = 2 if is_fp4 else 1
    if inter_real % div != 0:
        return False
    # Never trigger a D2H `.any()` sync inside an active HIP graph capture!
    try:
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            return False
    except Exception:
        pass
    try:
        w13_u8 = w13.view(torch.uint8)
        w2_u8 = w2.view(torch.uint8)
        if gate_up_interleaved:
            pad_13 = bool(w13_u8[:, 2 * inter_real :].any())
        else:
            pad_13 = bool(w13_u8[:, inter_real:inter_stride].any()) or bool(
                w13_u8[:, inter_stride + inter_real :].any()
            )
        pad_2 = bool(w2_u8[:, :, inter_real // div :].any())
        return not (pad_13 or pad_2)
    except Exception:
        return False


def _build_rdna4_moe_descriptor_from_tensors(
    w13_raw: torch.Tensor,
    w13_s_raw: torch.Tensor,
    w2_raw: torch.Tensor,
    w2_s_raw: torch.Tensor,
    inter_real_hint: Optional[int] = None,
    gate_up_interleaved: bool = False,
    verify_pad_on_tensors: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
) -> Optional[RDNA4MoEDescriptor]:
    """Build a zero-copy RDNA4MoEDescriptor from 3D weight/scale tensors (native or transposed)."""
    if not all(isinstance(t, torch.Tensor) for t in (w13_raw, w13_s_raw, w2_raw, w2_s_raw)):
        return None
    if w13_raw.element_size() != 1 or w2_raw.element_size() != 1:
        return None
    w13 = _normalize_expert_3d_zero_copy(w13_raw)
    w2 = _normalize_expert_3d_zero_copy(w2_raw)
    if w13 is None or w2 is None:
        return None

    E, two_np, w13_kb = int(w13.shape[0]), int(w13.shape[1]), int(w13.shape[2])
    E2, H, w2_kb = int(w2.shape[0]), int(w2.shape[1]), int(w2.shape[2])
    if E != E2 or two_np % 2 != 0:
        return None
    inter_stride = two_np // 2
    pad_w13, pad_w2 = verify_pad_on_tensors if verify_pad_on_tensors is not None else (w13, w2)

    if (
        w13.dtype == torch.uint8
        and w2.dtype == torch.uint8
        and w13_kb * 2 == H
        and w2_kb * 2 == inter_stride
        and _is_e8m0_tensor(w13_s_raw)
        and _is_e8m0_tensor(w2_s_raw)
    ):
        s13 = _normalize_expert_3d_zero_copy(w13_s_raw.view(torch.uint8))
        s2 = _normalize_expert_3d_zero_copy(w2_s_raw.view(torch.uint8))
        if (
            s13 is not None
            and s2 is not None
            and tuple(s13.shape) == (E, two_np, _cdiv(H, 32))
            and tuple(s2.shape) == (E, H, _cdiv(inter_stride, 32))
        ):
            inter_real = inter_stride
            if (
                inter_real_hint is not None
                and 0 < inter_real_hint < inter_stride
                and inter_real_hint % 32 == 0
                and _verify_zero_padded_inter(
                    pad_w13, pad_w2, inter_real_hint, inter_stride,
                    is_fp4=True, gate_up_interleaved=gate_up_interleaved,
                )
            ):
                inter_real = inter_real_hint
            return RDNA4MoEDescriptor(
                fmt=MOE_FMT_MXFP4, w13=w13, w13_scale=s13, w2=w2, w2_scale=s2,
                num_experts=E, hidden_size=H, inter_real=inter_real, inter_stride=inter_stride,
                scale_mode=FP8_SCALE_MXFP8_1x32_E8M0, gate_up_interleaved=gate_up_interleaved,
            )

    if (
        _is_fp8_e4m3fn_tensor(w13)
        and _is_fp8_e4m3fn_tensor(w2)
        and w13_kb == H
        and w2_kb == inter_stride
    ):
        s13_cand = (
            _normalize_expert_3d_zero_copy(w13_s_raw.view(torch.uint8))
            if (_is_e8m0_tensor(w13_s_raw) and w13_s_raw.ndim == 3)
            else w13_s_raw
        )
        s2_cand = (
            _normalize_expert_3d_zero_copy(w2_s_raw.view(torch.uint8))
            if (_is_e8m0_tensor(w2_s_raw) and w2_s_raw.ndim == 3)
            else w2_s_raw
        )
        if s13_cand is None or s2_cand is None:
            return None
        m13 = _detect_3d_fp8_scale_mode(s13_cand, E, two_np, H)
        m2 = _detect_3d_fp8_scale_mode(s2_cand, E, H, inter_stride)
        modes_compatible = (m13 is not None and m13 == m2) or (
            m13 == FP8_SCALE_BLOCK_128_SPLIT_F32 and m2 == FP8_SCALE_BLOCK_128_F32
        )
        if modes_compatible:
            inter_real = inter_stride
            if (
                inter_real_hint is not None
                and 0 < inter_real_hint < inter_stride
                and inter_real_hint % 32 == 0
                and _verify_zero_padded_inter(
                    pad_w13, pad_w2, inter_real_hint, inter_stride,
                    is_fp4=False, gate_up_interleaved=gate_up_interleaved,
                )
            ):
                inter_real = inter_real_hint
            return RDNA4MoEDescriptor(
                fmt=MOE_FMT_FP8, w13=w13, w13_scale=s13_cand, w2=w2, w2_scale=s2_cand,
                num_experts=E, hidden_size=H, inter_real=inter_real, inter_stride=inter_stride,
                scale_mode=m13, gate_up_interleaved=gate_up_interleaved,
            )
    return None


def inspect_rdna4_moe_weights(
    routed_experts: Any,
    inter_real_hint: Optional[int] = None,
    plain_override: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None,
) -> Optional[RDNA4MoEDescriptor]:
    """Inspect full RoutedExperts tensors and build a zero-copy RDNA4MoEDescriptor."""
    if routed_experts is None or getattr(routed_experts, "expert_map", None) is not None:
        return None
    if getattr(routed_experts, "w13_bias", None) is not None or getattr(
        routed_experts, "w2_bias", None
    ) is not None:
        return None
    if plain_override is not None:
        w13, w13_s, w2, w2_s = plain_override
    else:
        w13 = getattr(routed_experts, "w13_weight", None)
        w2 = getattr(routed_experts, "w2_weight", None)
        w13_s = getattr(routed_experts, "w13_weight_scale", None)
        if w13_s is None:
            w13_s = getattr(routed_experts, "w13_weight_scale_inv", None)
        w2_s = getattr(routed_experts, "w2_weight_scale", None)
        if w2_s is None:
            w2_s = getattr(routed_experts, "w2_weight_scale_inv", None)
    return _build_rdna4_moe_descriptor_from_tensors(
        w13, w13_s, w2, w2_s,
        inter_real_hint=inter_real_hint,
        gate_up_interleaved=_detect_gate_up_interleaved(routed_experts),
    )


def inspect_rdna4_paged_slot_moe(
    cache: Any,
    routed_experts: Any,
    inter_real_hint: Optional[int] = None,
) -> Optional[RDNA4MoEDescriptor]:
    """Full Fusion: Build a zero-copy RDNA4MoEDescriptor directly over TritonSlotCache.slots."""
    if cache is None or routed_experts is None:
        return None
    slots = getattr(cache, "slots", None)
    if not isinstance(slots, dict) or "w13_bias" in slots or "w2_bias" in slots:
        return None
    if getattr(routed_experts, "w13_bias", None) is not None or getattr(
        routed_experts, "w2_bias", None
    ) is not None:
        return None
    w13_slot = slots.get("w13_weight")
    s13_slot = slots.get("w13_weight_scale")
    w2_slot = slots.get("w2_weight")
    s2_slot = slots.get("w2_weight_scale")
    if not all(isinstance(t, torch.Tensor) for t in (w13_slot, s13_slot, w2_slot, s2_slot)):
        return None
    src_w13 = _normalize_expert_3d_zero_copy(getattr(routed_experts, "w13_weight", None))
    src_w2 = _normalize_expert_3d_zero_copy(getattr(routed_experts, "w2_weight", None))
    verify_pair = (src_w13, src_w2) if (src_w13 is not None and src_w2 is not None) else None
    if verify_pair is None:
        inter_real_hint = None
    # When TritonSlotCache was armed with trimmed 288-column slabs, slots are already compact!
    trimmed_ir = getattr(cache, "trimmed_inter_real", None)
    if trimmed_ir is not None:
        return _build_rdna4_moe_descriptor_from_tensors(
            w13_slot, s13_slot, w2_slot, s2_slot,
            inter_real_hint=None,
            gate_up_interleaved=bool(
                getattr(cache, "trimmed_gate_up_interleaved", _detect_gate_up_interleaved(routed_experts))
            ),
            verify_pad_on_tensors=None,
        )
    return _build_rdna4_moe_descriptor_from_tensors(
        w13_slot, s13_slot, w2_slot, s2_slot,
        inter_real_hint=inter_real_hint,
        gate_up_interleaved=_detect_gate_up_interleaved(routed_experts),
        verify_pad_on_tensors=verify_pair,
    )


def try_prepare_rdna4_trimmed_mxfp4_spec(
    routed_experts: Any,
    inter_real_hint: Optional[int] = None,
    slots: int = 0,
) -> Optional[dict[str, Any]]:
    """v0.6.5 Upgrade 2: Verify whether `routed_experts` qualifies for compact 288-column
    trimmed MXFP4 slot slabs (-25% VRAM and -25% PCIe UVA miss bytes at TP8).

    Returns a spec dict `{inter_real, inter_stride, hidden_size, gate_up_interleaved}`
    or None (cleanly keeping standard padded slots with OAI Triton fallback).
    """
    if (
        routed_experts is None
        or slots <= 0
        or slots > 512
        or os.environ.get("VLLM_DSV41_RDNA4_USE_MOE", "1") == "0"
        or os.environ.get("VLLM_DSV41_RDNA4_FUSE_PAGED_MOE", "1") == "0"
        or os.environ.get("VLLM_DSV41_RDNA4_USE_MOE_PREFILL_WMMA", "1") == "0"
    ):
        return None
    if getattr(routed_experts, "w13_bias", None) is not None or getattr(
        routed_experts, "w2_bias", None
    ) is not None:
        return None
    ext = get_dsv41_hip_extension()
    if ext is None or not all(
        hasattr(ext, fn)
        for fn in (
            "gather_trimmed_mxfp4_slots_w32",
            "moe_mxfp4_decode_w32",
            "moe_mxfp4_prefill_wmma_gfx12",
        )
    ):
        return None

    w13_raw = getattr(routed_experts, "w13_weight", None)
    s13_raw = getattr(routed_experts, "w13_weight_scale", None)
    w2_raw = getattr(routed_experts, "w2_weight", None)
    s2_raw = getattr(routed_experts, "w2_weight_scale", None)
    if not all(isinstance(t, torch.Tensor) for t in (w13_raw, s13_raw, w2_raw, s2_raw)):
        return None
    if not _hip_active_for(w13_raw):
        return None

    w13 = _normalize_expert_3d_zero_copy(w13_raw)
    w2 = _normalize_expert_3d_zero_copy(w2_raw)
    s13 = _normalize_expert_3d_zero_copy(s13_raw.view(torch.uint8)) if _is_e8m0_tensor(s13_raw) else None
    s2 = _normalize_expert_3d_zero_copy(s2_raw.view(torch.uint8)) if _is_e8m0_tensor(s2_raw) else None
    if w13 is None or w2 is None or s13 is None or s2 is None:
        return None
    if w13.dtype != torch.uint8 or w2.dtype != torch.uint8:
        return None

    E, two_np, w13_kb = int(w13.shape[0]), int(w13.shape[1]), int(w13.shape[2])
    E2, H, w2_kb = int(w2.shape[0]), int(w2.shape[1]), int(w2.shape[2])
    if E != E2 or two_np % 2 != 0:
        return None
    inter_stride = two_np // 2
    if w13_kb * 2 != H or w2_kb * 2 != inter_stride:
        return None
    if tuple(s13.shape) != (E, two_np, _cdiv(H, 32)) or tuple(s2.shape) != (E, H, _cdiv(inter_stride, 32)):
        return None

    if inter_real_hint is None or not (0 < inter_real_hint < inter_stride) or (inter_real_hint % 32 != 0):
        return None
    interleaved = _detect_gate_up_interleaved(routed_experts)
    if not _verify_zero_padded_inter(
        w13, w2, inter_real_hint, inter_stride, is_fp4=True, gate_up_interleaved=interleaved
    ):
        return None
    return {
        "inter_real": int(inter_real_hint),
        "inter_stride": int(inter_stride),
        "hidden_size": int(H),
        "gate_up_interleaved": bool(interleaved),
    }

# High-water-mark capture-safe FP8 WMMA Prefill/MTP MoE workspace keyed by (dev_idx, H, inter_real)
_MOE_PREFILL_SCRATCH_CACHE: dict[tuple[int, int, int], tuple[torch.Tensor, ...]] = {}


def _get_moe_prefill_wmma_scratch(
    device: torch.device, M: int, H: int, topk: int, inter_real: int, num_experts: int
) -> tuple[torch.Tensor, ...]:
    P = max(M * topk, 1)
    max_tiles = min(P, num_experts + (P // 16) + 1)
    kb_h = _cdiv(H, 128)
    kb_i = _cdiv(inter_real, 128)
    dev_idx = device.index if device.index is not None else -1
    key = (dev_idx, H, inter_real)
    bufs = _MOE_PREFILL_SCRATCH_CACHE.get(key)
    if (
        bufs is not None
        and int(bufs[0].shape[0]) >= M
        and int(bufs[2].shape[0]) >= P
        and int(bufs[6].shape[0]) >= max_tiles
    ):
        return (
            bufs[0][:M], bufs[1][:M], bufs[2][:P], bufs[3][:P], bufs[4][:P],
            bufs[5][:P], bufs[6][:max_tiles], bufs[7][:max_tiles], bufs[8][:max_tiles],
            bufs[9], bufs[10][:M],
        )

    prealloc_cap = max(int(os.environ.get("VLLM_DSV41_RDNA4_PREALLOC_MAX_TOKENS", "96")), 96)
    if _is_stream_capturing() or M > prealloc_cap:
        return (
            torch.empty((M, H), dtype=torch.uint8, device=device),
            torch.empty((M, kb_h), dtype=torch.float32, device=device),
            torch.empty((P, inter_real), dtype=torch.bfloat16, device=device),
            torch.empty((P, inter_real), dtype=torch.uint8, device=device),
            torch.empty((P, kb_i), dtype=torch.float32, device=device),
            torch.empty((P,), dtype=torch.int32, device=device),
            torch.empty((max_tiles,), dtype=torch.int32, device=device),
            torch.empty((max_tiles,), dtype=torch.int32, device=device),
            torch.empty((max_tiles,), dtype=torch.int32, device=device),
            torch.empty((1,), dtype=torch.int32, device=device),
            torch.empty((M, H), dtype=torch.float32, device=device),
        )

    cap_m = max(prealloc_cap, M)
    cap_p = max(cap_m * max(topk, 6), P)
    cap_t = max(min(cap_p, max(num_experts, 384) + (cap_p // 16) + 1), max_tiles)
    alloc = (
        torch.empty((cap_m, H), dtype=torch.uint8, device=device),
        torch.empty((cap_m, kb_h), dtype=torch.float32, device=device),
        torch.empty((cap_p, inter_real), dtype=torch.bfloat16, device=device),
        torch.empty((cap_p, inter_real), dtype=torch.uint8, device=device),
        torch.empty((cap_p, kb_i), dtype=torch.float32, device=device),
        torch.empty((cap_p,), dtype=torch.int32, device=device),
        torch.empty((cap_t,), dtype=torch.int32, device=device),
        torch.empty((cap_t,), dtype=torch.int32, device=device),
        torch.empty((cap_t,), dtype=torch.int32, device=device),
        torch.empty((1,), dtype=torch.int32, device=device),
        torch.empty((cap_m, H), dtype=torch.float32, device=device),
    )
    _MOE_PREFILL_SCRATCH_CACHE[key] = alloc
    return (
        alloc[0][:M], alloc[1][:M], alloc[2][:P], alloc[3][:P], alloc[4][:P],
        alloc[5][:P], alloc[6][:max_tiles], alloc[7][:max_tiles], alloc[8][:max_tiles],
        alloc[9], alloc[10][:M],
    )


def try_rdna4_moe_decode(
    x: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    desc: Optional[RDNA4MoEDescriptor],
    swiglu_limit: float = 10.0,
    shared_out: Optional[torch.Tensor] = None,
    reduce_tp: bool = False,
) -> Optional[torch.Tensor]:
    """Execute Item 2 native gfx12 Wave32 Fused MoE Decode (MXFP4 or FP8).

    When `reduce_tp=True` and Design A 1-shot IPC all-reduce is active for `M <= ar_max_m`,
    fuses Stage-2 Down + top-k combine + optional `shared_out` add + 1-shot IPC all-reduce
    into ONE persistent 64-CTA launch (`moe_*_ipc_decode_w32`).
    """
    if desc is None or x.ndim != 2 or topk_ids.ndim != 2 or topk_weights.ndim != 2:
        return None
    if os.environ.get("VLLM_DSV41_RDNA4_USE_MOE", "1") == "0":
        return None

    M, H = int(x.shape[0]), int(x.shape[1])
    topk = int(topk_ids.shape[1])
    if M <= 0 or H != desc.hidden_size or int(topk_ids.shape[0]) != M:
        return None
    if not _hip_active_for(x):
        return None

    ext = get_dsv41_hip_extension()
    if ext is None:
        return None

    env_lim = os.environ.get("VLLM_DSV41_RDNA4_MOE_SWIGLU_LIMIT", "").strip()
    if env_lim:
        swiglu_limit = float(env_lim)

    # v0.6.4/v0.6.5: Grouped gfx12 FP8 WMMA for M >= 17 (BOTH FP8 AND bit-exact MXFP4->FP8 WMMA!)
    # Covers concurrency-16 MTP (M=18..96), token_waves, expert_waves route_chunks, AND prefill!
    moe_wmma_min_m = int(os.environ.get("VLLM_DSV41_RDNA4_MOE_WMMA_MIN_M", "17"))
    use_prefill_wmma = (
        M >= moe_wmma_min_m
        and desc.num_experts <= 512
        and os.environ.get("VLLM_DSV41_RDNA4_USE_MOE_PREFILL_WMMA", "1") != "0"
        and (
            (desc.fmt == MOE_FMT_FP8 and hasattr(ext, "moe_fp8_prefill_wmma_gfx12"))
            or (desc.fmt == MOE_FMT_MXFP4 and hasattr(ext, "moe_mxfp4_prefill_wmma_gfx12"))
        )
    )
    if use_prefill_wmma:
        (
            x_fp8_b, x_sc_b, mid_bf16_b, mid_fp8_b, mid_sc_b,
            spicks_b, te_b, ts_b, tl_b, tot_t_b, out_f32_b,
        ) = _get_moe_prefill_wmma_scratch(
            x.device, M, H, topk, desc.inter_real, desc.num_experts
        )
        if desc.fmt == MOE_FMT_FP8:
            out = ext.moe_fp8_prefill_wmma_gfx12(
                x, desc.w13, desc.w13_scale, desc.w2, desc.w2_scale,
                topk_ids, topk_weights,
                x_fp8_b, x_sc_b, mid_bf16_b, mid_fp8_b, mid_sc_b,
                spicks_b, te_b, ts_b, tl_b, tot_t_b, out_f32_b,
                int(desc.inter_real), int(desc.scale_mode), float(swiglu_limit),
                bool(desc.gate_up_interleaved),
            )
        else:
            out = ext.moe_mxfp4_prefill_wmma_gfx12(
                x, desc.w13, desc.w13_scale, desc.w2, desc.w2_scale,
                topk_ids, topk_weights,
                x_fp8_b, x_sc_b, mid_bf16_b, mid_fp8_b, mid_sc_b,
                spicks_b, te_b, ts_b, tl_b, tot_t_b, out_f32_b,
                int(desc.inter_real), float(swiglu_limit),
                bool(desc.gate_up_interleaved),
            )
        if out.dtype != x.dtype:
            out = out.to(x.dtype)
        if shared_out is not None:
            out = out + shared_out.to(dtype=out.dtype)
        if reduce_tp:
            from .ipc_allreduce import get_rdna4_ipc_allreduce

            ipc_ar = get_rdna4_ipc_allreduce(device=x.device, max_h=H)
            if ipc_ar is not None and ipc_ar.matches_active_tp_group() and ipc_ar.can_reduce_any(out):
                reduced = ipc_ar.all_reduce(out, inplace=True)
                if reduced is not None:
                    return reduced
            from vllm.distributed import (
                get_tensor_model_parallel_world_size,
                tensor_model_parallel_all_reduce,
            )
            if get_tensor_model_parallel_world_size() > 1:
                out = tensor_model_parallel_all_reduce(out)
        return out

    max_m = int(os.environ.get("VLLM_DSV41_RDNA4_MOE_MAX_M", "96"))
    if M > max_m:
        return None

    num_picks = M * topk
    mid_f32, uniq, offs, spicks, num_u = _get_moe_decode_scratch(
        x.device, num_picks, desc.inter_real
    )

    if reduce_tp:
        from .ipc_allreduce import get_rdna4_ipc_allreduce

        ipc_ar = get_rdna4_ipc_allreduce(device=x.device, max_h=H)
        fuse_ar = os.environ.get("VLLM_DSV41_RDNA4_FUSE_AR_EPILOGUE", "1") != "0"
        if ipc_ar is not None and ipc_ar.matches_active_tp_group() and ipc_ar.can_reduce(M, H) and fuse_ar:
            if desc.fmt == MOE_FMT_MXFP4 and hasattr(ext, "moe_mxfp4_ipc_decode_w32"):
                out = ext.moe_mxfp4_ipc_decode_w32(
                    x, desc.w13, desc.w13_scale, desc.w2, desc.w2_scale,
                    topk_ids, topk_weights, shared_out,
                    mid_f32, uniq, offs, spicks, num_u,
                    ipc_ar.peer_ptrs, ipc_ar.cta_epochs,
                    int(desc.inter_real), float(swiglu_limit),
                    int(ipc_ar.rank), int(ipc_ar.tp_size),
                    int(ipc_ar.slot_elems), int(ipc_ar.flag_offset_bytes),
                    bool(desc.gate_up_interleaved),
                )
                return out if out.dtype == x.dtype else out.to(x.dtype)
            if desc.fmt == MOE_FMT_FP8 and hasattr(ext, "moe_fp8_ipc_decode_w32"):
                out = ext.moe_fp8_ipc_decode_w32(
                    x, desc.w13, desc.w13_scale, desc.w2, desc.w2_scale,
                    topk_ids, topk_weights, shared_out,
                    mid_f32, uniq, offs, spicks, num_u,
                    ipc_ar.peer_ptrs, ipc_ar.cta_epochs,
                    int(desc.inter_real), int(desc.scale_mode), float(swiglu_limit),
                    int(ipc_ar.rank), int(ipc_ar.tp_size),
                    int(ipc_ar.slot_elems), int(ipc_ar.flag_offset_bytes),
                    bool(desc.gate_up_interleaved),
                )
                return out if out.dtype == x.dtype else out.to(x.dtype)

    if desc.fmt == MOE_FMT_MXFP4:
        if not hasattr(ext, "moe_mxfp4_decode_w32"):
            return None
        out = ext.moe_mxfp4_decode_w32(
            x, desc.w13, desc.w13_scale, desc.w2, desc.w2_scale,
            topk_ids, topk_weights, mid_f32, uniq, offs, spicks, num_u,
            int(desc.inter_real), float(swiglu_limit), bool(desc.gate_up_interleaved),
        )
    else:
        if not hasattr(ext, "moe_fp8_decode_w32"):
            return None
        out = ext.moe_fp8_decode_w32(
            x, desc.w13, desc.w13_scale, desc.w2, desc.w2_scale,
            topk_ids, topk_weights, mid_f32, uniq, offs, spicks, num_u,
            int(desc.inter_real), int(desc.scale_mode), float(swiglu_limit), bool(desc.gate_up_interleaved),
        )

    if out.dtype != x.dtype:
        out = out.to(x.dtype)
    if shared_out is not None:
        out = out + shared_out.to(dtype=out.dtype)
    if reduce_tp:
        from .ipc_allreduce import get_rdna4_ipc_allreduce

        ipc_ar = get_rdna4_ipc_allreduce(device=x.device, max_h=H)
        if ipc_ar is not None and ipc_ar.matches_active_tp_group() and ipc_ar.can_reduce_any(out):
            reduced = ipc_ar.all_reduce(out, inplace=True)
            if reduced is not None:
                return reduced
        from vllm.distributed import (
            get_tensor_model_parallel_world_size,
            tensor_model_parallel_all_reduce,
        )
        if get_tensor_model_parallel_world_size() > 1:
            out = tensor_model_parallel_all_reduce(out)
    return out


def preallocate_rdna4_graph_workspaces(
    device: torch.device,
    *,
    max_tokens: Optional[int] = None,
    topk_experts: int = 6,
    inter_real: int = 288,
    h_q: int = 8,
    head_dim: int = 512,
    num_cands: int = 16384,
    index_topk: int = 512,
    block_sizes: Tuple[int, ...] = (64, 128),
    vocab_size: Optional[int] = None,
) -> dict[str, int]:
    """Eagerly pre-allocate all 5 RDNA4 static scratch caches outside HIP graph capture.

    Prevents graph-private memory-pool poisoning across all concurrency 1..16 capture buckets
    (up to M=96 MTP verification tokens, ~15 MiB total VRAM per GPU). Safe no-op during capture.
    """
    if _is_stream_capturing():
        return {}
    if max_tokens is None:
        max_tokens = max(int(os.environ.get("VLLM_DSV41_RDNA4_PREALLOC_MAX_TOKENS", "96")), 16)

    # 1. MoE Stage-1 mid + CSR grouping scratch
    max_picks = max(max_tokens * max(int(topk_experts), 1), 640)
    if inter_real > 0:
        _get_moe_decode_scratch(device, max_picks, int(inter_real))

    # 2. 1-launch fused candidate indexer + Radix Top-512 scratch
    if num_cands > 0:
        _get_mono_indexer_scratch(device, max_tokens, int(num_cands))

    # 3. Split-KV attention workspace for all active decode split regimes
    from .triton_kernels.unified_mla_splitkv_w32 import (
        _get_split_kv_workspace,
        choose_dsv41_rdna4_kv_splits,
    )

    if h_q > 0 and head_dim > 0:
        seen_splits: dict[int, int] = {}
        for tok_probe in (4, 8, 16, 32, max_tokens):
            ns = choose_dsv41_rdna4_kv_splits(tok_probe, h_q, is_decode=True)
            if ns > 1:
                seen_splits[ns] = max(seen_splits.get(ns, 0), tok_probe)
        for ns, cap_t in seen_splits.items():
            _get_split_kv_workspace(device, cap_t, ns, h_q, head_dim)

    # 4. 1-launch Top-K physical slot packer buffers (for compress_ratio=1 and 2 block sizes)
    from .mono.dsv41_meta_pack_w32 import META_PACK_MAX_ROWS, _get_static_topk_pack_buffers

    pack_rows = max(min(max_tokens, META_PACK_MAX_ROWS), 1)
    if index_topk > 0:
        for bs in block_sizes:
            if bs > 0:
                _get_static_topk_pack_buffers(device, pack_rows, int(index_topk), int(bs))

    # 5. Fused DSpark Markov sampling scratch buffers (if vocab_size provided)
    if vocab_size is not None and vocab_size > 0:
        try:
            from ..ops import fused_markov

            fused_markov._scratch(device, int(vocab_size), False)
            fused_markov._scratch(device, int(vocab_size), True)
        except Exception:
            pass

    # 6. Pre-quantized 128x128 FP8 GEMM scratch (wo_b K=1024, wo_a K=4096, dense/shared K=5120)
    for k_dim in (1024, 4096, 5120):
        _get_fp8_prequant_scratch(device, max_tokens, k_dim)

    # 7. Grouped FP8 WMMA MoE scratch for concurrency-16 MTP capture buckets (M <= max_tokens)
    if inter_real > 0:
        _get_moe_prefill_wmma_scratch(device, max_tokens, 5120, max(int(topk_experts), 6), int(inter_real), 384)

    return {
        "max_tokens": int(max_tokens),
        "max_picks": int(max_picks),
        "inter_real": int(inter_real),
        "h_q": int(h_q),
    }
