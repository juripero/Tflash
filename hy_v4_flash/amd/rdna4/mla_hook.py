"""Option A non-invasive Sparse MLA hook for HYV4 Flash (BF16 AND FP8 KV WITH Learnable Sinks).

Transparently wraps `rocm_sparse_attn_decode_bf16`, `rocm_sparse_attn_decode`, and
`rocm_sparse_attn_prefill` when `is_rdna4_hy4_arch()` is True and `(head_dim, nope, rope) == (576, 512, 64)`:
  - BF16 KV (`kv.dtype == torch.bfloat16`):
      * Prefill -> `hy4_mla_bf16_prefill_wmma` (gfx12 BF16 WMMA)
      * Decode  -> `hy4_mono_mla_bf16_decode` (Persistent 64-CTA Wave32 MonoKernel) / Triton Split-KV
  - FP8 KV (`kv.dtype == torch.uint8`, 648B E8M0 per-64 or 656B FP32 per-128) WITH Learnable Sinks:
      * Prefill -> `hy4_mla_fp8_wmma_prefill` (native gfx12 FP8xFP8 WMMA, ~325 TF!)
      * Decode  -> `hy4_mono_mla_fp8_decode` (Persistent 64-CTA Wave32 FP8 MonoKernel, ~1.78x less BW!) / Triton Split-KV
"""

from __future__ import annotations

import os
from typing import Optional

import torch

from . import is_rdna4_hy4_arch
from .hip_ops import (
    try_hy4_mla_bf16_prefill_hip,
    try_hy4_mla_fp8_prefill_hip,
    try_hy4_mono_mla_bf16_decode_hip,
    try_hy4_mono_mla_fp8_decode_hip,
)
from .triton_kernels.hy4_sparse_mla_bf16_w32 import (
    choose_hy4_rdna4_kv_splits,
    hy4_sparse_mla_bf16_splitkv_w32,
)
from .triton_kernels.hy4_sparse_mla_fp8_w32 import (
    hy4_sparse_mla_fp8_splitkv_w32,
)

_HOOK_INSTALLED = False


def _dense_to_ragged_indices(
    indices: torch.Tensor, topk_length: Optional[torch.Tensor]
) -> tuple[torch.Tensor, torch.Tensor]:
    idx2d = indices.reshape(indices.shape[0], -1).to(torch.int32)
    lens = (
        topk_length.to(torch.int32).reshape(-1)
        if topk_length is not None
        else (idx2d >= 0).sum(dim=-1, dtype=torch.int32)
    )
    indptr = torch.zeros(idx2d.shape[0] + 1, dtype=torch.int32, device=idx2d.device)
    torch.cumsum(lens, dim=0, out=indptr[1:])
    cols = torch.arange(idx2d.shape[1], dtype=torch.int32, device=idx2d.device).unsqueeze(0)
    ragged = idx2d[cols < lens.unsqueeze(1)].contiguous()
    return ragged, indptr


def rdna4_hy4_sparse_attn_decode_bf16(
    q: torch.Tensor,
    kv: torch.Tensor,
    scale: float,
    head_dim: int,
    nope_head_dim: int,
    rope_head_dim: int,
    attn_sink: Optional[torch.Tensor],
    output: torch.Tensor,
    ragged_indices: torch.Tensor,
    ragged_indptr: torch.Tensor,
    num_splits: int = 0,
) -> None:
    mono_max_b = int(os.environ.get("VLLM_HY4_RDNA4_MONO_MAX_BATCH", "16"))
    splits = choose_hy4_rdna4_kv_splits(q.shape[0], q.shape[1], is_decode=True)
    if kv.dtype == torch.uint8:
        if try_hy4_mono_mla_fp8_decode_hip(
            q=q, kv_u8=kv, ragged_indices=ragged_indices, ragged_indptr=ragged_indptr,
            attn_sink=attn_sink, scale=scale, output=output,
            num_splits_hint=splits, mono_max_batch=mono_max_b,
        ):
            return
        hy4_sparse_mla_fp8_splitkv_w32(
            q=q, kv_u8=kv, ragged_indices=ragged_indices, ragged_indptr=ragged_indptr,
            attn_sink=attn_sink, scale=scale, output=output,
            is_decode=True, num_splits_override=splits,
        )
        return

    if try_hy4_mono_mla_bf16_decode_hip(
        q=q, kv=kv, ragged_indices=ragged_indices, ragged_indptr=ragged_indptr,
        attn_sink=attn_sink, scale=scale, output=output,
        num_splits_hint=splits, mono_max_batch=mono_max_b,
    ):
        return
    hy4_sparse_mla_bf16_splitkv_w32(
        q=q, kv=kv, ragged_indices=ragged_indices, ragged_indptr=ragged_indptr,
        attn_sink=attn_sink, scale=scale, output=output,
        is_decode=True, num_splits_override=splits,
    )


def rdna4_hy4_sparse_attn_prefill_bf16(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: Optional[torch.Tensor],
    topk_length: Optional[torch.Tensor],
    scale: float,
    head_dim: int,
    nope_head_dim: int,
    rope_head_dim: int,
    attn_sink: Optional[torch.Tensor],
    output: torch.Tensor,
    ragged_indices: Optional[torch.Tensor] = None,
    ragged_indptr: Optional[torch.Tensor] = None,
) -> None:
    if ragged_indices is None or ragged_indptr is None:
        assert indices is not None
        ragged_indices, ragged_indptr = _dense_to_ragged_indices(indices, topk_length)

    if kv.dtype == torch.uint8:
        if try_hy4_mla_fp8_prefill_hip(
            q=q, kv_u8=kv, ragged_indices=ragged_indices, ragged_indptr=ragged_indptr,
            attn_sink=attn_sink, scale=scale, output=output,
        ):
            return
        hy4_sparse_mla_fp8_splitkv_w32(
            q=q, kv_u8=kv, ragged_indices=ragged_indices, ragged_indptr=ragged_indptr,
            attn_sink=attn_sink, scale=scale, output=output,
            is_decode=False, num_splits_override=1,
        )
        return

    if try_hy4_mla_bf16_prefill_hip(
        q=q, kv=kv, ragged_indices=ragged_indices, ragged_indptr=ragged_indptr,
        attn_sink=attn_sink, scale=scale, output=output,
    ):
        return
    hy4_sparse_mla_bf16_splitkv_w32(
        q=q, kv=kv, ragged_indices=ragged_indices, ragged_indptr=ragged_indptr,
        attn_sink=attn_sink, scale=scale, output=output,
        is_decode=False, num_splits_override=1,
    )


rdna4_hy4_sparse_attn_decode_fp8 = rdna4_hy4_sparse_attn_decode_bf16
rdna4_hy4_sparse_attn_prefill_fp8 = rdna4_hy4_sparse_attn_prefill_bf16


def install_rdna4_hy4_sparse_mla_hook() -> bool:
    """Idempotently wrap `rocm_sparse_attn_decode_bf16`, `rocm_sparse_attn_decode`, and `rocm_sparse_attn_prefill`."""
    global _HOOK_INSTALLED
    if _HOOK_INSTALLED:
        return True
    if not is_rdna4_hy4_arch() or os.environ.get("VLLM_HY4_RDNA4_HOOK_SPARSE_MLA", "1") == "0":
        return False

    try:
        import vllm.v1.attention.ops.rocm_aiter_mla_sparse as ops_mod
    except ImportError:
        return False

    orig_decode_bf16 = getattr(ops_mod, "rocm_sparse_attn_decode_bf16", None)
    orig_decode = getattr(ops_mod, "rocm_sparse_attn_decode", None)
    orig_prefill = getattr(ops_mod, "rocm_sparse_attn_prefill", None)
    if orig_decode_bf16 is None or orig_prefill is None:
        return False

    def _wrapped_decode_bf16(
        q, kv, scale, head_dim, nope_head_dim, rope_head_dim,
        attn_sink, output, ragged_indices, ragged_indptr, num_splits,
    ):
        if (
            head_dim == 576
            and nope_head_dim == 512
            and rope_head_dim == 64
            and kv.dtype in (torch.bfloat16, torch.uint8)
            and os.environ.get("VLLM_HY4_RDNA4_HOOK_SPARSE_MLA", "1") != "0"
        ):
            rdna4_hy4_sparse_attn_decode_bf16(
                q, kv, scale, head_dim, nope_head_dim, rope_head_dim,
                attn_sink, output, ragged_indices, ragged_indptr, num_splits,
            )
            return
        return orig_decode_bf16(
            q, kv, scale, head_dim, nope_head_dim, rope_head_dim,
            attn_sink, output, ragged_indices, ragged_indptr, num_splits,
        )

    def _wrapped_decode(*args, **kwargs):
        # Intercept HYV4 Flash FP8 KV decode calls (head_dim=576, nope=512, rope=64, swa_only=True)
        hd = kwargs.get("head_dim")
        nd = kwargs.get("nope_head_dim")
        rd = kwargs.get("rope_head_dim")
        swa_only = kwargs.get("swa_only", False)
        swa_k = kwargs.get("swa_k_cache")
        out = kwargs.get("output")
        rag_i = kwargs.get("swa_ragged_indices")
        rag_p = kwargs.get("swa_ragged_indptr")
        if (
            hd == 576
            and nd == 512
            and rd == 64
            and swa_only
            and swa_k is not None
            and swa_k.dtype == torch.uint8
            and out is not None
            and rag_i is not None
            and rag_p is not None
            and os.environ.get("VLLM_HY4_RDNA4_HOOK_SPARSE_MLA", "1") != "0"
        ):
            rdna4_hy4_sparse_attn_decode_bf16(
                kwargs["q"], swa_k, kwargs["scale"], hd, nd, rd,
                kwargs.get("attn_sink"), out, rag_i, rag_p, 0,
            )
            return 0
        return orig_decode(*args, **kwargs)

    def _wrapped_prefill(
        q, kv, indices, topk_length, scale, head_dim, nope_head_dim, rope_head_dim,
        attn_sink, output, ragged_indices=None, ragged_indptr=None,
    ):
        if (
            head_dim == 576
            and nope_head_dim == 512
            and rope_head_dim == 64
            and kv.dtype in (torch.bfloat16, torch.uint8)
            and os.environ.get("VLLM_HY4_RDNA4_HOOK_SPARSE_MLA", "1") != "0"
        ):
            rdna4_hy4_sparse_attn_prefill_bf16(
                q, kv, indices, topk_length, scale, head_dim, nope_head_dim, rope_head_dim,
                attn_sink, output, ragged_indices=ragged_indices, ragged_indptr=ragged_indptr,
            )
            return
        return orig_prefill(
            q, kv, indices, topk_length, scale, head_dim, nope_head_dim, rope_head_dim,
            attn_sink, output, ragged_indices=ragged_indices, ragged_indptr=ragged_indptr,
        )

    ops_mod.rocm_sparse_attn_decode_bf16 = _wrapped_decode_bf16
    ops_mod.rocm_sparse_attn_prefill = _wrapped_prefill
    if orig_decode is not None:
        ops_mod.rocm_sparse_attn_decode = _wrapped_decode

    try:
        import vllm.v1.attention.backends.mla.rocm_aiter_mla_sparse as backend_mod

        if hasattr(backend_mod, "rocm_sparse_attn_decode_bf16"):
            backend_mod.rocm_sparse_attn_decode_bf16 = _wrapped_decode_bf16
        if hasattr(backend_mod, "rocm_sparse_attn_prefill"):
            backend_mod.rocm_sparse_attn_prefill = _wrapped_prefill
        if orig_decode is not None and hasattr(backend_mod, "rocm_sparse_attn_decode"):
            backend_mod.rocm_sparse_attn_decode = _wrapped_decode
    except ImportError:
        pass

    _HOOK_INSTALLED = True
    return True
