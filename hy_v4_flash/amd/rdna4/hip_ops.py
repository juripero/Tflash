"""Runtime loader & zero-copy dispatchers for `_hy4_rdna4_hip` (Phases 2A + 2B + 3)."""

from __future__ import annotations

import importlib
import os
from typing import Any, Optional, Tuple

import torch

from .triton_kernels.hy4_sparse_mla_bf16_w32 import (
    choose_hy4_rdna4_kv_splits,
    get_hy4_split_kv_workspace,
    inspect_bf16_kv_zero_copy,
)

_HIP_EXT: Optional[Any] = None
_HIP_CHECKED: bool = False


def get_hy4_hip_extension() -> Optional[Any]:
    global _HIP_EXT, _HIP_CHECKED
    if _HIP_CHECKED:
        return _HIP_EXT
    _HIP_CHECKED = True

    if os.environ.get("VLLM_HY4_RDNA4_USE_HIP", "1") == "0":
        return None
    if os.environ.get("VLLM_HY4_RDNA4_FORCE_REF", "0") == "1":
        return None

    for mod_name in (
        "vllm.models.hy_v4_flash.amd.rdna4._hy4_rdna4_hip",
        "_hy4_rdna4_hip",
    ):
        try:
            _HIP_EXT = importlib.import_module(mod_name)
            return _HIP_EXT
        except ImportError:
            continue
    return None


def set_hy4_hip_extension_for_testing(mock_ext: Optional[Any]) -> None:
    global _HIP_EXT, _HIP_CHECKED
    _HIP_EXT = mock_ext
    _HIP_CHECKED = mock_ext is not None


def is_hy4_hip_available() -> bool:
    return get_hy4_hip_extension() is not None


def _hip_active_for(tensor: torch.Tensor) -> bool:
    if os.environ.get("VLLM_HY4_RDNA4_USE_HIP", "1") == "0":
        return False
    if os.environ.get("VLLM_HY4_RDNA4_FORCE_REF", "0") == "1":
        return False
    ext = get_hy4_hip_extension()
    if ext is None:
        return False
    return tensor.is_cuda or bool(getattr(ext, "_allow_cpu_mock", False))


def inspect_indexpool_planar_cache_zero_copy(cache: torch.Tensor) -> Tuple[int, int, int]:
    """Zero-copy descriptor for HYV4 Flash planar-page IndexPoolCache (`write_pool` layout).

    Returns: `(num_pages, page_size, page_stride_bytes)` without EVER cloning `cache`!
    """
    if cache.ndim < 2 or cache.dtype != torch.uint8:
        raise ValueError(f"Expected uint8 IndexPoolCache, got shape={tuple(cache.shape)}, dtype={cache.dtype}")
    num_pages = int(cache.shape[0])
    page_size = int(cache.shape[1])
    page_stride_bytes = int(cache.stride(0))
    return num_pages, page_size, page_stride_bytes


def try_hy4_mla_bf16_prefill_hip(
    q: torch.Tensor,
    kv: torch.Tensor,
    ragged_indices: torch.Tensor,
    ragged_indptr: torch.Tensor,
    attn_sink: Optional[torch.Tensor],
    scale: float,
    output: torch.Tensor,
    hip_min_tokens: int = 8,
) -> bool:
    num_tokens, h_q, head_dim = q.shape
    out_dim = int(output.shape[-1])
    if (
        num_tokens < hip_min_tokens
        or head_dim != 576
        or out_dim not in (512, 576)
        or h_q > 128
        or output.dtype != torch.bfloat16
        or output.stride(-1) != 1
        or not _hip_active_for(q)
    ):
        return False
    ext = get_hy4_hip_extension()
    if ext is None or not hasattr(ext, "hy4_mla_bf16_prefill_wmma"):
        return False

    kv_2d, num_kv_slots, stride_kv_slot = inspect_bf16_kv_zero_copy(kv, head_dim=576)
    ext.hy4_mla_bf16_prefill_wmma(
        q, kv_2d, ragged_indices, ragged_indptr,
        attn_sink[:h_q] if attn_sink is not None else None,
        output, float(scale), int(num_kv_slots), int(stride_kv_slot),
    )
    return True


def try_hy4_mono_mla_bf16_decode_hip(
    q: torch.Tensor,
    kv: torch.Tensor,
    ragged_indices: torch.Tensor,
    ragged_indptr: torch.Tensor,
    attn_sink: Optional[torch.Tensor],
    scale: float,
    output: torch.Tensor,
    num_splits_hint: Optional[int] = None,
    mono_max_batch: int = 16,
) -> bool:
    if os.environ.get("VLLM_HY4_RDNA4_USE_MONO", "1") == "0":
        return False
    batch_size, h_q, head_dim = q.shape
    out_dim = int(output.shape[-1])
    if (
        batch_size <= 0
        or batch_size > mono_max_batch
        or head_dim != 576
        or out_dim not in (512, 576)
        or output.dtype != torch.bfloat16
        or output.stride(-1) != 1
        or not _hip_active_for(q)
    ):
        return False
    ext = get_hy4_hip_extension()
    if ext is None or not hasattr(ext, "hy4_mono_mla_bf16_decode"):
        return False

    kv_2d, num_kv_slots, stride_kv_slot = inspect_bf16_kv_zero_copy(kv, head_dim=576)
    num_splits = (
        num_splits_hint
        if (num_splits_hint is not None and num_splits_hint >= 1)
        else choose_hy4_rdna4_kv_splits(batch_size, h_q, is_decode=True)
    )
    p_out, p_lse = (
        get_hy4_split_kv_workspace(q.device, batch_size, num_splits, h_q, out_dim)
        if num_splits > 1
        else (None, None)
    )
    ext.hy4_mono_mla_bf16_decode(
        q, kv_2d, ragged_indices, ragged_indptr,
        attn_sink[:h_q] if attn_sink is not None else None,
        p_out, p_lse, output, float(scale), int(num_splits),
        int(num_kv_slots), int(stride_kv_slot),
    )
    return True


def try_hy4_fwht128_quantize_hip(vectors: torch.Tensor) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    if vectors.ndim != 2 or vectors.shape[1] != 128 or not _hip_active_for(vectors):
        return None
    ext = get_hy4_hip_extension()
    if ext is None or not hasattr(ext, "hy4_fwht128_quantize_w32"):
        return None
    return ext.hy4_fwht128_quantize_w32(vectors)


def try_hy4_gated_pool_hip(
    values: torch.Tensor, gates: torch.Tensor, ape: torch.Tensor, norm_w: torch.Tensor, eps: float
) -> Optional[torch.Tensor]:
    if values.ndim != 3 or values.shape[2] != 128 or not _hip_active_for(values):
        return None
    ext = get_hy4_hip_extension()
    if ext is None or not hasattr(ext, "hy4_gated_pool_rmsnorm128_w32"):
        return None
    return ext.hy4_gated_pool_rmsnorm128_w32(values, gates, ape, norm_w, float(eps))


def try_hy4_flash_window_indices_1launch_hip(
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    out_indices: torch.Tensor,
    num_actual_tokens: int,
    window: int,
) -> bool:
    if os.environ.get("VLLM_HY4_RDNA4_USE_MONO", "1") == "0" or not _hip_active_for(out_indices):
        return False
    ext = get_hy4_hip_extension()
    if ext is None or not hasattr(ext, "hy4_flash_window_indices_1launch_w32"):
        return False
    ext.hy4_flash_window_indices_1launch_w32(
        query_start_loc, seq_lens, out_indices, int(num_actual_tokens), int(window)
    )
    return True


def try_hy4_indexpool_score_select_expand_hip(
    quant_q_3d: torch.Tensor,     # [chunk, heads, 128] float8_e4m3fn
    cache: torch.Tensor,          # planar-page uint8 IndexPoolCache [num_pages, page_size, row_bytes]
    weights: torch.Tensor,        # [chunk, heads] fp32
    table: torch.Tensor,          # [chunk, max_pages] int32
    bounds: torch.Tensor,         # [chunk] int32 (upper live groups)
    logical: torch.Tensor,        # [chunk] int32
    live: torch.Tensor,           # [chunk] bool
    out_slice: torch.Tensor,      # [chunk, out_width] int32 (written in-place)
    width: int,
    group_budget: int,
    ratio: int,
) -> bool:
    """Phase 2B: Planar-page gfx12 FP8 WMMA scorer + 1-launch Zero-(-inf) Radix Select & Expand."""
    if os.environ.get("VLLM_HY4_RDNA4_USE_HIP_INDEXER", "1") == "0":
        return False
    heads = int(quant_q_3d.shape[1])
    if heads not in (16, 32, 64) or group_budget > 2048 or not _hip_active_for(quant_q_3d):
        return False
    ext = get_hy4_hip_extension()
    if ext is None or not (
        hasattr(ext, "hy4_indexpool_planar_wmma_fp8")
        and hasattr(ext, "hy4_indexpool_select_expand_w32")
    ):
        return False

    num_pages, page_size, page_stride_bytes = inspect_indexpool_planar_cache_zero_copy(cache)
    logits = ext.hy4_indexpool_planar_wmma_fp8(
        quant_q_3d, cache, weights, table, bounds,
        int(width), int(num_pages), int(page_size), int(page_stride_bytes),
    )
    ext.hy4_indexpool_select_expand_w32(
        logits, bounds, logical, live, out_slice, int(group_budget), int(ratio)
    )
    return True


def try_hy4_mono_latent_moe_decode_hip(
    x_latent: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13_bf16: torch.Tensor,
    w2_bf16: torch.Tensor,
    mono_max_batch: int = 16,
) -> Optional[torch.Tensor]:
    if os.environ.get("VLLM_HY4_RDNA4_USE_MONO_MOE", "0") != "1":
        return None
    if (
        x_latent.ndim != 2
        or x_latent.shape[0] <= 0
        or x_latent.shape[0] > mono_max_batch
        or w13_bf16.dtype != torch.bfloat16
        or w2_bf16.dtype != torch.bfloat16
        or not _hip_active_for(x_latent)
    ):
        return None
    ext = get_hy4_hip_extension()
    if ext is None or not hasattr(ext, "hy4_mono_latent_moe_bf16_decode_w32"):
        return None
    return ext.hy4_mono_latent_moe_bf16_decode_w32(x_latent, topk_ids, topk_weights, w13_bf16, w2_bf16)


# ---------------------------------------------------------------------------
# RDNA4 Built-In FP8 Acceleration Dispatchers (KV + LatentMoE + Skinny-GEMV + 1-Launch IndexPool)
# ---------------------------------------------------------------------------
FP8_SCALE_PER_TENSOR = 0
FP8_SCALE_PER_CHANNEL = 1
FP8_SCALE_BLOCK_128x128 = 2
FP8_SCALE_E8M0_BLOCK_128 = 3

_MONO_INDEXPOOL_SCRATCH: dict[tuple[int, int, int], torch.Tensor] = {}


def _get_mono_indexpool_scratch(device: torch.device, num_rows: int, width: int) -> torch.Tensor:
    cap_r = 1
    while cap_r < num_rows:
        cap_r *= 2
    dev_idx = device.index if device.index is not None else -1
    key = (dev_idx, cap_r, width)
    buf = _MONO_INDEXPOOL_SCRATCH.get(key)
    if buf is None:
        buf = torch.empty((cap_r, width), dtype=torch.float32, device=device)
        _MONO_INDEXPOOL_SCRATCH[key] = buf
    return buf[:num_rows]


def infer_fp8_scale_mode(weight_fp8: torch.Tensor, scale: torch.Tensor) -> int:
    """Automatically infer FP8 weight scale format (per-tensor, per-channel, 128x128 FP32, or E8M0)."""
    is_e8m0 = (scale.dtype == torch.uint8) or (
        hasattr(torch, "float8_e8m0fnu") and scale.dtype == torch.float8_e8m0fnu
    )
    if scale.numel() == 1 or (scale.ndim == 2 and scale.shape[-1] == 1 and weight_fp8.ndim == 3):
        return FP8_SCALE_PER_TENSOR
    if (weight_fp8.ndim == 2 and scale.ndim == 1 and scale.shape[0] == weight_fp8.shape[0]) or (
        weight_fp8.ndim == 3 and scale.ndim == 2 and scale.shape[1] == weight_fp8.shape[1]
    ):
        return FP8_SCALE_PER_CHANNEL
    return FP8_SCALE_E8M0_BLOCK_128 if is_e8m0 else FP8_SCALE_BLOCK_128x128


def try_hy4_mla_fp8_prefill_hip(
    q: torch.Tensor,
    kv_u8: torch.Tensor,
    ragged_indices: torch.Tensor,
    ragged_indptr: torch.Tensor,
    attn_sink: Optional[torch.Tensor],
    scale: float,
    output: torch.Tensor,
    hip_min_tokens: int = 8,
) -> bool:
    """Native gfx12 FP8xFP8 WMMA Prefill WITH learnable sinks (~325 TF peak, 2x BF16)."""
    from .triton_kernels.hy4_sparse_mla_fp8_w32 import inspect_fp8_kv_zero_copy

    num_tokens, h_q, head_dim = q.shape
    out_dim = int(output.shape[-1])
    if (
        num_tokens < hip_min_tokens
        or head_dim != 576
        or out_dim not in (512, 576)
        or h_q > 64
        or output.dtype != torch.bfloat16
        or output.stride(-1) != 1
        or not _hip_active_for(q)
    ):
        return False
    ext = get_hy4_hip_extension()
    if ext is None or not hasattr(ext, "hy4_mla_fp8_wmma_prefill"):
        return False

    kv_view, layout, nblk, bs, sblk, stok = inspect_fp8_kv_zero_copy(kv_u8)
    ext.hy4_mla_fp8_wmma_prefill(
        q, kv_view, ragged_indices, ragged_indptr,
        attn_sink[:h_q] if attn_sink is not None else None,
        output, float(scale), int(nblk * bs), int(bs), int(sblk), int(stok), int(layout),
    )
    return True


def try_hy4_mono_mla_fp8_decode_hip(
    q: torch.Tensor,
    kv_u8: torch.Tensor,
    ragged_indices: torch.Tensor,
    ragged_indptr: torch.Tensor,
    attn_sink: Optional[torch.Tensor],
    scale: float,
    output: torch.Tensor,
    num_splits_hint: Optional[int] = None,
    mono_max_batch: int = 16,
) -> bool:
    """Persistent 64-CTA Wave32 FP8 KV Decode MonoKernel WITH learnable sinks (648B/656B)."""
    from .triton_kernels.hy4_sparse_mla_fp8_w32 import inspect_fp8_kv_zero_copy

    if os.environ.get("VLLM_HY4_RDNA4_USE_MONO", "1") == "0":
        return False
    batch_size, h_q, head_dim = q.shape
    out_dim = int(output.shape[-1])
    if (
        batch_size <= 0
        or batch_size > mono_max_batch
        or head_dim != 576
        or out_dim not in (512, 576)
        or output.dtype != torch.bfloat16
        or output.stride(-1) != 1
        or not _hip_active_for(q)
    ):
        return False
    ext = get_hy4_hip_extension()
    if ext is None or not hasattr(ext, "hy4_mono_mla_fp8_decode"):
        return False

    kv_view, layout, nblk, bs, sblk, stok = inspect_fp8_kv_zero_copy(kv_u8)
    num_splits = (
        num_splits_hint
        if (num_splits_hint is not None and num_splits_hint >= 1)
        else choose_hy4_rdna4_kv_splits(batch_size, h_q, is_decode=True)
    )
    p_out, p_lse = (
        get_hy4_split_kv_workspace(q.device, batch_size, num_splits, h_q, out_dim)
        if num_splits > 1
        else (None, None)
    )
    ext.hy4_mono_mla_fp8_decode(
        q, kv_view, ragged_indices, ragged_indptr,
        attn_sink[:h_q] if attn_sink is not None else None,
        p_out, p_lse, output, float(scale), int(num_splits),
        int(nblk * bs), int(bs), int(sblk), int(stok), int(layout),
    )
    return True


def try_hy4_mono_indexpool_1launch_hip(
    quant_q_3d: torch.Tensor,
    cache: torch.Tensor,
    weights: torch.Tensor,
    table: torch.Tensor,
    bounds: torch.Tensor,
    logical: torch.Tensor,
    live: torch.Tensor,
    out_slice: torch.Tensor,
    width: int,
    group_budget: int,
    ratio: int,
    mono_max_rows: int = 16,
) -> bool:
    """Single-launch Fused Planar FP8 WMMA + Pass-1 Histogram + Radix Select/Expand MonoKernel (B <= 16)."""
    if (
        os.environ.get("VLLM_HY4_RDNA4_USE_MONO", "1") == "0"
        or os.environ.get("VLLM_HY4_RDNA4_USE_HIP_INDEXER", "1") == "0"
    ):
        return False
    num_rows, heads = int(quant_q_3d.shape[0]), int(quant_q_3d.shape[1])
    if (
        num_rows <= 0
        or num_rows > mono_max_rows
        or heads not in (16, 32, 64)
        or group_budget > 2048
        or not _hip_active_for(quant_q_3d)
    ):
        return False
    ext = get_hy4_hip_extension()
    if ext is None or not hasattr(ext, "hy4_mono_indexpool_planar_wmma_select_expand_w32"):
        return False

    num_pages, page_size, page_stride_bytes = inspect_indexpool_planar_cache_zero_copy(cache)
    scratch = _get_mono_indexpool_scratch(quant_q_3d.device, num_rows, int(width))
    ext.hy4_mono_indexpool_planar_wmma_select_expand_w32(
        quant_q_3d, cache, weights, table, bounds, logical, live, scratch, out_slice,
        int(width), int(num_pages), int(page_size), int(page_stride_bytes),
        int(group_budget), int(ratio),
    )
    return True


def try_hy4_mono_latent_moe_fp8_decode_hip(
    x_latent: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13_fp8: torch.Tensor,
    w13_scales: torch.Tensor,
    w2_fp8: torch.Tensor,
    w2_scales: torch.Tensor,
    scale_mode: Optional[int] = None,
    mono_max_batch: int = 16,
) -> Optional[torch.Tensor]:
    """Dual-regime Wave32 FP8 LatentMoE decode (supports per-tensor, per-channel, 128x128 FP32 & E8M0)."""
    if os.environ.get("VLLM_HY4_RDNA4_USE_FP8_MOE", "1") == "0":
        return None
    if (
        x_latent.ndim != 2
        or x_latent.shape[0] <= 0
        or x_latent.shape[0] > mono_max_batch
        or not _hip_active_for(x_latent)
    ):
        return None
    ext = get_hy4_hip_extension()
    if ext is None or not hasattr(ext, "hy4_mono_latent_moe_fp8_decode_w32"):
        return None
    sm = infer_fp8_scale_mode(w13_fp8, w13_scales) if scale_mode is None else int(scale_mode)
    return ext.hy4_mono_latent_moe_fp8_decode_w32(
        x_latent, topk_ids, topk_weights, w13_fp8, w13_scales, w2_fp8, w2_scales, sm
    )


def extract_hy4_fp8_weight_and_scale(
    linear_module: torch.nn.Module,
) -> Optional[Tuple[torch.Tensor, torch.Tensor, int]]:
    """Inspect a vLLM Linear module for OCP FP8 weights + scale tensor (without mutating weights)."""
    w = getattr(linear_module, "weight", None)
    if w is None or not isinstance(w, torch.Tensor):
        return None
    if w.dtype != torch.float8_e4m3fn or w.ndim != 2:
        return None
    for attr in ("weight_scale_inv", "weight_scale", "scale"):
        sc = getattr(linear_module, attr, None)
        if isinstance(sc, torch.Tensor):
            return w, sc, infer_fp8_scale_mode(w, sc)
    return None


def try_hy4_fp8_linear_w32_hip(
    x: torch.Tensor,
    w_fp8: torch.Tensor,
    w_scales: torch.Tensor,
    x_scales: Optional[torch.Tensor] = None,
    scale_mode: Optional[int] = None,
    skinny_max_m: int = 8,
) -> Optional[torch.Tensor]:
    """Dispatch M <= 8 -> Wave32 FP8 Skinny-GEMV, M > 8 -> gfx12 FP8xFP8 WMMA (BF16 or FP8 input)."""
    if os.environ.get("VLLM_HY4_RDNA4_USE_FP8_LINEAR", "1") == "0" or not _hip_active_for(x):
        return None
    ext = get_hy4_hip_extension()
    if ext is None or not hasattr(ext, "hy4_fp8_linear_w32"):
        return None
    sm = infer_fp8_scale_mode(w_fp8, w_scales) if scale_mode is None else int(scale_mode)
    return ext.hy4_fp8_linear_w32(x, x_scales, w_fp8, w_scales, sm, int(skinny_max_m))


def try_hy4_fp8_linear_module_hip(
    linear_module: torch.nn.Module,
    x: torch.Tensor,
    x_scales: Optional[torch.Tensor] = None,
    apply_tp_all_reduce: bool = False,
    skinny_max_m: int = 8,
) -> Optional[torch.Tensor]:
    """Execute a vLLM Linear module via RDNA4 FP8 Skinny-GEMV / WMMA when its weights are FP8."""
    if x.ndim != 2 or x.shape[0] <= 0:
        return None
    info = extract_hy4_fp8_weight_and_scale(linear_module)
    if info is None:
        return None
    w_fp8, w_scales, sm = info
    if w_fp8.shape[1] != x.shape[1]:
        return None
    out = try_hy4_fp8_linear_w32_hip(
        x=x, w_fp8=w_fp8, w_scales=w_scales, x_scales=x_scales, scale_mode=sm, skinny_max_m=skinny_max_m
    )
    if out is None:
        return None
    bias = getattr(linear_module, "bias", None)
    if isinstance(bias, torch.Tensor):
        out = out + bias
    if apply_tp_all_reduce and getattr(linear_module, "reduce_results", False):
        from vllm.distributed import (
            get_tensor_model_parallel_world_size,
            tensor_model_parallel_all_reduce,
        )

        if get_tensor_model_parallel_world_size() > 1:
            out = tensor_model_parallel_all_reduce(out)
    return out


def try_hy4_rmsnorm_fp8_quant128_hip(
    x_bf16: torch.Tensor, norm_w: torch.Tensor, eps: float
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    if x_bf16.ndim != 2 or x_bf16.shape[1] % 128 != 0 or not _hip_active_for(x_bf16):
        return None
    ext = get_hy4_hip_extension()
    if ext is None or not hasattr(ext, "hy4_rmsnorm_fp8_quant128_w32"):
        return None
    return ext.hy4_rmsnorm_fp8_quant128_w32(x_bf16, norm_w, float(eps))


def try_hy4_sigmoid_gate_mul_fp8_quant128_hip(
    x_bf16: torch.Tensor, gate_bf16: torch.Tensor
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    if x_bf16.ndim != 2 or x_bf16.shape[1] % 128 != 0 or not _hip_active_for(x_bf16):
        return None
    ext = get_hy4_hip_extension()
    if ext is None or not hasattr(ext, "hy4_sigmoid_gate_mul_fp8_quant128_w32"):
        return None
    return ext.hy4_sigmoid_gate_mul_fp8_quant128_w32(x_bf16, gate_bf16)
