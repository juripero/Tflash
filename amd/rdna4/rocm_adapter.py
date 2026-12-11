"""Option A Wave32 + Native gfx12 HIP WMMA Adapter for vLLM v0.34 DeepSeek-V4.1 `amd/rocm.py`.

Integrates both Phase 2A and Phase 2B cleanly inside vLLM's existing `ROCM_FLASHMLA_SPARSE_DSV41`:
  - Phase 2A (Decode): Adaptive TP-aware Split-KV Wave32 Triton (`unified_mla_splitkv_w32.py`)
    with zero-copy 64-bit 3D strided 584B E8M0 loader + auto-probed fused 64-dim Inverse RoPE.
  - Phase 2A (Prefill): Native `gfx12` HIP BF16 WMMA prefill (`dsv41_unified_mla_prefill_wmma.hip`)
    with fused 64-dim Inverse RoPE, seamlessly falling back to zero-copy 3D Wave32 Triton.
  - Phase 2B (Sparse Indexer): `RDNA4SparseAttnIndexer` modeled on `Gfx942SparseAttnIndexer`:
      * Intercepts decode-only steps (`skip_k_cache_insert=True`) when `_dsv41_rdna4_hip` is loaded:
          - Layers 24..36 (`candidate_blocks != None and not candidate_write`): runs
            **candidate-only gfx12 FP8 WMMA + zero-(-inf)-contention Wave32 Radix Top-512**
            (8x compute reduction at 128K context).
          - Anchor layer 20 (`candidate_write=True`) & dense decode layers: runs
            **dense gfx12 FP8 WMMA + Wave32 coarse candidate selection + Radix Top-512**.
      * Falls back transparently to `torch.ops.vllm.rocm_aiter_sparse_attn_indexer` for warmup,
        prefill K-insert, or when `VLLM_DSV41_RDNA4_USE_HIP_INDEXER=0`.
"""

from __future__ import annotations

import os
from typing import Optional

import torch

from .hip_ops import (
    FP8LinearDescriptor,
    RDNA4MoEDescriptor,
    inspect_fp8_linear_for_rdna4,
    inspect_rdna4_moe_weights,
    inspect_rdna4_paged_slot_moe,
    is_dsv41_hip_available,
    run_indexer_candidate_wmma_and_topk,
    run_indexer_dense_wmma_and_topk,
    run_indexer_k_quant_and_cache,
    run_indexer_prefill_wmma_and_topk,
    run_mono_cand_indexer_top512,
    try_mono_attn_decode_hip,
    try_rdna4_fp8_linear,
    try_rdna4_moe_decode,
    try_unified_mla_prefill_hip_wmma,
)
from .triton_kernels.unified_mla_splitkv_w32 import (
    INV_ROPE_INTERLEAVED,
    INV_ROPE_NEOX,
    INV_ROPE_NONE,
    apply_inv_rope64_torch,
    choose_dsv41_rdna4_kv_splits,
    unified_mla_splitkv_w32,
)

try:
    from vllm.compilation.breakable_cudagraph import eager_break_during_capture
    from vllm.forward_context import get_forward_context
    from vllm.model_executor.layers.sparse_attn_indexer import (
        SparseAttnIndexer as _BaseSparseAttnIndexer,
        _encode_layer_name,
    )
    from vllm.models.deepseek_v41.attention import (
        DeepseekV4Indexer as _BaseDeepseekV4Indexer,
    )
    from vllm.platforms import current_platform as _vllm_current_platform
    from vllm.v1.attention.backends.mla.indexer import DeepseekV32IndexerMetadata
    from vllm.v1.attention.ops.common import pack_seq_triton, unpack_seq_triton
except ImportError:
    def eager_break_during_capture(fn):  # type: ignore[misc]
        return fn

    def get_forward_context():  # type: ignore[misc]
        return None

    class _BaseSparseAttnIndexer:  # type: ignore[no-redef]
        pass

    class _BaseDeepseekV4Indexer:  # type: ignore[no-redef]
        pass

    def _encode_layer_name(name: str) -> str:
        return name

    _vllm_current_platform = None
    DeepseekV32IndexerMetadata = object  # type: ignore[assignment]
    pack_seq_triton = None
    unpack_seq_triton = None


def _debug_sync(tag: str) -> None:
    if os.environ.get("VLLM_DSV41_RDNA4_DEBUG_SYNC", "0") == "1" and torch.cuda.is_available():
        try:
            torch.cuda.synchronize()
        except Exception as exc:
            raise RuntimeError(f"[RDNA4_DEBUG_SYNC failed at '{tag}']: {exc}") from exc


def _is_fnuz_platform() -> bool:
    if _vllm_current_platform is not None and hasattr(_vllm_current_platform, "is_fp8_fnuz"):
        return bool(_vllm_current_platform.is_fp8_fnuz())
    return False


# ---------------------------------------------------------------------------
# Auto-Probing 64-dim Inverse RoPE Convention (Verified Once Against vLLM!)
# ---------------------------------------------------------------------------
_DETECTED_INV_ROPE_MODE: Optional[int] = None


def reset_inv_rope_probe_for_testing() -> None:
    global _DETECTED_INV_ROPE_MODE
    _DETECTED_INV_ROPE_MODE = None


def _resolve_inv_rope_mode(
    inv_rope_positions: Optional[torch.Tensor],
    inv_rope_cos_sin_cache: Optional[torch.Tensor],
    rope_head_dim: int,
) -> int:
    """Resolve fused 64-dim Inverse RoPE mode safely.

    Honors explicit `VLLM_DSV41_RDNA4_INV_ROPE_STYLE=neox|interleaved|off`.
    When unset (default `auto`), probes vLLM's `rocm_inverse_rope_rows_` once on a
    tiny [1, 1, 512] tensor so fused Inverse RoPE only activates when proven exact!
    """
    global _DETECTED_INV_ROPE_MODE
    if rope_head_dim != 64 or inv_rope_positions is None or inv_rope_cos_sin_cache is None:
        return INV_ROPE_NONE

    env = os.environ.get("VLLM_DSV41_RDNA4_INV_ROPE_STYLE", "auto").strip().lower()
    if env == "off":
        return INV_ROPE_NONE
    if env == "neox":
        return INV_ROPE_NEOX
    if env == "interleaved":
        return INV_ROPE_INTERLEAVED

    if _DETECTED_INV_ROPE_MODE is not None:
        return _DETECTED_INV_ROPE_MODE

    try:
        from vllm.v1.attention.ops.rocm_aiter_mla_sparse import rocm_inverse_rope_rows_

        dev = inv_rope_cos_sin_cache.device
        probe_pos = torch.tensor([min(3, inv_rope_cos_sin_cache.shape[0] - 1)], dtype=torch.int64, device=dev)
        gen = torch.Generator(device="cpu").manual_seed(1201)
        base = torch.randn((1, 1, 512), generator=gen, dtype=torch.bfloat16).to(dev)

        ref = base.clone()
        rocm_inverse_rope_rows_(ref, probe_pos, inv_rope_cos_sin_cache, 64)

        cand_neox = base.clone()
        apply_inv_rope64_torch(cand_neox, probe_pos, inv_rope_cos_sin_cache, INV_ROPE_NEOX)
        err_neox = (ref[:, :, 448:].float() - cand_neox[:, :, 448:].float()).abs().max().item()

        cand_inter = base.clone()
        apply_inv_rope64_torch(cand_inter, probe_pos, inv_rope_cos_sin_cache, INV_ROPE_INTERLEAVED)
        err_inter = (ref[:, :, 448:].float() - cand_inter[:, :, 448:].float()).abs().max().item()

        if err_neox < 2e-2 and err_neox <= err_inter:
            _DETECTED_INV_ROPE_MODE = INV_ROPE_NEOX
        elif err_inter < 2e-2:
            _DETECTED_INV_ROPE_MODE = INV_ROPE_INTERLEAVED
        else:
            _DETECTED_INV_ROPE_MODE = INV_ROPE_NONE
    except Exception:
        _DETECTED_INV_ROPE_MODE = INV_ROPE_NONE

    return _DETECTED_INV_ROPE_MODE


def rdna4_prefill_fuses_inv_rope() -> bool:
    """Return True if our prefill epilogue already applied 64-dim Inverse RoPE."""
    env = os.environ.get("VLLM_DSV41_RDNA4_INV_ROPE_STYLE", "auto").strip().lower()
    if env == "off":
        return False
    if env in ("neox", "interleaved"):
        return True
    return (_DETECTED_INV_ROPE_MODE is not None) and (_DETECTED_INV_ROPE_MODE != INV_ROPE_NONE)


# ---------------------------------------------------------------------------
# Phase 2B: RDNA4SparseAttnIndexer (Gfx942SparseAttnIndexer pattern)
# ---------------------------------------------------------------------------
@eager_break_during_capture
def _rdna4_sparse_attn_indexer_dispatch(
    hidden_states: torch.Tensor,
    k_cache_prefix: str,
    kv_cache: torch.Tensor,
    q_fp8: torch.Tensor,
    k: Optional[torch.Tensor],
    weights: torch.Tensor,
    quant_block_size: int,
    scale_fmt: Optional[str],
    topk_tokens: int,
    head_dim: int,
    max_model_len: int,
    total_seq_lens: int,
    topk_indices_buffer: torch.Tensor,
    skip_k_cache_insert: bool = False,
    compress_ratio: int = 1,
    candidate_blocks: Optional[torch.Tensor] = None,
    candidate_block_size: int = 0,
    candidate_write: bool = False,
) -> torch.Tensor:
    """Phase 2B RDNA4 decode indexer using native gfx12 FP8 WMMA + Wave32 Radix Top-512.

    Falls back to `torch.ops.vllm.rocm_aiter_sparse_attn_indexer` for warmup, prefill,
    K-cache insertion steps, or when `_dsv41_rdna4_hip` is not compiled/enabled.
    """
    use_hip_idx = (
        os.environ.get("VLLM_DSV41_RDNA4_USE_HIP_INDEXER", "1") != "0"
        and is_dsv41_hip_available()
    )
    fwd_ctx = get_forward_context()
    attn_meta = getattr(fwd_ctx, "attn_metadata", None) if fwd_ctx is not None else None
    meta = attn_meta.get(k_cache_prefix) if isinstance(attn_meta, dict) else None

    # Item 1: Support BOTH shared-KV follower layers (`skip_k_cache_insert=True`) AND
    # KV-source decode layers (`skip_k_cache_insert=False`) natively on gfx12 so steady-state
    # decode never falls through to `rocm_aiter_sparse_attn_indexer` / `fp8_paged_mqa_logits_torch`.
    slot_mapping = getattr(meta, "slot_mapping", None) if meta is not None else None
    needs_k_insert = (not skip_k_cache_insert) and (k is not None)
    can_k_insert = (
        (not needs_k_insert)
        or (
            slot_mapping is not None
            and head_dim == 128
            and quant_block_size == 128
            and compress_ratio == 1
            and (scale_fmt is None or str(scale_fmt).strip().lower() in ("", "fp32", "ue8m0"))
        )
    )

    # v0.6.4 Priority 1B: Native gfx12 FP8 WMMA prefill sparse indexer (pure prefill or mixed!)
    can_hip_prefill = (
        use_hip_idx
        and os.environ.get("VLLM_DSV41_RDNA4_USE_HIP_PREFILL_INDEXER", "1") != "0"
        and isinstance(meta, DeepseekV32IndexerMetadata)
        and meta.num_prefills > 0
        and getattr(meta, "prefill", None) is not None
        and can_k_insert
        and quant_block_size == 128
        and kv_cache.dtype == torch.uint8
    )
    if can_hip_prefill and (meta.num_decodes == 0 or meta.decode is not None):
        prefill_meta = meta.prefill
        chunks = getattr(prefill_meta, "chunks", None)
        prefill_bt = getattr(prefill_meta, "block_table", None)
        if chunks and (prefill_bt is not None or all(getattr(ch, "block_table", None) is not None for ch in chunks)):
            k_ok = True
            if needs_k_insert:
                assert k is not None and slot_mapping is not None
                k_ok = run_indexer_k_quant_and_cache(
                    k=k, k_cache_u8=kv_cache, slot_mapping=slot_mapping,
                    quant_block_size=quant_block_size, scale_fmt=scale_fmt,
                )
            if k_ok:
                all_chunks_ok = True
                for ch in chunks:
                    ks = getattr(ch, "cu_seqlen_ks", None)
                    ke = getattr(ch, "cu_seqlen_ke", None)
                    t_start = int(getattr(ch, "token_start", 0))
                    t_end = int(getattr(ch, "token_end", 0))
                    ch_bt = getattr(ch, "block_table", prefill_bt)
                    if ks is None or ke is None or ch_bt is None or t_end <= t_start:
                        all_chunks_ok = False
                        break
                    n_rows_ch = t_end - t_start
                    t2r = getattr(ch, "token_to_req", None)
                    if t2r is None:
                        if int(getattr(ch, "num_reqs", 1)) == 1:
                            t2r = torch.zeros((n_rows_ch,), dtype=torch.int32, device=q_fp8.device)
                        else:
                            all_chunks_ok = False
                            break
                    max_k_ch = int(getattr(ch, "max_seq_len", 0) or getattr(ch, "total_seq_lens", 0) or meta.max_seq_len)
                    max_k_ch = max(max_k_ch // max(compress_ratio, 1), 1)
                    ok_ch = run_indexer_prefill_wmma_and_topk(
                        q_fp8=q_fp8[t_start:t_end],
                        k_cache_u8=kv_cache,
                        weights=weights[t_start:t_end],
                        block_table=ch_bt,
                        token_to_req=t2r,
                        cu_seqlen_ks=ks,
                        cu_seqlen_ke=ke,
                        out_topk=topk_indices_buffer[t_start:t_end, :topk_tokens],
                        max_k_len=max_k_ch,
                        topk_tokens=topk_tokens,
                    )
                    if not ok_ch:
                        all_chunks_ok = False
                        break
                if all_chunks_ok and meta.num_decodes == 0:
                    return topk_indices_buffer
                if all_chunks_ok and meta.num_decodes > 0:
                    needs_k_insert = False

    can_hip_decode = (
        use_hip_idx
        and isinstance(meta, DeepseekV32IndexerMetadata)
        and (meta.num_prefills == 0 or (can_hip_prefill and not needs_k_insert))
        and meta.num_decodes > 0
        and can_k_insert
        and meta.decode is not None
        and quant_block_size == 128
        and kv_cache.dtype == torch.uint8
    )

    if can_hip_decode and needs_k_insert:
        assert k is not None and slot_mapping is not None
        inserted = run_indexer_k_quant_and_cache(
            k=k,
            k_cache_u8=kv_cache,
            slot_mapping=slot_mapping,
            quant_block_size=quant_block_size,
            scale_fmt=scale_fmt,
        )
        if not inserted:
            can_hip_decode = False

    if can_hip_decode:
        decode = meta.decode
        assert decode is not None
        num_tokens = hidden_states.shape[0]
        num_decode_tokens = meta.num_decode_tokens
        decode_lens = decode.decode_lens
        batch_size = int(decode.seq_lens.shape[0])

        if decode.requires_padding and pack_seq_triton is not None:
            q_packed = pack_seq_triton(q_fp8[:num_decode_tokens], decode_lens)
            next_n = int(q_packed.shape[1])
            q_flat = q_packed.reshape(batch_size * next_n, *q_fp8.shape[1:])
        else:
            next_n = max(num_decode_tokens // batch_size, 1)
            q_flat = q_fp8[: batch_size * next_n]

        num_rows = int(q_flat.shape[0])
        if num_rows < num_tokens:
            topk_indices_buffer[num_rows:num_tokens] = -1
        topk_out = topk_indices_buffer[:num_rows, :topk_tokens]

        handled = False
        if candidate_blocks is not None and not candidate_write and candidate_block_size > 0:
            # Phase 3B (B <= 16): 1-launch Fused Candidate FP8 WMMA + Pass-1 Histogram + Radix Top-512!
            mono_max_rows = int(os.environ.get("VLLM_DSV41_RDNA4_MONO_MAX_BATCH", "96"))
            handled = run_mono_cand_indexer_top512(
                q_fp8=q_flat,
                k_cache_u8=kv_cache,
                weights=weights[:num_rows],
                block_table=decode.block_table,
                seq_lens=decode.seq_lens,
                cand_blocks=candidate_blocks[:num_rows],
                out_topk=topk_out,
                next_n=next_n,
                cand_block_size=candidate_block_size,
                topk_tokens=topk_tokens,
                mono_max_rows=mono_max_rows,
            )
            if not handled:
                # Phase 2B fallback (B > 16): 2-launch Candidate FP8 WMMA + Radix Top-512
                handled = run_indexer_candidate_wmma_and_topk(
                    q_fp8=q_flat,
                    k_cache_u8=kv_cache,
                    weights=weights[:num_rows],
                    block_table=decode.block_table,
                    seq_lens=decode.seq_lens,
                    cand_blocks=candidate_blocks[:num_rows],
                    out_topk=topk_out,
                    next_n=next_n,
                    cand_block_size=candidate_block_size,
                    topk_tokens=topk_tokens,
                )
        else:
            # Anchor layer 20 (`candidate_write=True`) or dense decode layer
            max_comp_len = max(int(meta.max_seq_len) // max(compress_ratio, 1), 1)
            out_cands = candidate_blocks[:num_rows] if (candidate_blocks is not None and candidate_write) else None
            handled = run_indexer_dense_wmma_and_topk(
                q_fp8=q_flat,
                k_cache_u8=kv_cache,
                weights=weights[:num_rows],
                block_table=decode.block_table,
                seq_lens=decode.seq_lens,
                out_topk=topk_out,
                next_n=next_n,
                max_seq_len=max_comp_len,
                topk_tokens=topk_tokens,
                out_cand_blocks=out_cands,
                cand_block_size=candidate_block_size,
            )

        if handled:
            if decode.requires_padding and unpack_seq_triton is not None:
                unpacked = unpack_seq_triton(
                    topk_out.reshape(batch_size, next_n, topk_tokens),
                    decode_lens,
                )
                topk_indices_buffer[:num_decode_tokens, : unpacked.shape[-1]] = unpacked
            return topk_indices_buffer

    _debug_sync("before_rocm_aiter_sparse_attn_indexer")
    out = torch.ops.vllm.rocm_aiter_sparse_attn_indexer(
        hidden_states,
        _encode_layer_name(k_cache_prefix),
        kv_cache,
        q_fp8,
        k,
        weights,
        quant_block_size,
        scale_fmt,
        topk_tokens,
        head_dim,
        max_model_len,
        total_seq_lens,
        topk_indices_buffer,
        skip_k_cache_insert=skip_k_cache_insert,
        compress_ratio=compress_ratio,
        candidate_blocks=candidate_blocks,
        candidate_block_size=candidate_block_size,
        candidate_write=candidate_write,
    )
    _debug_sync("after_rocm_aiter_sparse_attn_indexer")
    return out


class RDNA4SparseAttnIndexer(_BaseSparseAttnIndexer):
    """RDNA4 Wave32 / gfx12 FP8 WMMA sparse indexer bypassing the AITER/gfx950 hard raise."""

    def forward_hip(
        self,
        hidden_states: torch.Tensor,
        q_quant: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        k: Optional[torch.Tensor],
        weights: torch.Tensor,
    ):
        assert not self.use_fp4_cache, "AMD RDNA4 sparse indexer expects FP8 cache (not fp4)"
        assert isinstance(q_quant, torch.Tensor), (
            "AMD sparse_attn_indexer expects a single FP8 q_quant tensor"
        )
        return _rdna4_sparse_attn_indexer_dispatch(
            hidden_states=hidden_states,
            k_cache_prefix=self.k_cache.prefix,
            kv_cache=self.k_cache.kv_cache,
            q_fp8=q_quant,
            k=k,
            weights=weights,
            quant_block_size=self.quant_block_size,
            scale_fmt=self.scale_fmt,
            topk_tokens=self.topk_tokens,
            head_dim=self.head_dim,
            max_model_len=self.max_model_len,
            total_seq_lens=self.max_total_seq_len,
            topk_indices_buffer=self.topk_indices_buffer,
            skip_k_cache_insert=self.skip_k_cache_insert,
            compress_ratio=self.compress_ratio,
            candidate_blocks=self.candidate_blocks,
            candidate_block_size=self.candidate_block_size,
            candidate_write=self.candidate_write,
        )


def rdna4_get_or_build_fp8_linear_desc(
    owner: object,
    cache_attr: str,
    linear: object,
) -> Optional[FP8LinearDescriptor]:
    """Lazily inspect & cache a zero-copy RDNA4 FP8LinearDescriptor (invalidated if weight_ptr changes)."""
    if linear is None:
        return None
    w = getattr(linear, "weight", None)
    cur_ptr = int(w.data_ptr()) if isinstance(w, torch.Tensor) else 0
    cached = getattr(owner, cache_attr, _UNSET_DESC)
    if cached is not _UNSET_DESC:
        if cached is None:
            # Re-check only if a weight tensor appeared or moved after init
            if getattr(owner, f"{cache_attr}_ptr", 0) == cur_ptr:
                return None
        elif cached.weight_ptr == cur_ptr:
            return cached
    desc = inspect_fp8_linear_for_rdna4(linear)
    setattr(owner, cache_attr, desc)
    setattr(owner, f"{cache_attr}_ptr", cur_ptr)
    return desc


_UNSET_DESC = object()


def rdna4_fp8_linear_forward(
    owner: object,
    cache_attr: str,
    linear: object,
    x: torch.Tensor,
    reduce_tp: bool = False,
) -> Optional[torch.Tensor]:
    """Attempt Item 3 native gfx12 block-scaled FP8/MXFP8 linear for a dense projection."""
    desc = rdna4_get_or_build_fp8_linear_desc(owner, cache_attr, linear)
    if desc is None:
        return None
    return try_rdna4_fp8_linear(x, desc, reduce_tp=reduce_tp)


def rdna4_get_or_build_wo_a_descs(
    owner: object,
    wo_a_module: object,
    n_local_groups: int,
    o_lora_rank: int,
) -> Optional[list[FP8LinearDescriptor]]:
    """Pre-build zero-copy per-group FP8LinearDescriptors for `wo_a` (2D [G*R, K_g] or 3D [G, R, K_g])."""
    cached = getattr(owner, "_rdna4_wo_a_descs", _UNSET_DESC)
    if cached is not _UNSET_DESC:
        return cached
    if wo_a_module is None or n_local_groups <= 0 or o_lora_rank <= 0:
        setattr(owner, "_rdna4_wo_a_descs", None)
        return None
    w = getattr(wo_a_module, "weight", None)
    ws = getattr(wo_a_module, "weight_scale", None)
    if ws is None:
        ws = getattr(wo_a_module, "weight_scale_inv", None)
    if not isinstance(w, torch.Tensor) or not isinstance(ws, torch.Tensor):
        setattr(owner, "_rdna4_wo_a_descs", None)
        return None

    descs: list[FP8LinearDescriptor] = []
    if w.ndim == 2:
        if n_local_groups == 1:
            d0 = inspect_fp8_linear_for_rdna4(wo_a_module)
            if d0 is not None:
                descs.append(d0)
        elif int(w.shape[0]) == n_local_groups * o_lora_rank:
            for g in range(n_local_groups):
                wg = w[g * o_lora_rank : (g + 1) * o_lora_rank]
                if ws.ndim == 2 and int(ws.shape[0]) % n_local_groups == 0:
                    s_rows = int(ws.shape[0]) // n_local_groups
                    wsg = ws[g * s_rows : (g + 1) * s_rows]
                elif ws.ndim == 1 and int(ws.shape[0]) == int(w.shape[0]):
                    wsg = ws[g * o_lora_rank : (g + 1) * o_lora_rank]
                else:
                    wsg = ws
                proxy = type("_WoAProxy", (), {"weight": wg, "weight_scale": wsg, "bias": None})()
                dg = inspect_fp8_linear_for_rdna4(proxy)
                if dg is None:
                    descs = []
                    break
                descs.append(dg)
    elif w.ndim == 3 and int(w.shape[0]) == n_local_groups and int(w.shape[1]) == o_lora_rank:
        for g in range(n_local_groups):
            wg = w[g]
            wsg = ws[g] if (ws.ndim >= 2 and int(ws.shape[0]) == n_local_groups) else ws
            proxy = type("_WoAProxy", (), {"weight": wg, "weight_scale": wsg, "bias": None})()
            dg = inspect_fp8_linear_for_rdna4(proxy)
            if dg is None:
                descs = []
                break
            descs.append(dg)

    res = descs if len(descs) == n_local_groups else None
    setattr(owner, "_rdna4_wo_a_descs", res)
    return res


def rdna4_wo_a_fp8_forward(
    owner: object,
    wo_a_module: object,
    o: torch.Tensor,
    n_local_groups: int,
    o_lora_rank: int,
) -> Optional[torch.Tensor]:
    """v0.6.4 Priority 2: Native gfx12 FP8 GEMV / 128x128 WMMA for `wo_a` (replaces BF16 einsum!)."""
    if os.environ.get("VLLM_DSV41_RDNA4_USE_WO_A_FP8", "1") == "0":
        return None
    if o.ndim != 3 or o.shape[0] <= 0 or n_local_groups <= 0:
        return None
    descs = rdna4_get_or_build_wo_a_descs(owner, wo_a_module, n_local_groups, o_lora_rank)
    if descs is None:
        return None
    T = int(o.shape[0])
    if n_local_groups == 1:
        x2d = o.reshape(T, -1)
        if not x2d.is_contiguous():
            x2d = x2d.contiguous()
        return try_rdna4_fp8_linear(x2d, descs[0], reduce_tp=False)
    o_grp = o.reshape(T, n_local_groups, -1)
    parts: list[torch.Tensor] = []
    for g in range(n_local_groups):
        xg = o_grp[:, g, :]
        if not xg.is_contiguous():
            xg = xg.contiguous()
        yg = try_rdna4_fp8_linear(xg, descs[g], reduce_tp=False)
        if yg is None:
            return None
        parts.append(yg)
    return torch.cat(parts, dim=-1)


class DeepseekV41RDNA4Indexer(_BaseDeepseekV4Indexer):
    """RDNA4 sparse indexer wired into DeepseekV41ROCMAiterMLAAttention._indexer_cls."""

    attn_cls = RDNA4SparseAttnIndexer

    def _wq_b_proj(
        self,
        qr: torch.Tensor,
        qr_scale: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if qr_scale is None and isinstance(qr, torch.Tensor) and qr.ndim == 2:
            out = rdna4_fp8_linear_forward(self, "_rdna4_wq_b_desc", getattr(self, "wq_b", None), qr, reduce_tp=False)
            if out is not None:
                return out
        return super()._wq_b_proj(qr, qr_scale)


# ---------------------------------------------------------------------------
# Phase 2A: Unified Decode (Split-KV + Inv-RoPE) & Prefill (gfx12 HIP BF16 WMMA)
# ---------------------------------------------------------------------------
def _dispatch_unified_mla(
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
    output: Optional[torch.Tensor],
    output_mxfp8: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    inv_rope_positions: Optional[torch.Tensor] = None,
    inv_rope_cos_sin_cache: Optional[torch.Tensor] = None,
    *,
    is_decode: bool,
) -> int:
    _debug_sync("enter_rdna4_unified_mla")
    num_tokens, h_q, _ = q.shape
    if num_tokens == 0:
        return 0

    write_buf = (
        output
        if output is not None
        else torch.empty((num_tokens, h_q, head_dim), dtype=q.dtype, device=q.device)
    )
    swa_is_fnuz = _is_fnuz_platform()

    # For MXFP8 output (only gfx950 in upstream, kept for completeness), leave unrotated until quant step
    inv_rope_mode = (
        INV_ROPE_NONE
        if output_mxfp8 is not None
        else _resolve_inv_rope_mode(inv_rope_positions, inv_rope_cos_sin_cache, rope_head_dim)
    )

    rotated_in_kernel: Optional[bool] = None
    if not is_decode:
        # Phase 2A Prefill: prefer native gfx12 HIP BF16 WMMA when compiled & num_tokens >= 8
        _debug_sync("before_hip_prefill_wmma")
        rotated_in_kernel = try_unified_mla_prefill_hip_wmma(
            q=q,
            kv_cache=kv_cache,
            swa_k_cache=swa_k_cache,
            swa_only=swa_only,
            swa_ragged_indices=swa_ragged_indices,
            swa_ragged_indptr=swa_ragged_indptr,
            topk_ragged_indices=topk_ragged_indices,
            topk_ragged_indptr=topk_ragged_indptr,
            attn_sink=attn_sink,
            scale=scale,
            head_dim=head_dim,
            nope_head_dim=nope_head_dim,
            rope_head_dim=rope_head_dim,
            write_buf=write_buf,
            swa_is_fnuz=swa_is_fnuz,
            inv_rope_positions=inv_rope_positions,
            inv_rope_cos_sin_cache=inv_rope_cos_sin_cache,
            inv_rope_mode=inv_rope_mode,
        )
        _debug_sync("after_hip_prefill_wmma")

    if is_decode and rotated_in_kernel is None:
        # Phase 3B Decode (B <= 16): Persistent 64-CTA Wave32 Unified Attention MonoKernel + Inv-RoPE
        mono_max_b = int(os.environ.get("VLLM_DSV41_RDNA4_MONO_MAX_BATCH", "96"))
        mono_splits = choose_dsv41_rdna4_kv_splits(num_tokens, h_q, is_decode=True)
        _debug_sync("before_mono_attn_decode_hip")
        rotated_in_kernel = try_mono_attn_decode_hip(
            q=q,
            kv_cache=kv_cache,
            swa_k_cache=swa_k_cache,
            swa_only=swa_only,
            swa_ragged_indices=swa_ragged_indices,
            swa_ragged_indptr=swa_ragged_indptr,
            topk_ragged_indices=topk_ragged_indices,
            topk_ragged_indptr=topk_ragged_indptr,
            attn_sink=attn_sink,
            scale=scale,
            head_dim=head_dim,
            nope_head_dim=nope_head_dim,
            rope_head_dim=rope_head_dim,
            write_buf=write_buf,
            swa_is_fnuz=swa_is_fnuz,
            inv_rope_positions=inv_rope_positions,
            inv_rope_cos_sin_cache=inv_rope_cos_sin_cache,
            inv_rope_mode=inv_rope_mode,
            num_splits=mono_splits,
            mono_max_batch=mono_max_b,
        )
        _debug_sync("after_mono_attn_decode_hip")

    if rotated_in_kernel is None:
        # Phase 2A Decode (Adaptive Split-KV Triton) or Prefill Triton fallback
        _debug_sync("before_triton_splitkv")
        rotated_in_kernel = unified_mla_splitkv_w32(
            q=q,
            kv_cache=kv_cache,
            swa_k_cache=swa_k_cache,
            swa_only=swa_only,
            swa_ragged_indices=swa_ragged_indices,
            swa_ragged_indptr=swa_ragged_indptr,
            topk_ragged_indices=topk_ragged_indices,
            topk_ragged_indptr=topk_ragged_indptr,
            attn_sink=attn_sink,
            scale=scale,
            head_dim=head_dim,
            nope_head_dim=nope_head_dim,
            rope_head_dim=rope_head_dim,
            write_buf=write_buf,
            is_decode=is_decode,
            swa_is_fnuz=swa_is_fnuz,
            inv_rope_positions=inv_rope_positions,
            inv_rope_cos_sin_cache=inv_rope_cos_sin_cache,
            inv_rope_mode=inv_rope_mode,
        )
        _debug_sync("after_triton_splitkv")

    if output_mxfp8 is not None:
        from vllm.v1.attention.ops.rocm_aiter_mla_sparse import rocm_inverse_rope_mxfp8_rows

        assert inv_rope_positions is not None and inv_rope_cos_sin_cache is not None
        rocm_inverse_rope_mxfp8_rows(
            write_buf,
            inv_rope_positions,
            inv_rope_cos_sin_cache,
            rope_head_dim,
            output_mxfp8[0],
            output_mxfp8[1],
        )
        return num_tokens

    return num_tokens if rotated_in_kernel else 0


def rdna4_sparse_attn_decode(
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
    output: Optional[torch.Tensor],
    output_mxfp8: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    inv_rope_positions: Optional[torch.Tensor] = None,
    inv_rope_cos_sin_cache: Optional[torch.Tensor] = None,
) -> int:
    return _dispatch_unified_mla(
        q=q, kv_cache=kv_cache, swa_k_cache=swa_k_cache, swa_only=swa_only,
        swa_ragged_indices=swa_ragged_indices, swa_ragged_indptr=swa_ragged_indptr,
        topk_ragged_indices=topk_ragged_indices, topk_ragged_indptr=topk_ragged_indptr,
        attn_sink=attn_sink, scale=scale, head_dim=head_dim,
        nope_head_dim=nope_head_dim, rope_head_dim=rope_head_dim,
        output=output, output_mxfp8=output_mxfp8,
        inv_rope_positions=inv_rope_positions, inv_rope_cos_sin_cache=inv_rope_cos_sin_cache,
        is_decode=True,
    )


def rdna4_sparse_attn_prefill(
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
    output: Optional[torch.Tensor],
    output_mxfp8: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    inv_rope_positions: Optional[torch.Tensor] = None,
    inv_rope_cos_sin_cache: Optional[torch.Tensor] = None,
) -> int:
    return _dispatch_unified_mla(
        q=q, kv_cache=kv_cache, swa_k_cache=swa_k_cache, swa_only=swa_only,
        swa_ragged_indices=swa_ragged_indices, swa_ragged_indptr=swa_ragged_indptr,
        topk_ragged_indices=topk_ragged_indices, topk_ragged_indptr=topk_ragged_indptr,
        attn_sink=attn_sink, scale=scale, head_dim=head_dim,
        nope_head_dim=nope_head_dim, rope_head_dim=rope_head_dim,
        output=output, output_mxfp8=output_mxfp8,
        inv_rope_positions=inv_rope_positions, inv_rope_cos_sin_cache=inv_rope_cos_sin_cache,
        is_decode=False,
    )


# ---------------------------------------------------------------------------
# Item 2: RDNA4 Wave32 Fused MoE & Shared-Expert Hooks for DeepseekV4MoE
# ---------------------------------------------------------------------------
def _resolve_moe_swiglu_limit(layer: object, moe_module: object, kwargs: dict) -> float:
    """Resolve DeepSeek-V4.1 SwiGLU clamp limit (10.0 on V4.1 backbone, 0.0 if unclamped)."""
    for obj in (layer, getattr(layer, "moe_config", None), moe_module):
        if obj is None:
            continue
        for attr in ("swiglu_limit", "activation_limit"):
            val = getattr(obj, attr, None)
            if isinstance(val, (int, float)):
                return float(val)
    act = str(kwargs.get("activation", getattr(layer, "activation", ""))).lower()
    if "clamp" in act or "swigluoai" in act:
        return 10.0
    # DeepSeek-V4.1 backbone MoE defaults to swiglu_limit=10.0
    return 10.0


def _wrap_shared_expert_linear_rdna4(linear: object, cache_attr: str) -> None:
    """Route shared_experts.gate_up_proj / down_proj through Item 3 gfx12 FP8/MXFP8 linear."""
    if linear is None or getattr(linear, "_rdna4_fp8_wrapped", False) or not callable(getattr(linear, "forward", None)):
        return
    orig_forward = linear.forward

    def _rdna4_linear_forward(x: torch.Tensor, *args, **kwargs):
        if not args and not kwargs and isinstance(x, torch.Tensor) and x.ndim == 2:
            out = rdna4_fp8_linear_forward(
                linear,
                cache_attr,
                linear,
                x,
                reduce_tp=bool(getattr(linear, "reduce_results", False)),
            )
            if out is not None:
                # Comfy/vLLM ColumnParallelLinear & RowParallelLinear return (out, bias_out)
                # when skip_bias_add=True or standard 2-tuple (output, None) in vLLM LinearBase!
                return (out, None) if getattr(linear, "return_bias", True) else out
        return orig_forward(x, *args, **kwargs)

    linear.forward = _rdna4_linear_forward  # type: ignore[method-assign]
    linear._rdna4_fp8_wrapped = True


def install_rdna4_moe_hooks(
    moe_module: object,
    inter_real_hint: Optional[int] = None,
) -> None:
    """Install Full Fusion RDNA4 MoE + Shared-Expert + IPC All-Reduce hooks.

    - Always wires Item 3 gfx12 FP8/MXFP8 linear onto `shared_experts.{gate_up_proj,down_proj}`.
    - Always wires unified 1-shot + Hierarchical 4+4 IPC all-reduce onto
      `experts.maybe_all_reduce_tensor_model_parallel`.
    - When `vllm_expert_cache` owns `routed_experts` (`_expert_cache_requested=True`),
      records `_rdna4_moe_inter_hint` and lets `vllm_expert_cache` own `quant_method.apply`.
    - When `routed_experts` is resident (DSpark draft or `EXPERT_CACHE_DISABLE=1`),
      wraps `routed.quant_method.apply` directly.
    """
    if getattr(moe_module, "use_mega_moe", False):
        return

    sh = getattr(moe_module, "shared_experts", None)
    if sh is not None:
        _wrap_shared_expert_linear_rdna4(getattr(sh, "gate_up_proj", None), "_rdna4_sh_gu_desc")
        _wrap_shared_expert_linear_rdna4(getattr(sh, "down_proj", None), "_rdna4_sh_dn_desc")

    experts = getattr(moe_module, "experts", None)
    routed = getattr(experts, "routed_experts", None) if experts is not None else None
    qm = getattr(routed, "quant_method", None) if routed is not None else None

    if experts is not None:
        orig_maybe_ar = getattr(experts, "maybe_all_reduce_tensor_model_parallel", None)
        if callable(orig_maybe_ar) and not getattr(experts, "_rdna4_ar_hooked", False):
            def _rdna4_maybe_all_reduce(final_hidden_states: torch.Tensor):
                if (
                    getattr(experts, "reduce_results", True)
                    and isinstance(final_hidden_states, torch.Tensor)
                    and final_hidden_states.ndim == 2
                ):
                    from .ipc_allreduce import get_rdna4_ipc_allreduce

                    ipc_ar = get_rdna4_ipc_allreduce(
                        device=final_hidden_states.device,
                        max_h=int(final_hidden_states.shape[1]),
                    )
                    if ipc_ar is not None and ipc_ar.can_reduce_any(final_hidden_states):
                        reduced = ipc_ar.all_reduce(final_hidden_states, inplace=True)
                        if reduced is not None:
                            return reduced
                return orig_maybe_ar(final_hidden_states)

            experts.maybe_all_reduce_tensor_model_parallel = _rdna4_maybe_all_reduce  # type: ignore[method-assign]
            experts._rdna4_ar_hooked = True

    if routed is None or qm is None or getattr(routed, "_rdna4_moe_hooked", False):
        return

    routed._rdna4_moe_inter_hint = inter_real_hint
    if getattr(moe_module, "_expert_cache_requested", False):
        routed._rdna4_moe_hooked = True
        return

    routed._rdna4_moe_desc = _UNSET_DESC
    routed._rdna4_moe_plain_override = None

    orig_process = getattr(qm, "process_weights_after_loading", None)
    if callable(orig_process):
        def _rdna4_process_weights(layer, *args, **kwargs):
            if (
                layer is routed
                and os.environ.get("VLLM_DSV41_RDNA4_CAPTURE_PLAIN_MOE", "0") == "1"
            ):
                desc_pre = inspect_rdna4_moe_weights(routed, inter_real_hint=routed._rdna4_moe_inter_hint)
                if desc_pre is not None:
                    copies = tuple(t.detach().clone() for t in (desc_pre.w13, desc_pre.w13_scale, desc_pre.w2, desc_pre.w2_scale))
                    prev = routed._rdna4_moe_plain_override
                    if prev is None:
                        routed._rdna4_moe_plain_override = copies
                    else:
                        for old_t, new_t in zip(prev, copies):
                            old_t.copy_(new_t)
            out = orig_process(layer, *args, **kwargs)
            if layer is routed:
                routed._rdna4_moe_desc = inspect_rdna4_moe_weights(
                    routed,
                    inter_real_hint=routed._rdna4_moe_inter_hint,
                    plain_override=routed._rdna4_moe_plain_override,
                )
            return out

        qm.process_weights_after_loading = _rdna4_process_weights  # type: ignore[method-assign]

    orig_apply = getattr(qm, "apply", None)
    if callable(orig_apply):
        def _rdna4_apply(layer, x, topk_weights, topk_ids, *args, **kwargs):
            if (
                layer is routed
                and not args
                and not kwargs.get("shared_experts")
                and not kwargs.get("apply_router_weight_on_input", False)
                and not getattr(layer, "apply_router_weight_on_input", False)
            ):
                desc = routed._rdna4_moe_desc
                if desc is _UNSET_DESC:
                    desc = inspect_rdna4_moe_weights(
                        routed,
                        inter_real_hint=routed._rdna4_moe_inter_hint,
                        plain_override=routed._rdna4_moe_plain_override,
                    )
                    routed._rdna4_moe_desc = desc
                if desc is not None:
                    limit = _resolve_moe_swiglu_limit(layer, moe_module, kwargs)
                    out = try_rdna4_moe_decode(x, topk_weights, topk_ids, desc, swiglu_limit=limit)
                    if out is not None:
                        return out
            return orig_apply(layer, x, topk_weights, topk_ids, *args, **kwargs)

        qm.apply = _rdna4_apply  # type: ignore[method-assign]

    routed._rdna4_moe_hooked = True


def _call_vllm_router_select(
    router: object,
    hidden_states: torch.Tensor,
    router_logits: torch.Tensor,
    input_ids: Optional[torch.Tensor],
) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    """Invoke vLLM's router.select_experts cleanly, preserving bias_vl / input_ids if accepted."""
    select_fn = getattr(router, "select_experts", None)
    if not callable(select_fn):
        return None
    cached_sig = getattr(router, "_rdna4_select_has_input_ids", None)
    if cached_sig is None:
        import inspect
        try:
            params = inspect.signature(select_fn).parameters
            cached_sig = "input_ids" in params
        except Exception:
            cached_sig = False
        setattr(router, "_rdna4_select_has_input_ids", cached_sig)
    if cached_sig:
        res = select_fn(hidden_states=hidden_states, router_logits=router_logits, input_ids=input_ids)
    else:
        res = select_fn(hidden_states=hidden_states, router_logits=router_logits)
    if isinstance(res, tuple) and len(res) >= 2:
        return res[0], res[1]
    return None


def _get_or_build_paged_slot_desc(cache: object, routed: object) -> Optional[RDNA4MoEDescriptor]:
    """Lazily build and cache a zero-copy RDNA4MoEDescriptor over cache.slots (GPU VRAM)."""
    desc = getattr(cache, "_rdna4_slot_moe_desc", _UNSET_DESC)
    if desc is not _UNSET_DESC:
        return desc
    is_trimmed = getattr(cache, "trimmed_inter_real", None) is not None
    if not is_trimmed:
        try:
            if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
                return None
        except Exception:
            pass
    inter_hint = getattr(routed, "_rdna4_moe_inter_hint", None)
    desc = inspect_rdna4_paged_slot_moe(cache, routed, inter_real_hint=inter_hint)
    setattr(cache, "_rdna4_slot_moe_desc", desc)
    return desc


def try_rdna4_paged_slot_moe_decode(
    cache: object,
    routed: object,
    x: torch.Tensor,
    topk_weights: torch.Tensor,
    mapped_ids: torch.Tensor,
    moe_module: object = None,
) -> Optional[torch.Tensor]:
    """Full Fusion (Unfused AR): Execute Wave32 MXFP4/FP8 MoE directly on cache.slots + mapped_ids."""
    if (
        os.environ.get("VLLM_DSV41_RDNA4_USE_MOE", "1") == "0"
        or os.environ.get("VLLM_DSV41_RDNA4_FUSE_PAGED_MOE", "1") == "0"
    ):
        return None
    desc = _get_or_build_paged_slot_desc(cache, routed)
    if desc is None:
        return None
    limit = _resolve_moe_swiglu_limit(routed, moe_module, {})
    return try_rdna4_moe_decode(
        x, topk_weights, mapped_ids, desc, swiglu_limit=limit, shared_out=None, reduce_tp=False,
    )


def try_rdna4_fused_moe_ipc_forward(
    moe_module: object,
    hidden_states: torch.Tensor,
    input_ids: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """Full Fusion Design A FFN forward (supports BOTH paged VRAM slots AND resident experts)."""
    if (
        hidden_states.ndim != 2
        or hidden_states.shape[0] <= 0
        or os.environ.get("VLLM_DSV41_RDNA4_USE_MOE", "1") == "0"
        or os.environ.get("VLLM_DSV41_RDNA4_USE_IPC_AR", "1") == "0"
        or os.environ.get("VLLM_DSV41_RDNA4_FUSE_AR_EPILOGUE", "1") == "0"
        or getattr(moe_module, "use_mega_moe", False)
        or getattr(moe_module, "use_sequence_parallel", False)
    ):
        return None

    experts = getattr(moe_module, "experts", None)
    routed = getattr(experts, "routed_experts", None) if experts is not None else None
    router = getattr(experts, "router", None) if experts is not None else None
    gate = getattr(moe_module, "gate", None)
    if routed is None or router is None or gate is None:
        return None
    if not getattr(experts, "reduce_results", True):
        return None
    if getattr(routed, "apply_router_weight_on_input", False):
        return None

    sh = getattr(moe_module, "shared_experts", None)
    if sh is not None:
        sh_dn = getattr(sh, "down_proj", None)
        if sh_dn is not None and bool(getattr(sh_dn, "reduce_results", False)):
            return None

    M, H = int(hidden_states.shape[0]), int(hidden_states.shape[1])
    from .ipc_allreduce import get_rdna4_ipc_allreduce

    ipc_ar = get_rdna4_ipc_allreduce(device=hidden_states.device, max_h=H)
    if ipc_ar is None or not ipc_ar.can_reduce(M, H):
        return None

    cache = getattr(routed, "_expert_cache", None)
    is_paged = cache is not None or bool(getattr(moe_module, "_expert_cache_requested", False))

    if is_paged:
        if cache is None or os.environ.get("VLLM_DSV41_RDNA4_FUSE_PAGED_MOE", "1") == "0":
            return None
        if getattr(cache, "failed", False) or hidden_states.device != cache.table.device:
            return None
        # Fix #3 (v0.6.6): Avoid computing gate() + router.select_experts() twice when M * top_k > cache.S!
        topk_hint = (
            getattr(routed, "top_k", None)
            or getattr(moe_module, "top_k", None)
            or getattr(router, "top_k", None)
        )
        if isinstance(topk_hint, int) and topk_hint > 0 and (M * topk_hint) > int(cache.S):
            return None
        desc = _get_or_build_paged_slot_desc(cache, routed)
        if desc is None or desc.hidden_size != H:
            return None
    else:
        desc = getattr(routed, "_rdna4_moe_desc", _UNSET_DESC)
        if desc is _UNSET_DESC:
            desc = inspect_rdna4_moe_weights(
                routed,
                inter_real_hint=getattr(routed, "_rdna4_moe_inter_hint", None),
                plain_override=getattr(routed, "_rdna4_moe_plain_override", None),
            )
            routed._rdna4_moe_desc = desc
        if desc is None or desc.hidden_size != H:
            return None

    gate_out = gate(hidden_states)
    router_logits = gate_out[0] if isinstance(gate_out, tuple) else gate_out
    sel = _call_vllm_router_select(router, hidden_states, router_logits, input_ids)
    if sel is None:
        return None
    topk_weights, topk_ids = sel

    if is_paged:
        if (
            topk_ids.ndim != 2
            or topk_ids.shape != topk_weights.shape
            or topk_ids.shape[0] != M
            or not cache.fits(topk_ids)
            or topk_ids.dtype not in (torch.int32, torch.int64)
            or topk_ids.device != hidden_states.device
            or topk_weights.device != hidden_states.device
        ):
            return None
        capturing = hidden_states.is_cuda and torch.cuda.is_current_stream_capturing()
        if capturing and (tuple(topk_ids.shape), topk_ids.dtype) not in cache._warm_keys:
            return None

    shared_out: Optional[torch.Tensor] = None
    if sh is not None:
        sh_res = sh(hidden_states)
        shared_out = sh_res[0] if isinstance(sh_res, tuple) else sh_res

    limit = _resolve_moe_swiglu_limit(routed, moe_module, {})

    if is_paged:
        binding = getattr(cache, "binding", None)
        with cache.invocation():
            if binding is not None:
                binding.sync_sources()
            mapped_ids = cache.refresh(topk_ids)
            out = try_rdna4_moe_decode(
                hidden_states, topk_weights, mapped_ids, desc,
                swiglu_limit=limit, shared_out=shared_out, reduce_tp=True,
            )
            if out is None:
                raise RuntimeError("RDNA4 paged fused MoE decode returned None after cache.refresh")
            return out

    return try_rdna4_moe_decode(
        hidden_states, topk_weights, topk_ids, desc,
        swiglu_limit=limit, shared_out=shared_out, reduce_tp=True,
    )
