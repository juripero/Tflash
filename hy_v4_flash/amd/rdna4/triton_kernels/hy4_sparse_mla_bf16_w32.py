"""Zero-copy 64-bit strided Wave32 Split-KV BF16 Sparse MLA (`512 NoPE + 64 RoPE = 576` + Sink).

Provides both:
  - Adaptive TP-aware Split-KV Wave32 Triton kernels (Stage 1 + Stage 2 LSE reduce)
    matching `rocm_sparse_attn_decode_bf16` and `rocm_sparse_attn_prefill` contracts.
  - Exact Split-KV FP32 reference fallback for CPU CI verification & edge shapes.
  - Static pre-allocated Split-KV workspace buffers (zero per-step allocations inside HIP Graphs).
  - NEVER calls `.reshape()`, `.contiguous()`, or `.view()` on the KV cache!
"""

from __future__ import annotations

import os
from typing import Dict, Optional, Tuple

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    _HAS_TRITON = False

_SPLIT_KV_WORKSPACE_CACHE: Dict[Tuple[int, int, int, int, int], Tuple[torch.Tensor, torch.Tensor]] = {}


def choose_hy4_rdna4_kv_splits(num_tokens: int, h_q: int, is_decode: bool) -> int:
    if not is_decode:
        return 1
    env_s = os.environ.get("VLLM_HY4_RDNA4_NUM_SPLITS", "")
    if env_s.isdigit() and int(env_s) >= 1:
        return int(env_s)
    tp_boost = 2 if h_q <= 16 else 1
    if num_tokens <= 4:
        return min(16, 8 * tp_boost)
    if num_tokens <= 8:
        return 8
    if num_tokens <= 16:
        return 4
    if num_tokens <= 32:
        return 2
    return 1


def get_hy4_split_kv_workspace(
    device: torch.device,
    num_tokens: int,
    num_splits: int,
    h_q: int,
    out_dim: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    cap_t = 1
    while cap_t < num_tokens:
        cap_t *= 2
    dev_idx = device.index if device.index is not None else -1
    key = (dev_idx, cap_t, num_splits, h_q, out_dim)
    bufs = _SPLIT_KV_WORKSPACE_CACHE.get(key)
    if bufs is None:
        p_out = torch.empty((cap_t, num_splits, h_q, out_dim), dtype=torch.float32, device=device)
        p_lse = torch.empty((cap_t, num_splits, h_q), dtype=torch.float32, device=device)
        bufs = (p_out, p_lse)
        _SPLIT_KV_WORKSPACE_CACHE[key] = bufs
    return bufs[0][:num_tokens], bufs[1][:num_tokens]


def inspect_bf16_kv_zero_copy(kv: torch.Tensor, head_dim: int = 576) -> Tuple[torch.Tensor, int, int]:
    """Zero-copy inspector for `[skv, 1, 576]` or `[skv, 576]` BF16 KV caches (NEVER clones!).

    Returns: `(kv_view_2d, num_kv_slots, stride_kv_slot)`
    """
    c = kv.squeeze(1) if (kv.ndim == 3 and kv.shape[1] == 1) else kv
    if c.ndim != 2 or c.shape[1] != head_dim:
        raise ValueError(f"Expected BF16 KV [skv, (1,) {head_dim}], got shape={tuple(kv.shape)}")
    assert c.stride(-1) == 1, f"Expected contiguous last dim in KV cache, got strides={c.stride()}"
    return c, int(c.shape[0]), int(c.stride(0))


def _next_pow2_min16(n: int) -> int:
    p = 16
    while p < n:
        p *= 2
    return p


if _HAS_TRITON:

    @triton.jit
    def _hy4_sparse_mla_bf16_splitkv_stage1_w32_kernel(
        q_ptr,                # [T, H_Q, 576]
        kv_ptr,               # [N_slots, 576] zero-copy strided
        indices_ptr,          # [indices_len] int32
        indptr_ptr,           # [T + 1] int32
        sink_ptr,             # [H_Q] fp32
        partial_out_ptr,      # [T, NUM_SPLITS, H_Q, OUT_DIM] fp32
        partial_lse_ptr,      # [T, NUM_SPLITS, H_Q] fp32
        sm_scale,
        num_kv_slots,
        indices_len,
        stride_qt,
        stride_qh,
        stride_kv_s,
        stride_pot,
        stride_pos,
        stride_poh,
        stride_plt,
        stride_pls,
        NUM_SPLITS: tl.constexpr,
        H_Q: tl.constexpr,
        H_Q_PAD: tl.constexpr,
        OUT_DIM: tl.constexpr,  # 512 or 576
        BLOCK_N: tl.constexpr,
        HAS_SINK: tl.constexpr,
    ):
        t_id = tl.program_id(0).to(tl.int64)
        s_id = tl.program_id(1)
        h_offs = tl.arange(0, H_Q_PAD)
        h_mask = h_offs < H_Q
        h_offs_i64 = h_offs.to(tl.int64)
        offs128 = tl.arange(0, 128).to(tl.int64)
        offs64 = tl.arange(0, 64).to(tl.int64)

        seg_start = tl.maximum(tl.load(indptr_ptr + t_id), 0)
        seg_end = tl.minimum(tl.load(indptr_ptr + t_id + 1), indices_len)
        total_len = tl.maximum(seg_end - seg_start, 0)
        per_split = tl.cdiv(total_len, NUM_SPLITS)
        r_start = seg_start + tl.minimum(s_id * per_split, total_len)
        r_end = seg_start + tl.minimum((s_id + 1) * per_split, total_len)

        if HAS_SINK and (s_id == 0):
            m_i = tl.load(sink_ptr + h_offs_i64, mask=h_mask, other=float("-inf")).to(tl.float32)
            l_i = tl.where(h_mask, 1.0, 0.0).to(tl.float32)
        else:
            m_i = tl.full([H_Q_PAD], float("-inf"), dtype=tl.float32)
            l_i = tl.zeros([H_Q_PAD], dtype=tl.float32)

        acc0 = tl.zeros([H_Q_PAD, 128], dtype=tl.float32)
        acc1 = tl.zeros([H_Q_PAD, 128], dtype=tl.float32)
        acc2 = tl.zeros([H_Q_PAD, 128], dtype=tl.float32)
        acc3 = tl.zeros([H_Q_PAD, 128], dtype=tl.float32)
        acc_r = tl.zeros([H_Q_PAD, 64], dtype=tl.float32)

        if r_start < r_end:
            qb = q_ptr + t_id * stride_qt.to(tl.int64) + h_offs_i64[:, None] * stride_qh.to(tl.int64)
            q0 = tl.load(qb + offs128[None, :], mask=h_mask[:, None], other=0.0).to(tl.bfloat16)
            q1 = tl.load(qb + (128 + offs128)[None, :], mask=h_mask[:, None], other=0.0).to(tl.bfloat16)
            q2 = tl.load(qb + (256 + offs128)[None, :], mask=h_mask[:, None], other=0.0).to(tl.bfloat16)
            q3 = tl.load(qb + (384 + offs128)[None, :], mask=h_mask[:, None], other=0.0).to(tl.bfloat16)
            qr = tl.load(qb + (512 + offs64)[None, :], mask=h_mask[:, None], other=0.0).to(tl.bfloat16)

            num_kv_i64 = num_kv_slots.to(tl.int64)
            skv_i64 = stride_kv_s.to(tl.int64)
            for pos in range(r_start, r_end, BLOCK_N):
                offs = pos + tl.arange(0, BLOCK_N)
                in_rng = (offs >= r_start) & (offs < r_end)
                slots = tl.load(indices_ptr + offs.to(tl.int64), mask=in_rng, other=-1).to(tl.int64)
                valid = in_rng & (slots >= 0) & (slots < num_kv_i64)
                safe = tl.where(valid, slots, 0)

                kb = kv_ptr + safe[:, None] * skv_i64
                k0 = tl.load(kb + offs128[None, :], mask=valid[:, None], other=0.0).to(tl.bfloat16)
                k1 = tl.load(kb + (128 + offs128)[None, :], mask=valid[:, None], other=0.0).to(tl.bfloat16)
                k2 = tl.load(kb + (256 + offs128)[None, :], mask=valid[:, None], other=0.0).to(tl.bfloat16)
                k3 = tl.load(kb + (384 + offs128)[None, :], mask=valid[:, None], other=0.0).to(tl.bfloat16)
                kr = tl.load(kb + (512 + offs64)[None, :], mask=valid[:, None], other=0.0).to(tl.bfloat16)

                qk = tl.dot(q0, tl.trans(k0), out_dtype=tl.float32)
                qk += tl.dot(q1, tl.trans(k1), out_dtype=tl.float32)
                qk += tl.dot(q2, tl.trans(k2), out_dtype=tl.float32)
                qk += tl.dot(q3, tl.trans(k3), out_dtype=tl.float32)
                qk += tl.dot(qr, tl.trans(kr), out_dtype=tl.float32)
                qk = tl.where(valid[None, :], qk * sm_scale, float("-inf"))

                m_ij = tl.max(qk, axis=1)
                m_new = tl.maximum(m_i, m_ij)
                safe_m = tl.where(m_new == float("-inf"), 0.0, m_new)
                alpha = tl.where(m_i == float("-inf"), 0.0, tl.exp(m_i - safe_m))
                p = tl.where(valid[None, :], tl.exp(qk - safe_m[:, None]), 0.0)
                l_i = l_i * alpha + tl.sum(p, axis=1)
                m_i = m_new

                p_bf = p.to(tl.bfloat16)
                acc0 = acc0 * alpha[:, None] + tl.dot(p_bf, k0, out_dtype=tl.float32)
                acc1 = acc1 * alpha[:, None] + tl.dot(p_bf, k1, out_dtype=tl.float32)
                acc2 = acc2 * alpha[:, None] + tl.dot(p_bf, k2, out_dtype=tl.float32)
                acc3 = acc3 * alpha[:, None] + tl.dot(p_bf, k3, out_dtype=tl.float32)
                if OUT_DIM == 576:
                    acc_r = acc_r * alpha[:, None] + tl.dot(p_bf, kr, out_dtype=tl.float32)

        inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
        lse = tl.where(l_i > 0.0, m_i + tl.log(tl.maximum(l_i, 1e-12)), float("-inf"))
        po_b = (
            partial_out_ptr
            + t_id * stride_pot.to(tl.int64)
            + s_id.to(tl.int64) * stride_pos.to(tl.int64)
            + h_offs_i64[:, None] * stride_poh.to(tl.int64)
        )
        tl.store(po_b + offs128[None, :], acc0 * inv_l[:, None], mask=h_mask[:, None])
        tl.store(po_b + (128 + offs128)[None, :], acc1 * inv_l[:, None], mask=h_mask[:, None])
        tl.store(po_b + (256 + offs128)[None, :], acc2 * inv_l[:, None], mask=h_mask[:, None])
        tl.store(po_b + (384 + offs128)[None, :], acc3 * inv_l[:, None], mask=h_mask[:, None])
        if OUT_DIM == 576:
            tl.store(po_b + (512 + offs64)[None, :], acc_r * inv_l[:, None], mask=h_mask[:, None])
        tl.store(
            partial_lse_ptr + t_id * stride_plt.to(tl.int64) + s_id.to(tl.int64) * stride_pls.to(tl.int64) + h_offs_i64,
            lse,
            mask=h_mask,
        )

    @triton.jit
    def _hy4_sparse_mla_bf16_splitkv_reduce_w32_kernel(
        partial_out_ptr,
        partial_lse_ptr,
        out_ptr,
        stride_pot,
        stride_pos,
        stride_poh,
        stride_plt,
        stride_pls,
        stride_ot,
        stride_oh,
        NUM_SPLITS: tl.constexpr,
        OUT_DIM: tl.constexpr,
    ):
        t_id = tl.program_id(0).to(tl.int64)
        h_id = tl.program_id(1).to(tl.int64)
        d_blk = tl.program_id(2)  # 0..3 (or 0..4 when OUT_DIM==576)

        m_g = float("-inf")
        for s in tl.static_range(0, NUM_SPLITS):
            ls = tl.load(partial_lse_ptr + t_id * stride_plt.to(tl.int64) + s * stride_pls.to(tl.int64) + h_id)
            m_g = tl.maximum(m_g, ls)
        safe_m = tl.where(m_g == float("-inf"), 0.0, m_g)

        d_offs = (d_blk * 128 + tl.arange(0, 128)).to(tl.int64)
        d_mask = d_offs < OUT_DIM
        denom = 0.0
        acc = tl.zeros([128], dtype=tl.float32)
        for s in tl.static_range(0, NUM_SPLITS):
            ls = tl.load(partial_lse_ptr + t_id * stride_plt.to(tl.int64) + s * stride_pls.to(tl.int64) + h_id)
            w = tl.where(ls > float("-inf"), tl.exp(ls - safe_m), 0.0)
            denom += w
            po = tl.load(
                partial_out_ptr
                + t_id * stride_pot.to(tl.int64)
                + s * stride_pos.to(tl.int64)
                + h_id * stride_poh.to(tl.int64)
                + d_offs,
                mask=d_mask,
                other=0.0,
            )
            acc += w * po
        inv_d = tl.where(denom > 0.0, 1.0 / denom, 0.0)
        out_base = out_ptr + t_id * stride_ot.to(tl.int64) + h_id * stride_oh.to(tl.int64)
        tl.store(out_base + d_offs, (acc * inv_d).to(out_ptr.dtype.element_ty), mask=d_mask)


def hy4_sparse_mla_bf16_splitkv_w32(
    q: torch.Tensor,
    kv: torch.Tensor,
    ragged_indices: torch.Tensor,
    ragged_indptr: torch.Tensor,
    attn_sink: Optional[torch.Tensor],
    scale: float,
    output: torch.Tensor,
    *,
    is_decode: bool,
    num_splits_override: Optional[int] = None,
) -> None:
    """Execute zero-copy strided BF16 Sparse MLA (`512 + 64 = 576` + learnable sink)."""
    num_tokens, h_q, head_dim = q.shape
    out_dim = int(output.shape[-1])
    if num_tokens == 0:
        return
    assert head_dim == 576 and out_dim in (512, 576), (
        f"Expected head_dim=576 and out_dim in (512, 576), got q={q.shape}, out={output.shape}"
    )

    num_splits = (
        num_splits_override
        if num_splits_override is not None
        else choose_hy4_rdna4_kv_splits(num_tokens, h_q, is_decode=is_decode)
    )
    kv_2d, num_kv_slots, stride_kv_slot = inspect_bf16_kv_zero_copy(kv, head_dim=576)

    can_triton = (
        _HAS_TRITON
        and q.is_cuda
        and output.stride(-1) == 1
        and os.environ.get("VLLM_HY4_RDNA4_FORCE_REF", "0") != "1"
    )
    if can_triton:
        q_c = q.contiguous()
        idx_c = ragged_indices.to(torch.int32).contiguous()
        ind_c = ragged_indptr.to(torch.int32).contiguous()
        has_sink = attn_sink is not None
        sink_arg = attn_sink[:h_q].contiguous() if has_sink else q_c
        p_out, p_lse = get_hy4_split_kv_workspace(q.device, num_tokens, num_splits, h_q, out_dim)

        _hy4_sparse_mla_bf16_splitkv_stage1_w32_kernel[(num_tokens, num_splits)](
            q_c, kv_2d, idx_c, ind_c, sink_arg, p_out, p_lse, float(scale),
            num_kv_slots, idx_c.numel(),
            q_c.stride(0), q_c.stride(1), stride_kv_slot,
            p_out.stride(0), p_out.stride(1), p_out.stride(2),
            p_lse.stride(0), p_lse.stride(1),
            NUM_SPLITS=num_splits, H_Q=h_q, H_Q_PAD=_next_pow2_min16(h_q),
            OUT_DIM=out_dim, BLOCK_N=32, HAS_SINK=has_sink,
            num_warps=4,
        )
        n_dblks = 4 if out_dim == 512 else 5
        _hy4_sparse_mla_bf16_splitkv_reduce_w32_kernel[(num_tokens, h_q, n_dblks)](
            p_out, p_lse, output,
            p_out.stride(0), p_out.stride(1), p_out.stride(2),
            p_lse.stride(0), p_lse.stride(1),
            output.stride(0), output.stride(1),
            NUM_SPLITS=num_splits, OUT_DIM=out_dim,
            num_warps=2,
        )
        return

    # Exact Split-KV FP32 CPU reference (validates multi-split LSE combination + sink on split 0!)
    for t in range(num_tokens):
        qt = q[t].float()
        s0 = max(int(ragged_indptr[t].item()), 0)
        s1 = min(int(ragged_indptr[t + 1].item()), ragged_indices.numel())
        slots = ragged_indices[s0:s1]
        valid_all = (slots >= 0) & (slots < num_kv_slots)
        safe_slots = slots.clamp(min=0, max=max(num_kv_slots - 1, 0)).to(torch.long)
        kv_all = kv_2d[safe_slots].float() if slots.numel() > 0 else torch.empty((0, 576), device=q.device)
        total_len = slots.numel()
        per_split = max((total_len + num_splits - 1) // num_splits, 1)

        p_outs, p_lses = [], []
        for s_id in range(num_splits):
            lo = min(s_id * per_split, total_len)
            hi = min(lo + per_split, total_len)
            has_sink_s = (attn_sink is not None) and (s_id == 0)
            if lo >= hi and not has_sink_s:
                continue
            kv_s = kv_all[lo:hi]
            val_s = valid_all[lo:hi]
            logits_s = torch.matmul(qt, kv_s.t()) * scale if lo < hi else torch.empty((h_q, 0), device=q.device)
            if lo < hi:
                logits_s = logits_s.masked_fill(~val_s.unsqueeze(0), float("-inf"))
            if has_sink_s:
                sink_col = attn_sink[:h_q].float().unsqueeze(1)
                logits_ext = torch.cat([logits_s, sink_col], dim=-1)
                lse_s = torch.logsumexp(logits_ext, dim=-1)
                probs_s = torch.softmax(logits_ext, dim=-1)[:, :-1]
            else:
                if not val_s.any():
                    continue
                lse_s = torch.logsumexp(logits_s, dim=-1)
                probs_s = torch.softmax(logits_s, dim=-1)
            if lo < hi:
                probs_s = torch.where(val_s.unsqueeze(0), probs_s, torch.zeros_like(probs_s))
                out_s = torch.matmul(probs_s, kv_s[:, :out_dim])
            else:
                out_s = torch.zeros((h_q, out_dim), dtype=torch.float32, device=q.device)
            p_outs.append(out_s)
            p_lses.append(lse_s)

        if not p_outs:
            output[t].zero_()
        else:
            lse_st = torch.stack(p_lses, dim=0)
            out_st = torch.stack(p_outs, dim=0)
            m_g = lse_st.max(dim=0).values
            w = torch.exp(lse_st - m_g.unsqueeze(0))
            denom = w.sum(dim=0).clamp(min=1e-12)
            output[t] = ((w.unsqueeze(-1) * out_st).sum(dim=0) / denom.unsqueeze(-1)).to(output.dtype)
