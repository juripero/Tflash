"""Zero-copy 64-bit 3D/2D strided Wave32 Split-KV FP8 MLA (`512 FP8 NoPE + 64 BF16 RoPE` + Learnable Sinks).

Unlocks FP8 KV storage on HYV4 Flash for AMD RDNA4 (`gfx1200`/`gfx1201`) with learnable attention sinks:
  - Layout 0 (`648 B/slot`, E8M0 per-64): 512 FP8 NoPE + 128 B BF16 RoPE + 8 E8M0 scales
  - Layout 1 (`656 B/slot`, FP32 per-128): 512 FP8 NoPE + 16 B 4xFP32 scales + 128 B BF16 RoPE
  - Zero-copy 3D/2D strided reads (NEVER calls `.reshape()`/`.contiguous()`/`.view()` on >4 GB KV slabs!)
  - Casts Triton `tl.dot` operands to `tl.bfloat16` (native gfx1201 BF16 WMMA fallback when HIP ext is off).
"""

from __future__ import annotations

import os
from typing import Optional, Tuple

import torch

from .hy4_sparse_mla_bf16_w32 import (
    _next_pow2_min16,
    choose_hy4_rdna4_kv_splits,
    get_hy4_split_kv_workspace,
)

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    _HAS_TRITON = False

HY4_FP8_KV_LAYOUT_E8M0_648 = 0
HY4_FP8_KV_LAYOUT_FP32_656 = 1


def inspect_fp8_kv_zero_copy(kv: torch.Tensor) -> Tuple[torch.Tensor, int, int, int, int, int]:
    """Zero-copy inspector for HYV4 Flash packed uint8 FP8 KV caches (648B E8M0 or 656B FP32).

    Returns:
      `(kv_view, kv_layout, num_blocks, block_size, stride_blk, stride_tok)`
    """
    c = kv
    if c.ndim == 4 and c.shape[2] == 1:
        c = c.squeeze(2)
    elif c.ndim == 3 and c.shape[1] == 1:
        c = c.squeeze(1)

    if c.ndim == 3:
        num_blocks, block_size, row_bytes = int(c.shape[0]), int(c.shape[1]), int(c.shape[2])
        stride_blk, stride_tok = int(c.stride(0)), int(c.stride(1))
    elif c.ndim == 2:
        num_blocks, block_size, row_bytes = int(c.shape[0]), 1, int(c.shape[1])
        stride_blk, stride_tok = int(c.stride(0)), 0
    else:
        raise ValueError(f"Unsupported FP8 KV rank {c.ndim}: shape={tuple(kv.shape)}")

    assert c.dtype == torch.uint8, f"Expected uint8 packed FP8 KV cache, got {c.dtype}"
    assert c.stride(-1) == 1, f"Expected contiguous last dim in FP8 KV cache, got strides={c.stride()}"

    if row_bytes == 648:
        layout = HY4_FP8_KV_LAYOUT_E8M0_648
    elif row_bytes >= 656:
        layout = HY4_FP8_KV_LAYOUT_FP32_656
    else:
        raise ValueError(
            f"Unsupported HYV4 FP8 KV row_bytes={row_bytes}; expected 648 (E8M0 per-64) or 656 (FP32 per-128)"
        )
    return c, layout, num_blocks, block_size, stride_blk, stride_tok


def decode_e8m0_torch(enc_u8: torch.Tensor) -> torch.Tensor:
    bits = enc_u8.to(torch.int32) << 23
    bits = torch.where(enc_u8 == 0, torch.full_like(bits, 1 << 22), bits)
    return bits.view(torch.float32)


if _HAS_TRITON:

    @triton.jit
    def _decode_e8m0_w32(enc):
        bits = enc.to(tl.uint32) << 23
        bits = tl.where(enc == 0, 1 << 22, bits)
        return bits.to(tl.float32, bitcast=True)

    @triton.jit
    def _hy4_fp8_kv_row_ptrs(kv_ptr, safe_slots_i64, block_size_i64, stride_blk_i64, stride_tok_i64):
        blk_id = safe_slots_i64 // block_size_i64
        blk_off = safe_slots_i64 % block_size_i64
        return kv_ptr + blk_id * stride_blk_i64 + blk_off * stride_tok_i64

    @triton.jit
    def _load_hy4_fp8_nope128(
        tok_ptrs, valid, CHUNK: tl.constexpr, BLOCK_N: tl.constexpr, KV_LAYOUT: tl.constexpr
    ):
        offs = (CHUNK * 128 + tl.arange(0, 128)).to(tl.int64)
        x_u8 = tl.load(tok_ptrs[:, None] + offs[None, :], mask=valid[:, None], other=0)
        x_f32 = x_u8.to(tl.float8e4nv, bitcast=True).to(tl.float32)
        if KV_LAYOUT == 0:  # 648B E8M0 per-64 at byte 640
            sc_offs = (640 + CHUNK * 2 + tl.arange(0, 2)).to(tl.int64)
            enc = tl.load(tok_ptrs[:, None] + sc_offs[None, :], mask=valid[:, None], other=127)
            sc = _decode_e8m0_w32(enc)
            sc = tl.reshape(tl.broadcast_to(sc[:, :, None], (BLOCK_N, 2, 64)), (BLOCK_N, 128))
            val = (x_f32 * sc).to(tl.bfloat16)
        else:               # 656B FP32 per-128 at byte 512 + CHUNK * 4
            sc_ptrs = (tok_ptrs + 512 + CHUNK * 4).to(tl.pointer_type(tl.float32))
            sc = tl.load(sc_ptrs, mask=valid, other=0.0)
            val = (x_f32 * sc[:, None]).to(tl.bfloat16)
        return tl.where(valid[:, None], val, tl.zeros((BLOCK_N, 128), dtype=tl.bfloat16))

    @triton.jit
    def _hy4_sparse_mla_fp8_splitkv_stage1_w32_kernel(
        q_ptr, kv_u8_ptr, indices_ptr, indptr_ptr, sink_ptr,
        partial_out_ptr, partial_lse_ptr,
        sm_scale, num_kv_slots, kv_block_size, kv_stride_blk, kv_stride_tok, indices_len,
        stride_qt, stride_qh, stride_pot, stride_pos, stride_poh, stride_plt, stride_pls,
        NUM_SPLITS: tl.constexpr, H_Q: tl.constexpr, H_Q_PAD: tl.constexpr,
        OUT_DIM: tl.constexpr, BLOCK_N: tl.constexpr, HAS_SINK: tl.constexpr, KV_LAYOUT: tl.constexpr,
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
            bs_i64 = kv_block_size.to(tl.int64)
            sblk_i64 = kv_stride_blk.to(tl.int64)
            stok_i64 = kv_stride_tok.to(tl.int64)
            ROPE_OFF: tl.constexpr = 512 if KV_LAYOUT == 0 else 528

            for pos in range(r_start, r_end, BLOCK_N):
                offs = pos + tl.arange(0, BLOCK_N)
                in_rng = (offs >= r_start) & (offs < r_end)
                slots = tl.load(indices_ptr + offs.to(tl.int64), mask=in_rng, other=-1).to(tl.int64)
                valid = in_rng & (slots >= 0) & (slots < num_kv_i64)
                safe = tl.where(valid, slots, 0)

                tok_ptrs = _hy4_fp8_kv_row_ptrs(kv_u8_ptr, safe, bs_i64, sblk_i64, stok_i64)
                k0 = _load_hy4_fp8_nope128(tok_ptrs, valid, 0, BLOCK_N, KV_LAYOUT)
                k1 = _load_hy4_fp8_nope128(tok_ptrs, valid, 1, BLOCK_N, KV_LAYOUT)
                k2 = _load_hy4_fp8_nope128(tok_ptrs, valid, 2, BLOCK_N, KV_LAYOUT)
                k3 = _load_hy4_fp8_nope128(tok_ptrs, valid, 3, BLOCK_N, KV_LAYOUT)
                rope_ptrs = (tok_ptrs + ROPE_OFF).to(tl.pointer_type(tl.bfloat16))
                kr = tl.load(rope_ptrs[:, None] + offs64[None, :], mask=valid[:, None], other=0.0).to(tl.bfloat16)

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


def _dequant_hy4_fp8_rows_ref(kv: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
    c, layout, nblk, bs, _, _ = inspect_fp8_kv_zero_copy(kv)
    total_slots = nblk * bs
    valid = (slots >= 0) & (slots < total_slots)
    safe = slots.clamp(min=0, max=max(total_slots - 1, 0)).to(torch.long)
    rows = c[safe // bs, safe % bs] if c.ndim == 3 else c[safe]
    nope_fp8 = rows[:, :512].contiguous().view(torch.float8_e4m3fn).float()
    if layout == HY4_FP8_KV_LAYOUT_E8M0_648:
        sc = decode_e8m0_torch(rows[:, 640:648])  # [N, 8]
        nope_f = (nope_fp8.view(-1, 8, 64) * sc.unsqueeze(-1)).view(-1, 512)
        rope_f = rows[:, 512:640].contiguous().view(torch.bfloat16).float()
    else:
        sc = rows[:, 512:528].contiguous().view(torch.float32)  # [N, 4]
        nope_f = (nope_fp8.view(-1, 4, 128) * sc.unsqueeze(-1)).view(-1, 512)
        rope_f = rows[:, 528:656].contiguous().view(torch.bfloat16).float()
    out = torch.cat([nope_f, rope_f], dim=-1)
    return torch.where(valid.unsqueeze(-1), out, torch.zeros_like(out))


def hy4_sparse_mla_fp8_splitkv_w32(
    q: torch.Tensor,
    kv_u8: torch.Tensor,
    ragged_indices: torch.Tensor,
    ragged_indptr: torch.Tensor,
    attn_sink: Optional[torch.Tensor],
    scale: float,
    output: torch.Tensor,
    *,
    is_decode: bool,
    num_splits_override: Optional[int] = None,
) -> None:
    """Zero-copy 64-bit strided Split-KV FP8 MLA WITH learnable attention sinks (648B or 656B)."""
    num_tokens, h_q, head_dim = q.shape
    out_dim = int(output.shape[-1])
    if num_tokens == 0:
        return
    assert head_dim == 576 and out_dim in (512, 576)

    num_splits = (
        num_splits_override
        if num_splits_override is not None
        else choose_hy4_rdna4_kv_splits(num_tokens, h_q, is_decode=is_decode)
    )
    kv_view, layout, nblk, bs, sblk, stok = inspect_fp8_kv_zero_copy(kv_u8)

    can_triton = (
        _HAS_TRITON
        and q.is_cuda
        and output.stride(-1) == 1
        and os.environ.get("VLLM_HY4_RDNA4_FORCE_REF", "0") != "1"
    )
    if can_triton:
        from .hy4_sparse_mla_bf16_w32 import _hy4_sparse_mla_bf16_splitkv_reduce_w32_kernel

        q_c = q.contiguous()
        idx_c = ragged_indices.to(torch.int32).contiguous()
        ind_c = ragged_indptr.to(torch.int32).contiguous()
        has_sink = attn_sink is not None
        sink_arg = attn_sink[:h_q].contiguous() if has_sink else q_c
        p_out, p_lse = get_hy4_split_kv_workspace(q.device, num_tokens, num_splits, h_q, out_dim)

        _hy4_sparse_mla_fp8_splitkv_stage1_w32_kernel[(num_tokens, num_splits)](
            q_c, kv_view, idx_c, ind_c, sink_arg, p_out, p_lse, float(scale),
            nblk * bs, bs, sblk, stok, idx_c.numel(),
            q_c.stride(0), q_c.stride(1),
            p_out.stride(0), p_out.stride(1), p_out.stride(2),
            p_lse.stride(0), p_lse.stride(1),
            NUM_SPLITS=num_splits, H_Q=h_q, H_Q_PAD=_next_pow2_min16(h_q),
            OUT_DIM=out_dim, BLOCK_N=32, HAS_SINK=has_sink, KV_LAYOUT=layout,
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

    # Exact Split-KV FP32 CPU reference
    total_kv = nblk * bs
    for t in range(num_tokens):
        qt = q[t].float()
        s0 = max(int(ragged_indptr[t].item()), 0)
        s1 = min(int(ragged_indptr[t + 1].item()), ragged_indices.numel())
        slots = ragged_indices[s0:s1]
        valid_all = (slots >= 0) & (slots < total_kv)
        kv_all = _dequant_hy4_fp8_rows_ref(kv_u8, slots) if slots.numel() > 0 else torch.empty((0, 576), device=q.device)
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
