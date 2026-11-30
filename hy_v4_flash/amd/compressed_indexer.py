# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Flash coarse-only gated IndexPool with bounded paged FP8 scoring (ROCm + RDNA4)."""

import torch
from torch import nn

from vllm import envs
from vllm.config import CUDAGraphMode
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.platforms import current_platform
from vllm.utils.math_utils import cdiv, next_power_of_2
from vllm.v1.attention.ops.rocm_aiter_mla_sparse import rocm_fp8_paged_mqa_logits

from ..common.indexpool_cache import POOL_PAGE_SIZE, IndexPoolCache, IndexPoolMetadata
from .indexpool_ops import (
    INDEX_DIM,
    expand_groups,
    fwht_quantize,
    gated_pool,
    rope_inverse_frequencies,
    rotate_indexer,
    select_groups,
    write_pool,
)
from .indexpool_prepare import prepare_groups, write_tails
from .rdna4 import is_rdna4_hy4_arch
from .rdna4.hip_ops import (
    try_hy4_fp8_linear_module_hip,
    try_hy4_fwht128_quantize_hip,
    try_hy4_gated_pool_hip,
    try_hy4_indexpool_score_select_expand_hip,
    try_hy4_mono_indexpool_1launch_hip,
)


class FlashCompressedIndexer(nn.Module):
    def __init__(self, vllm_config, config, topk_indices_buffer, prefix):
        super().__init__()
        self._use_rdna4_wave32 = is_rdna4_hy4_arch()
        if current_platform.fp8_dtype() != torch.float8_e4m3fn:
            raise NotImplementedError(
                "Flash IndexPool requires OCP FP8 (gfx950 or RDNA4 gfx1200/gfx1201)"
            )
        self.ratio = config.compressed_indexer_compress_ratio
        self.group_budget = config.compressed_indexer_group_topk - 1
        self.num_heads = config.compressed_indexer_num_attention_heads
        if not 1 <= self.num_heads <= 64:
            raise ValueError("IndexPool requires 1..64 scoring heads")
        self.rope_dim = config.qk_rope_head_dim
        self.rope_parameters = config.rope_parameters
        self.register_buffer(
            "rope_inverse",
            rope_inverse_frequencies(self.rope_dim, self.rope_parameters)
            if self.rope_dim
            else None,
            persistent=False,
        )
        self.eps = config.rms_norm_eps
        self.topk_indices_buffer = topk_indices_buffer
        self.max_model_len = vllm_config.model_config.max_model_len
        self.logits_budget = envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB * 1024 * 1024 // 4
        for name, input_size, output_size in (
            ("query_projection", config.q_lora_rank, self.num_heads * INDEX_DIM),
            ("head_weight_projection", config.hidden_size, self.num_heads),
            ("token_key_projection", config.hidden_size, INDEX_DIM),
        ):
            setattr(
                self,
                name,
                ReplicatedLinear(
                    input_size,
                    output_size,
                    bias=False,
                    quant_config=vllm_config.quant_config,
                    prefix=f"{prefix}.{name}",
                ),
            )
        self.token_key_norm = nn.RMSNorm(INDEX_DIM, eps=self.eps)
        self.key_value_projection = nn.Linear(
            INDEX_DIM, INDEX_DIM, bias=False, dtype=torch.float32
        )
        self.key_gate_projection = nn.Linear(
            INDEX_DIM, INDEX_DIM, bias=False, dtype=torch.float32
        )
        self.key_norm = nn.RMSNorm(INDEX_DIM, eps=self.eps, dtype=torch.float32)
        self.intra_group_ape = nn.Parameter(
            torch.empty(self.ratio, INDEX_DIM, dtype=torch.float32)
        )
        self.k_cache = IndexPoolCache(
            f"{prefix}.k_cache", vllm_config.cache_config, self.ratio
        )
        self.tail_cache = IndexPoolCache(
            f"{prefix}.tail_cache",
            vllm_config.cache_config,
            self.ratio,
            tail=True,
        )

    def forward(self, hidden_states, q_c, positions, rope=None):
        output = self.topk_indices_buffer[: hidden_states.shape[0]]
        output.fill_(-1)
        metadata = get_forward_context().attn_metadata
        if metadata is None:
            return output
        if not isinstance(metadata, dict):
            raise TypeError("IndexPool requires per-layer metadata")
        km = metadata[self.k_cache.prefix]
        tm = metadata[self.tail_cache.prefix]
        if not isinstance(km, IndexPoolMetadata) or not isinstance(
            tm, IndexPoolMetadata
        ):
            raise TypeError("IndexPool cache metadata has an incompatible type")
        tokens = km.num_actual_tokens
        if tokens == 0 or km.seq_lens.numel() == 0:
            return output
        tk_raw = (
            try_hy4_fp8_linear_module_hip(self.token_key_projection, hidden_states)
            if self._use_rdna4_wave32
            else None
        )
        if tk_raw is None:
            tk_raw = self.token_key_projection(hidden_states)[0]
        keys = self.token_key_norm(tk_raw).bfloat16()
        cache, tail = self.k_cache.kv_cache, self.tail_cache.kv_cache
        (
            raw,
            group_positions,
            group_owner,
            groups,
            group_live,
            owner,
            logical,
            upper,
            live,
        ) = prepare_groups(
            keys,
            positions,
            tail,
            tm.block_table,
            km.query_start_loc,
            km.seq_lens,
            tokens,
            self.ratio,
        )
        if raw.shape[0]:
            values = self.key_value_projection(raw.float())
            gates = self.key_gate_projection(raw.float())
            pooled = (
                try_hy4_gated_pool_hip(
                    values, gates, self.intra_group_ape, self.key_norm.weight, self.eps
                )
                if self._use_rdna4_wave32
                else None
            )
            if pooled is None:
                pooled = gated_pool(
                    values, gates, self.intra_group_ape, self.key_norm.weight, self.eps
                ).bfloat16()
            rotated_k = rotate_indexer(
                pooled,
                group_positions,
                self.rope_dim,
                self.rope_parameters,
                self.rope_inverse,
            )
            fwht_k = (
                try_hy4_fwht128_quantize_hip(rotated_k)
                if self._use_rdna4_wave32
                else None
            )
            if fwht_k is not None:
                quant, scales = fwht_k
            else:
                quant, scales = fwht_quantize(rotated_k)
            write_pool(
                cache, km.block_table, group_owner, groups, group_live, quant, scales
            )
        write_tails(
            keys, positions, tail, tm.block_table, km.query_start_loc, km.seq_lens
        )
        q_in = q_c[:tokens]
        q_proj_raw = (
            try_hy4_fp8_linear_module_hip(self.query_projection, q_in)
            if self._use_rdna4_wave32
            else None
        )
        if q_proj_raw is None:
            q_proj_raw = self.query_projection(q_in)[0]
        query = q_proj_raw.reshape(tokens, self.num_heads, INDEX_DIM)
        query = rotate_indexer(
            query,
            positions[..., :tokens],
            self.rope_dim,
            self.rope_parameters,
            self.rope_inverse,
        )
        q_flat_bf16 = query.reshape(-1, INDEX_DIM).bfloat16()
        fwht_q = (
            try_hy4_fwht128_quantize_hip(q_flat_bf16)
            if self._use_rdna4_wave32
            else None
        )
        if fwht_q is not None:
            quant_q, scales_q = fwht_q
        else:
            quant_q, scales_q = fwht_quantize(q_flat_bf16)
        # The Triton/WMMA scorer needs a power-of-two head tile of at least 16.
        heads = max(16, next_power_of_2(self.num_heads))
        quant_q = quant_q.reshape(tokens, self.num_heads, INDEX_DIM)
        h_in = hidden_states[:tokens]
        w_raw = (
            try_hy4_fp8_linear_module_hip(self.head_weight_projection, h_in)
            if self._use_rdna4_wave32
            else None
        )
        if w_raw is None:
            w_raw = self.head_weight_projection(h_in)[0]
        weights = w_raw.float()
        weights = weights * (self.num_heads**-0.5 * INDEX_DIM**-0.5)
        weights = weights * scales_q.reshape(tokens, self.num_heads)
        if heads != self.num_heads:
            quant_q = torch.cat(
                (quant_q, quant_q.new_zeros(tokens, heads - self.num_heads, INDEX_DIM)),
                1,
            )
            weights = torch.cat(
                (weights, weights.new_zeros(tokens, heads - self.num_heads)), 1
            )
        quant_q_4d = quant_q[:, None]
        max_seq_len = (
            self.max_model_len
            if get_forward_context().cudagraph_runtime_mode == CUDAGraphMode.FULL
            else km.max_seq_len
        )
        width = max(
            POOL_PAGE_SIZE,
            cdiv(max_seq_len, self.ratio * POOL_PAGE_SIZE) * POOL_PAGE_SIZE,
        )
        if self.logits_budget < width:
            raise ValueError("IndexPool logits budget cannot hold a single scoring row")
        chunk = max(1, self.logits_budget // width)
        for begin in range(0, tokens, chunk):
            end = min(tokens, begin + chunk)
            bounds = upper[begin:end]
            table = km.block_table[owner[begin:end]].contiguous()
            # Phase 3B (B <= 16): 1-Launch Fused Planar FP8 WMMA + Pass-1 Histogram + Radix Select/Expand!
            if self._use_rdna4_wave32 and (
                try_hy4_mono_indexpool_1launch_hip(
                    quant_q_3d=quant_q[begin:end],
                    cache=cache,
                    weights=weights[begin:end],
                    table=table,
                    bounds=bounds,
                    logical=logical[begin:end],
                    live=live[begin:end],
                    out_slice=output[begin:end],
                    width=width,
                    group_budget=self.group_budget,
                    ratio=self.ratio,
                )
                or try_hy4_indexpool_score_select_expand_hip(
                quant_q_3d=quant_q[begin:end],
                cache=cache,
                weights=weights[begin:end],
                table=table,
                bounds=bounds,
                logical=logical[begin:end],
                live=live[begin:end],
                out_slice=output[begin:end],
                width=width,
                group_budget=self.group_budget,
                ratio=self.ratio,
            )
            ):
                continue
            lengths = bounds.clamp_min(1).int()[:, None].contiguous()
            logits = rocm_fp8_paged_mqa_logits(
                quant_q_4d[begin:end].contiguous(),
                cache.unsqueeze(2),
                weights[begin:end].contiguous(),
                lengths,
                table,
                None,
                width,
                cache_layout="NORMAL",
            )
            recalled = select_groups(logits, bounds, self.group_budget)
            output[begin:end].copy_(
                expand_groups(
                    recalled,
                    logical[begin:end],
                    self.ratio,
                    active=live[begin:end],
                )
            )
        return output
