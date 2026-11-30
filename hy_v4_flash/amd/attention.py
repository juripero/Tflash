# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-layer MLA projections with Flash's SWA/IndexPool selection (ROCm + Full RDNA4 FP8 Pipeline)."""

from copy import deepcopy

import torch
from torch import nn

from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.kernels.triton.fused_sigmoid_gate_mul import fused_sigmoid_gate_mul
from vllm.model_executor.layers.attention import MLAAttention
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.model_loader.weight_utils import make_attention_sink
from vllm.models.hy_v4.amd.attention import HYV4MLAAttention
from vllm.models.hy_v4_flash.configs import SLIDING_ATTENTION

from .compressed_indexer import FlashCompressedIndexer
from .rdna4 import is_rdna4_hy4_arch
from .rdna4.hip_ops import (
    try_hy4_fp8_linear_module_hip,
    try_hy4_rmsnorm_fp8_quant128_hip,
    try_hy4_sigmoid_gate_mul_fp8_quant128_hip,
)
from .rdna4.mla_hook import install_rdna4_hy4_sparse_mla_hook
from .swa import FlashSparseBackend, FlashSWABackend, FlashWindowIndexer


class HYV4FlashAttention(HYV4MLAAttention):
    q_a_layernorm: RMSNorm
    q_b_proj: ColumnParallelLinear
    kv_a_proj_with_mqa: ReplicatedLinear
    linear_gate: ColumnParallelLinear

    def __init__(self, vllm_config, config, layer_idx, topk_indices_buffer, prefix):
        nn.Module.__init__(self)
        self.is_window_layer = config.layer_types[layer_idx] == SLIDING_ATTENTION
        self.config = deepcopy(config)
        self.config.rope_parameters = config.rope_for_layer(layer_idx)
        self.hidden_size = config.hidden_size
        self.layer_idx = self.layer_id = layer_idx
        self.prefix = prefix
        self.q_lora_rank = config.q_lora_rank
        self.kv_lora_rank = config.kv_lora_rank
        self.max_position_embeddings = vllm_config.model_config.max_model_len
        self.num_heads = (
            config.swa_num_attention_heads
            if self.is_window_layer
            else config.num_attention_heads
        )
        self.num_local_heads = self.num_heads // get_tensor_model_parallel_world_size()
        self.qk_nope_head_dim = (
            config.swa_qk_nope_head_dim
            if self.is_window_layer
            else config.qk_nope_head_dim
        )
        self.qk_rope_head_dim = (
            config.swa_qk_rope_head_dim
            if self.is_window_layer
            else config.qk_rope_head_dim
        )
        self.v_head_dim = (
            config.swa_v_head_dim if self.is_window_layer else config.v_head_dim
        )
        self.qk_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        self.scaling = self.qk_head_dim**-0.5
        self.is_sparse = self.create_indexer = True
        self.skip_topk = self.external_topk = False
        self.topk_snapshot = None
        self.gated_mla = config.gated_mla
        self.learnable_sink = config.learnable_sink
        from vllm.platforms.rocm import on_gfx950

        self._use_rdna4_wave32 = is_rdna4_hy4_arch()
        if not (on_gfx950() or self._use_rdna4_wave32):
            raise NotImplementedError(
                "Flash sparse MLA on ROCm requires gfx950 or RDNA4 (gfx1200/gfx1201)"
            )
        if self._use_rdna4_wave32:
            install_rdna4_hy4_sparse_mla_hook()
        # Upstream ROCm fp8_ds_mla sparse path cannot apply learnable sinks,
        # but our native RDNA4 FP8 MLA kernels fold learnable sinks directly!
        allowed_kv_dtypes = (
            ("auto", "bfloat16", "fp8", "fp8_e4m3", "fp8_ds_mla")
            if self._use_rdna4_wave32
            else ("auto", "bfloat16")
        )
        if vllm_config.cache_config.cache_dtype not in allowed_kv_dtypes:
            raise ValueError(
                f"HYV4 Flash on ROCm does not support cache_dtype={vllm_config.cache_config.cache_dtype}; "
                f"supported: {allowed_kv_dtypes}"
            )
        if self.kv_lora_rank != 512 or self.qk_rope_head_dim != 64:
            raise ValueError("Flash sparse MLA requires latent512 + rotary64 KV")
        if (
            not config.learnable_sink
            or not config.gated_mla
            or config.gating_type != "elementwise"
        ):
            raise ValueError("Flash requires learnable sinks and elementwise gated MLA")
        if any(
            getattr(config, name, None) is not None
            for name in ("gate_lora_rank", "o_lora_rank")
        ):
            raise ValueError("Flash requires direct gate/output projections")
        if (
            getattr(config, "gate_groups", 1) != 1
            or getattr(config, "o_groups", 1) != 1
            or getattr(config, "full_nope", False)
            or not getattr(config, "qk_norm", True)
        ):
            raise ValueError("Flash requires normalized ungrouped RoPE MLA")
        quant = vllm_config.quant_config
        self.fused_qkv_a_proj = None
        self.q_a_proj = ReplicatedLinear(
            config.hidden_size,
            self.q_lora_rank,
            bias=False,
            quant_config=quant,
            prefix=f"{prefix}.q_a_proj",
        )
        self.kv_a_proj_with_mqa = ReplicatedLinear(
            config.hidden_size,
            self.kv_lora_rank + self.qk_rope_head_dim,
            bias=False,
            quant_config=quant,
            prefix=f"{prefix}.kv_a_proj_with_mqa",
        )
        self.q_a_layernorm = RMSNorm(self.q_lora_rank, config.rms_norm_eps)
        self.kv_a_layernorm = RMSNorm(self.kv_lora_rank, config.rms_norm_eps)
        self.q_b_proj = ColumnParallelLinear(
            self.q_lora_rank,
            self.num_heads * self.qk_head_dim,
            bias=False,
            quant_config=quant,
            prefix=f"{prefix}.q_b_proj",
        )
        self.kv_b_proj = ColumnParallelLinear(
            self.kv_lora_rank,
            self.num_heads * (self.qk_nope_head_dim + self.v_head_dim),
            bias=False,
            quant_config=quant,
            prefix=f"{prefix}.kv_b_proj",
        )
        self.linear_gate = ColumnParallelLinear(
            config.hidden_size,
            self.num_heads * self.v_head_dim,
            bias=False,
            quant_config=quant,
            prefix=f"{prefix}.linear_gate",
        )
        self.o_proj = RowParallelLinear(
            self.num_heads * self.v_head_dim,
            config.hidden_size,
            bias=False,
            quant_config=quant,
            prefix=f"{prefix}.o_proj",
        )
        self.rotary_emb = get_rope(
            self.qk_rope_head_dim,
            max_position=self.max_position_embeddings,
            rope_parameters=self.config.rope_parameters,
            is_neox_style=False,
        )
        self.indexer_rope_emb = self.rotary_emb
        self.indexer = (
            FlashWindowIndexer(
                config.sliding_window, topk_indices_buffer, f"{prefix}.attn"
            )
            if self.is_window_layer
            else FlashCompressedIndexer(
                vllm_config, self.config, topk_indices_buffer, f"{prefix}.indexer"
            )
        )
        self.learnable_sink_param = make_attention_sink(
            self.num_local_heads, torch.float32
        )
        self._force_sparse_mqa()
        self.mla_attn = MLAAttention(
            num_heads=self.num_local_heads,
            scale=self.scaling,
            qk_nope_head_dim=self.qk_nope_head_dim,
            qk_rope_head_dim=self.qk_rope_head_dim,
            v_head_dim=self.v_head_dim,
            q_lora_rank=self.q_lora_rank,
            kv_lora_rank=self.kv_lora_rank,
            cache_config=vllm_config.cache_config,
            quant_config=quant,
            prefix=f"{prefix}.attn",
            kv_b_proj=self.kv_b_proj,
            use_sparse=True,
            indexer=self.indexer,
            topk_indices_buffer=self.indexer.topk_indices_buffer,
            attn_backend=FlashSWABackend
            if self.is_window_layer
            else FlashSparseBackend,
            sliding_window=config.sliding_window if self.is_window_layer else None,
            sinks=self.learnable_sink_param,
        )
        self.post_proj_norm = (
            RMSNorm(config.hidden_size, config.rms_norm_eps)
            if config.sandwich_norm
            and (self.is_window_layer or not config.dsa_skip_attn_post_norm)
            else None
        )

    def _rdna4_linear(
        self,
        linear_module: nn.Module,
        x: torch.Tensor,
        x_scales: torch.Tensor | None = None,
        apply_tp_all_reduce: bool = False,
    ) -> torch.Tensor:
        if self._use_rdna4_wave32:
            rdna4_out = try_hy4_fp8_linear_module_hip(
                linear_module,
                x,
                x_scales=x_scales,
                apply_tp_all_reduce=apply_tp_all_reduce,
            )
            if rdna4_out is not None:
                return rdna4_out
        return linear_module(x)[0]

    def forward(self, positions, hidden_states, llama_4_scaling=None):
        # 1. q_a_proj -> fused (RMSNorm + per-1x128 FP8 quant) -> pre-quantized FP8 q_b_proj!
        q_a_raw = self._rdna4_linear(self.q_a_proj, hidden_states)
        q_c = None
        q_raw = None
        if self._use_rdna4_wave32:
            fused_q = try_hy4_rmsnorm_fp8_quant128_hip(
                q_a_raw, self.q_a_layernorm.weight.data, self.q_a_layernorm.variance_epsilon
            )
            if fused_q is not None:
                q_c_fp8, q_c_scales = fused_q
                q_raw = try_hy4_fp8_linear_module_hip(
                    self.q_b_proj, q_c_fp8, x_scales=q_c_scales
                )
        if q_raw is None:
            q_c = self.q_a_layernorm(q_a_raw)
            q_raw = self._rdna4_linear(self.q_b_proj, q_c)
        elif not self.is_window_layer:
            # IndexPool `query_projection` expects normalized q_c (and can also run FP8 linear!)
            q_c = self.q_a_layernorm(q_a_raw)

        q = q_raw.reshape(-1, self.num_local_heads, self.qk_head_dim)

        # 2. kv_a_proj_with_mqa -> kv_a_layernorm
        kv = self._rdna4_linear(self.kv_a_proj_with_mqa, hidden_states)
        kv_c, k_pe = kv.split((self.kv_lora_rank, self.qk_rope_head_dim), -1)
        kv_c = self.kv_a_layernorm(kv_c)

        if positions.ndim == 2:
            q_pe, k_pe = self.rotary_emb(
                positions,
                q[..., self.qk_nope_head_dim :].reshape(q.shape[0], -1),
                k_pe,
            )
            q[..., self.qk_nope_head_dim :] = q_pe.reshape(
                -1, self.num_local_heads, self.qk_rope_head_dim
            )
            k_pe = k_pe.reshape(-1, 1, self.qk_rope_head_dim)
        else:
            k_pe = k_pe.unsqueeze(1)
            q[..., self.qk_nope_head_dim :], k_pe = self.rotary_emb(
                positions,
                q[..., self.qk_nope_head_dim :],
                k_pe,
            )
        if llama_4_scaling is not None:
            q *= llama_4_scaling

        out = torch.empty(
            (hidden_states.shape[0], self.num_local_heads * self.v_head_dim),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        self._indexer_and_attn(hidden_states, q_c, positions, q, kv_c, k_pe, out)

        # 3. linear_gate -> fused (SigmoidGateMul + per-1x128 FP8 quant) -> pre-quantized FP8 o_proj!
        gate = self._rdna4_linear(self.linear_gate, hidden_states)
        proj_out = None
        if self._use_rdna4_wave32:
            fused_gate = try_hy4_sigmoid_gate_mul_fp8_quant128_hip(out, gate)
            if fused_gate is not None:
                out_fp8, out_scales = fused_gate
                proj_out = try_hy4_fp8_linear_module_hip(
                    self.o_proj,
                    out_fp8,
                    x_scales=out_scales,
                    apply_tp_all_reduce=True,
                )
        if proj_out is None:
            gated = fused_sigmoid_gate_mul(out, gate)
            proj_out = self._rdna4_linear(
                self.o_proj, gated, apply_tp_all_reduce=True
            )

        return (
            self.post_proj_norm(proj_out)
            if self.post_proj_norm is not None
            else proj_out
        )
