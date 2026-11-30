# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Flash latent experts with HYV4's routing, shared experts and weight format (ROCm + Full RDNA4 FP8)."""

import torch
from torch import nn

from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.models.hy_v4.nvidia.moe import HYV4FeedForward, HYV4MoEFused
from vllm.models.hy_v4_flash.configs import HYV4FlashConfig

from .rdna4 import is_rdna4_hy4_arch
from .rdna4.hip_ops import (
    try_hy4_fp8_linear_module_hip,
    try_hy4_mono_latent_moe_fp8_decode_hip,
)


class HYV4FlashFeedForward(HYV4FeedForward):
    def __init__(
        self,
        config: HYV4FlashConfig,
        quant_config: QuantizationConfig | None,
        prefix: str,
    ) -> None:
        super().__init__(
            config.hidden_size,
            config.intermediate_size,
            config.hidden_act,
            quant_config=quant_config,
            prefix=prefix,
        )
        self.post_fc2_norm = (
            RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            if config.sandwich_norm
            else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        result = super().forward(x)
        return self.post_fc2_norm(result) if self.post_fc2_norm is not None else result


class HYV4FlashMoE(HYV4MoEFused):
    def __init__(
        self,
        config: HYV4FlashConfig,
        quant_config: QuantizationConfig | None,
        prefix: str,
    ) -> None:
        latent = config.routed_expert_hidden_size
        down: nn.Module | None = None
        up: nn.Module | None = None
        if latent is not None:
            down = ReplicatedLinear(
                config.hidden_size,
                latent,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.routed_expert_down_proj",
            )
            up = ReplicatedLinear(
                latent,
                config.hidden_size,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.routed_expert_up_proj",
            )
        super().__init__(
            config,
            quant_config=quant_config,
            prefix=prefix,
            routed_hidden_size=latent,
            routed_input_transform=down,
            routed_output_transform=up,
        )
        self._use_rdna4_wave32 = is_rdna4_hy4_arch()
        self.routed_expert_down_proj = down
        self.routed_expert_up_proj = up
        self.combine_output_norm = (
            RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            if config.sandwich_norm
            else None
        )

    def _try_rdna4_fp8_latent_moe_decode(
        self, hidden_states: torch.Tensor
    ) -> torch.Tensor | None:
        """Fast RDNA4 FP8 LatentMoE decode path when all required weights & scales are exposed."""
        if (
            not self._use_rdna4_wave32
            or hidden_states.ndim != 2
            or hidden_states.shape[0] <= 0
            or hidden_states.shape[0] > 16
            or self.routed_expert_down_proj is None
            or self.routed_expert_up_proj is None
        ):
            return None

        w13 = getattr(self, "w13_weight", None)
        w2 = getattr(self, "w2_weight", None)
        sc13 = getattr(self, "w13_weight_scale_inv", getattr(self, "w13_weight_scale", None))
        sc2 = getattr(self, "w2_weight_scale_inv", getattr(self, "w2_weight_scale", None))
        gate = getattr(self, "gate", None)
        if (
            not isinstance(w13, torch.Tensor)
            or w13.dtype != torch.float8_e4m3fn
            or not isinstance(w2, torch.Tensor)
            or w2.dtype != torch.float8_e4m3fn
            or not isinstance(sc13, torch.Tensor)
            or not isinstance(sc2, torch.Tensor)
            or gate is None
        ):
            return None

        # 1. Down-project hidden_states -> latent via RDNA4 FP8 Skinny-GEMV / WMMA
        x_lat = try_hy4_fp8_linear_module_hip(self.routed_expert_down_proj, hidden_states)
        if x_lat is None:
            x_lat = self.routed_expert_down_proj(hidden_states)[0]

        # 2. Router logits -> top_k selection (uses HYV4MoEFused's select_experts if available)
        router_logits = gate(hidden_states)[0]
        topk_ids = getattr(self, "_rdna4_last_topk_ids", None)
        topk_weights = getattr(self, "_rdna4_last_topk_weights", None)
        if hasattr(self, "select_experts"):
            topk_weights, topk_ids = self.select_experts(hidden_states, router_logits)
        elif topk_ids is None or topk_weights is None:
            return None

        # 3. Persistent 64-CTA Wave32 FP8 LatentMoE decode kernel
        routed_lat = try_hy4_mono_latent_moe_fp8_decode_hip(
            x_lat, topk_ids, topk_weights, w13, sc13, w2, sc2
        )
        if routed_lat is None:
            return None

        # 4. Up-project latent -> hidden_size via RDNA4 FP8 Skinny-GEMV / WMMA
        routed_out = try_hy4_fp8_linear_module_hip(self.routed_expert_up_proj, routed_lat)
        if routed_out is None:
            routed_out = self.routed_expert_up_proj(routed_lat)[0]

        # 5. Add shared experts if present
        shared = getattr(self, "shared_experts", None)
        if shared is not None:
            routed_out = routed_out + shared(hidden_states)
        return routed_out

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        result = self._try_rdna4_fp8_latent_moe_decode(hidden_states)
        if result is None:
            result = super().forward(hidden_states)
        return (
            self.combine_output_norm(result)
            if self.combine_output_norm is not None
            else result
        )
