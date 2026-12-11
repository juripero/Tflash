"""Native AMD RDNA4 (gfx1200/gfx1201) Phase 2A + 2B package for vLLM v0.34 DeepSeek-V4.1."""

from __future__ import annotations

import os
from typing import Optional, Tuple

RDNA4_SUPPORTED_ARCHS: Tuple[str, ...] = ("gfx1200", "gfx1201")
RDNA4_EXCLUDED_ARCHS: Tuple[str, ...] = ("gfx1250",)


def normalize_gcn_arch(gcn_arch_name: Optional[str]) -> str:
    if not gcn_arch_name:
        return ""
    return gcn_arch_name.strip().lower().split(":", 1)[0]


def detect_rocm_gcn_arch() -> str:
    override = os.environ.get("VLLM_ROCM_ARCH_OVERRIDE", "")
    if override:
        return normalize_gcn_arch(override)
    try:
        import torch

        if torch.cuda.is_available() and getattr(torch.version, "hip", None) is not None:
            props = torch.cuda.get_device_properties(0)
            return normalize_gcn_arch(getattr(props, "gcnArchName", ""))
    except Exception:
        pass
    return ""


def is_rdna4_dsv41_arch(gcn_arch_name: Optional[str] = None) -> bool:
    """Return True strictly for consumer/workstation RDNA4 GPUs (gfx1200/gfx1201).

    Explicitly excludes gfx1250 (CDNA-class in vLLM), gfx942, and gfx950.
    """
    if os.environ.get("VLLM_DSV41_DISABLE_RDNA4_BACKEND", "0") == "1":
        return False
    arch = normalize_gcn_arch(gcn_arch_name) if gcn_arch_name is not None else detect_rocm_gcn_arch()
    if not arch or arch in RDNA4_EXCLUDED_ARCHS:
        return False
    return arch in RDNA4_SUPPORTED_ARCHS


__all__ = [
    "RDNA4_SUPPORTED_ARCHS",
    "RDNA4_EXCLUDED_ARCHS",
    "normalize_gcn_arch",
    "detect_rocm_gcn_arch",
    "is_rdna4_dsv41_arch",
]
