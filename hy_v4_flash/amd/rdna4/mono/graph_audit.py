"""Zero-Host-Sync HIP Graph Safety Guard for HYV4 Flash on AMD RDNA4."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator, List, Tuple

import torch

HY4_FULL_GRAPH_BUCKETS: Tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64)


class HY4GraphSyncError(RuntimeError):
    """Raised when a forbidden host sync occurs inside HIP Graph capture."""


@contextmanager
def GraphSafetyGuard(enabled: bool = True) -> Iterator[List[str]]:
    violations: List[str] = []
    if not enabled:
        yield violations
        return

    orig_item = torch.Tensor.item
    orig_tolist = torch.Tensor.tolist
    orig_cpu = torch.Tensor.cpu

    def _forbid_item(self, *args, **kwargs):
        violations.append("Tensor.item()")
        raise HY4GraphSyncError("Forbidden host sync `Tensor.item()` inside HYV4 Flash RDNA4 HIP Graph!")

    def _forbid_tolist(self, *args, **kwargs):
        violations.append("Tensor.tolist()")
        raise HY4GraphSyncError("Forbidden host sync `Tensor.tolist()` inside HYV4 Flash RDNA4 HIP Graph!")

    def _forbid_gpu_cpu(self, *args, **kwargs):
        if self.is_cuda:
            violations.append("Tensor.cpu()")
            raise HY4GraphSyncError("Forbidden host sync `Tensor.cpu()` on GPU tensor inside HIP Graph!")
        return orig_cpu(self, *args, **kwargs)

    torch.Tensor.item = _forbid_item  # type: ignore[method-assign]
    torch.Tensor.tolist = _forbid_tolist  # type: ignore[method-assign]
    torch.Tensor.cpu = _forbid_gpu_cpu  # type: ignore[method-assign]
    try:
        yield violations
    finally:
        torch.Tensor.item = orig_item  # type: ignore[method-assign]
        torch.Tensor.tolist = orig_tolist  # type: ignore[method-assign]
        torch.Tensor.cpu = orig_cpu  # type: ignore[method-assign]
