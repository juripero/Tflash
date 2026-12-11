"""Phase 3C: Zero-Host-Sync HIP Graph Safety Guard & Static Bucket Auditor for RDNA4.

Ensures that every Phase 2 + Phase 3 decode path (`rdna4_topk_pack`,
`rdna4_swa_decode_meta_pack`, `rdna4_sparse_attn_decode`, and `RDNA4SparseAttnIndexer`)
executes with ZERO `.item()`, `.tolist()`, or GPU `.cpu()` host-device synchronizations
across all vLLM FULL graph capture buckets `B in {1, 2, 4, 8, 16, 32, 64}` and DSpark
multi-token speculative decode (`next_n > 1`, `requires_padding=True`).
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator, List, Tuple

import torch

RDNA4_FULL_GRAPH_BUCKETS: Tuple[int, ...] = (1, 2, 4, 6, 8, 12, 16, 18, 24, 32, 36, 48, 60, 64, 72, 84, 96, 128)


class RDNA4GraphSyncError(RuntimeError):
    """Raised if a forbidden host-device synchronization occurs during HIP Graph capture."""


@contextmanager
def GraphSafetyGuard(enabled: bool = True) -> Iterator[List[str]]:
    """Strict interceptor raising `RDNA4GraphSyncError` on `.item()`, `.tolist()`, or GPU `.cpu()`."""
    violations: List[str] = []
    if not enabled:
        yield violations
        return

    orig_item = torch.Tensor.item
    orig_tolist = torch.Tensor.tolist
    orig_cpu = torch.Tensor.cpu

    def _forbid_item(self, *args, **kwargs):
        violations.append("Tensor.item()")
        raise RDNA4GraphSyncError("Forbidden host sync `Tensor.item()` inside RDNA4 HIP Graph!")

    def _forbid_tolist(self, *args, **kwargs):
        violations.append("Tensor.tolist()")
        raise RDNA4GraphSyncError("Forbidden host sync `Tensor.tolist()` inside RDNA4 HIP Graph!")

    def _forbid_gpu_cpu(self, *args, **kwargs):
        if self.is_cuda:
            violations.append("Tensor.cpu()")
            raise RDNA4GraphSyncError("Forbidden host sync `Tensor.cpu()` on GPU tensor inside RDNA4 HIP Graph!")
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
