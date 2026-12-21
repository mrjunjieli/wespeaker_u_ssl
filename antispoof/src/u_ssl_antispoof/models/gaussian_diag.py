"""Anti-spoofing adapter wrapping the shared :class:`wespeaker.models.gaussian_diag.GaussianDiag`.

All mathematical upgrades (frame masking, SyncBN-consistent batch-var variance propagation,
pre-projection ``var_bn`` exposure, ``logprec_l2`` regularization, and ``forward_from_kv``)
live directly in ``wespeaker/models/gaussian_diag.py`` as the single source of truth.
This thin wrapper simply defaults ``forward(..., return_output=True)`` for anti-spoofing
heads while keeping ``wespeaker.models.gaussian_diag.GaussianDiag`` 100% backward compatible
with upstream speaker-recognition callers.
"""
from __future__ import annotations

from pathlib import Path
import sys

import torch

try:
    from wespeaker.models.gaussian_diag import (
        GaussianDiag as _UpstreamGaussianDiag,
        GaussianDiagOutput,
        _batch_var_matching_bn,
    )
except ImportError:  # pragma: no cover - fallback when PYTHONPATH only contains antispoof/src
    _repo_root = str(Path(__file__).resolve().parents[4])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)
    from wespeaker.models.gaussian_diag import (
        GaussianDiag as _UpstreamGaussianDiag,
        GaussianDiagOutput,
        _batch_var_matching_bn,
    )


class GaussianDiag(_UpstreamGaussianDiag):
    """Anti-spoofing view of :class:`wespeaker.models.gaussian_diag.GaussianDiag` returning ``GaussianDiagOutput``."""

    def forward(
        self,
        x: torch.Tensor | tuple[torch.Tensor, ...] | list[torch.Tensor],
        frame_mask: torch.Tensor | None = None,
        *,
        return_output: bool = True,
    ) -> GaussianDiagOutput | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return super().forward(x, frame_mask=frame_mask, return_output=return_output)


__all__ = ["GaussianDiag", "GaussianDiagOutput", "_batch_var_matching_bn"]
