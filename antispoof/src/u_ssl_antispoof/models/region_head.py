"""50 Hz (20 ms) partial-spoof localization head (FrameTCN) with decoupled ``v_loc`` and ``sg(mean_d(ell))``.

Architecture:
  - Decoupled layer-fusion weights ``weights_v_loc`` over all 25 W2V-BERT hidden states +
    ``Linear(feat_dim, hidden_dim) + LayerNorm``, so localization frame gradients never
    interfere with the utterance-level ``GaussianDiag`` value projection.
  - Concatenates stop-gradient per-frame mean log-precision ``sg(mean_d(ell))`` from
    ``GaussianDiag`` (projected via a lightweight linear layer) to give the boundary detector
    explicit frame-certainty cues without destabilizing ``GaussianDiag`` precision training.
  - Multi-scale masked residual dilated 1D TCN (dilations 1, 2, 4) zeroing padded frames
    before every convolution so right-padding never bleeds into valid frame predictions.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class _MaskedDilatedResBlock(nn.Module):
    """Masked dilated residual 1D TCN block with per-frame LayerNorm (strict padding invariance)."""

    def __init__(
        self,
        channels: int,
        *,
        kernel_size: int = 3,
        dilation: int = 1,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        padding = ((kernel_size - 1) * dilation) // 2
        self.conv1 = nn.Conv1d(
            channels, channels, kernel_size=kernel_size, padding=padding, dilation=dilation
        )
        # Per-frame LayerNorm over channel dim C (never mixes padded frames along time axis T).
        self.norm1 = nn.LayerNorm(channels)
        self.conv2 = nn.Conv1d(
            channels, channels, kernel_size=kernel_size, padding=padding, dilation=dilation
        )
        self.norm2 = nn.LayerNorm(channels)
        self.dropout = nn.Dropout(float(dropout))

    def _frame_norm(self, h: torch.Tensor, norm: nn.LayerNorm) -> torch.Tensor:
        return norm(h.transpose(1, 2)).transpose(1, 2)

    def forward(self, x: torch.Tensor, mask_1d: torch.Tensor) -> torch.Tensor:
        # x: [B, C, T], mask_1d: [B, 1, T] float in {0, 1}
        h = self.conv1(x * mask_1d)
        h = F.gelu(self._frame_norm(h, self.norm1))
        h = self.dropout(h) * mask_1d
        h = self.conv2(h)
        h = F.gelu(self._frame_norm(h, self.norm2))
        h = self.dropout(h)
        return (x + h) * mask_1d


class FrameTCNRegionHead(nn.Module):
    """50 Hz FrameTCN localization head with decoupled ``v_loc`` and ``sg(mean_d(ell))``."""

    def __init__(
        self,
        feat_dim: int = 1024,
        layer_num: int = 25,
        hidden_dim: int = 256,
        dilations: tuple[int, ...] = (1, 2, 4),
        kernel_size: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.feat_dim = int(feat_dim)
        self.layer_num = int(layer_num)
        self.hidden_dim = int(hidden_dim)

        # Decoupled localization layer fusion & projection (independent of GaussianDiag weights_v).
        self.weights_v_loc = nn.Parameter(torch.ones(self.layer_num))
        self.proj_v_loc = nn.Linear(self.feat_dim, self.hidden_dim)
        self.norm_v_loc = nn.LayerNorm(self.hidden_dim)

        # Fusion of v_loc [B, T, H] + detached sg(mean_d(ell)) [B, T, 1] -> [B, T, H].
        self.fuse_in = nn.Linear(self.hidden_dim + 1, self.hidden_dim)
        self.fuse_norm = nn.LayerNorm(self.hidden_dim)

        self.blocks = nn.ModuleList(
            [
                _MaskedDilatedResBlock(
                    self.hidden_dim,
                    kernel_size=int(kernel_size),
                    dilation=int(d),
                    dropout=float(dropout),
                )
                for d in dilations
            ]
        )
        self.out_proj = nn.Conv1d(self.hidden_dim, 1, kernel_size=1)

    def forward(
        self,
        hidden_states: tuple[torch.Tensor, ...] | list[torch.Tensor] | torch.Tensor,
        frame_logprec_mean: torch.Tensor,
        frame_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Predict 50 Hz spoof logits ``[B, T]`` (higher = spoof)."""
        if isinstance(hidden_states, (tuple, list)):
            if len(hidden_states) != self.layer_num:
                raise ValueError(
                    f"Expected {self.layer_num} hidden states, got {len(hidden_states)}"
                )
            w = self.weights_v_loc.softmax(dim=0)
            v_loc = sum(h * w[i] for i, h in enumerate(hidden_states))
        else:
            if hidden_states.ndim != 4 or int(hidden_states.shape[2]) != self.layer_num:
                raise ValueError(f"Expected [B, T, {self.layer_num}, D], got {tuple(hidden_states.shape)}")
            w = self.weights_v_loc.softmax(dim=0)[None, None, :, None]
            v_loc = (hidden_states * w).sum(dim=2)

        v_loc = self.norm_v_loc(self.proj_v_loc(v_loc))  # [B, T, H]
        # Explicit stop-gradient on mean_d(ell) so localization loss never distorts GaussianDiag precision.
        ell_sg = frame_logprec_mean.detach().to(dtype=v_loc.dtype).unsqueeze(-1)  # [B, T, 1]

        x = self.fuse_norm(self.fuse_in(torch.cat([v_loc, ell_sg], dim=-1)))  # [B, T, H]
        mask_1d = frame_mask.to(device=x.device, dtype=x.dtype).unsqueeze(1)  # [B, 1, T]
        x_ct = x.transpose(1, 2) * mask_1d  # [B, H, T]

        for block in self.blocks:
            x_ct = block(x_ct, mask_1d)

        logits = self.out_proj(x_ct).squeeze(1)  # [B, T]
        return logits.float()
