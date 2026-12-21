"""Pluggable anti-spoofing detection heads with margin-free ``inference_logits()``.

Label convention (canonical across ``triad_v1`` and DF-Arena-14):
  - ``0`` = bonafide (human)
  - ``1`` = spoof (synthetic / manipulated)
  - Higher logit / score => higher spoof likelihood.

Supported head types:
  - ``probit_bce`` (default): Exact projected variance ``sigma_z^2 = ((w W_fc)^2)^T var_bn``
    (with diagonal fallback ``(w^2)^T Sigma_diag``) and MacKay probit attenuation
    ``z_eff = mu_z / sqrt(1 + (pi / 8) * sigma_z^2)``.
  - ``oc_softmax``: One-Class Softmax (Zhang et al., ICASSP 2021) with margin-free cosine
    inference logits ``-alpha * cos(x, w_bona)``.
  - ``linear``: WeDefense ``BatchNorm1d -> ReLU -> Linear(D, 2)`` softmax head.
  - ``mse_p2sgrad``: WeDefense cosine ``MSEp2sgrad`` head.
"""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


def _safe_binary_targets(
    labels: torch.Tensor,
    detect_mask: torch.Tensor | None,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(safe_binary_long_labels in {0, 1}, valid_float_mask)`` safe against ``-1`` ignore labels."""
    lbl = labels.to(device=device)
    valid = lbl >= 0
    if detect_mask is not None:
        valid = valid & detect_mask.to(device=device, dtype=torch.bool)
    safe_bin = torch.where(valid, (lbl > 0.5).long(), torch.zeros(lbl.shape, dtype=torch.long, device=device))
    return safe_bin, valid.float()


class BaseDetectionHead(nn.Module):
    """Common interface for all pluggable detection heads."""

    def inference_logits(
        self,
        embed: torch.Tensor,
        embed_var: torch.Tensor | None = None,
        *,
        var_bn: torch.Tensor | None = None,
        pooling_fc_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return margin-free 1D spoof logits ``[B]`` (higher = more likely spoof)."""
        raise NotImplementedError

    def forward(
        self,
        embed: torch.Tensor,
        embed_var: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        detect_mask: torch.Tensor | None = None,
        *,
        var_bn: torch.Tensor | None = None,
        pooling_fc_weight: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        raise NotImplementedError


class ProbitBCEHead(BaseDetectionHead):
    """Uncertainty-aware Probit BCE head with exact projected Gaussian variance.

    Given pre-projection posterior ``u ~ N(mu_bn, diag(var_bn))``, ``e = W_fc u + b_fc``,
    and linear classifier ``z = w^T e + b``:
      - ``mu_z = w^T mu + b``
      - When ``(var_bn, pooling_fc_weight)`` are provided:
        ``w_eff = w @ W_fc`` (or ``(w * keep) @ W_fc`` under dropout),
        ``sigma_z^2 = (w_eff^2)^T var_bn`` (exact full-covariance projection through ``W_fc``).
      - Otherwise (diagonal fallback):
        ``sigma_z^2 = (w^2)^T embed_var``.
      - ``z_eff = mu_z / sqrt(1 + (pi / 8) * sigma_z^2)``
    """

    def __init__(
        self,
        embed_dim: int,
        *,
        pos_weight: float = 1.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.pos_weight_val = float(pos_weight)
        self.dropout_p = float(dropout)
        if not (0.0 <= self.dropout_p < 1.0):
            raise ValueError(f"dropout must be in [0, 1), got {dropout}")
        self.classifier = nn.Linear(self.embed_dim, 1)
        # Plain eval-only caches (not buffers/parameters -> zero state_dict change).
        self._cached_w_eff_sq: torch.Tensor | None = None
        self._cached_w_eff_key: tuple[int, int, int, int, torch.device] | None = None
        self._prepared_w_eff_sq: torch.Tensor | None = None

    @torch.no_grad()
    def prepare_fast_eval_caches(self, pooling_fc_weight: torch.Tensor) -> None:
        """Precompute ``(w @ pooling_fc_weight)^2`` for zero-graph-break compiled eval."""
        w = self.classifier.weight.detach().float()
        w_eff_sq = torch.matmul(w, pooling_fc_weight.detach().float()).square().contiguous()
        self._prepared_w_eff_sq = w_eff_sq
        self._cached_w_eff_sq = None
        self._cached_w_eff_key = None

    def invalidate_eval_cache(self) -> None:
        """Clear cached ``(w @ pooling_fc_weight)^2`` projection vectors."""
        self._cached_w_eff_sq = None
        self._cached_w_eff_key = None
        self._prepared_w_eff_sq = None

    def train(self, mode: bool = True) -> ProbitBCEHead:
        if mode:
            self.invalidate_eval_cache()
        return super().train(mode)

    def _apply(self, fn, recurse: bool = True):
        self.invalidate_eval_cache()
        return super()._apply(fn, recurse=recurse)

    def _get_w_eff_sq(self, w: torch.Tensor, pooling_fc_weight: torch.Tensor) -> torch.Tensor:
        if self._prepared_w_eff_sq is not None:
            return self._prepared_w_eff_sq
        if not self.training and not torch.is_grad_enabled():
            key = (
                self.classifier.weight.data_ptr(),
                self.classifier.weight._version,
                pooling_fc_weight.data_ptr(),
                pooling_fc_weight._version,
                pooling_fc_weight.device,
            )
            if self._cached_w_eff_sq is not None and self._cached_w_eff_key == key:
                return self._cached_w_eff_sq
            w_eff_sq = torch.matmul(w, pooling_fc_weight.float()).square()
            self._cached_w_eff_sq = w_eff_sq
            self._cached_w_eff_key = key
            return w_eff_sq
        return torch.matmul(w, pooling_fc_weight.float()).square()

    def _compute_probit(
        self,
        embed: torch.Tensor,
        embed_var: torch.Tensor | None,
        *,
        var_bn: torch.Tensor | None = None,
        pooling_fc_weight: torch.Tensor | None = None,
        dropout_keep: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        with torch.autocast(device_type=embed.device.type, enabled=False):
            mu_e = embed.float()
            w = self.classifier.weight.float()  # [1, D]
            b = self.classifier.bias.float()    # [1]
            raw_logit = F.linear(mu_e, w, b).squeeze(-1)  # [B]
            if var_bn is not None and pooling_fc_weight is not None:
                v_bn = var_bn.float().clamp_min(0.0)
                if dropout_keep is not None:
                    w_eff = torch.matmul(w * dropout_keep.float(), pooling_fc_weight.float())  # [B, H*D]
                    proj_var = (v_bn * w_eff.square()).sum(dim=1).clamp_min(0.0)  # [B]
                else:
                    w_eff_sq = self._get_w_eff_sq(w, pooling_fc_weight)  # [1, H*D]
                    proj_var = F.linear(v_bn, w_eff_sq).squeeze(-1).clamp_min(0.0)  # [B]
            elif embed_var is not None:
                var_e = embed_var.float().clamp_min(0.0)
                proj_var = F.linear(var_e, w.square()).squeeze(-1).clamp_min(0.0)  # [B]
            else:
                proj_var = torch.zeros_like(raw_logit)
            denom = torch.sqrt(1.0 + (math.pi / 8.0) * proj_var)
            probit_logit = raw_logit / denom
        return probit_logit, raw_logit, proj_var

    def inference_logits(
        self,
        embed: torch.Tensor,
        embed_var: torch.Tensor | None = None,
        *,
        var_bn: torch.Tensor | None = None,
        pooling_fc_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        probit_logit, _, _ = self._compute_probit(
            embed,
            embed_var,
            var_bn=var_bn,
            pooling_fc_weight=pooling_fc_weight,
        )
        return probit_logit

    def forward(
        self,
        embed: torch.Tensor,
        embed_var: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        detect_mask: torch.Tensor | None = None,
        *,
        var_bn: torch.Tensor | None = None,
        pooling_fc_weight: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        keep: torch.Tensor | None = None
        if self.training and self.dropout_p > 0.0:
            keep = (
                (torch.rand_like(embed.float()) >= self.dropout_p).to(dtype=embed.dtype)
                / (1.0 - self.dropout_p)
            )
            h = embed * keep
            v_h = (embed_var.float() * keep.float().square()) if embed_var is not None else None
        else:
            h = embed
            v_h = embed_var
        probit_logit, raw_logit, proj_var = self._compute_probit(
            h,
            v_h,
            var_bn=var_bn,
            pooling_fc_weight=pooling_fc_weight,
            dropout_keep=keep,
        )
        out: dict[str, torch.Tensor] = {
            "logits": probit_logit,
            "raw_logits": raw_logit,
            "projected_var": proj_var,
        }
        if labels is not None:
            safe_y, m = _safe_binary_targets(labels, detect_mask, probit_logit.device)
            pw = (
                probit_logit.new_tensor(self.pos_weight_val)
                if self.pos_weight_val != 1.0
                else None
            )
            per_sample = F.binary_cross_entropy_with_logits(
                probit_logit, safe_y.float(), pos_weight=pw, reduction="none"
            )
            loss = (per_sample * m).sum() / m.sum().clamp_min(1.0)
            out["loss"] = loss
        return out


class OCSoftmaxHead(BaseDetectionHead):
    """One-Class Softmax (Zhang et al., ICASSP 2021) with bonafide prototype and margin-free inference.

    - ``label == 0`` (bonafide): pulls cosine ``s = cos(x, w_bona)`` above ``m_real`` (default 0.9).
    - ``label == 1`` (spoof): pushes cosine ``s = cos(x, w_bona)`` below ``m_fake`` (default 0.2).
    - ``inference_logits`` returns ``-alpha * s`` (margin-free, strictly higher for spoof).
    """

    def __init__(
        self,
        embed_dim: int,
        *,
        alpha: float = 20.0,
        m_real: float = 0.9,
        m_fake: float = 0.2,
    ) -> None:
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.alpha = float(alpha)
        self.m_real = float(m_real)
        self.m_fake = float(m_fake)
        self.center = nn.Parameter(torch.empty(1, self.embed_dim))
        nn.init.kaiming_uniform_(self.center, a=0.25, nonlinearity="leaky_relu")

    def _cosine(self, embed: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=embed.device.type, enabled=False):
            w = F.normalize(self.center.float(), p=2, dim=1)
            x = F.normalize(embed.float(), p=2, dim=1)
            return F.linear(x, w).squeeze(-1).clamp(-1.0, 1.0)

    def inference_logits(
        self,
        embed: torch.Tensor,
        embed_var: torch.Tensor | None = None,
        *,
        var_bn: torch.Tensor | None = None,
        pooling_fc_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del embed_var, var_bn, pooling_fc_weight
        return -self.alpha * self._cosine(embed)

    def forward(
        self,
        embed: torch.Tensor,
        embed_var: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        detect_mask: torch.Tensor | None = None,
        *,
        var_bn: torch.Tensor | None = None,
        pooling_fc_weight: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        del embed_var, var_bn, pooling_fc_weight
        cos = self._cosine(embed)
        logits = -self.alpha * cos
        out: dict[str, torch.Tensor] = {
            "logits": logits,
            "cosine_bona": cos,
        }
        if labels is not None:
            safe_y, m = _safe_binary_targets(labels, detect_mask, cos.device)
            is_bona = safe_y == 0
            # Bona (y=0): log(1 + exp(alpha * (m_real - cos)))
            # Spoof (y=1): log(1 + exp(alpha * (cos - m_fake)))
            margin_arg = torch.where(
                is_bona,
                self.alpha * (self.m_real - cos),
                self.alpha * (cos - self.m_fake),
            )
            per_sample = F.softplus(margin_arg)
            loss = (per_sample * m).sum() / m.sum().clamp_min(1.0)
            out["loss"] = loss
        return out


class LinearDetectionHead(BaseDetectionHead):
    """WeDefense-style ``BatchNorm1d -> ReLU -> Linear(D, 2)`` binary softmax head."""

    def __init__(
        self,
        embed_dim: int,
        *,
        class_weights: tuple[float, float] | None = None,
    ) -> None:
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.trans = nn.Sequential(
            nn.BatchNorm1d(self.embed_dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.embed_dim, 2),
        )
        if class_weights is not None:
            self.register_buffer(
                "class_weights",
                torch.tensor([float(class_weights[0]), float(class_weights[1])], dtype=torch.float32),
                persistent=False,
            )
        else:
            self.class_weights = None

    def _logits_2way(self, embed: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=embed.device.type, enabled=False):
            return self.trans(embed.float())

    def inference_logits(
        self,
        embed: torch.Tensor,
        embed_var: torch.Tensor | None = None,
        *,
        var_bn: torch.Tensor | None = None,
        pooling_fc_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del embed_var, var_bn, pooling_fc_weight
        logits2 = self._logits_2way(embed)
        return logits2[:, 1] - logits2[:, 0]

    def forward(
        self,
        embed: torch.Tensor,
        embed_var: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        detect_mask: torch.Tensor | None = None,
        *,
        var_bn: torch.Tensor | None = None,
        pooling_fc_weight: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        del embed_var, var_bn, pooling_fc_weight
        logits2 = self._logits_2way(embed)
        spoof_logit = logits2[:, 1] - logits2[:, 0]
        out: dict[str, torch.Tensor] = {
            "logits": spoof_logit,
            "logits_2way": logits2,
        }
        if labels is not None:
            safe_y, m = _safe_binary_targets(labels, detect_mask, logits2.device)
            per_sample = F.cross_entropy(logits2, safe_y, weight=self.class_weights, reduction="none")
            loss = (per_sample * m).sum() / m.sum().clamp_min(1.0)
            out["loss"] = loss
        return out


class MSEp2sgradHead(BaseDetectionHead):
    """WeDefense cosine ``MSEp2sgrad`` head (Zhang et al., CVPR 2019)."""

    def __init__(self, embed_dim: int) -> None:
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.weight = nn.Parameter(torch.empty(2, self.embed_dim))
        nn.init.xavier_uniform_(self.weight)

    def _cosine_2way(self, embed: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=embed.device.type, enabled=False):
            return F.linear(
                F.normalize(embed.float(), p=2, dim=1),
                F.normalize(self.weight.float(), p=2, dim=1),
            ).clamp(-1.0, 1.0)

    def inference_logits(
        self,
        embed: torch.Tensor,
        embed_var: torch.Tensor | None = None,
        *,
        var_bn: torch.Tensor | None = None,
        pooling_fc_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del embed_var, var_bn, pooling_fc_weight
        cos = self._cosine_2way(embed)
        normed = torch.clamp((cos + 1.0) * 0.5, 1e-5, 1.0 - 1e-5)
        logits2 = torch.log(normed / (1.0 - normed))
        return logits2[:, 1] - logits2[:, 0]

    def forward(
        self,
        embed: torch.Tensor,
        embed_var: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        detect_mask: torch.Tensor | None = None,
        *,
        var_bn: torch.Tensor | None = None,
        pooling_fc_weight: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        del embed_var, var_bn, pooling_fc_weight
        cos = self._cosine_2way(embed)
        normed = torch.clamp((cos + 1.0) * 0.5, 1e-5, 1.0 - 1e-5)
        logits2 = torch.log(normed / (1.0 - normed))
        spoof_logit = logits2[:, 1] - logits2[:, 0]
        out: dict[str, torch.Tensor] = {
            "logits": spoof_logit,
            "logits_2way": logits2,
            "cosine_2way": cos,
        }
        if labels is not None:
            safe_y, m = _safe_binary_targets(labels, detect_mask, cos.device)
            one_hot = F.one_hot(safe_y, num_classes=2).float()
            per_sample = (cos - one_hot).square().mean(dim=1)
            loss = (per_sample * m).sum() / m.sum().clamp_min(1.0)
            out["loss"] = loss
        return out


def build_detection_head(
    head_type: str,
    embed_dim: int,
    **kwargs: Any,
) -> BaseDetectionHead:
    """Factory for pluggable detection heads."""
    key = str(head_type).strip().lower()
    if key in ("probit_bce", "probit"):
        return ProbitBCEHead(
            embed_dim,
            pos_weight=float(kwargs.get("pos_weight", 1.0)),
            dropout=float(kwargs.get("dropout", 0.0)),
        )
    if key in ("oc_softmax", "ocsoftmax"):
        return OCSoftmaxHead(
            embed_dim,
            alpha=float(kwargs.get("alpha", 20.0)),
            m_real=float(kwargs.get("m_real", 0.9)),
            m_fake=float(kwargs.get("m_fake", 0.2)),
        )
    if key == "linear":
        cw = kwargs.get("class_weights")
        cw_t = (float(cw[0]), float(cw[1])) if cw is not None else None
        return LinearDetectionHead(embed_dim, class_weights=cw_t)
    if key in ("mse_p2sgrad", "msep2sgrad"):
        return MSEp2sgradHead(embed_dim)
    raise ValueError(
        f"Unsupported detection head_type={head_type!r}; "
        "expected one of ('probit_bce', 'oc_softmax', 'linear', 'mse_p2sgrad')"
    )
