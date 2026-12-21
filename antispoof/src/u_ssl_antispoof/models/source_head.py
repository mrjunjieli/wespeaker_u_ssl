"""238-class Source Attribution Head (ArcMargin InterTopK Subcenter Uncertainty).

Implements all required adaptations and bugfixes over upstream ``wespeaker_u_ssl``:
  1. **Zero ``print()`` statements** inside ``forward()``.
  2. **Training-only Logit Adjustment** (Menon et al., ICLR 2021; ``tau_la = 1.0``) for long-tail
     238-generator balance; strictly disabled in ``inference_logits()``.
  3. **Bonafide repulsion loss**: pushes bonafide embeddings away from all 238 spoof generator
     prototypes (``relu(max_c cos - bona_repulsion_margin)^2``).
  4. **Safe spoof-weighted conditioning**: optional frame-level spoof pooling helper using
     ``clamp(-15.0, 15.0)`` on logits and ``log(clamp_min(..., 1e-6))`` so all-bonafide or
     extreme logits can never produce NaN/-inf.
  5. **Fixed-sign monotonic variance-decreasing open-set confidence factor** ``alpha_conf``:
     ``alpha_conf(u) = 1 / sqrt(1 + beta * u)`` (strictly decreasing in uncertainty ``u >= 0``),
     paired with positive-shifted ``open_set_score = 0.5 * (max_cos + 1.0) * alpha_conf`` so
     increasing variance ALWAYS lowers open-set confidence even when ``max_cos < 0``.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def safe_spoof_weighted_pool(
    frame_feats: torch.Tensor,
    frame_spoof_logits: torch.Tensor,
    frame_mask: torch.Tensor,
    *,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Safely pool frame features weighted by spoof probability (NaN/inf-proof).

    Uses ``clamp(-15.0, 15.0)`` on logits and ``log(clamp_min(p, 1e-6))`` so even all-bonafide
    or masked inputs remain strictly finite with clean gradients.
    """
    with torch.autocast(device_type=frame_feats.device.type, enabled=False):
        x = frame_feats.float()
        logits = frame_spoof_logits.float().clamp(-15.0, 15.0) / max(float(temperature), 1e-3)
        probs = torch.sigmoid(logits).clamp_min(1e-6)
        log_w = torch.log(probs)
        mask_b = frame_mask.to(device=x.device, dtype=torch.bool)
        log_w_masked = log_w.masked_fill(~mask_b, float("-inf"))
        # Guard against all-masked row by falling back to uniform over index 0.
        any_valid = mask_b.any(dim=1, keepdim=True)
        safe_log_w = torch.where(any_valid, log_w_masked, torch.zeros_like(log_w))
        lse = torch.logsumexp(safe_log_w, dim=1, keepdim=True)
        weights = torch.where(
            mask_b,
            torch.exp(log_w - lse),
            torch.zeros_like(log_w),
        )
        return torch.einsum("bt,btd->bd", weights, x)


class ArcMarginInterTopKSubcenterUncertaintyHead(nn.Module):
    """238-class source attribution head with InterTopK, Subcenter, Uncertainty, LA, and Bonafide Repulsion."""

    def __init__(
        self,
        in_features: int,
        num_classes: int,
        *,
        scale: float = 32.0,
        margin: float = 0.2,
        easy_margin: bool = False,
        subcenters: int = 3,
        mp: float = 0.06,
        k_top: int = 5,
        do_lm: bool = False,
        use_uncertainty_scale: bool = True,
        tau_la: float = 1.0,
        bona_repulsion_margin: float = 0.2,
        open_set_var_beta: float = 1.0,
        class_counts: torch.Tensor | list[int] | None = None,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(num_classes)
        self.scale = float(scale)
        self.easy_margin = bool(easy_margin)
        self.K = max(1, int(subcenters))
        self.do_lm = bool(do_lm)
        self.use_uncertainty_scale = bool(use_uncertainty_scale)
        self.tau_la = float(tau_la)
        self.bona_repulsion_margin = float(bona_repulsion_margin)
        self.open_set_var_beta = float(open_set_var_beta)
        if self.open_set_var_beta <= 0.0:
            raise ValueError(f"open_set_var_beta must be positive, got {open_set_var_beta}")

        if self.do_lm:
            self.mp = 0.0
            self.k_top = 0
        else:
            self.mp = float(mp)
            self.k_top = min(int(k_top), max(0, self.out_features - 1))

        self.weight = nn.Parameter(torch.empty(self.K * self.out_features, self.in_features))
        nn.init.xavier_uniform_(self.weight)

        # Register class log-prior for training-only Logit Adjustment (uniform until set_class_counts).
        log_prior = torch.full((self.out_features,), -math.log(max(1, self.out_features)), dtype=torch.float32)
        self.register_buffer("log_prior", log_prior, persistent=True)
        if class_counts is not None:
            self.set_class_counts(class_counts)

        self.margin = 0.0
        self.cos_m = 1.0
        self.sin_m = 0.0
        self.th = -1.0
        self.mm = 0.0
        self.mmm = 0.0
        self.cos_mp = 1.0
        self.sin_mp = 0.0
        self.update(margin=float(margin))
        self._last_uncertainty_mult: torch.Tensor | None = None

    def get_last_uncertainty_stats(self) -> dict[str, float]:
        """Lazily read detached uncertainty multiplier stats without forcing host sync in forward()."""
        if self._last_uncertainty_mult is None:
            return {}
        t = self._last_uncertainty_mult
        return {
            "mult_mean": float(t.mean().item()),
            "mult_min": float(t.min().item()),
            "mult_max": float(t.max().item()),
        }

    def set_class_counts(self, counts: torch.Tensor | list[int]) -> None:
        c = torch.as_tensor(counts, dtype=torch.float64, device=self.log_prior.device).reshape(-1)
        if int(c.numel()) != self.out_features:
            raise ValueError(f"class_counts length {int(c.numel())} != num_classes {self.out_features}")
        # Laplace smoothing (+1) guarantees finite log-priors even if a class has 0 count in a subset.
        probs = (c.clamp_min(0.0) + 1.0)
        probs = probs / probs.sum()
        self.log_prior.copy_(torch.log(probs).to(dtype=torch.float32))

    def update(self, margin: float = 0.2) -> None:
        m = float(margin)
        self.margin = m
        self.cos_m = math.cos(m)
        self.sin_m = math.sin(m)
        self.th = math.cos(math.pi - m)
        self.mm = math.sin(math.pi - m) * m
        self.mmm = 1.0 + math.cos(math.pi - m)
        eff_mp = self.mp * (m / 0.2) if m > 0.001 else 0.0
        self.cos_mp = math.cos(eff_mp)
        self.sin_mp = math.sin(eff_mp)

    def _cosine(self, embed: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=embed.device.type, enabled=False):
            cos_all = F.linear(
                F.normalize(embed.float(), p=2, dim=1),
                F.normalize(self.weight.float(), p=2, dim=1),
            )
            cos = cos_all.reshape(-1, self.out_features, self.K).max(dim=2).values
            return cos.clamp(-1.0 + 1e-7, 1.0 - 1e-7)

    def open_set_confidence(
        self,
        embed: torch.Tensor,
        embed_var: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute fixed-sign monotonic variance-decreasing open-set confidence factor and score.

        - Scalar uncertainty ``u = mean_d(embed_var) >= 0``
        - Confidence factor ``alpha_conf = 1 / sqrt(1 + beta * u)`` in ``(0, 1]`` (strictly decreasing in ``u``)
        - Open-set score ``0.5 * (max_cos + 1.0) * alpha_conf`` in ``[0, 1]`` (strictly increasing in
          ``max_cos`` and strictly decreasing in ``u`` for ALL ``max_cos in [-1, 1]``).
        """
        with torch.autocast(device_type=embed.device.type, enabled=False):
            cos = self._cosine(embed)
            max_cos, pred_class = cos.max(dim=1)
            if embed_var is not None:
                u = embed_var.float().clamp_min(0.0).mean(dim=1)
            else:
                u = torch.zeros_like(max_cos)
            alpha_conf = torch.rsqrt(1.0 + self.open_set_var_beta * u)
            pos_cos = 0.5 * (max_cos + 1.0)  # strictly in [0, 1]
            open_set_score = pos_cos * alpha_conf
        return {
            "cosine": cos,
            "max_cosine": max_cos,
            "pred_class": pred_class,
            "uncertainty": u,
            "alpha_conf": alpha_conf,
            "open_set_score": open_set_score,
        }

    def inference_logits(
        self,
        embed: torch.Tensor,
        embed_var: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Margin-free and LA-free scaled cosine logits ``[B, C]``."""
        del embed_var
        return self._cosine(embed) * self.scale

    def bonafide_repulsion_loss(
        self,
        embed: torch.Tensor,
        bonafide_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Push bonafide embeddings below ``bona_repulsion_margin`` from all spoof prototypes."""
        with torch.autocast(device_type=embed.device.type, enabled=False):
            cos = self._cosine(embed)
            max_cos = cos.max(dim=1).values
            penalty = F.relu(max_cos - self.bona_repulsion_margin).square()
            m = bonafide_mask.to(device=embed.device, dtype=torch.float32)
            return (penalty * m).sum() / m.sum().clamp_min(1.0)

    def forward(
        self,
        embed: torch.Tensor,
        embed_var: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        source_mask: torch.Tensor | None = None,
        bonafide_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        with torch.autocast(device_type=embed.device.type, enabled=False):
            x = embed.float()
            cosine = self._cosine(x)
            raw_logits = cosine * self.scale
            out: dict[str, torch.Tensor] = {
                "logits": raw_logits,
                "cosine": cosine,
            }

            if labels is None or not self.training:
                return out

            bsz = int(x.shape[0])
            mask_b = (
                source_mask.to(device=x.device, dtype=torch.bool)
                if source_mask is not None
                else (labels >= 0)
            )
            safe_labels = torch.where(
                mask_b,
                labels.to(device=x.device, dtype=torch.long).clamp(0, self.out_features - 1),
                torch.zeros((bsz,), dtype=torch.long, device=x.device),
            )

            sine = torch.sqrt((1.0 - cosine.square()).clamp_min(1e-7))
            phi = cosine * self.cos_m - sine * self.sin_m
            phi_mp = cosine * self.cos_mp + sine * self.sin_mp
            if self.easy_margin:
                phi = torch.where(cosine > 0.0, phi, cosine)
            else:
                phi = torch.where(cosine > self.th, phi, cosine - self.mmm)

            one_hot = cosine.new_zeros(cosine.size())
            one_hot.scatter_(1, safe_labels.view(-1, 1), 1.0)

            if self.k_top > 0:
                _, top_k_index = torch.topk(cosine - 2.0 * one_hot, self.k_top, dim=1)
                top_k_one_hot = cosine.new_zeros(cosine.size()).scatter_(1, top_k_index, 1.0)
                margin_cos = (
                    (one_hot * phi)
                    + (top_k_one_hot * phi_mp)
                    + ((1.0 - one_hot - top_k_one_hot) * cosine)
                )
            else:
                margin_cos = (one_hot * phi) + ((1.0 - one_hot) * cosine)

            if self.use_uncertainty_scale and embed_var is not None:
                cov = embed_var.float().clamp_min(0.0)
                with torch.no_grad():
                    target_cos = cosine.gather(1, safe_labels.view(-1, 1))
                    max_non_target = cosine.masked_fill(one_hot.bool(), float("-inf")).max(
                        dim=1, keepdim=True
                    ).values
                    cosine_gap = target_cos - max_non_target
                    intra = torch.exp(cosine.max(dim=1, keepdim=True).values)

                eps = 1e-6
                gap_offset = -cosine_gap + 0.7
                cov_denom = (cov + gap_offset + eps).clamp_min(eps)
                x_sq = x.square()
                numerator = x_sq.sum(dim=1, keepdim=True).clamp_min(eps)
                denominator = (x_sq * cov_denom).sum(dim=1, keepdim=True).clamp_min(eps)
                uncertainty_scale = torch.sqrt(numerator / denominator)
                uncertainty_mult = (uncertainty_scale * torch.exp(cosine_gap * intra)).clamp(0.2, 6.0)
                margin_cos = margin_cos * uncertainty_mult
                self._last_uncertainty_mult = uncertainty_mult.detach()

            train_logits = margin_cos * self.scale
            if self.tau_la != 0.0:
                train_logits = train_logits + self.tau_la * self.log_prior.unsqueeze(0)

            per_sample_ce = F.cross_entropy(train_logits, safe_labels, reduction="none")
            m_f = mask_b.float()
            ce_loss = (per_sample_ce * m_f).sum() / m_f.sum().clamp_min(1.0)
            out["train_logits"] = train_logits
            out["ce_loss"] = ce_loss

            if bonafide_mask is not None:
                rep_loss = self.bonafide_repulsion_loss(x, bonafide_mask)
            else:
                rep_loss = x.new_tensor(0.0)
            out["bona_repulsion_loss"] = rep_loss
        return out
