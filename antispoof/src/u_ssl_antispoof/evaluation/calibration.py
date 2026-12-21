"""Prior-weighted L-BFGS score calibration with sign-alignment constraint (``a >= 0``)."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize

ArrayLike = np.ndarray | Sequence[float]


def cllr_from_loglr(loglr: ArrayLike, labels: Sequence[int] | np.ndarray) -> float:
    """Cost of log-likelihood ratios (Cllr) at balanced 0.5/0.5 prior (pos=1 spoof, neg=0 bonafide)."""
    values = np.asarray(loglr, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64) == 1
    spoof = values[y]
    bona = values[~y]
    if spoof.size == 0 or bona.size == 0:
        return float("nan")
    c_spoof = np.mean(np.logaddexp(0.0, -spoof) / math.log(2.0))
    c_bona = np.mean(np.logaddexp(0.0, bona) / math.log(2.0))
    return float(0.5 * (c_spoof + c_bona))


@dataclass(frozen=True)
class ScoreCalibrator:
    """Sign-aligned affine score-to-logLR calibrator ``llr = scale * score + shift`` (``scale >= 0``)."""

    scale: float
    shift: float
    prior: float = 0.5
    system: str = "u_ssl_antispoof"

    def __post_init__(self) -> None:
        if float(self.scale) < 0.0:
            raise ValueError(f"Sign-aligned calibrator requires scale >= 0, got {self.scale}")

    def transform(self, scores: ArrayLike) -> np.ndarray:
        x = np.asarray(scores, dtype=np.float64)
        return float(self.scale) * x + float(self.shift)

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "prior_weighted_lbfgs_calibrator",
            "system": self.system,
            "scale": float(self.scale),
            "shift": float(self.shift),
            "prior": float(self.prior),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ScoreCalibrator:
        return cls(
            scale=float(data["scale"]),
            shift=float(data["shift"]),
            prior=float(data.get("prior", 0.5)),
            system=str(data.get("system", "u_ssl_antispoof")),
        )

    def save_json(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return p

    @classmethod
    def load_json(cls, path: str | Path) -> ScoreCalibrator:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def fit_prior_weighted_calibrator(
    scores: ArrayLike,
    labels: Sequence[int] | np.ndarray,
    *,
    prior: float = 0.5,
    l2_reg: float = 1e-6,
    system: str = "u_ssl_antispoof",
) -> ScoreCalibrator:
    """Fit sign-aligned (``scale >= 0``) prior-weighted logistic calibration via L-BFGS-B.

    Optimizes the exact prior-weighted log-loss (minimizing Cllr at ``prior = 0.5``) even when
    the dev set has severe class imbalance (e.g. 12% bonafide / 88% spoof in ``triad_v1``).
    Enforces ``scale >= 0.0`` via L-BFGS-B box bounds so the calibrator preserves EER sign
    alignment and never inverts score ordering.
    """
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    if s.shape[0] != y.shape[0]:
        raise ValueError(f"scores length {s.shape[0]} != labels length {y.shape[0]}")
    if not (0.0 < float(prior) < 1.0):
        raise ValueError(f"prior must be in (0, 1), got {prior}")

    pos = y == 1
    neg = y == 0
    n_pos = int(np.sum(pos))
    n_neg = int(np.sum(neg))
    if n_pos == 0 or n_neg == 0:
        raise ValueError("Calibration requires both bonafide (0) and spoof (1) samples")

    # Clean finite scores.
    s = np.nan_to_num(s, nan=0.0, posinf=50.0, neginf=-50.0)

    # Prior weights: total positive weight = prior, total negative weight = 1 - prior.
    # Logit offset for prior pi: log(pi / (1 - pi)) is added during logistic fit so the
    # learned affine map a*s + b directly represents log-likelihood ratio log P(x|spoof)/P(x|bona).
    pi = float(prior)
    w = np.where(pos, pi / float(n_pos), (1.0 - pi) / float(n_neg))
    prior_logit = math.log(pi / (1.0 - pi))
    y_f = pos.astype(np.float64)
    reg = float(l2_reg)

    # Standardize s internally for well-conditioned L-BFGS-B convergence.
    s_mean = float(np.mean(s))
    s_std = max(float(np.std(s)), 1e-6)
    s_norm = (s - s_mean) / s_std

    def _loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        a_n, b_n = float(params[0]), float(params[1])
        z = a_n * s_norm + b_n + prior_logit
        # Numerically stable weighted BCE: log(1 + exp(z)) - y * z
        loss = float(np.sum(w * (np.logaddexp(0.0, z) - y_f * z))) + 0.5 * reg * (a_n * a_n + b_n * b_n)
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))
        diff = w * (p - y_f)
        ga = float(np.sum(diff * s_norm)) + reg * a_n
        gb = float(np.sum(diff)) + reg * b_n
        return loss, np.array([ga, gb], dtype=np.float64)

    res = minimize(
        _loss_and_grad,
        x0=np.array([1.0, 0.0], dtype=np.float64),
        method="L-BFGS-B",
        jac=True,
        bounds=[(0.0, None), (None, None)],
        options={"maxiter": 500, "ftol": 1e-12, "gtol": 1e-9},
    )
    a_norm = max(0.0, float(res.x[0]))
    b_norm = float(res.x[1])
    # Convert back to raw score coordinates: a_norm * (s - s_mean)/s_std + b_norm
    scale = a_norm / s_std
    shift = b_norm - scale * s_mean
    return ScoreCalibrator(scale=scale, shift=shift, prior=pi, system=system)
