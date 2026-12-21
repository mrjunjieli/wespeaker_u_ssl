"""Explicit-LR schedulers (no hidden ``scale_ratio``) and resumable ``MarginScheduler``."""
from __future__ import annotations

import math
from typing import Any

import torch


class ExplicitLRScheduler:
    """Step-based learning-rate scheduler with explicit per-group peak & final LRs.

    Unlike upstream WeSpeaker/WeDefense schedulers, there is NO hidden ``scale_ratio``
    multiplier: every parameter group's ``peak_lr`` and ``final_lr`` are specified explicitly
    in config (``frontend_lr``, ``backend_lr``) and logged verbatim.
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        *,
        total_steps: int,
        warmup_steps: int = 0,
        schedule_type: str = "exp",
        final_lr_ratio: float = 0.05,
        warm_from_zero: bool = True,
    ) -> None:
        self.optimizer = optimizer
        self.total_steps = max(1, int(total_steps))
        self.warmup_steps = max(0, int(warmup_steps))
        self.schedule_type = str(schedule_type).strip().lower()
        if self.schedule_type not in ("exp", "cosine", "constant"):
            raise ValueError(f"Unsupported schedule_type={schedule_type!r}; expected 'exp', 'cosine', or 'constant'")
        self.final_lr_ratio = float(final_lr_ratio)
        if not (0.0 < self.final_lr_ratio <= 1.0):
            raise ValueError(f"final_lr_ratio must be in (0, 1], got {final_lr_ratio}")
        self.warm_from_zero = bool(warm_from_zero)

        # Record each group's explicit peak LR and final LR.
        self.peak_lrs: list[float] = [float(g["lr"]) for g in self.optimizer.param_groups]
        self.final_lrs: list[float] = [
            float(g.get("final_lr", float(g["lr"]) * self.final_lr_ratio))
            for g in self.optimizer.param_groups
        ]
        self.current_step = 0
        self._apply_lrs(0)

    def _compute_group_lr(self, step: int, peak_lr: float, final_lr: float) -> float:
        s = max(0, min(int(step), self.total_steps))
        if self.warmup_steps > 0 and s < self.warmup_steps:
            if self.warm_from_zero:
                # Linear ramp from peak_lr / warmup_steps (or 0 at step 0 -> peak_lr at warmup_steps)
                return peak_lr * float(s + 1) / float(self.warmup_steps)
            return peak_lr

        if self.schedule_type == "constant" or peak_lr <= 0.0:
            return peak_lr

        decay_steps = max(1, self.total_steps - self.warmup_steps)
        progress = min(1.0, max(0.0, float(s - self.warmup_steps) / float(decay_steps)))
        if self.schedule_type == "exp":
            ratio = max(final_lr, 1e-12) / max(peak_lr, 1e-12)
            return peak_lr * math.exp(progress * math.log(ratio))
        # cosine
        return final_lr + 0.5 * (peak_lr - final_lr) * (1.0 + math.cos(math.pi * progress))

    def _apply_lrs(self, step: int) -> list[float]:
        lrs: list[float] = []
        for g, pk, fn in zip(self.optimizer.param_groups, self.peak_lrs, self.final_lrs, strict=True):
            lr = self._compute_group_lr(step, pk, fn)
            g["lr"] = lr
            lrs.append(lr)
        return lrs

    def step(self, global_step: int | None = None) -> list[float]:
        if global_step is not None:
            self.current_step = int(global_step)
        else:
            self.current_step += 1
        return self._apply_lrs(self.current_step)

    def get_lrs(self) -> dict[str, float]:
        return {
            str(g.get("name", f"group_{i}")): float(g["lr"])
            for i, g in enumerate(self.optimizer.param_groups)
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "current_step": int(self.current_step),
            "total_steps": int(self.total_steps),
            "warmup_steps": int(self.warmup_steps),
            "schedule_type": self.schedule_type,
            "final_lr_ratio": float(self.final_lr_ratio),
            "warm_from_zero": bool(self.warm_from_zero),
            "peak_lrs": list(self.peak_lrs),
            "final_lrs": list(self.final_lrs),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.current_step = int(state["current_step"])
        if "total_steps" in state:
            self.total_steps = max(1, int(state["total_steps"]))
        if "warmup_steps" in state:
            self.warmup_steps = max(0, int(state["warmup_steps"]))
        if "schedule_type" in state:
            self.schedule_type = str(state["schedule_type"])
        if "final_lr_ratio" in state:
            self.final_lr_ratio = float(state["final_lr_ratio"])
        if "warm_from_zero" in state:
            self.warm_from_zero = bool(state["warm_from_zero"])
        if "peak_lrs" in state and len(state["peak_lrs"]) == len(self.optimizer.param_groups):
            self.peak_lrs = [float(x) for x in state["peak_lrs"]]
        if "final_lrs" in state and len(state["final_lrs"]) == len(self.optimizer.param_groups):
            self.final_lrs = [float(x) for x in state["final_lrs"]]
        self._apply_lrs(self.current_step)


class MarginScheduler:
    """Resumable step-deterministic margin scheduler for ArcMargin source heads.

    Fixes upstream non-resumability: exposes ``state_dict()`` / ``load_state_dict()`` and
    computes margin purely as a deterministic function of ``current_step``.
    """

    def __init__(
        self,
        module: torch.nn.Module | None,
        *,
        increase_start_step: int,
        fix_start_step: int,
        initial_margin: float = 0.0,
        final_margin: float = 0.2,
        update_margin: bool = True,
        increase_type: str = "exp",
    ) -> None:
        self.module = module
        self.increase_start_step = max(0, int(increase_start_step))
        self.fix_start_step = max(self.increase_start_step, int(fix_start_step))
        self.initial_margin = float(initial_margin)
        self.final_margin = float(final_margin)
        self.increase_type = str(increase_type).strip().lower()
        if self.increase_type not in ("exp", "linear"):
            raise ValueError(f"increase_type must be 'exp' or 'linear', got {increase_type!r}")
        self.update_margin = bool(update_margin) and (module is not None) and hasattr(module, "update")
        self.current_step = 0
        self._apply_margin(0)

    def compute_margin(self, step: int) -> float:
        s = int(step)
        if not self.update_margin or s < self.increase_start_step:
            return self.initial_margin
        if s >= self.fix_start_step or self.fix_start_step <= self.increase_start_step:
            return self.final_margin
        progress = float(s - self.increase_start_step) / float(self.fix_start_step - self.increase_start_step)
        if self.increase_type == "exp":
            ratio = 1.0 - math.exp(progress * math.log(1e-3))
        else:
            ratio = progress
        return self.initial_margin + (self.final_margin - self.initial_margin) * ratio

    def _apply_margin(self, step: int) -> float:
        m = self.compute_margin(step)
        if self.module is not None and hasattr(self.module, "update"):
            self.module.update(margin=m)
        return m

    def step(self, global_step: int | None = None) -> float:
        if global_step is not None:
            self.current_step = int(global_step)
        else:
            self.current_step += 1
        return self._apply_margin(self.current_step)

    def get_margin(self) -> float:
        if self.module is not None and hasattr(self.module, "margin"):
            return float(self.module.margin)
        return self.compute_margin(self.current_step)

    def state_dict(self) -> dict[str, Any]:
        return {
            "current_step": int(self.current_step),
            "increase_start_step": int(self.increase_start_step),
            "fix_start_step": int(self.fix_start_step),
            "initial_margin": float(self.initial_margin),
            "final_margin": float(self.final_margin),
            "update_margin": bool(self.update_margin),
            "increase_type": self.increase_type,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.current_step = int(state["current_step"])
        if "increase_start_step" in state:
            self.increase_start_step = max(0, int(state["increase_start_step"]))
        if "fix_start_step" in state:
            self.fix_start_step = max(self.increase_start_step, int(state["fix_start_step"]))
        if "initial_margin" in state:
            self.initial_margin = float(state["initial_margin"])
        if "final_margin" in state:
            self.final_margin = float(state["final_margin"])
        if "increase_type" in state:
            self.increase_type = str(state["increase_type"]).strip().lower()
        if "update_margin" in state:
            self.update_margin = (
                bool(state["update_margin"])
                and (self.module is not None)
                and hasattr(self.module, "update")
            )
        self._apply_margin(self.current_step)
