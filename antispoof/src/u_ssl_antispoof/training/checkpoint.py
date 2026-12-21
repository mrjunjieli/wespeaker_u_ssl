"""Atomic checkpoint saving, exact resume loading, and WeDefense-style checkpoint averaging."""
from __future__ import annotations

from collections.abc import Sequence
import os
from pathlib import Path
from typing import Any
import uuid

import torch


def unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    return model.module if hasattr(model, "module") else model


def save_checkpoint_atomic(
    path: str | Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    lr_scheduler: Any | None = None,
    margin_scheduler: Any | None = None,
    epoch: int = 0,
    global_step: int = 0,
    config: dict[str, Any] | None = None,
    method_vocab: Sequence[str] | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Atomically write a checkpoint via temp file + POSIX rename."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    raw_model = unwrap_model(model)
    payload: dict[str, Any] = {
        "model": {k: v.detach().cpu() for k, v in raw_model.state_dict().items()},
        "epoch": int(epoch),
        "global_step": int(global_step),
        "config": config or {},
    }
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    if lr_scheduler is not None and hasattr(lr_scheduler, "state_dict"):
        payload["lr_scheduler"] = lr_scheduler.state_dict()
    if margin_scheduler is not None and hasattr(margin_scheduler, "state_dict"):
        payload["margin_scheduler"] = margin_scheduler.state_dict()
    if method_vocab is not None:
        payload["method_vocab"] = list(method_vocab)
    if extra is not None:
        payload["extra"] = dict(extra)

    tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")
    try:
        torch.save(payload, tmp)
        os.replace(tmp, dst)
    except BaseException:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise
    return dst


def load_checkpoint(
    path: str | Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    lr_scheduler: Any | None = None,
    margin_scheduler: Any | None = None,
    strict: bool = True,
    weights_only_init: bool = False,
) -> dict[str, Any]:
    """Load checkpoint for either exact resume or stage-to-stage weight initialization."""
    ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
    state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    raw_model = unwrap_model(model)
    load_res = raw_model.load_state_dict(state_dict, strict=strict)

    if not weights_only_init and isinstance(ckpt, dict):
        if optimizer is not None and "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        if lr_scheduler is not None and "lr_scheduler" in ckpt and hasattr(lr_scheduler, "load_state_dict"):
            lr_scheduler.load_state_dict(ckpt["lr_scheduler"])
        if (
            margin_scheduler is not None
            and "margin_scheduler" in ckpt
            and hasattr(margin_scheduler, "load_state_dict")
        ):
            margin_scheduler.load_state_dict(ckpt["margin_scheduler"])

    return {
        "epoch": int(ckpt.get("epoch", 0)) if isinstance(ckpt, dict) and not weights_only_init else 0,
        "global_step": int(ckpt.get("global_step", 0)) if isinstance(ckpt, dict) and not weights_only_init else 0,
        "missing_keys": list(load_res.missing_keys),
        "unexpected_keys": list(load_res.unexpected_keys),
        "config": ckpt.get("config", {}) if isinstance(ckpt, dict) else {},
        "method_vocab": ckpt.get("method_vocab") if isinstance(ckpt, dict) else None,
    }


def average_checkpoints(
    ckpt_paths: Sequence[str | Path],
    dst_path: str | Path,
) -> Path:
    """Average floating-point model weights across checkpoints (preserving integer buffers from latest)."""
    paths = [Path(p) for p in ckpt_paths]
    if not paths:
        raise ValueError("average_checkpoints requires at least one checkpoint path")

    avg_state: dict[str, torch.Tensor] | None = None
    last_ckpt: dict[str, Any] = {}
    n = len(paths)

    for p in paths:
        ckpt = torch.load(str(p), map_location="cpu", weights_only=False)
        sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        if avg_state is None:
            avg_state = {}
            for k, v in sd.items():
                if v.is_floating_point():
                    avg_state[k] = v.double()
                else:
                    avg_state[k] = v.clone()
        else:
            for k, v in sd.items():
                if v.is_floating_point():
                    avg_state[k] = avg_state[k] + v.double()
                else:
                    avg_state[k] = v.clone()
        last_ckpt = ckpt if isinstance(ckpt, dict) else {}

    assert avg_state is not None
    final_sd: dict[str, torch.Tensor] = {}
    ref_sd = last_ckpt["model"] if "model" in last_ckpt else avg_state
    for k, v in avg_state.items():
        if v.is_floating_point():
            final_sd[k] = (v / float(n)).to(dtype=ref_sd[k].dtype)
        else:
            final_sd[k] = v

    dst = Path(dst_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": final_sd,
        "epoch": int(last_ckpt.get("epoch", 0)),
        "global_step": int(last_ckpt.get("global_step", 0)),
        "config": last_ckpt.get("config", {}),
        "method_vocab": last_ckpt.get("method_vocab"),
        "averaged_from": [str(p) for p in paths],
    }
    tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")
    try:
        torch.save(payload, tmp)
        os.replace(tmp, dst)
    except BaseException:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise
    return dst
