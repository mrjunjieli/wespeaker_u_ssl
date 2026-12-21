"""Multi-task anti-spoofing loss combining Detection, Log-Precision L2, 50 Hz Region, and 238-class Source."""
from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F


def masked_region_bce_dice_loss(
    frame_logits: torch.Tensor,
    frame_targets: torch.Tensor,
    frame_mask: torch.Tensor,
    region_mask: torch.Tensor,
    *,
    dice_weight: float = 0.25,
) -> torch.Tensor:
    """Masked 50 Hz frame BCE + soft Dice loss over rows with ``region_mask == True``."""
    with torch.autocast(device_type=frame_logits.device.type, enabled=False):
        logits = frame_logits.float()
        targets = frame_targets.float().to(device=logits.device)
        t_len = min(int(logits.shape[1]), int(targets.shape[1]), int(frame_mask.shape[1]))
        logits = logits[:, :t_len]
        targets = targets[:, :t_len]
        valid = frame_mask[:, :t_len].to(device=logits.device, dtype=torch.bool) & region_mask.to(
            device=logits.device, dtype=torch.bool
        ).unsqueeze(1)
        valid_f = valid.float()
        denom = valid_f.sum().clamp_min(1.0)

        bce_elem = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        bce = (bce_elem * valid_f).sum() / denom

        if float(dice_weight) > 0.0:
            probs = torch.sigmoid(logits) * valid_f
            t_v = targets * valid_f
            inter = (probs * t_v).sum()
            union = probs.sum() + t_v.sum()
            # Only apply dice when there are valid frames in the batch.
            has_valid = (valid_f.sum() > 0.0).float()
            dice = (1.0 - (2.0 * inter + 1.0) / (union + 1.0)) * has_valid
            return bce + float(dice_weight) * dice
        return bce


def materialize_loss_metrics(raw_metrics: dict[str, float | torch.Tensor]) -> dict[str, float]:
    """Convert detached scalar GPU loss tensors into Python floats in a single host transfer."""
    tensor_keys: list[str] = []
    tensor_vals: list[torch.Tensor] = []
    out: dict[str, float] = {}
    for k, v in raw_metrics.items():
        if torch.is_tensor(v):
            tensor_keys.append(k)
            tensor_vals.append(v.detach().float().reshape(()))
        else:
            out[k] = float(v)
    if tensor_vals:
        host_vals = torch.stack(tensor_vals).cpu().tolist()
        for k, fv in zip(tensor_keys, host_vals, strict=True):
            out[k] = float(fv)
    return out


def compute_triad_loss(
    outputs: dict[str, Any],
    batch: dict[str, torch.Tensor],
    *,
    det_weight: float = 1.0,
    lambda_prec: float = 1e-3,
    region_weight: float = 0.5,
    region_dice_weight: float = 0.25,
    source_weight: float = 0.5,
    bona_repulsion_weight: float = 0.2,
    sync_metrics: bool = True,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Compute weighted multi-task total loss and scalar metric dict.

    Set ``sync_metrics=False`` in GPU training loops to keep detached 0-d tensors on device
    (zero per-microbatch ``.item()`` stalls) and materialize in one batched transfer via
    :func:`materialize_loss_metrics` only on logging / check steps.
    """
    det_loss: torch.Tensor = outputs["det_out"]["loss"]
    logprec_l2: torch.Tensor = outputs["logprec_l2"]
    total = float(det_weight) * det_loss + float(lambda_prec) * logprec_l2

    raw_metrics: dict[str, torch.Tensor] = {
        "loss_det": det_loss.detach(),
        "logprec_l2": logprec_l2.detach(),
    }

    if "frame_logits" in outputs and float(region_weight) > 0.0:
        reg_loss = masked_region_bce_dice_loss(
            outputs["frame_logits"],
            batch["frame_targets"],
            outputs["frame_mask"],
            batch["region_mask"],
            dice_weight=region_dice_weight,
        )
        total = total + float(region_weight) * reg_loss
        raw_metrics["loss_region"] = reg_loss.detach()

    if "source_out" in outputs and float(source_weight) > 0.0:
        src_out = outputs["source_out"]
        if "ce_loss" in src_out:
            src_ce = src_out["ce_loss"]
            total = total + float(source_weight) * src_ce
            raw_metrics["loss_source"] = src_ce.detach()
        if "bona_repulsion_loss" in src_out and float(bona_repulsion_weight) > 0.0:
            rep = src_out["bona_repulsion_loss"]
            total = total + float(bona_repulsion_weight) * rep
            raw_metrics["loss_bona_rep"] = rep.detach()

    raw_metrics["loss_total"] = total.detach()
    if sync_metrics:
        return total, materialize_loss_metrics(raw_metrics)
    return total, raw_metrics
