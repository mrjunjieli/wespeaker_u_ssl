"""Training loop, losses, explicit-LR & resumable Margin schedulers, and checkpointing."""
from __future__ import annotations

from u_ssl_antispoof.training.checkpoint import (
    average_checkpoints,
    load_checkpoint,
    save_checkpoint_atomic,
    unwrap_model,
)
from u_ssl_antispoof.training.losses import compute_triad_loss, masked_region_bce_dice_loss
from u_ssl_antispoof.training.schedulers import ExplicitLRScheduler, MarginScheduler
from u_ssl_antispoof.training.trainer import (
    build_model_from_config,
    build_optimizer_explicit_lr,
    evaluate_dev_subset,
    run_training,
)

__all__ = [
    "ExplicitLRScheduler",
    "MarginScheduler",
    "average_checkpoints",
    "build_model_from_config",
    "build_optimizer_explicit_lr",
    "compute_triad_loss",
    "evaluate_dev_subset",
    "load_checkpoint",
    "masked_region_bce_dice_loss",
    "run_training",
    "save_checkpoint_atomic",
    "unwrap_model",
]
