"""BF16 DDP Trainer (no FP16 GradScaler) for Stage 1 / Stage 2 / Stage 3 training."""
from __future__ import annotations

import json
import math
from pathlib import Path
import random
import re
import time
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from u_ssl_antispoof.data.augment import MusanRirAugmenter, apply_gpu_batch_splice
from u_ssl_antispoof.data.columnar_index import DEFAULT_TRIAD_CACHE_ROOT, ColumnarTriadIndex
from u_ssl_antispoof.data.dataset import TriadTrainDataset, collate_audio_batch
from u_ssl_antispoof.data.pcm_store import (
    DEFAULT_COLD_PCM_ROOT,
    DEFAULT_HOT_PCM_ROOT,
    DEFAULT_STORE_REGISTRY,
)
from u_ssl_antispoof.data.sampler import BalancedBucketBatchSampler
from u_ssl_antispoof.evaluation.metrics import detection_metrics
from u_ssl_antispoof.models.antispoof_model import USSLAntiSpoofModel, build_model_from_config
from u_ssl_antispoof.training.checkpoint import (
    average_checkpoints,
    load_checkpoint,
    save_checkpoint_atomic,
    unwrap_model,
)
from u_ssl_antispoof.training.losses import compute_triad_loss, materialize_loss_metrics
from u_ssl_antispoof.training.schedulers import ExplicitLRScheduler, MarginScheduler
from u_ssl_antispoof.utils.distributed import DistContext, barrier
from u_ssl_antispoof.utils.logging import setup_logger


def _grad_accum_step_plan(
    micro_idx: int,
    num_batches: int,
    grad_accum: int,
    micro_in_window: int,
) -> tuple[bool, int]:
    """Return ``(is_sync_step, window_size)`` for a micro-batch with trailing-window flush.

    ``micro_in_window`` is the 1-based count of micro-batches accumulated in the current
    window (including ``micro_idx``). Ensures the final batch of an epoch always flushes
    and scales gradients by the exact number of micro-batches in that window.
    """
    if grad_accum < 1:
        raise ValueError(f"grad_accum must be >= 1, got {grad_accum}")
    if micro_in_window < 1:
        raise ValueError(f"micro_in_window must be >= 1, got {micro_in_window}")
    window_start = micro_idx - (micro_in_window - 1)
    window_end = min(window_start + grad_accum, num_batches)
    window_size = max(1, window_end - window_start)
    is_last_batch = (micro_idx + 1) >= num_batches
    is_sync_step = (micro_in_window >= grad_accum) or is_last_batch
    return is_sync_step, window_size


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_optimizer_explicit_lr(
    model: nn.Module,
    cfg: dict[str, Any],
) -> torch.optim.Optimizer:
    """Build AdamW with explicit separate ``frontend`` and ``backend`` parameter groups (no hidden scale_ratio)."""
    opt_cfg = cfg.get("optimizer", {})
    sched_cfg = cfg.get("scheduler", {})
    backend_lr = float(opt_cfg.get("backend_lr", 5e-4))
    frontend_lr = float(opt_cfg.get("frontend_lr", 1e-5))
    backend_final_lr = float(sched_cfg.get("backend_final_lr", backend_lr * float(sched_cfg.get("final_lr_ratio", 0.05))))
    frontend_final_lr = float(sched_cfg.get("frontend_final_lr", frontend_lr * float(sched_cfg.get("final_lr_ratio", 0.05))))
    weight_decay = float(opt_cfg.get("weight_decay", 1e-4))
    betas = tuple(float(b) for b in opt_cfg.get("betas", (0.9, 0.999)))

    raw = unwrap_model(model)
    fe_decay, fe_nodecay = [], []
    be_decay, be_nodecay = [], []

    for name, param in raw.named_parameters():
        if not param.requires_grad:
            continue
        is_no_decay = param.ndim <= 1 or name.endswith(".bias") or "norm" in name.lower()
        if name.startswith("frontend."):
            (fe_nodecay if is_no_decay else fe_decay).append(param)
        else:
            (be_nodecay if is_no_decay else be_decay).append(param)

    groups: list[dict[str, Any]] = []
    if fe_decay:
        groups.append({"name": "frontend", "params": fe_decay, "lr": frontend_lr, "final_lr": frontend_final_lr, "weight_decay": weight_decay})
    if fe_nodecay:
        groups.append({"name": "frontend_nodecay", "params": fe_nodecay, "lr": frontend_lr, "final_lr": frontend_final_lr, "weight_decay": 0.0})
    if be_decay:
        groups.append({"name": "backend", "params": be_decay, "lr": backend_lr, "final_lr": backend_final_lr, "weight_decay": weight_decay})
    if be_nodecay:
        groups.append({"name": "backend_nodecay", "params": be_nodecay, "lr": backend_lr, "final_lr": backend_final_lr, "weight_decay": 0.0})

    if not groups:
        raise RuntimeError("No trainable parameters found in model")
    return torch.optim.AdamW(groups, betas=betas)


@torch.no_grad()
def evaluate_dev_subset(
    model: nn.Module,
    dev_loader: DataLoader,
    ctx: DistContext,
    *,
    use_bf16: bool = True,
    max_batches: int = 0,
) -> dict[str, Any]:
    raw = unwrap_model(model)
    was_training = raw.training
    raw.eval()

    scores_local: list[np.ndarray] = []
    labels_local: list[np.ndarray] = []
    amp_enabled = bool(use_bf16 and ctx.device.type == "cuda")
    use_fast_det = (
        hasattr(raw, "inference_detection_fast")
        and not bool(getattr(raw, "enable_region", False))
        and not bool(getattr(raw, "enable_source", False))
    )

    for step_idx, batch in enumerate(dev_loader):
        if max_batches > 0 and step_idx >= max_batches:
            break
        wavs = batch["wav"].to(ctx.device, non_blocking=True)
        wav_lens = batch["wav_len"].to(ctx.device, non_blocking=True)
        with torch.autocast(device_type=ctx.device.type, dtype=torch.bfloat16, enabled=amp_enabled):
            if use_fast_det:
                det_logits = raw.inference_detection_fast(wavs, wav_lens, allow_compiled=False)
            else:
                det_logits = raw.inference(wavs, wav_lens)["det_logits"]
        mask = batch["detect_mask"].numpy().astype(bool)
        if mask.any():
            scores_local.append(det_logits.float().cpu().numpy()[mask])
            labels_local.append((batch["label"].numpy()[mask] > 0.5).astype(np.int64))

    s_np = np.concatenate(scores_local) if scores_local else np.empty((0,), dtype=np.float64)
    y_np = np.concatenate(labels_local) if labels_local else np.empty((0,), dtype=np.int64)

    if ctx.is_distributed and dist.is_initialized():
        gathered_s: list[np.ndarray | None] = [None for _ in range(ctx.world_size)]
        gathered_y: list[np.ndarray | None] = [None for _ in range(ctx.world_size)]
        dist.all_gather_object(gathered_s, s_np)
        dist.all_gather_object(gathered_y, y_np)
        s_all = np.concatenate([a for a in gathered_s if a is not None and a.size > 0]) if any(
            a is not None and a.size > 0 for a in gathered_s
        ) else np.empty((0,), dtype=np.float64)
        y_all = np.concatenate([a for a in gathered_y if a is not None and a.size > 0]) if any(
            a is not None and a.size > 0 for a in gathered_y
        ) else np.empty((0,), dtype=np.int64)
    else:
        s_all, y_all = s_np, y_np

    if was_training:
        raw.train()
    return detection_metrics(s_all, y_all)


def run_training(cfg: dict[str, Any], ctx: DistContext) -> dict[str, Any]:
    """Execute Stage 1 / Stage 2 / Stage 3 training with BF16 DDP, telemetry, and atomic checkpoints."""
    exp_dir = Path(cfg.get("exp_dir", "exp/default_run"))
    if ctx.is_main:
        exp_dir.mkdir(parents=True, exist_ok=True)
        (exp_dir / "models").mkdir(parents=True, exist_ok=True)
    barrier(ctx)

    logger = setup_logger("u_ssl_train", rank=ctx.rank, log_file=exp_dir / "train.log")
    seed = int(cfg.get("seed", 42))
    seed_everything(seed + ctx.rank)

    data_cfg = cfg.get("data", {})
    train_cache = Path(data_cfg.get("train_cache", DEFAULT_TRIAD_CACHE_ROOT / "train"))
    dev_cache = Path(data_cfg.get("dev_cache", DEFAULT_TRIAD_CACHE_ROOT / "dev"))
    pcm_roots = tuple(
        Path(p) for p in data_cfg.get("pcm_roots", [str(DEFAULT_HOT_PCM_ROOT), str(DEFAULT_COLD_PCM_ROOT)])
    )
    store_registry = data_cfg.get("store_registry", str(DEFAULT_STORE_REGISTRY))
    max_train_rows = int(data_cfg.get("max_train_rows", 0))
    max_dev_rows = int(data_cfg.get("max_dev_rows", 0))

    train_index = ColumnarTriadIndex.load_shard(
        train_cache, rank=ctx.rank, world_size=ctx.world_size, max_rows=max_train_rows
    )
    dev_index = (
        ColumnarTriadIndex.load_shard(dev_cache, rank=ctx.rank, world_size=ctx.world_size, max_rows=max_dev_rows)
        if bool(data_cfg.get("run_dev_eval", True)) and dev_cache.exists()
        else None
    )

    if ctx.is_main:
        logger.info("Train index summary: %s", json.dumps(train_index.summary()))

    # Augmentations
    aug_cfg = cfg.get("augment", {})
    musan_rir = MusanRirAugmenter(
        musan_lmdb=aug_cfg.get("musan_lmdb"),
        rir_lmdb=aug_cfg.get("rir_lmdb"),
        noise_prob=float(aug_cfg.get("noise_prob", 0.0)),
        reverb_prob=float(aug_cfg.get("reverb_prob", 0.0)),
        snr_db_range=tuple(float(x) for x in aug_cfg.get("snr_db_range", (5.0, 20.0))),
    )
    train_ds = TriadTrainDataset(
        train_index,
        crop_samples=int(data_cfg.get("crop_samples", 64000)),
        random_crop=True,
        pcm_roots=pcm_roots,
        store_registry_path=store_registry,
        rawboost_prob=float(aug_cfg.get("rawboost_prob", 0.0)),
        rawboost_algo=str(aug_cfg.get("rawboost_algo", "random")),
        musan_rir=musan_rir,
        seed=seed,
    )

    train_cfg = cfg.get("train", {})
    batch_size = int(train_cfg.get("batch_size", 32))
    grad_accum = max(1, int(train_cfg.get("grad_accum_steps", 1)))
    num_epochs = int(train_cfg.get("num_epochs", 1))
    steps_per_epoch = int(train_cfg.get("steps_per_epoch", 0))
    smoke_steps = int(train_cfg.get("smoke_steps", 0))
    num_workers = int(data_cfg.get("num_workers", 4))

    sampler_cfg = cfg.get("sampler", {})
    batch_sampler = BalancedBucketBatchSampler(
        train_index,
        batch_size=batch_size,
        steps_per_epoch=steps_per_epoch,
        bonafide_ratio=float(sampler_cfg.get("bonafide_ratio", 0.35)),
        corpus_temp=float(sampler_cfg.get("corpus_temp", 2.0)),
        region_boost=float(sampler_cfg.get("region_boost", 1.0)),
        bucket_megabatch_mult=int(sampler_cfg.get("bucket_megabatch_mult", 32)),
        seed=seed,
        drop_last=True,
        replacement=bool(sampler_cfg.get("replacement", False)),
    )

    train_loader = DataLoader(
        train_ds,
        batch_sampler=batch_sampler,
        num_workers=num_workers,
        pin_memory=(ctx.device.type == "cuda"),
        persistent_workers=(num_workers > 0),
        prefetch_factor=2 if num_workers > 0 else None,
        collate_fn=collate_audio_batch,
    )

    dev_loader: DataLoader | None = None
    if dev_index is not None:
        dev_ds = TriadTrainDataset(
            dev_index,
            crop_samples=int(data_cfg.get("dev_crop_samples", 64000)),
            random_crop=False,
            pcm_roots=pcm_roots,
            store_registry_path=store_registry,
            rawboost_prob=0.0,
            musan_rir=None,
            seed=seed,
        )
        # Deterministic permutation when subsampling dev so partial dev eval spans all corpora & classes.
        dev_max_b = int(train_cfg.get("dev_max_batches", 0))
        dev_sampler = None
        if dev_max_b > 0 and len(dev_ds) > 0:
            perm = np.random.default_rng(seed + ctx.rank).permutation(len(dev_ds)).tolist()
            dev_sampler = perm
        dev_loader = DataLoader(
            dev_ds,
            batch_size=int(train_cfg.get("eval_batch_size", batch_size)),
            sampler=dev_sampler,
            shuffle=False,
            num_workers=max(0, min(num_workers, 2)),
            pin_memory=(ctx.device.type == "cuda"),
            collate_fn=collate_audio_batch,
        )

    # Model
    model = build_model_from_config(cfg, num_source_classes=train_index.num_methods)
    if model.source_head is not None:
        model.source_head.set_class_counts(train_index.global_method_counts)

    # Stage-to-stage weight initialization (e.g. S1 -> S2 -> S3) before DDP wrap.
    # Skip init_from when --resume is set (resume restores full model + optimizer + schedulers).
    resume_ckpt = train_cfg.get("resume")
    init_ckpt = train_cfg.get("init_from")
    if init_ckpt and not resume_ckpt:
        info = load_checkpoint(init_ckpt, model=model, strict=False, weights_only_init=True)
        if ctx.is_main:
            logger.info(
                "Initialized model weights from %s (missing=%d, unexpected=%d)",
                init_ckpt,
                len(info["missing_keys"]),
                len(info["unexpected_keys"]),
            )

    if ctx.is_distributed and ctx.device.type == "cuda" and bool(train_cfg.get("sync_bn", True)):
        model = nn.SyncBatchNorm.convert_sync_batchnorm(model)

    model = model.to(ctx.device)
    if ctx.is_distributed:
        model = DDP(
            model,
            device_ids=[ctx.local_rank] if ctx.device.type == "cuda" else None,
            output_device=ctx.local_rank if ctx.device.type == "cuda" else None,
            find_unused_parameters=False,
            broadcast_buffers=False,
        )

    optimizer = build_optimizer_explicit_lr(model, cfg)
    eff_epoch_opt_steps = max(1, math.ceil(len(batch_sampler) / grad_accum))
    total_opt_steps = eff_epoch_opt_steps * num_epochs
    sched_cfg = cfg.get("scheduler", {})
    warmup_steps = int(sched_cfg.get("warmup_steps", int(float(sched_cfg.get("warmup_epochs", 0.0)) * eff_epoch_opt_steps)))
    lr_scheduler = ExplicitLRScheduler(
        optimizer,
        total_steps=total_opt_steps,
        warmup_steps=warmup_steps,
        schedule_type=str(sched_cfg.get("type", "exp")),
        final_lr_ratio=float(sched_cfg.get("final_lr_ratio", 0.05)),
        warm_from_zero=bool(sched_cfg.get("warm_from_zero", True)),
    )

    m_sched_cfg = cfg.get("margin_scheduler", {})
    margin_scheduler = MarginScheduler(
        unwrap_model(model).projection,
        increase_start_step=int(m_sched_cfg.get("increase_start_step", int(float(m_sched_cfg.get("increase_start_epoch", 0)) * eff_epoch_opt_steps))),
        fix_start_step=int(m_sched_cfg.get("fix_start_step", int(float(m_sched_cfg.get("fix_start_epoch", 1)) * eff_epoch_opt_steps))),
        initial_margin=float(m_sched_cfg.get("initial_margin", 0.0)),
        final_margin=float(m_sched_cfg.get("final_margin", 0.2)),
        update_margin=bool(m_sched_cfg.get("update_margin", False)),
        increase_type=str(m_sched_cfg.get("increase_type", "exp")),
    )

    start_epoch = 0
    global_step = 0
    if resume_ckpt:
        res_info = load_checkpoint(
            resume_ckpt,
            model=model,
            optimizer=optimizer,
            lr_scheduler=lr_scheduler,
            margin_scheduler=margin_scheduler,
            strict=True,
            weights_only_init=False,
        )
        start_epoch = int(res_info["epoch"])
        global_step = int(res_info["global_step"])
        if ctx.is_main:
            logger.info("Resumed exact state from %s at epoch=%d step=%d", resume_ckpt, start_epoch, global_step)

    loss_cfg = cfg.get("loss", {})
    use_bf16 = bool(train_cfg.get("bf16", True)) and (ctx.device.type == "cuda")
    grad_clip = float(train_cfg.get("grad_clip", 5.0))
    log_interval = max(1, int(train_cfg.get("log_interval", 20)))
    strict_nan_guard = bool(train_cfg.get("strict_nan_guard", ctx.device.type != "cuda"))
    nan_check_interval = max(1, int(train_cfg.get("nan_check_interval", min(log_interval, 10))))
    splice_prob = float(aug_cfg.get("splice_prob", 0.0))
    bona_splice_prob = float(aug_cfg.get("bona_splice_prob", 0.0))

    if ctx.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(ctx.device)

    total_samples_processed = 0
    total_audio_seconds = 0.0
    t_train_start = time.perf_counter()
    saved_ckpts: list[Path] = []
    last_metrics: dict[str, float] = {}
    dev_history: list[dict[str, Any]] = []

    if ctx.is_main:
        n_total = sum(p.numel() for p in unwrap_model(model).parameters())
        n_train = sum(p.numel() for p in unwrap_model(model).parameters() if p.requires_grad)
        logger.info(
            "Starting training: stage=%s epochs=%d world_size=%d bs=%d grad_accum=%d bf16=%s params=%d (trainable=%d) lrs=%s",
            cfg.get("stage_name", "train"),
            num_epochs,
            ctx.world_size,
            batch_size,
            grad_accum,
            use_bf16,
            n_total,
            n_train,
            lr_scheduler.get_lrs(),
        )

    stop_early = False
    for epoch in range(start_epoch, num_epochs):
        if smoke_steps > 0 and global_step >= smoke_steps:
            break
        batch_sampler.set_epoch(epoch)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        epoch_t0 = time.perf_counter()
        num_batches = len(train_loader)
        micro_in_window = 0
        nonfinite_flag = torch.zeros((), dtype=torch.bool, device=ctx.device)

        for micro_idx, batch in enumerate(train_loader):
            # Sum audio duration on CPU BEFORE async H2D transfer (zero GPU->CPU sync).
            batch_samples = int(batch["wav"].shape[0])
            batch_audio_samples = int(batch["wav_len"].sum().item())

            gpu_batch = {
                k: v.to(ctx.device, non_blocking=True) if torch.is_tensor(v) else v
                for k, v in batch.items()
            }
            if splice_prob > 0.0 or bona_splice_prob > 0.0:
                gpu_batch = apply_gpu_batch_splice(
                    gpu_batch,
                    splice_prob=splice_prob,
                    bona_splice_prob=bona_splice_prob,
                    seed=seed,
                    rank=ctx.rank,
                    global_step=global_step * grad_accum + micro_idx,
                )

            micro_in_window += 1
            is_sync_step, window_size = _grad_accum_step_plan(
                micro_idx,
                num_batches,
                grad_accum,
                micro_in_window,
            )
            ddp_ctx = model.no_sync() if (ctx.is_distributed and not is_sync_step) else _nullcontext()

            with ddp_ctx:
                with torch.autocast(device_type=ctx.device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    outputs = model(
                        gpu_batch["wav"],
                        gpu_batch["wav_len"],
                        labels=gpu_batch["label"],
                        detect_mask=gpu_batch["detect_mask"],
                        method_id=gpu_batch["method_id"],
                        method_mask=gpu_batch["method_mask"],
                    )
                    loss, raw_step_metrics = compute_triad_loss(
                        outputs,
                        gpu_batch,
                        det_weight=float(loss_cfg.get("det_weight", 1.0)),
                        lambda_prec=float(loss_cfg.get("lambda_prec", 1e-3)),
                        region_weight=float(loss_cfg.get("region_weight", 0.5)),
                        region_dice_weight=float(loss_cfg.get("region_dice_weight", 0.25)),
                        source_weight=float(loss_cfg.get("source_weight", 0.5)),
                        bona_repulsion_weight=float(loss_cfg.get("bona_repulsion_weight", 0.2)),
                        sync_metrics=False,
                    )
                    if strict_nan_guard:
                        if not math.isfinite(float(loss.detach().item())):
                            mat = materialize_loss_metrics(raw_step_metrics)
                            raise RuntimeError(
                                f"Non-finite loss detected at epoch={epoch + 1} step={global_step} "
                                f"micro_idx={micro_idx}: {mat}"
                            )
                    else:
                        nonfinite_flag = nonfinite_flag | (~torch.isfinite(loss.detach()))
                    scaled_loss = loss / float(window_size)
                scaled_loss.backward()

            total_samples_processed += batch_samples * ctx.world_size
            total_audio_seconds += (float(batch_audio_samples) / 16000.0) * ctx.world_size

            if is_sync_step:
                if grad_clip > 0.0:
                    grad_norm_t: torch.Tensor | None = torch.nn.utils.clip_grad_norm_(
                        model.parameters(), grad_clip
                    ).detach()
                else:
                    grad_norm_t = None
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                micro_in_window = 0
                global_step += 1
                lr_scheduler.step(global_step)
                margin_scheduler.step(global_step)

                is_last_batch_of_epoch = (micro_idx + 1) >= num_batches
                is_smoke_end = smoke_steps > 0 and global_step >= smoke_steps
                should_log = (
                    (global_step % log_interval == 0)
                    or global_step == 1
                    or is_smoke_end
                    or is_last_batch_of_epoch
                )
                should_check_nan = (not strict_nan_guard) and (
                    should_log or (global_step % nan_check_interval == 0)
                )

                if should_log or should_check_nan:
                    packed: dict[str, float | torch.Tensor] = dict(raw_step_metrics)
                    if grad_norm_t is not None:
                        packed["grad_norm"] = grad_norm_t
                    if not strict_nan_guard:
                        packed["_nonfinite"] = nonfinite_flag.float()
                    mat_metrics = materialize_loss_metrics(packed)
                    had_nonfinite = mat_metrics.pop("_nonfinite", 0.0) > 0.5
                    grad_norm = mat_metrics.get("grad_norm", float("nan"))
                    if had_nonfinite or not math.isfinite(mat_metrics.get("loss_total", 0.0)):
                        raise RuntimeError(
                            f"Non-finite loss detected at epoch={epoch + 1} step={global_step}: {mat_metrics}"
                        )
                    if not strict_nan_guard:
                        nonfinite_flag.zero_()
                    last_metrics = mat_metrics

                    if ctx.is_main and (
                        (global_step % log_interval == 0) or global_step == 1 or is_smoke_end
                    ):
                        elapsed = max(time.perf_counter() - t_train_start, 1e-6)
                        peak_gib = (
                            torch.cuda.max_memory_allocated(ctx.device) / (1024.0 ** 3)
                            if ctx.device.type == "cuda"
                            else 0.0
                        )
                        logger.info(
                            "epoch=%d step=%d loss=%.4f det=%.4f lp2=%.4f reg=%.4f src=%.4f gnorm=%.2f margin=%.3f lrs=%s utt/s=%.1f audio_h/s=%.3f peak_vram=%.2fGiB",
                            epoch + 1,
                            global_step,
                            mat_metrics.get("loss_total", 0.0),
                            mat_metrics.get("loss_det", 0.0),
                            mat_metrics.get("logprec_l2", 0.0),
                            mat_metrics.get("loss_region", 0.0),
                            mat_metrics.get("loss_source", 0.0),
                            grad_norm,
                            margin_scheduler.get_margin(),
                            {k: round(v, 7) for k, v in lr_scheduler.get_lrs().items()},
                            total_samples_processed / elapsed,
                            (total_audio_seconds / 3600.0) / elapsed,
                            peak_gib,
                        )

                if is_smoke_end:
                    stop_early = True
                    break

        epoch_dur = time.perf_counter() - epoch_t0
        if dev_loader is not None and bool(data_cfg.get("run_dev_eval", True)):
            dev_res = evaluate_dev_subset(
                model,
                dev_loader,
                ctx,
                use_bf16=use_bf16,
                max_batches=int(train_cfg.get("dev_max_batches", 0)),
            )
            dev_res["epoch"] = epoch + 1
            dev_res["global_step"] = global_step
            dev_history.append(dev_res)
            if ctx.is_main:
                logger.info("Dev eval epoch=%d: EER=%.3f%% Cllr=%.4f minCllr=%.4f n=%d", epoch + 1, dev_res.get("eer_pct", float("nan")), dev_res.get("cllr", float("nan")), dev_res.get("min_cllr", float("nan")), dev_res.get("n", 0))

        if ctx.is_main and bool(train_cfg.get("save_checkpoints", True)):
            ckpt_path = exp_dir / "models" / f"model_epoch{epoch + 1}.pt"
            save_checkpoint_atomic(
                ckpt_path,
                model=model,
                optimizer=optimizer,
                lr_scheduler=lr_scheduler,
                margin_scheduler=margin_scheduler,
                epoch=epoch + 1,
                global_step=global_step,
                config=cfg,
                method_vocab=train_index.method_vocab,
                extra={"epoch_seconds": epoch_dur, "last_metrics": last_metrics},
            )
            saved_ckpts.append(ckpt_path)
            logger.info("Saved checkpoint: %s", ckpt_path)
        barrier(ctx)

        if stop_early:
            break

    num_avg = int(train_cfg.get("num_avg", 1))
    avg_path: Path | None = None
    if ctx.is_main and saved_ckpts and num_avg >= 1:
        def _ep_key(p: Path) -> tuple[int, str]:
            m = re.search(r"epoch(\d+)", p.name)
            return (int(m.group(1)) if m else -1, p.name)

        all_ep_ckpts = sorted((exp_dir / "models").glob("model_epoch*.pt"), key=_ep_key)
        pool = all_ep_ckpts if all_ep_ckpts else saved_ckpts
        to_avg = pool[-num_avg:]
        avg_path = average_checkpoints(to_avg, exp_dir / "models" / "avg_model.pt")
        logger.info("Averaged %d checkpoint(s) (%s) -> %s", len(to_avg), [c.name for c in to_avg], avg_path)
    barrier(ctx)

    total_elapsed = max(time.perf_counter() - t_train_start, 1e-6)
    peak_vram_gib = (
        float(torch.cuda.max_memory_allocated(ctx.device)) / (1024.0 ** 3)
        if ctx.device.type == "cuda"
        else 0.0
    )
    summary = {
        "stage_name": cfg.get("stage_name", "train"),
        "exp_dir": str(exp_dir),
        "world_size": ctx.world_size,
        "global_step": global_step,
        "elapsed_s": round(total_elapsed, 3),
        "samples_per_sec": round(total_samples_processed / total_elapsed, 2),
        "audio_sec_per_sec": round(total_audio_seconds / total_elapsed, 2),
        "peak_vram_gib": round(peak_vram_gib, 3),
        "last_metrics": last_metrics,
        "dev_history": dev_history,
        "avg_model": str(avg_path) if avg_path else None,
    }
    if ctx.is_main:
        (exp_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    train_ds.close()
    return summary


class _nullcontext:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *args: Any) -> None:
        return None
