"""Tests for explicit-LR scheduler, resumable MarginScheduler, checkpoint averaging, and L-BFGS calibration."""
from __future__ import annotations

from pathlib import Path
import math

import numpy as np
import pytest
import torch
from transformers import Wav2Vec2BertConfig

from u_ssl_antispoof.data.columnar_index import ColumnarTriadIndex
from u_ssl_antispoof.evaluation.calibration import cllr_from_loglr, fit_prior_weighted_calibrator
from u_ssl_antispoof.evaluation.metrics import eer
from u_ssl_antispoof.models.antispoof_model import USSLAntiSpoofModel
from u_ssl_antispoof.models.source_head import ArcMarginInterTopKSubcenterUncertaintyHead
from u_ssl_antispoof.training.checkpoint import average_checkpoints, save_checkpoint_atomic
from u_ssl_antispoof.training.schedulers import ExplicitLRScheduler, MarginScheduler
from u_ssl_antispoof.training import trainer as trainer_mod
from u_ssl_antispoof.training.trainer import _grad_accum_step_plan, run_training
from u_ssl_antispoof.utils.distributed import DistContext


def test_explicit_lr_scheduler_and_resume():
    p_fe = torch.nn.Parameter(torch.randn(4, 4))
    p_be = torch.nn.Parameter(torch.randn(4, 4))
    opt = torch.optim.AdamW(
        [
            {"name": "frontend", "params": [p_fe], "lr": 2e-5, "final_lr": 2e-6},
            {"name": "backend", "params": [p_be], "lr": 1e-4, "final_lr": 1e-5},
        ]
    )
    sched = ExplicitLRScheduler(opt, total_steps=100, warmup_steps=10, schedule_type="exp", warm_from_zero=True)
    # At warmup end (step 10), exact explicit peak LRs (zero hidden scale_ratio!).
    sched.step(10)
    assert np.isclose(opt.param_groups[0]["lr"], 2e-5, rtol=1e-6)
    assert np.isclose(opt.param_groups[1]["lr"], 1e-4, rtol=1e-6)
    # At total_steps (step 100), exact explicit final LRs.
    sched.step(100)
    assert np.isclose(opt.param_groups[0]["lr"], 2e-6, rtol=1e-6)
    assert np.isclose(opt.param_groups[1]["lr"], 1e-5, rtol=1e-6)

    # Exact resume round-trip at step 37
    sched.step(37)
    state = sched.state_dict()
    lr_before = sched.get_lrs()
    sched2 = ExplicitLRScheduler(opt, total_steps=100, warmup_steps=10, schedule_type="exp", warm_from_zero=True)
    sched2.load_state_dict(state)
    assert sched2.get_lrs() == lr_before


def test_resumable_margin_scheduler():
    head1 = ArcMarginInterTopKSubcenterUncertaintyHead(8, 10, margin=0.0)
    head2 = ArcMarginInterTopKSubcenterUncertaintyHead(8, 10, margin=0.0)

    ms1 = MarginScheduler(head1, increase_start_step=10, fix_start_step=50, initial_margin=0.0, final_margin=0.25, update_margin=True)
    ms2 = MarginScheduler(head2, increase_start_step=10, fix_start_step=50, initial_margin=0.0, final_margin=0.25, update_margin=True)

    # Run ms1 uninterrupted from step 1..60; interrupt & resume ms2 at step 27.
    for s in range(1, 28):
        ms1.step(s)
        ms2.step(s)
    saved = ms2.state_dict()
    ms2_resumed = MarginScheduler(head2, increase_start_step=10, fix_start_step=50, initial_margin=0.0, final_margin=0.25, update_margin=True)
    ms2_resumed.load_state_dict(saved)
    assert np.isclose(ms1.get_margin(), ms2_resumed.get_margin(), atol=1e-12)

    for s in range(28, 61):
        m1 = ms1.step(s)
        m2 = ms2_resumed.step(s)
        assert np.isclose(m1, m2, atol=1e-12)
    assert np.isclose(ms1.get_margin(), 0.25, atol=1e-9)


def test_checkpoint_averaging(tmp_path: Path):
    m1 = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.BatchNorm1d(4))
    m2 = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.BatchNorm1d(4))
    with torch.no_grad():
        m1[0].weight.fill_(1.0)
        m2[0].weight.fill_(3.0)
        m1[1].num_batches_tracked.fill_(10)
        m2[1].num_batches_tracked.fill_(25)

    p1 = save_checkpoint_atomic(tmp_path / "m1.pt", model=m1, epoch=1, global_step=10)
    p2 = save_checkpoint_atomic(tmp_path / "m2.pt", model=m2, epoch=2, global_step=25)
    avg_p = average_checkpoints([p1, p2], tmp_path / "avg.pt")

    ckpt = torch.load(str(avg_p), map_location="cpu", weights_only=False)
    assert torch.allclose(ckpt["model"]["0.weight"], torch.full((4, 4), 2.0))
    assert int(ckpt["model"]["1.num_batches_tracked"].item()) == 25


def test_prior_weighted_lbfgs_calibration_sign_aligned():
    """Verify calibration lowers Cllr on imbalanced data while preserving EER and scale >= 0."""
    rng = np.random.default_rng(123)
    # 10% bonafide (0), 90% spoof (1), badly shifted & mis-scaled raw scores
    n_bona, n_spoof = 200, 1800
    s_bona = rng.normal(loc=5.0, scale=1.0, size=n_bona)
    s_spoof = rng.normal(loc=8.0, scale=1.0, size=n_spoof)
    scores = np.concatenate([s_bona, s_spoof])
    labels = np.concatenate([np.zeros(n_bona, dtype=np.int64), np.ones(n_spoof, dtype=np.int64)])

    raw_eer = eer(scores, labels)
    raw_cllr = cllr_from_loglr(scores, labels)
    cal = fit_prior_weighted_calibrator(scores, labels, prior=0.5)
    cal_scores = cal.transform(scores)
    cal_eer = eer(cal_scores, labels)
    cal_cllr = cllr_from_loglr(cal_scores, labels)

    assert cal.scale > 0.0
    assert abs(cal_eer - raw_eer) < 1e-9
    assert cal_cllr < raw_cllr * 0.25

    # Pathological inverted scores: sign alignment enforces scale >= 0 (never flips sign!).
    cal_inv = fit_prior_weighted_calibrator(-scores, labels, prior=0.5)
    assert cal_inv.scale >= 0.0


def test_grad_accum_trailing_window_flush_and_exact_gradient_scaling():
    """Partial trailing grad_accum windows at end of epoch must flush with exact 1/window_size scaling."""
    # Verify step counts and sync indices across divisible, partial, and smaller-than-accum epochs.
    for num_batches, grad_accum, expected_windows in (
        (6, 3, [3, 3]),
        (5, 2, [2, 2, 1]),
        (5, 3, [3, 2]),
        (7, 3, [3, 3, 1]),
        (2, 4, [2]),
        (4, 1, [1, 1, 1, 1]),
    ):
        micro_in_window = 0
        synced_windows: list[int] = []
        for micro_idx in range(num_batches):
            micro_in_window += 1
            is_sync, window_size = _grad_accum_step_plan(
                micro_idx, num_batches, grad_accum, micro_in_window
            )
            if is_sync:
                assert window_size == micro_in_window
                synced_windows.append(window_size)
                micro_in_window = 0
        assert micro_in_window == 0, "Trailing micro-batches were left unflushed!"
        assert synced_windows == expected_windows
        assert len(synced_windows) == max(1, math.ceil(num_batches / grad_accum))

    # End-to-end autograd check: 5 micro-batches with grad_accum=3 -> windows [3, 2] have exact mean gradients.
    torch.manual_seed(55)
    w = torch.nn.Parameter(torch.randn(4))
    xs = [torch.randn(4) for _ in range(5)]

    micro_in_window = 0
    observed_grads: list[torch.Tensor] = []
    for micro_idx, x in enumerate(xs):
        micro_in_window += 1
        is_sync, window_size = _grad_accum_step_plan(micro_idx, len(xs), 3, micro_in_window)
        loss = (w * x).sum()
        (loss / float(window_size)).backward()
        if is_sync:
            assert w.grad is not None
            observed_grads.append(w.grad.detach().clone())
            w.grad = None
            micro_in_window = 0

    assert len(observed_grads) == 2
    assert torch.allclose(observed_grads[0], (xs[0] + xs[1] + xs[2]) / 3.0, atol=1e-6)
    assert torch.allclose(observed_grads[1], (xs[3] + xs[4]) / 2.0, atol=1e-6)


def test_run_training_trailing_grad_accum_flush_smoke_and_nan_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """End-to-end run_training() test verifying trailing grad_accum flush, multi-epoch smoke_steps, and interior NaN guard."""
    n_rows = 12
    fake_idx = ColumnarTriadIndex(
        generation_dir=tmp_path,
        meta={"num_rows": n_rows},
        rank=0,
        world_size=1,
        store_vocab=("dummy",),
        store_id=np.zeros(n_rows, dtype=np.uint16),
        corpus_vocab=("c0",),
        corpus_id=np.zeros(n_rows, dtype=np.uint16),
        label=np.array([0.0, 1.0] * (n_rows // 2), dtype=np.float32),
        dur_s=np.full(n_rows, 0.4, dtype=np.float64),
        detect_mask=np.ones(n_rows, dtype=np.bool_),
        region_mask=np.zeros(n_rows, dtype=np.bool_),
        native_annotated=np.zeros(n_rows, dtype=np.bool_),
        span_offsets=np.zeros(n_rows + 1, dtype=np.int64),
        span_starts=np.empty(0, dtype=np.float64),
        span_ends=np.empty(0, dtype=np.float64),
        method_vocab=("m0", "m1"),
        method_id=np.full(n_rows, -1, dtype=np.int32),
        method_mask=np.zeros(n_rows, dtype=np.bool_),
        arch_vocab=("a0",),
        arch_id=np.full(n_rows, -1, dtype=np.int32),
        arch_mask=np.zeros(n_rows, dtype=np.bool_),
        family_vocab=("f0",),
        family_id=np.full(n_rows, -1, dtype=np.int32),
        family_mask=np.zeros(n_rows, dtype=np.bool_),
        is_full_spoof_donor=np.zeros(n_rows, dtype=np.bool_),
        pcm_shard_id=np.zeros(n_rows, dtype=np.uint16),
        pcm_byte_offset=np.zeros(n_rows, dtype=np.uint64),
        pcm_num_samples=np.full(n_rows, 4800, dtype=np.uint32),
        global_method_counts=np.array([5, 5], dtype=np.int64),
    )

    class _SyntheticDataset(torch.utils.data.Dataset):
        def __init__(self, index, *args, **kwargs):
            self.index = index
            self._n_frames = ((4800 - 400) // 320) + 1

        def __len__(self):
            return len(self.index)

        def __getitem__(self, pos: int):
            g = torch.Generator().manual_seed(100 + int(pos))
            lbl = float(self.index.label[int(pos)])
            return {
                "wav": torch.randn(4800, generator=g),
                "wav_len": 4800,
                "label": lbl,
                "detect_mask": True,
                "region_mask": False,
                "frame_targets": torch.full((self._n_frames,), lbl, dtype=torch.float32),
                "method_id": -1,
                "method_mask": False,
                "is_full_spoof_donor": False,
                "pos": int(pos),
            }

        def close(self):
            pass

    tiny_cfg = Wav2Vec2BertConfig(
        hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
        intermediate_size=32, conv_depthwise_kernel_size=7,
        feature_projection_input_dim=160, layerdrop=0.0, apply_spec_augment=False,
    )

    def _build_tiny_model(cfg, *, num_source_classes=2):
        return USSLAntiSpoofModel(
            custom_w2vbert_config=tiny_cfg,
            frozen_frontend=True,
            head_num=2, embed_dim=8, compression_dim=4, pooling_head_chunk_size=2,
            pooling_checkpoint=False,
            detection_head_type="probit_bce",
            detection_head_args={"dropout": 0.1},
        )

    monkeypatch.setattr(trainer_mod.ColumnarTriadIndex, "load_shard", classmethod(lambda cls, *a, **k: fake_idx))
    monkeypatch.setattr(trainer_mod, "TriadTrainDataset", _SyntheticDataset)
    monkeypatch.setattr(trainer_mod, "build_model_from_config", _build_tiny_model)

    ctx = DistContext(rank=0, local_rank=0, world_size=1, device=torch.device("cpu"), is_distributed=False)

    # 1. Full 2 epochs with steps_per_epoch=5, grad_accum=2 -> 3 opt steps/epoch -> global_step == 6.
    cfg = {
        "stage_name": "test_trailing",
        "exp_dir": str(tmp_path / "run_full"),
        "seed": 7,
        "data": {"num_workers": 0, "run_dev_eval": False},
        "train": {
            "num_epochs": 2,
            "steps_per_epoch": 5,
            "batch_size": 2,
            "grad_accum_steps": 2,
            "bf16": False,
            "log_interval": 10,
            "save_checkpoints": True,
            "num_avg": 1,
        },
        "optimizer": {"backend_lr": 1e-3, "frontend_lr": 1e-5},
        "scheduler": {"type": "exp", "warmup_steps": 0, "final_lr_ratio": 0.1},
    }
    summary = run_training(cfg, ctx)
    assert summary["global_step"] == 6
    ckpt2 = torch.load(str(tmp_path / "run_full" / "models" / "model_epoch2.pt"), map_location="cpu", weights_only=False)
    assert int(ckpt2["global_step"]) == 6
    assert np.isclose(ckpt2["lr_scheduler"]["current_step"], 6)

    # 2. Multi-epoch smoke_steps=4 with steps_per_epoch=5, grad_accum=2 -> 3 steps in ep1 + 1 step in ep2 == 4.
    cfg_smoke = {
        **cfg,
        "exp_dir": str(tmp_path / "run_smoke"),
        "train": {**cfg["train"], "smoke_steps": 4, "save_checkpoints": False},
    }
    summary_smoke = run_training(cfg_smoke, ctx)
    assert summary_smoke["global_step"] == 4

    # 3. Non-finite loss on micro-batch 0 of a grad_accum=2 window must fail immediately before backward/step.
    orig_loss_fn = trainer_mod.compute_triad_loss
    call_counter = {"n": 0}

    def _nan_on_first_micro(*args, **kwargs):
        call_counter["n"] += 1
        loss, metrics = orig_loss_fn(*args, **kwargs)
        if call_counter["n"] == 1:
            return loss * float("nan"), metrics
        return loss, metrics

    monkeypatch.setattr(trainer_mod, "compute_triad_loss", _nan_on_first_micro)
    cfg_nan = {
        **cfg,
        "exp_dir": str(tmp_path / "run_nan"),
        "train": {**cfg["train"], "num_epochs": 1, "save_checkpoints": False},
    }
    with pytest.raises(RuntimeError, match="Non-finite loss detected.*micro_idx=0"):
        run_training(cfg_nan, ctx)
    assert call_counter["n"] == 1
