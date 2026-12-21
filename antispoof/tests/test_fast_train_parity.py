"""Parity, gradient, DDP, zero-sync loss, and persistent compile-cache tests for fast training optimizations."""
from __future__ import annotations

import os
from pathlib import Path
import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import Wav2Vec2BertConfig

from u_ssl_antispoof.models.antispoof_model import USSLAntiSpoofModel
from u_ssl_antispoof.training.losses import compute_triad_loss, materialize_loss_metrics
from u_ssl_antispoof.utils.distributed import configure_rank_miopen_cache


def _tiny_w2vbert_cfg() -> Wav2Vec2BertConfig:
    return Wav2Vec2BertConfig(
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=64,
        conv_depthwise_kernel_size=7,
        feature_projection_input_dim=160,
        layerdrop=0.0,
        apply_spec_augment=False,
        # Zero dropout for exact forward & backward gradient parity checks.
        attention_dropout=0.0,
        hidden_dropout=0.0,
        feat_proj_dropout=0.0,
        final_dropout=0.0,
        conformer_conv_dropout=0.0,
        activation_dropout=0.0,
    )


@pytest.mark.parametrize("use_gc", [False, True])
@pytest.mark.parametrize("enable_triad", [False, True])
def test_fast_encoder_training_forward_and_backward_parity(use_gc: bool, enable_triad: bool):
    """fast_encoder=True (48x Conv1d(k=1)->F.linear + fused QKV + rel-key gather) matches HF fwd & bwd grads."""
    torch.manual_seed(2026)
    cfg = _tiny_w2vbert_cfg()
    common_kwargs = dict(
        custom_w2vbert_config=cfg,
        frozen_frontend=False,
        gradient_checkpointing=use_gc,
        layerdrop=0.0,
        head_num=4,
        embed_dim=16,
        compression_dim=8,
        pooling_head_chunk_size=2,
        detection_head_type="probit_bce",
        detection_head_args={"dropout": 0.0},
        enable_region=enable_triad,
        region_head_args={"hidden_dim": 16, "dilations": [1, 2], "dropout": 0.0},
        enable_source=enable_triad,
        num_source_classes=10,
        source_head_args={"subcenters": 2, "k_top": 3},
        use_spoof_weighted_source=enable_triad,
    )
    ref_model = USSLAntiSpoofModel(fast_encoder=False, pooling_checkpoint=True, **common_kwargs)
    fast_model = USSLAntiSpoofModel(fast_encoder=True, pooling_checkpoint=False, **common_kwargs)
    fast_model.load_state_dict(ref_model.state_dict())

    ref_model.train()
    fast_model.train()

    wavs = torch.randn(4, 16000)
    wav_lens = torch.tensor([16000, 12320, 8160, 16000], dtype=torch.long)
    n_frames = ((16000 - 400) // 320) + 1
    batch = {
        "wav": wavs,
        "wav_len": wav_lens,
        "label": torch.tensor([0.0, 0.0, 1.0, 1.0]),
        "detect_mask": torch.ones(4, dtype=torch.bool),
        "region_mask": torch.tensor([True, False, True, True]),
        "frame_targets": torch.cat([torch.zeros(2, n_frames), torch.ones(2, n_frames)], dim=0),
        "method_id": torch.tensor([-1, -1, 2, 7], dtype=torch.long),
        "method_mask": torch.tensor([False, False, True, True]),
    }

    out_ref = ref_model(
        batch["wav"],
        batch["wav_len"],
        labels=batch["label"],
        detect_mask=batch["detect_mask"],
        method_id=batch["method_id"],
        method_mask=batch["method_mask"],
    )
    out_fast = fast_model(
        batch["wav"],
        batch["wav_len"],
        labels=batch["label"],
        detect_mask=batch["detect_mask"],
        method_id=batch["method_id"],
        method_mask=batch["method_mask"],
    )

    assert torch.allclose(out_ref["det_logits"], out_fast["det_logits"], atol=1e-4, rtol=1e-4)
    assert torch.allclose(out_ref["embedding"], out_fast["embedding"], atol=1e-4, rtol=1e-4)
    assert torch.allclose(out_ref["embedding_var"], out_fast["embedding_var"], atol=1e-4, rtol=1e-4)

    loss_ref, m_ref = compute_triad_loss(out_ref, batch, sync_metrics=True)
    loss_fast, m_fast_raw = compute_triad_loss(out_fast, batch, sync_metrics=False)
    # Verify sync_metrics=False returns detached tensors (zero per-microbatch .item() syncs).
    assert all(torch.is_tensor(v) for v in m_fast_raw.values())
    m_fast = materialize_loss_metrics(m_fast_raw)
    assert abs(m_ref["loss_total"] - m_fast["loss_total"]) < 1e-4

    loss_ref.backward()
    loss_fast.backward()

    for (n1, p1), (n2, p2) in zip(
        ref_model.named_parameters(), fast_model.named_parameters(), strict=True
    ):
        assert n1 == n2
        assert p1.grad is not None, f"Missing ref grad for {n1}"
        assert p2.grad is not None, f"Missing fast grad for {n2}"
        assert torch.isfinite(p2.grad).all(), f"Non-finite fast grad for {n2}"
        max_diff = float((p1.grad - p2.grad).abs().max().item())
        assert max_diff < 2e-4, f"Grad mismatch on {n1}: max_diff={max_diff:.3e}"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _ddp_fast_worker(rank: int, world_size: int, port: int) -> None:
    torch.set_num_threads(1)
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        torch.manual_seed(77 + rank)
        model = USSLAntiSpoofModel(
            custom_w2vbert_config=_tiny_w2vbert_cfg(),
            frozen_frontend=False,
            gradient_checkpointing=True,
            fast_encoder=True,
            head_num=4,
            embed_dim=16,
            compression_dim=8,
            pooling_head_chunk_size=4,
            pooling_checkpoint=False,
            detection_head_type="probit_bce",
            enable_region=False,
            enable_source=False,
        )
        ddp_model = DDP(model, find_unused_parameters=False, broadcast_buffers=False)
        opt = torch.optim.AdamW(ddp_model.parameters(), lr=1e-3)
        wavs = torch.randn(4, 16000)
        wav_lens = torch.tensor([16000, 12000, 9600, 16000], dtype=torch.long)
        batch = {
            "wav": wavs,
            "wav_len": wav_lens,
            "label": torch.tensor([0.0, 0.0, 1.0, 1.0]),
            "detect_mask": torch.ones(4, dtype=torch.bool),
            "region_mask": torch.zeros(4, dtype=torch.bool),
            "frame_targets": torch.zeros(4, ((16000 - 400) // 320) + 1),
            "method_id": torch.full((4,), -1, dtype=torch.long),
            "method_mask": torch.zeros(4, dtype=torch.bool),
        }
        for _ in range(2):
            opt.zero_grad(set_to_none=True)
            out = ddp_model(
                batch["wav"],
                batch["wav_len"],
                labels=batch["label"],
                detect_mask=batch["detect_mask"],
            )
            loss, _ = compute_triad_loss(out, batch, region_weight=0.0, source_weight=0.0, sync_metrics=False)
            loss.backward()
            for name, p in ddp_model.named_parameters():
                assert p.grad is not None, f"Unused param in fast DDP: {name}"
                assert torch.isfinite(p.grad).all()
            opt.step()
    finally:
        dist.destroy_process_group()


def test_ddp_fast_encoder_grad_ckpt_and_no_pooling_ckpt():
    port = _free_port()
    mp.spawn(_ddp_fast_worker, args=(2, port), nprocs=2, join=True)


def test_persistent_compile_cache_root_isolation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    compile_root = tmp_path / "persist_compile"
    job_root = tmp_path / "job_local"
    monkeypatch.setenv("JOB_LOCAL_ROOT", str(job_root))
    monkeypatch.setenv("COMPILE_CACHE_ROOT", str(compile_root))

    configure_rank_miopen_cache(3)
    assert os.environ["MIOPEN_USER_DB_PATH"] == str(job_root / "u_ssl_rank3" / "miopen")
    assert os.environ["TRITON_CACHE_DIR"] == str(compile_root / "rank_3" / "triton")
    assert os.environ["TORCHINDUCTOR_CACHE_DIR"] == str(compile_root / "rank_3" / "inductor")
    assert Path(os.environ["TRITON_CACHE_DIR"]).is_dir()
    assert Path(os.environ["TORCHINDUCTOR_CACHE_DIR"]).is_dir()
