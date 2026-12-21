"""Multi-rank DDP smoke test verifying 0 unused parameters in both S1 (frozen) and S2 (joint FT + GC)."""
from __future__ import annotations

import math
import os
import socket

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import Wav2Vec2BertConfig

from u_ssl_antispoof.models.antispoof_model import USSLAntiSpoofModel
from u_ssl_antispoof.training.losses import compute_triad_loss
from u_ssl_antispoof.training.trainer import _grad_accum_step_plan, _nullcontext


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _ddp_worker(rank: int, world_size: int, port: int, frozen: bool, use_gc: bool) -> None:
    torch.set_num_threads(1)
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        torch.manual_seed(1234 + rank)
        tiny_cfg = Wav2Vec2BertConfig(
            hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
            intermediate_size=64, conv_depthwise_kernel_size=7,
            feature_projection_input_dim=160, layerdrop=0.0, apply_spec_augment=False,
        )
        model = USSLAntiSpoofModel(
            custom_w2vbert_config=tiny_cfg,
            frozen_frontend=frozen,
            gradient_checkpointing=use_gc,
            layerdrop=0.0,
            head_num=4, embed_dim=16, compression_dim=8, pooling_head_chunk_size=2,
            pooling_checkpoint=True,
            detection_head_type="probit_bce",
            enable_region=True, region_head_args={"hidden_dim": 16, "dilations": [1, 2]},
            enable_source=True, num_source_classes=12, source_head_args={"subcenters": 2, "k_top": 3},
            use_spoof_weighted_source=True,
        )
        # Verify masked_spec_embed was stripped cleanly.
        assert not hasattr(model.frontend.encoder, "masked_spec_embed")

        if torch.cuda.is_available():
            model = nn.SyncBatchNorm.convert_sync_batchnorm(model)
        # STRICT find_unused_parameters=False — DDP raises immediately if ANY trainable param has no grad!
        ddp_model = DDP(model, find_unused_parameters=False, broadcast_buffers=False)
        opt = torch.optim.AdamW([p for p in ddp_model.parameters() if p.requires_grad], lr=1e-3)

        wavs = torch.randn(4, 16000)
        wav_lens = torch.tensor([16000, 12000, 8000, 16000], dtype=torch.long)
        n_frames = ((16000 - 400) // 320) + 1
        batch = {
            "wav": wavs,
            "wav_len": wav_lens,
            "label": torch.tensor([0.0, 0.0, 1.0, 1.0]),
            "detect_mask": torch.ones(4, dtype=torch.bool),
            "region_mask": torch.tensor([True, False, True, True]),
            "frame_targets": torch.cat([torch.zeros(2, n_frames), torch.ones(2, n_frames)], dim=0),
            "method_id": torch.tensor([-1, -1, 2, 5], dtype=torch.long),
            "method_mask": torch.tensor([False, False, True, True]),
        }

        for _ in range(2):
            opt.zero_grad(set_to_none=True)
            out = ddp_model(
                batch["wav"], batch["wav_len"],
                labels=batch["label"], detect_mask=batch["detect_mask"],
                method_id=batch["method_id"], method_mask=batch["method_mask"],
            )
            loss, _ = compute_triad_loss(out, batch)
            assert torch.isfinite(loss)
            loss.backward()
            for name, p in ddp_model.named_parameters():
                if p.requires_grad:
                    assert p.grad is not None, f"Unused trainable param in DDP: {name}"
                    assert torch.isfinite(p.grad).all(), f"Non-finite grad in {name}"
            opt.step()
    finally:
        dist.destroy_process_group()


def test_ddp_zero_unused_params_s1_frozen():
    port = _free_port()
    mp.spawn(_ddp_worker, args=(2, port, True, False), nprocs=2, join=True)


def test_ddp_zero_unused_params_s2_joint_ft_grad_ckpt():
    port = _free_port()
    mp.spawn(_ddp_worker, args=(2, port, False, True), nprocs=2, join=True)


def _ddp_grad_accum_trailing_worker(rank: int, world_size: int, port: int) -> None:
    torch.set_num_threads(1)
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        # 1. Exact mean gradient across 2 ranks & non-divisible trailing window [3, 2] under no_sync().
        torch.manual_seed(77)
        lin = nn.Linear(4, 1, bias=False)
        ddp_lin = DDP(lin, find_unused_parameters=False)
        xs = [torch.tensor([[float(rank + 1) * (i + 1), float(i - rank), 1.0, -0.5]]) for i in range(5)]
        micro_in_window = 0
        grads = []
        for micro_idx, x in enumerate(xs):
            micro_in_window += 1
            is_sync, window_size = _grad_accum_step_plan(micro_idx, len(xs), 3, micro_in_window)
            ctx_mgr = ddp_lin.no_sync() if not is_sync else _nullcontext()
            with ctx_mgr:
                (ddp_lin(x).sum() / float(window_size)).backward()
            if is_sync:
                grads.append(ddp_lin.module.weight.grad.detach().clone())
                ddp_lin.module.weight.grad = None
                micro_in_window = 0
        ref0 = sum(
            torch.tensor([[float(r + 1) * (i + 1), float(i - r), 1.0, -0.5]])
            for r in range(2) for i in range(3)
        ) / 6.0
        ref1 = sum(
            torch.tensor([[float(r + 1) * (i + 1), float(i - r), 1.0, -0.5]])
            for r in range(2) for i in range(3, 5)
        ) / 4.0
        assert len(grads) == 2
        assert torch.allclose(grads[0], ref0, atol=1e-6)
        assert torch.allclose(grads[1], ref1, atol=1e-6)

        # 2. Detection-only USSLAntiSpoofModel with ProbitBCEHead(dropout=0.1) under no_sync() + trailing flush [2, 2, 1].
        torch.manual_seed(99)
        tiny_cfg = Wav2Vec2BertConfig(
            hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
            intermediate_size=64, conv_depthwise_kernel_size=7,
            feature_projection_input_dim=160, layerdrop=0.0, apply_spec_augment=False,
        )
        model = USSLAntiSpoofModel(
            custom_w2vbert_config=tiny_cfg,
            frozen_frontend=True,
            head_num=4, embed_dim=12, compression_dim=6, pooling_head_chunk_size=2,
            pooling_checkpoint=True,
            detection_head_type="probit_bce",
            detection_head_args={"dropout": 0.1},
            enable_region=False,
            enable_source=False,
        )
        ddp = DDP(model, find_unused_parameters=False, broadcast_buffers=False)
        opt = torch.optim.SGD([p for p in ddp.parameters() if p.requires_grad], lr=1e-2)
        opt.zero_grad(set_to_none=True)

        num_batches, grad_accum = 5, 2
        micro_in_window = 0
        opt_steps = 0
        for micro_idx in range(num_batches):
            g = torch.Generator().manual_seed(500 * rank + micro_idx)
            batch = {
                "wav": torch.randn(2, 8000, generator=g),
                "wav_len": torch.tensor([8000, 6400], dtype=torch.long),
                "label": torch.tensor([0.0, 1.0]),
                "detect_mask": torch.ones(2, dtype=torch.bool),
                "method_id": torch.tensor([-1, -1], dtype=torch.long),
                "method_mask": torch.zeros(2, dtype=torch.bool),
            }
            micro_in_window += 1
            is_sync, window_size = _grad_accum_step_plan(micro_idx, num_batches, grad_accum, micro_in_window)
            ctx_mgr = ddp.no_sync() if not is_sync else _nullcontext()
            with ctx_mgr:
                out = ddp(
                    batch["wav"], batch["wav_len"],
                    labels=batch["label"], detect_mask=batch["detect_mask"],
                )
                loss, _ = compute_triad_loss(out, batch)
                (loss / float(window_size)).backward()
            if is_sync:
                for name, p in ddp.named_parameters():
                    if p.requires_grad:
                        assert p.grad is not None, f"Unused param {name}"
                        assert torch.isfinite(p.grad).all(), f"Non-finite grad {name}"
                        g_ref = p.grad.clone()
                        dist.broadcast(g_ref, src=0)
                        assert torch.allclose(p.grad, g_ref, atol=1e-5, rtol=1e-5), f"Rank grad mismatch {name}"
                opt.step()
                opt.zero_grad(set_to_none=True)
                micro_in_window = 0
                opt_steps += 1
        assert micro_in_window == 0
        assert opt_steps == math.ceil(num_batches / grad_accum)
    finally:
        dist.destroy_process_group()


def test_ddp_grad_accum_trailing_flush_and_probit_dropout():
    port = _free_port()
    mp.spawn(_ddp_grad_accum_trailing_worker, args=(2, port), nprocs=2, join=True)
