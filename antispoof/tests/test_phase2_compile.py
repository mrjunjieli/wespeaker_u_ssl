"""Phase 2 tests: per-rank Triton/Inductor isolation, torch.compile parity, and static-bucket eval."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from transformers import Wav2Vec2BertConfig

from u_ssl_antispoof.data.dataset import DEFAULT_FIXED_FRAME_BUCKETS, bucket_samples_for_frames
from u_ssl_antispoof.data.pcm_store import (
    PCM_IDX_HEADER_STRUCT,
    PCM_IDX_MAGIC,
    PCM_IDX_RECORD_STRUCT,
    PCM_IDX_VERSION,
    _hash_key_u64,
)
from u_ssl_antispoof.evaluation.evaluator import evaluate_split, run_suite_evaluation
from u_ssl_antispoof.models.antispoof_model import USSLAntiSpoofModel
from u_ssl_antispoof.models.detection_heads import ProbitBCEHead
from u_ssl_antispoof.utils.distributed import DistContext, configure_rank_miopen_cache


def _tiny_w2vbert_config() -> Wav2Vec2BertConfig:
    return Wav2Vec2BertConfig(
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=64,
        conv_depthwise_kernel_size=7,
        feature_projection_input_dim=160,
        position_embeddings_type="relative_key",
        left_max_position_embeddings=16,
        right_max_position_embeddings=4,
        layerdrop=0.0,
        apply_spec_augment=False,
        attention_dropout=0.0,
        hidden_dropout=0.0,
        conformer_conv_dropout=0.0,
    )


def _build_tiny_model(
    *,
    head_type: str = "probit_bce",
    frozen_frontend: bool = False,
) -> USSLAntiSpoofModel:
    torch.manual_seed(2026)
    model = USSLAntiSpoofModel(
        custom_w2vbert_config=_tiny_w2vbert_config(),
        frozen_frontend=frozen_frontend,
        head_num=8,
        embed_dim=16,
        compression_dim=8,
        pooling_head_chunk_size=4,
        pooling_checkpoint=False,
        detection_head_type=head_type,
        enable_region=False,
        enable_source=False,
    )
    with torch.no_grad():
        model.pooling.bn_embed.running_mean.copy_(torch.randn_like(model.pooling.bn_embed.running_mean) * 0.2)
        model.pooling.bn_embed.running_var.copy_(torch.rand_like(model.pooling.bn_embed.running_var) + 0.5)
        model.pooling.weights_k.copy_(torch.randn_like(model.pooling.weights_k))
        model.pooling.weights_v.copy_(torch.randn_like(model.pooling.weights_v))
    return model.eval()


def _build_synthetic_pcm_store_and_manifest(
    root: Path,
    *,
    store_name: str,
    utterances: list[tuple[str, int, np.ndarray]],
) -> tuple[Path, Path]:
    pcm_root = root / "pcm"
    store_dir = pcm_root / f"{store_name}.pcm"
    gen_dir = store_dir / "gen0"
    gen_dir.mkdir(parents=True, exist_ok=True)
    (store_dir / "CURRENT").write_text("gen0\n", encoding="utf-8")

    shard_path = gen_dir / "shard_0000.pcm.bin"
    entries: list[tuple[int, bytes, int, int]] = []
    manifest_rows: list[dict[str, Any]] = []

    byte_offset = 0
    with shard_path.open("wb") as sfh:
        for utt_id, label, pcm_i16 in utterances:
            arr = np.ascontiguousarray(pcm_i16, dtype="<i2")
            raw = arr.tobytes()
            sfh.write(raw)
            key_b = utt_id.encode("utf-8")
            entries.append((_hash_key_u64(key_b), key_b, int(arr.size), byte_offset))
            byte_offset += len(raw)
            manifest_rows.append(
                {
                    "utt": utt_id,
                    "label": int(label),
                    "lmdb": store_name,
                    "lmdb_key": utt_id,
                }
            )

    entries.sort(key=lambda x: x[0])
    arena = bytearray()
    packed_records = bytearray()
    for key_hash, key_b, num_samples, off in entries:
        arena_off = len(arena)
        arena.extend(key_b)
        packed_records.extend(
            PCM_IDX_RECORD_STRUCT.pack(
                key_hash, arena_off, len(key_b), num_samples, off, 0, 0
            )
        )

    records_offset = PCM_IDX_HEADER_STRUCT.size
    arena_offset = records_offset + len(packed_records)
    header = PCM_IDX_HEADER_STRUCT.pack(
        PCM_IDX_MAGIC,
        PCM_IDX_VERSION,
        0,
        16000,
        1,
        len(entries),
        records_offset,
        arena_offset,
        len(arena),
        b"\x00" * 8,
    )
    (gen_dir / "index.pcm.idx").write_bytes(header + bytes(packed_records) + bytes(arena))

    store_manifest = {
        "version": PCM_IDX_VERSION,
        "store_name": store_name,
        "sample_rate": 16000,
        "store_sha256": "synthetic_p2_store",
        "shards": [
            {
                "shard_id": 0,
                "filename": "shard_0000.pcm.bin",
                "size_bytes": int(shard_path.stat().st_size),
            }
        ],
    }
    (gen_dir / "manifest.json").write_text(json.dumps(store_manifest), encoding="utf-8")

    manifest_dir = root / "manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = manifest_dir / f"{store_name}.jsonl"
    with manifest_path.open("w", encoding="utf-8") as mfh:
        for row in manifest_rows:
            mfh.write(json.dumps(row) + "\n")

    return pcm_root, manifest_dir


def _make_bucket_spanning_utterances(seed: int = 99) -> list[tuple[str, int, np.ndarray]]:
    """Generate utterances hitting multiple short buckets, exact-4s, and multi-chunk tails (with odd counts)."""
    rng = np.random.default_rng(seed)
    specs = [
        ("u_tiny_b", 0, 300),        # < MIN_SAMPLES -> bucket 48
        ("u_s1_s", 1, 10000),        # ~31 frames -> bucket 48
        ("u_s2_b", 0, 20000),        # ~62 frames -> bucket 80
        ("u_s3_s", 1, 30000),        # ~93 frames -> bucket 112
        ("u_s4_b", 0, 40000),        # ~124 frames -> bucket 144
        ("u_s5_s", 1, 52000),        # ~162 frames -> bucket 176
        ("u_s6_b", 0, 60000),        # ~187 frames -> bucket 199
        ("u_4s_1_b", 0, 64000),      # exact 4s
        ("u_4s_2_s", 1, 64000),      # exact 4s
        ("u_4s_3_b", 0, 64000),      # exact 4s (causes tail padding when batch_size_4s=2)
        ("u_long1_s", 1, 88000),     # 1 exact-4s + 1 short tail
        ("u_long2_b", 0, 120000),    # 2 exact-4s + 1 short tail
    ]
    out: list[tuple[str, int, np.ndarray]] = []
    for name, label, n_smp in specs:
        amp = 7500.0 if label == 0 else 17500.0
        wav = np.clip(rng.normal(0.0, amp, size=(n_smp,)), -32768, 32767).astype(np.int16)
        out.append((name, label, wav))
    return out


def _cpu_ctx() -> DistContext:
    return DistContext(rank=0, local_rank=0, world_size=1, device=torch.device("cpu"), is_distributed=False)


def test_per_rank_triton_and_inductor_cache_isolation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """configure_rank_miopen_cache must isolate MIOpen, Triton, and TorchInductor dirs per local_rank."""
    monkeypatch.setenv("JOB_LOCAL_ROOT", str(tmp_path))

    seen_triton: set[str] = set()
    seen_inductor: set[str] = set()
    seen_miopen: set[str] = set()

    for local_rank in range(4):
        configure_rank_miopen_cache(local_rank)
        expected_root = tmp_path / f"u_ssl_rank{local_rank}"
        miopen_dir = expected_root / "miopen"
        triton_dir = expected_root / "triton"
        inductor_dir = expected_root / "inductor"

        assert os.environ["MIOPEN_USER_DB_PATH"] == str(miopen_dir)
        assert os.environ["MIOPEN_CUSTOM_CACHE_DIR"] == str(miopen_dir)
        assert os.environ["TRITON_CACHE_DIR"] == str(triton_dir)
        assert os.environ["TORCHINDUCTOR_CACHE_DIR"] == str(inductor_dir)

        assert miopen_dir.is_dir()
        assert triton_dir.is_dir()
        assert inductor_dir.is_dir()

        seen_miopen.add(str(miopen_dir))
        seen_triton.add(str(triton_dir))
        seen_inductor.add(str(inductor_dir))

    assert len(seen_miopen) == 4
    assert len(seen_triton) == 4
    assert len(seen_inductor) == 4

    # Verify TorchInductor picks up the isolated env var dynamically.
    from torch._inductor.runtime.cache_dir_utils import cache_dir

    configure_rank_miopen_cache(2)
    assert cache_dir() == str(tmp_path / "u_ssl_rank2" / "inductor")


def test_prepared_detection_cores_zero_graph_breaks():
    """Both all_valid=True and all_valid=False detection cores must trace with 0 graph breaks."""
    model = _build_tiny_model(head_type="probit_bce")
    model.prepare_fast_eval(compile_encoder=False, bf16_weights=False)
    assert model.frontend._prepared_qkv is not None
    assert len(model.frontend._prepared_qkv) == model.frontend.num_layers
    assert isinstance(model.detection_head, ProbitBCEHead)
    assert model.detection_head._prepared_w_eff_sq is not None

    rng = np.random.default_rng(7)
    wav_4s = torch.from_numpy(rng.integers(-32768, 32768, size=(2, 64000), dtype=np.int16))
    with torch.no_grad():
        feats_4s, _ = model.frontend.fbank(wav_4s)
        exp_av = torch._dynamo.explain(model._detection_core_all_valid)(feats_4s)
        assert exp_av.graph_break_count == 0, f"all_valid graph breaks: {exp_av.break_reasons}"

        b_smp = bucket_samples_for_frames(80)
        wav_pad = torch.zeros((2, b_smp), dtype=torch.int16)
        wav_pad[0, :16000] = torch.from_numpy(rng.integers(-32768, 32768, size=(16000,), dtype=np.int16))
        wav_pad[1, :24000] = torch.from_numpy(rng.integers(-32768, 32768, size=(24000,), dtype=np.int16))
        lens_pad = torch.tensor([16000, 24000], dtype=torch.long)
        feats_pad, mask_pad = model.frontend.fbank(wav_pad, lens_pad)
        exp_mk = torch._dynamo.explain(model._detection_core_masked)(feats_pad, mask_pad.bool())
        assert exp_mk.graph_break_count == 0, f"masked graph breaks: {exp_mk.break_reasons}"


def test_prepare_fast_eval_eager_compiled_bf16_parity_and_invalidation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Verify prepare_fast_eval parity (eager, compiled, bf16_weights), zero state_dict drift, and train() reset."""
    monkeypatch.setenv("JOB_LOCAL_ROOT", str(tmp_path))
    configure_rank_miopen_cache(0)
    torch._dynamo.reset()

    model = _build_tiny_model(head_type="probit_bce", frozen_frontend=False)
    keys_before = list(model.state_dict().keys())

    rng = np.random.default_rng(12345)
    # 1. Exact-4s batch (all_valid=True)
    pcm_4s = rng.integers(-32768, 32768, size=(2, 64000), dtype=np.int16)
    wav_4s_i16 = torch.from_numpy(pcm_4s)
    wav_4s_f32 = torch.from_numpy(pcm_4s.astype(np.float32) * (1.0 / 32768.0))
    lens_4s = torch.full((2,), 64000, dtype=torch.long)

    # 2. Fixed-bucket padded batch (T=80 -> 25840 samples, all_valid=False)
    b80_smp = bucket_samples_for_frames(80)
    pcm_b80 = np.zeros((3, b80_smp), dtype=np.int16)
    b80_lens_list = [8000, 18000, 25000]
    for i, n in enumerate(b80_lens_list):
        pcm_b80[i, :n] = rng.integers(-32768, 32768, size=(n,), dtype=np.int16)
    wav_b80_i16 = torch.from_numpy(pcm_b80)
    wav_b80_f32 = torch.from_numpy(pcm_b80.astype(np.float32) * (1.0 / 32768.0))
    lens_b80 = torch.tensor(b80_lens_list, dtype=torch.long)

    # Reference FP32 model.inference()
    ref_4s = model.inference(wav_4s_f32, lens_4s)["det_logits"]
    ref_b80 = model.inference(wav_b80_f32, lens_b80)["det_logits"]

    # Mode A: prepare_fast_eval(compile_encoder=False)
    model.prepare_fast_eval(compile_encoder=False, bf16_weights=False)
    eager_4s = model.inference_detection_fast(wav_4s_i16, lens_4s, all_valid=True)
    eager_b80 = model.inference_detection_fast(wav_b80_i16, lens_b80, all_valid=False)
    assert float((eager_4s - ref_4s).abs().max().item()) < 1e-5
    assert float((eager_b80 - ref_b80).abs().max().item()) < 1e-5
    assert list(model.state_dict().keys()) == keys_before

    # Mode B: prepare_fast_eval(compile_encoder=True)
    model.prepare_fast_eval(compile_encoder=True, compile_mode="default", bf16_weights=False)
    assert model._compiled_det_core_all_valid is not None
    assert model._compiled_det_core_masked is not None
    comp_4s = model.inference_detection_fast(wav_4s_i16, lens_4s, all_valid=True)
    comp_b80 = model.inference_detection_fast(wav_b80_i16, lens_b80, all_valid=False)
    assert float((comp_4s - ref_4s).abs().max().item()) < 1e-4
    assert float((comp_b80 - ref_b80).abs().max().item()) < 1e-4
    assert list(model.state_dict().keys()) == keys_before

    # Mode C: prepare_fast_eval(compile_encoder=True, bf16_weights=True)
    model.prepare_fast_eval(compile_encoder=True, compile_mode="default", bf16_weights=True)
    assert next(model.frontend.encoder.parameters()).dtype == torch.bfloat16
    assert model.frontend.fbank.mel_filters.dtype == torch.float64
    assert model.pooling.pooling_fc.weight.dtype == torch.float32
    assert isinstance(model.detection_head, ProbitBCEHead)
    assert model.detection_head.classifier.weight.dtype == torch.float32
    assert list(model.state_dict().keys()) == keys_before

    bf16_4s = model.inference_detection_fast(wav_4s_i16, lens_4s, all_valid=True)
    bf16_b80 = model.inference_detection_fast(wav_b80_i16, lens_b80, all_valid=False)
    assert bf16_4s.dtype == torch.float32 and torch.isfinite(bf16_4s).all()
    assert bf16_b80.dtype == torch.float32 and torch.isfinite(bf16_b80).all()
    assert float((bf16_4s - ref_4s).abs().max().item()) < 5e-2
    assert float((bf16_b80 - ref_b80).abs().max().item()) < 5e-2

    # train(True) clears compiled wrappers, prepared caches, restores encoder dtype, and backward works
    model.train(True)
    assert model._compiled_det_core_all_valid is None
    assert model._compiled_det_core_masked is None
    assert model.frontend._prepared_qkv is None
    assert model.detection_head._prepared_w_eff_sq is None
    assert next(model.frontend.encoder.parameters()).dtype == torch.float32
    assert list(model.state_dict().keys()) == keys_before

    wav_train = torch.randn(2, 16000)
    labels = torch.tensor([0, 1], dtype=torch.long)
    out = model(wav_train, labels=labels)
    out["det_out"]["loss"].backward()
    assert torch.isfinite(out["det_out"]["loss"])
    assert model.detection_head.classifier.weight.grad is not None
    assert torch.isfinite(model.detection_head.classifier.weight.grad).all()


def test_evaluate_split_fixed_buckets_pad_tail_to_static_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """evaluate_split with fixed 6 buckets + pad_tail_to_static=True (utt_idx==-1) matches fast_eval=False."""
    monkeypatch.setenv("JOB_LOCAL_ROOT", str(tmp_path))
    configure_rank_miopen_cache(0)
    torch._dynamo.reset()

    model = _build_tiny_model(head_type="probit_bce")
    pcm_root, manifest_dir = _build_synthetic_pcm_store_and_manifest(
        tmp_path,
        store_name="synth_p2_buckets",
        utterances=_make_bucket_spanning_utterances(seed=77),
    )
    ctx = _cpu_ctx()

    ref = evaluate_split(
        model,
        "synth_p2_buckets",
        ctx=ctx,
        manifest_root=manifest_dir,
        pcm_roots=(pcm_root,),
        store_registry=None,
        chunk_samples=64000,
        hop_samples=32000,
        fast_eval=False,
        use_bf16=False,
        run_official_asvspoof21=False,
        return_per_utt_scores=True,
    )

    # 1. Fixed 6 buckets + explicit pad_tail_to_static=True (eager)
    res_eager_static = evaluate_split(
        model,
        "synth_p2_buckets",
        ctx=ctx,
        manifest_root=manifest_dir,
        pcm_roots=(pcm_root,),
        store_registry=None,
        chunk_samples=64000,
        hop_samples=32000,
        batch_size_4s=2,
        num_workers=0,
        fast_eval=True,
        fixed_frame_buckets=DEFAULT_FIXED_FRAME_BUCKETS,
        compile_eval=False,
        pad_tail_to_static=True,
        use_bf16=False,
        run_official_asvspoof21=False,
        return_per_utt_scores=True,
    )

    # 2. Fixed 6 buckets + compile_eval=True + explicit pad_tail_to_static=True
    res_compiled_static = evaluate_split(
        model,
        "synth_p2_buckets",
        ctx=ctx,
        manifest_root=manifest_dir,
        pcm_roots=(pcm_root,),
        store_registry=None,
        chunk_samples=64000,
        hop_samples=32000,
        batch_size_4s=2,
        num_workers=0,
        fast_eval=True,
        fixed_frame_buckets=DEFAULT_FIXED_FRAME_BUCKETS,
        compile_eval=True,
        compile_mode="default",
        pad_tail_to_static=True,
        use_bf16=False,
        run_official_asvspoof21=False,
        return_per_utt_scores=True,
    )

    ref_scores = ref["per_utt_raw_scores"]
    for label_name, res in (("eager_static", res_eager_static), ("compiled_static", res_compiled_static)):
        assert res["n"] == ref["n"] == 12
        scores = res["per_utt_raw_scores"]
        assert set(scores.keys()) == set(ref_scores.keys())
        max_diff = max(abs(scores[u] - ref_scores[u]) for u in ref_scores)
        assert max_diff < 1e-4, f"{label_name} max score diff={max_diff:.3e}"
        assert abs(res["detection"]["eer_pct"] - ref["detection"]["eer_pct"]) == 0.0
        assert abs(res["detection"]["cllr"] - ref["detection"]["cllr"]) < 1e-4


def test_unpadded_partial_tail_batches_eager_fallback_zero_recompiles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Unpadded partial tail batches (is_static_batch=False) run eagerly with 0 Dynamo recompiles."""
    monkeypatch.setenv("JOB_LOCAL_ROOT", str(tmp_path))
    configure_rank_miopen_cache(0)
    torch._dynamo.reset()

    model = _build_tiny_model(head_type="probit_bce")
    model.prepare_fast_eval(compile_encoder=True, compile_mode="default", bf16_weights=False)

    rng = np.random.default_rng(5150)
    # 1. Warm up compiled exact-4s core with full static batch (B=2, 64000)
    wav_full = torch.from_numpy(rng.integers(-32768, 32768, size=(2, 64000), dtype=np.int16))
    lens_full = torch.full((2,), 64000, dtype=torch.long)
    out_full = model.inference_detection_fast(wav_full, lens_full, all_valid=True, allow_compiled=True)
    ref_full = model.inference(wav_full.float() / 32768.0, lens_full)["det_logits"]
    assert float((out_full - ref_full).abs().max().item()) < 1e-4

    frames_after_full = int(torch._dynamo.utils.counters["frames"]["total"])
    assert frames_after_full >= 1

    # 2. Run varied partial-tail shapes with allow_compiled=False -> MUST trigger 0 Dynamo frames
    wav_tail_4s = torch.from_numpy(rng.integers(-32768, 32768, size=(1, 64000), dtype=np.int16))
    lens_tail_4s = torch.tensor([64000], dtype=torch.long)
    out_tail_4s = model.inference_detection_fast(
        wav_tail_4s, lens_tail_4s, all_valid=True, allow_compiled=False
    )
    ref_tail_4s = model.inference(wav_tail_4s.float() / 32768.0, lens_tail_4s)["det_logits"]
    assert float((out_tail_4s - ref_tail_4s).abs().max().item()) < 1e-5

    b80_smp = bucket_samples_for_frames(80)
    wav_tail_b80 = torch.zeros((1, b80_smp), dtype=torch.int16)
    wav_tail_b80[0, :18000] = torch.from_numpy(rng.integers(-32768, 32768, size=(18000,), dtype=np.int16))
    lens_tail_b80 = torch.tensor([18000], dtype=torch.long)
    out_tail_b80 = model.inference_detection_fast(
        wav_tail_b80, lens_tail_b80, all_valid=False, allow_compiled=False
    )
    ref_tail_b80 = model.inference(wav_tail_b80.float() / 32768.0, lens_tail_b80)["det_logits"]
    assert float((out_tail_b80 - ref_tail_b80).abs().max().item()) < 1e-5

    assert int(torch._dynamo.utils.counters["frames"]["total"]) == frames_after_full

    # 3. End-to-end evaluate_split with compile_eval=True and default pad_tail_to_static=None:
    #    Full static batches hit compiled core, partial EOF tails hit eager core, 0 extra compiles!
    pcm_root, manifest_dir = _build_synthetic_pcm_store_and_manifest(
        tmp_path,
        store_name="synth_p2_eager_tail",
        utterances=_make_bucket_spanning_utterances(seed=88),
    )
    ctx = _cpu_ctx()
    ref = evaluate_split(
        model,
        "synth_p2_eager_tail",
        ctx=ctx,
        manifest_root=manifest_dir,
        pcm_roots=(pcm_root,),
        store_registry=None,
        chunk_samples=64000,
        hop_samples=32000,
        fast_eval=False,
        use_bf16=False,
        run_official_asvspoof21=False,
        return_per_utt_scores=True,
    )

    seen_calls: list[tuple[tuple[int, ...], bool, bool]] = []
    orig_fast = model.inference_detection_fast

    def _spy_fast(wavs: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        seen_calls.append(
            (tuple(int(d) for d in wavs.shape), bool(kwargs.get("all_valid", False)), bool(kwargs.get("allow_compiled", True)))
        )
        return orig_fast(wavs, *args, **kwargs)

    monkeypatch.setattr(model, "inference_detection_fast", _spy_fast)
    res_compile_default = evaluate_split(
        model,
        "synth_p2_eager_tail",
        ctx=ctx,
        manifest_root=manifest_dir,
        pcm_roots=(pcm_root,),
        store_registry=None,
        chunk_samples=64000,
        hop_samples=32000,
        batch_size_4s=2,
        num_workers=0,
        fast_eval=True,
        fixed_frame_buckets=DEFAULT_FIXED_FRAME_BUCKETS,
        compile_eval=True,
        compile_mode="default",
        use_bf16=False,
        run_official_asvspoof21=False,
        return_per_utt_scores=True,
    )

    static_shapes = {(sh, av) for sh, av, comp in seen_calls if comp}
    eager_tail_calls = [(sh, av) for sh, av, comp in seen_calls if not comp]
    assert len(static_shapes) >= 1, "Expected at least one full static batch (allow_compiled=True)"
    assert len(eager_tail_calls) >= 2, "Expected unpadded partial tail batches (allow_compiled=False)"

    # Only newly encountered static bucket shapes (not already warmed up in step 1) may compile;
    # all unpadded partial tail batches must cause strictly 0 Dynamo frames/recompiles!
    new_static_shapes = static_shapes - {((2, 64000), True)}
    frames_after_split1 = int(torch._dynamo.utils.counters["frames"]["total"])
    assert frames_after_split1 - frames_after_full == len(new_static_shapes)

    # A second pass over the split must trigger strictly 0 additional Dynamo compilations.
    evaluate_split(
        model,
        "synth_p2_eager_tail",
        ctx=ctx,
        manifest_root=manifest_dir,
        pcm_roots=(pcm_root,),
        store_registry=None,
        chunk_samples=64000,
        hop_samples=32000,
        batch_size_4s=2,
        num_workers=0,
        fast_eval=True,
        fixed_frame_buckets=DEFAULT_FIXED_FRAME_BUCKETS,
        compile_eval=True,
        compile_mode="default",
        use_bf16=False,
        run_official_asvspoof21=False,
    )
    assert int(torch._dynamo.utils.counters["frames"]["total"]) == frames_after_split1

    ref_scores = ref["per_utt_raw_scores"]
    got_scores = res_compile_default["per_utt_raw_scores"]
    assert set(got_scores.keys()) == set(ref_scores.keys())
    max_diff = max(abs(got_scores[u] - ref_scores[u]) for u in ref_scores)
    assert max_diff < 1e-4, f"eager-tail compile eval max score diff={max_diff:.3e}"
    assert abs(res_compile_default["detection"]["eer_pct"] - ref["detection"]["eer_pct"]) == 0.0


def test_run_suite_evaluation_prepares_once_and_cli_bucket_parser(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """run_suite_evaluation must call prepare_fast_eval ONCE across multiple splits (zero re-compile)."""
    hf_dir = tmp_path / "tiny_hf_p2"
    hf_dir.mkdir(parents=True, exist_ok=True)
    _tiny_w2vbert_config().save_pretrained(hf_dir)

    cfg: dict[str, Any] = {
        "model": {
            "frontend": {"model_path": str(hf_dir), "frozen": True, "load_pretrained": False},
            "pooling": {"head_num": 4, "embed_dim": 16, "compression_dim": 8, "pooling_head_chunk_size": 2},
            "detection_head": {"type": "probit_bce", "args": {}},
            "enable_region": False,
            "enable_source": False,
        }
    }
    ref_model = USSLAntiSpoofModel(
        w2vbert_path=str(hf_dir),
        load_pretrained_frontend=False,
        frozen_frontend=True,
        head_num=4,
        embed_dim=16,
        compression_dim=8,
        pooling_head_chunk_size=2,
        detection_head_type="probit_bce",
    ).eval()
    ckpt_path = tmp_path / "model.pt"
    torch.save({"model": ref_model.state_dict(), "config": cfg}, ckpt_path)

    pcm_root, manifest_dir = _build_synthetic_pcm_store_and_manifest(
        tmp_path, store_name="sp_one", utterances=_make_bucket_spanning_utterances(seed=1)
    )
    _build_synthetic_pcm_store_and_manifest(
        tmp_path, store_name="sp_two", utterances=_make_bucket_spanning_utterances(seed=2)
    )

    prepare_calls: list[dict[str, Any]] = []
    orig_prepare = USSLAntiSpoofModel.prepare_fast_eval

    def _spy_prepare(self: USSLAntiSpoofModel, **kwargs: Any) -> None:
        prepare_calls.append(dict(kwargs))
        orig_prepare(self, **kwargs)

    monkeypatch.setattr(USSLAntiSpoofModel, "prepare_fast_eval", _spy_prepare)

    summary = run_suite_evaluation(
        ckpt_path,
        ctx=_cpu_ctx(),
        splits=["sp_one", "sp_two"],
        manifest_root=manifest_dir,
        pcm_roots=(pcm_root,),
        store_registry=None,
        batch_size_4s=2,
        num_workers=0,
        fast_eval=True,
        fixed_frame_buckets=DEFAULT_FIXED_FRAME_BUCKETS,
        compile_eval=False,
        bf16_weights=False,
        use_bf16=False,
    )
    assert summary["num_splits_evaluated"] == 2
    assert len(prepare_calls) == 1, f"Expected 1 prepare_fast_eval call across 2 splits, got {len(prepare_calls)}"

    # Verify scripts/eval.py --fixed-buckets parsing
    eval_script_path = Path(__file__).resolve().parents[1] / "scripts" / "eval.py"
    spec = importlib.util.spec_from_file_location("eval_cli_mod", eval_script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod._parse_fixed_buckets("48,80,112,144,176,199") == (48, 80, 112, 144, 176, 199)
    assert mod._parse_fixed_buckets("none") is None
    assert mod._parse_fixed_buckets("NONE") is None
