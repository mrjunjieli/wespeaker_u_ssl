"""End-to-end equivalence and optimization tests for the Phase 1 fast evaluator."""
from __future__ import annotations

import json
from pathlib import Path
import socket
from typing import Any

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from transformers import Wav2Vec2BertConfig

from u_ssl_antispoof.data.pcm_store import (
    PCM_IDX_HEADER_STRUCT,
    PCM_IDX_MAGIC,
    PCM_IDX_RECORD_STRUCT,
    PCM_IDX_VERSION,
    _hash_key_u64,
)
from u_ssl_antispoof.evaluation.calibration import ScoreCalibrator
import u_ssl_antispoof.evaluation.evaluator as evaluator_mod
from u_ssl_antispoof.evaluation.evaluator import evaluate_split, run_suite_evaluation
from u_ssl_antispoof.models.antispoof_model import USSLAntiSpoofModel
from u_ssl_antispoof.utils.distributed import DistContext


def _tiny_w2vbert_config() -> Wav2Vec2BertConfig:
    return Wav2Vec2BertConfig(
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=64,
        conv_depthwise_kernel_size=7,
        feature_projection_input_dim=160,
        layerdrop=0.0,
        apply_spec_augment=False,
    )


def _build_synthetic_pcm_store_and_manifest(
    root: Path,
    *,
    store_name: str,
    utterances: list[tuple[str, int, np.ndarray, dict[str, Any] | None]],
) -> tuple[Path, Path]:
    """Create a valid PCM v2 store (<root>/<store_name>.pcm) + JSONL manifest."""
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
        for utt_id, label, pcm_i16, extra in utterances:
            arr = np.ascontiguousarray(pcm_i16, dtype="<i2")
            raw = arr.tobytes()
            sfh.write(raw)
            key_b = utt_id.encode("utf-8")
            entries.append((_hash_key_u64(key_b), key_b, int(arr.size), byte_offset))
            byte_offset += len(raw)
            row: dict[str, Any] = {
                "utt": utt_id,
                "label": int(label),
                "lmdb": store_name,
                "lmdb_key": utt_id,
            }
            if extra:
                row.update(extra)
            manifest_rows.append(row)

    entries.sort(key=lambda x: x[0])
    arena = bytearray()
    packed_records = bytearray()
    for key_hash, key_b, num_samples, off in entries:
        arena_off = len(arena)
        arena.extend(key_b)
        packed_records.extend(
            PCM_IDX_RECORD_STRUCT.pack(
                key_hash,
                arena_off,
                len(key_b),
                num_samples,
                off,
                0,
                0,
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
        "store_sha256": "synthetic_test_store",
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


def _make_diverse_utterances(seed: int = 123) -> list[tuple[str, int, np.ndarray, dict[str, Any] | None]]:
    """Generate short (<4s, including <MIN_SAMPLES), exact-4s, and multi-chunk long (>4s, e.g. 9.5s) utterances."""
    rng = np.random.default_rng(seed)
    specs = [
        # (name, label, num_samples)
        ("utt_tiny_bona", 0, 200),         # < MIN_SAMPLES (400)
        ("utt_short1_bona", 0, 16000),     # 1.0s
        ("utt_short2_spoof", 1, 24000),    # 1.5s
        ("utt_short3_bona", 0, 48000),     # 3.0s
        ("utt_exact4s_1_bona", 0, 64000),  # exact 4.0s
        ("utt_exact4s_2_spoof", 1, 64000), # exact 4.0s
        ("utt_exact4s_3_bona", 0, 64000),  # exact 4.0s
        ("utt_exact4s_4_spoof", 1, 64000), # exact 4.0s
        ("utt_long1_spoof", 1, 80000),     # 5.0s (2 chunks)
        ("utt_long2_bona", 0, 112000),     # 7.0s (3 chunks)
        ("utt_long3_spoof", 1, 152000),    # 9.5s (4 chunks)
        ("utt_long4_spoof", 1, 160000),    # 10.0s (4 chunks)
    ]
    out: list[tuple[str, int, np.ndarray, dict[str, Any] | None]] = []
    for name, label, n_smp in specs:
        amp = 8000.0 if label == 0 else 18000.0
        wav = np.clip(rng.normal(0.0, amp, size=(n_smp,)), -32768, 32767).astype(np.int16)
        out.append((name, label, wav, None))
    return out


def _cpu_ctx() -> DistContext:
    return DistContext(rank=0, local_rank=0, world_size=1, device=torch.device("cpu"), is_distributed=False)


def test_fast_vs_legacy_evaluate_split_parity(tmp_path: Path):
    """Fast batched detection eval must match legacy infer_utterance_chunked on raw_score, EER, and Cllr."""
    torch.manual_seed(7)
    model = USSLAntiSpoofModel(
        custom_w2vbert_config=_tiny_w2vbert_config(),
        frozen_frontend=True,
        head_num=4,
        embed_dim=16,
        compression_dim=8,
        pooling_head_chunk_size=2,
        detection_head_type="probit_bce",
        enable_region=False,
        enable_source=False,
    ).eval()

    pcm_root, manifest_dir = _build_synthetic_pcm_store_and_manifest(
        tmp_path,
        store_name="synth_det",
        utterances=_make_diverse_utterances(seed=42),
    )
    ctx = _cpu_ctx()

    calibrators: list[ScoreCalibrator | None] = [
        None,
        ScoreCalibrator(scale=1.65, shift=-0.35),
        ScoreCalibrator(scale=0.0, shift=0.15),
    ]
    for cal in calibrators:
        ref = evaluate_split(
            model,
            "synth_det",
            ctx=ctx,
            manifest_root=manifest_dir,
            pcm_roots=(pcm_root,),
            store_registry=None,
            chunk_samples=64000,
            hop_samples=32000,
            fast_eval=False,
            use_bf16=False,
            calibrator=cal,
            run_official_asvspoof21=False,
            return_per_utt_scores=True,
        )
        fast = evaluate_split(
            model,
            "synth_det",
            ctx=ctx,
            manifest_root=manifest_dir,
            pcm_roots=(pcm_root,),
            store_registry=None,
            chunk_samples=64000,
            hop_samples=32000,
            batch_size_4s=2,
            num_workers=0,
            fast_eval=True,
            use_bf16=False,
            calibrator=cal,
            run_official_asvspoof21=False,
            return_per_utt_scores=True,
        )

        assert fast["n"] == ref["n"] == 12
        ref_scores = ref["per_utt_raw_scores"]
        fast_scores = fast["per_utt_raw_scores"]
        assert set(fast_scores.keys()) == set(ref_scores.keys())
        max_diff = max(abs(fast_scores[u] - ref_scores[u]) for u in ref_scores)
        assert max_diff < 1e-4, f"Per-utterance raw_score drift too large: {max_diff:.3e}"

        assert abs(fast["detection"]["eer_pct"] - ref["detection"]["eer_pct"]) == 0.0
        assert abs(fast["detection"]["raw_eer_pct"] - ref["detection"]["raw_eer_pct"]) == 0.0
        assert abs(fast["detection"]["cllr"] - ref["detection"]["cllr"]) < 1e-4
        assert abs(fast["detection"]["min_cllr"] - ref["detection"]["min_cllr"]) < 1e-4


def test_p2_redundant_detection_metrics_eliminated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """evaluate_split must call detection_metrics once (never twice) and use eer() only when scale == 0."""
    torch.manual_seed(11)
    model = USSLAntiSpoofModel(
        custom_w2vbert_config=_tiny_w2vbert_config(),
        frozen_frontend=True,
        head_num=4,
        embed_dim=16,
        compression_dim=8,
        pooling_head_chunk_size=2,
        detection_head_type="probit_bce",
        enable_region=False,
        enable_source=False,
    ).eval()

    pcm_root, manifest_dir = _build_synthetic_pcm_store_and_manifest(
        tmp_path,
        store_name="synth_p2",
        utterances=_make_diverse_utterances(seed=11),
    )

    calls = {"detection_metrics": 0, "eer": 0}
    orig_det = evaluator_mod.detection_metrics
    orig_eer = evaluator_mod.eer

    def _spy_det(*args: Any, **kwargs: Any) -> dict[str, Any]:
        calls["detection_metrics"] += 1
        return orig_det(*args, **kwargs)

    def _spy_eer(*args: Any, **kwargs: Any) -> float:
        calls["eer"] += 1
        return orig_eer(*args, **kwargs)

    monkeypatch.setattr(evaluator_mod, "detection_metrics", _spy_det)
    monkeypatch.setattr(evaluator_mod, "eer", _spy_eer)

    ctx = _cpu_ctx()

    # 1. Uncalibrated -> 1 detection_metrics call, 0 direct eer calls.
    res_none = evaluate_split(
        model,
        "synth_p2",
        ctx=ctx,
        manifest_root=manifest_dir,
        pcm_roots=(pcm_root,),
        store_registry=None,
        fast_eval=True,
        use_bf16=False,
        calibrator=None,
        run_official_asvspoof21=False,
    )
    assert calls["detection_metrics"] == 1
    assert calls["eer"] == 0
    assert res_none["detection"]["raw_eer_pct"] == res_none["detection"]["eer_pct"]

    # 2. Positive-scale calibrator -> 1 detection_metrics call, 0 direct eer calls.
    calls["detection_metrics"] = 0
    calls["eer"] = 0
    res_pos = evaluate_split(
        model,
        "synth_p2",
        ctx=ctx,
        manifest_root=manifest_dir,
        pcm_roots=(pcm_root,),
        store_registry=None,
        fast_eval=True,
        use_bf16=False,
        calibrator=ScoreCalibrator(scale=2.0, shift=-1.0),
        run_official_asvspoof21=False,
    )
    assert calls["detection_metrics"] == 1
    assert calls["eer"] == 0
    assert res_pos["detection"]["raw_eer_pct"] == res_pos["detection"]["eer_pct"]

    # 3. Zero-scale calibrator -> 1 detection_metrics call + 1 direct eer() call for raw_eer_pct.
    calls["detection_metrics"] = 0
    calls["eer"] = 0
    res_zero = evaluate_split(
        model,
        "synth_p2",
        ctx=ctx,
        manifest_root=manifest_dir,
        pcm_roots=(pcm_root,),
        store_registry=None,
        fast_eval=True,
        use_bf16=False,
        calibrator=ScoreCalibrator(scale=0.0, shift=0.5),
        run_official_asvspoof21=False,
    )
    assert calls["detection_metrics"] == 1
    assert calls["eer"] == 1
    assert res_zero["detection"]["raw_eer_pct"] == res_none["detection"]["eer_pct"]


def test_triad_model_automatically_uses_legacy_fallback(tmp_path: Path):
    """When enable_region=True or enable_source=True, fast_eval=True must cleanly fall back to infer_utterance_chunked."""
    torch.manual_seed(19)
    vocab = ["sysA", "sysB", "sysC", "sysD"]
    model = USSLAntiSpoofModel(
        custom_w2vbert_config=_tiny_w2vbert_config(),
        frozen_frontend=True,
        head_num=4,
        embed_dim=16,
        compression_dim=8,
        pooling_head_chunk_size=2,
        detection_head_type="probit_bce",
        enable_region=True,
        region_head_args={"hidden_dim": 16, "dilations": [1, 2]},
        enable_source=True,
        num_source_classes=len(vocab),
        source_head_args={"subcenters": 2, "k_top": 2},
    ).eval()

    rng = np.random.default_rng(19)
    utts = [
        ("t_bona_1", 0, rng.integers(-8000, 8000, size=32000, dtype=np.int16), {"region_spans": []}),
        ("t_bona_2", 0, rng.integers(-8000, 8000, size=64000, dtype=np.int16), {"region_spans": []}),
        (
            "t_spoof_1",
            1,
            rng.integers(-16000, 16000, size=48000, dtype=np.int16),
            {"region_spans": [[0.5, 2.0]], "source_system": "sysA"},
        ),
        (
            "t_spoof_2",
            1,
            rng.integers(-16000, 16000, size=80000, dtype=np.int16),
            {"region_spans": [[1.0, 3.5]], "source_system": "unseen_sys"},
        ),
    ]
    pcm_root, manifest_dir = _build_synthetic_pcm_store_and_manifest(
        tmp_path, store_name="synth_triad", utterances=utts
    )
    ctx = _cpu_ctx()

    res_fast_flag = evaluate_split(
        model,
        "synth_triad",
        ctx=ctx,
        manifest_root=manifest_dir,
        pcm_roots=(pcm_root,),
        store_registry=None,
        fast_eval=True,
        use_bf16=False,
        method_vocab=vocab,
        run_official_asvspoof21=False,
    )
    res_legacy = evaluate_split(
        model,
        "synth_triad",
        ctx=ctx,
        manifest_root=manifest_dir,
        pcm_roots=(pcm_root,),
        store_registry=None,
        fast_eval=False,
        use_bf16=False,
        method_vocab=vocab,
        run_official_asvspoof21=False,
    )
    assert "region" in res_fast_flag and "attribution" in res_fast_flag
    assert res_fast_flag["detection"]["eer_pct"] == res_legacy["detection"]["eer_pct"]
    assert res_fast_flag["region"]["frame_f1"] == res_legacy["region"]["frame_f1"]
    assert res_fast_flag["attribution"] == res_legacy["attribution"]


def test_run_suite_evaluation_single_load_no_pretrained_and_deterministic_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """run_suite_evaluation must load checkpoint ONCE, force load_pretrained=False, and keep deterministic split order."""
    torch.manual_seed(33)
    hf_dir = tmp_path / "tiny_hf_cfg_only"
    hf_dir.mkdir(parents=True, exist_ok=True)
    # Save ONLY config.json (no weights file!). If load_pretrained=True were ever passed,
    # Wav2Vec2BertModel.from_pretrained(hf_dir) would raise an OSError.
    _tiny_w2vbert_config().save_pretrained(hf_dir)

    cfg: dict[str, Any] = {
        "model": {
            "frontend": {
                "model_path": str(hf_dir),
                "frozen": True,
                "load_pretrained": True,  # Intentionally True in checkpoint config!
            },
            "pooling": {
                "head_num": 4,
                "embed_dim": 16,
                "compression_dim": 8,
                "pooling_head_chunk_size": 2,
            },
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
        enable_region=False,
        enable_source=False,
    ).eval()

    ckpt_path = tmp_path / "model.pt"
    torch.save({"model": ref_model.state_dict(), "config": cfg, "epoch": 1, "global_step": 10}, ckpt_path)

    pcm_root_a, manifest_dir = _build_synthetic_pcm_store_and_manifest(
        tmp_path, store_name="split_alpha", utterances=_make_diverse_utterances(seed=101)
    )
    _build_synthetic_pcm_store_and_manifest(
        tmp_path, store_name="split_beta", utterances=_make_diverse_utterances(seed=202)
    )

    torch_load_calls = 0
    orig_torch_load = torch.load

    def _spy_torch_load(*args: Any, **kwargs: Any) -> Any:
        nonlocal torch_load_calls
        torch_load_calls += 1
        return orig_torch_load(*args, **kwargs)

    seen_load_pretrained: list[bool] = []
    orig_build = evaluator_mod.build_model_from_config

    def _spy_build(c: dict[str, Any], *args: Any, **kwargs: Any) -> USSLAntiSpoofModel:
        seen_load_pretrained.append(bool(c["model"]["frontend"]["load_pretrained"]))
        return orig_build(c, *args, **kwargs)

    monkeypatch.setattr(torch, "load", _spy_torch_load)
    monkeypatch.setattr(evaluator_mod, "build_model_from_config", _spy_build)

    out_json = tmp_path / "suite_out.json"
    summary = run_suite_evaluation(
        ckpt_path,
        ctx=_cpu_ctx(),
        splits=["split_beta", "split_alpha"],
        manifest_root=manifest_dir,
        pcm_roots=(pcm_root_a,),
        store_registry=None,
        batch_size_4s=2,
        num_workers=0,
        fast_eval=True,
        use_bf16=False,
        out_json=out_json,
    )

    assert torch_load_calls == 1, f"Expected exactly 1 torch.load call, got {torch_load_calls}"
    assert seen_load_pretrained == [False], f"Expected load_pretrained=False, got {seen_load_pretrained}"
    assert list(summary["splits"].keys()) == ["split_beta", "split_alpha"]
    assert summary["num_splits_evaluated"] == 2
    assert out_json.is_file()
    written = json.loads(out_json.read_text(encoding="utf-8"))
    assert list(written["splits"].keys()) == ["split_beta", "split_alpha"]


def test_run_suite_evaluation_propagates_scoring_exception_fail_fast(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Exceptions in background ThreadPoolExecutor scoring must propagate cleanly without hanging."""
    torch.manual_seed(44)
    hf_dir = tmp_path / "tiny_hf_err"
    hf_dir.mkdir(parents=True, exist_ok=True)
    _tiny_w2vbert_config().save_pretrained(hf_dir)

    cfg: dict[str, Any] = {
        "model": {
            "frontend": {"model_path": str(hf_dir), "frozen": True, "load_pretrained": True},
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
    ckpt_path = tmp_path / "model_err.pt"
    torch.save({"model": ref_model.state_dict(), "config": cfg}, ckpt_path)

    pcm_root, manifest_dir = _build_synthetic_pcm_store_and_manifest(
        tmp_path, store_name="err_split_1", utterances=_make_diverse_utterances(seed=55)
    )
    _build_synthetic_pcm_store_and_manifest(
        tmp_path, store_name="err_split_2", utterances=_make_diverse_utterances(seed=66)
    )

    def _boom(**kwargs: Any) -> dict[str, Any]:
        raise RuntimeError(f"boom on {kwargs['split_name']}")

    monkeypatch.setattr(evaluator_mod, "_compute_split_metrics", _boom)

    with pytest.raises(RuntimeError, match="boom on err_split_1"):
        run_suite_evaluation(
            ckpt_path,
            ctx=_cpu_ctx(),
            splits=["err_split_1", "err_split_2"],
            manifest_root=manifest_dir,
            pcm_roots=(pcm_root,),
            store_registry=None,
            batch_size_4s=2,
            num_workers=0,
            fast_eval=True,
            use_bf16=False,
        )


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _gloo_fast_eval_worker(
    rank: int,
    world_size: int,
    port: int,
    state_dict_path: str,
    pcm_root_str: str,
    manifest_dir_str: str,
    out_file_str: str,
) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    try:
        model = USSLAntiSpoofModel(
            custom_w2vbert_config=_tiny_w2vbert_config(),
            frozen_frontend=True,
            head_num=4,
            embed_dim=16,
            compression_dim=8,
            pooling_head_chunk_size=2,
            detection_head_type="probit_bce",
            enable_region=False,
            enable_source=False,
        ).eval()
        model.load_state_dict(torch.load(state_dict_path, map_location="cpu", weights_only=True))
        ctx = DistContext(
            rank=rank,
            local_rank=rank,
            world_size=world_size,
            device=torch.device("cpu"),
            is_distributed=True,
        )
        res = evaluate_split(
            model,
            "synth_dist",
            ctx=ctx,
            manifest_root=Path(manifest_dir_str),
            pcm_roots=(Path(pcm_root_str),),
            store_registry=None,
            chunk_samples=64000,
            hop_samples=32000,
            batch_size_4s=2,
            num_workers=0,
            fast_eval=True,
            use_bf16=False,
            run_official_asvspoof21=False,
            return_per_utt_scores=True,
        )
        if rank == 0:
            Path(out_file_str).write_text(json.dumps(res), encoding="utf-8")
        else:
            assert res == {}
    finally:
        dist.destroy_process_group()


def test_distributed_fast_eval_gloo_matches_single_rank(tmp_path: Path):
    """2-rank Gloo dist.gather fast eval must match single-rank legacy eval per utterance."""
    torch.manual_seed(77)
    model = USSLAntiSpoofModel(
        custom_w2vbert_config=_tiny_w2vbert_config(),
        frozen_frontend=True,
        head_num=4,
        embed_dim=16,
        compression_dim=8,
        pooling_head_chunk_size=2,
        detection_head_type="probit_bce",
        enable_region=False,
        enable_source=False,
    ).eval()

    pcm_root, manifest_dir = _build_synthetic_pcm_store_and_manifest(
        tmp_path,
        store_name="synth_dist",
        utterances=_make_diverse_utterances(seed=77),
    )

    ref = evaluate_split(
        model,
        "synth_dist",
        ctx=_cpu_ctx(),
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

    sd_path = tmp_path / "sd.pt"
    torch.save(model.state_dict(), sd_path)
    out_file = tmp_path / "dist_res.json"
    port = _find_free_port()

    mp.spawn(
        _gloo_fast_eval_worker,
        args=(2, port, str(sd_path), str(pcm_root), str(manifest_dir), str(out_file)),
        nprocs=2,
        join=True,
    )

    dist_res = json.loads(out_file.read_text(encoding="utf-8"))
    assert dist_res["n"] == ref["n"] == 12
    ref_scores = ref["per_utt_raw_scores"]
    dist_scores = dist_res["per_utt_raw_scores"]
    assert set(dist_scores.keys()) == set(ref_scores.keys())
    max_diff = max(abs(dist_scores[u] - ref_scores[u]) for u in ref_scores)
    assert max_diff < 1e-4, f"Distributed fast eval drift: {max_diff:.3e}"
    assert abs(dist_res["detection"]["eer_pct"] - ref["detection"]["eer_pct"]) == 0.0
