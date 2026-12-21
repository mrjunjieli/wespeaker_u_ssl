"""Unit tests for Phase 2.5 persistent torch.compile cache and eval_cache_root plumbing."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
from typing import Any

import numpy as np
import pytest
import torch
from transformers import Wav2Vec2BertConfig

from u_ssl_antispoof.data.dataset import FastEvalSplitPlan
from u_ssl_antispoof.data.eval_cache import DEFAULT_EVAL_CACHE_ROOT
from u_ssl_antispoof.data.pcm_store import (
    PCM_IDX_HEADER_STRUCT,
    PCM_IDX_MAGIC,
    PCM_IDX_RECORD_STRUCT,
    PCM_IDX_VERSION,
    _hash_key_u64,
)
from u_ssl_antispoof.evaluation.evaluator import evaluate_split, run_suite_evaluation
from u_ssl_antispoof.models.antispoof_model import USSLAntiSpoofModel
from u_ssl_antispoof.utils.distributed import (
    DistContext,
    _persistent_compile_cache_tag,
    configure_rank_miopen_cache,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_eval_cli_module():
    eval_script_path = REPO_ROOT / "scripts" / "eval.py"
    spec = importlib.util.spec_from_file_location("eval_cli_p25_mod", eval_script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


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


def _build_synthetic_store_and_manifest(
    root: Path,
    *,
    store_name: str,
    seed: int = 13,
) -> tuple[Path, Path]:
    pcm_root = root / "pcm"
    store_dir = pcm_root / f"{store_name}.pcm"
    gen_dir = store_dir / "gen0"
    gen_dir.mkdir(parents=True, exist_ok=True)
    (store_dir / "CURRENT").write_text("gen0\n", encoding="utf-8")

    rng = np.random.default_rng(seed)
    utterances = [
        ("utt_bona_1", 0, rng.integers(-8000, 8000, size=(16000,), dtype=np.int16)),
        ("utt_spoof_1", 1, rng.integers(-16000, 16000, size=(32000,), dtype=np.int16)),
        ("utt_bona_2", 0, rng.integers(-8000, 8000, size=(64000,), dtype=np.int16)),
        ("utt_spoof_2", 1, rng.integers(-16000, 16000, size=(64000,), dtype=np.int16)),
    ]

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
        "store_sha256": f"synth_{store_name}",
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


def _cpu_ctx() -> DistContext:
    return DistContext(rank=0, local_rank=0, world_size=1, device=torch.device("cpu"), is_distributed=False)


def test_configure_rank_miopen_cache_persistent_routing_and_fx_graph_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """PERSISTENT_COMPILE_CACHE=1 routes Triton/Inductor to version-scoped persistent root while MIOpen stays local."""
    job_root = tmp_path / "job_local"
    persist_root = tmp_path / "persist_compile"
    monkeypatch.setenv("JOB_LOCAL_ROOT", str(job_root))
    monkeypatch.setenv("PERSISTENT_COMPILE_CACHE", "1")
    monkeypatch.setenv("PERSISTENT_COMPILE_CACHE_ROOT", str(persist_root))
    monkeypatch.delenv("COMPILE_CACHE_ROOT", raising=False)
    monkeypatch.delenv("TORCHINDUCTOR_FX_GRAPH_CACHE", raising=False)

    expected_tag = _persistent_compile_cache_tag()
    assert expected_tag.startswith("pt")
    assert "_hip" in expected_tag
    assert "/" not in expected_tag and "+" not in expected_tag

    seen_triton: set[str] = set()
    seen_inductor: set[str] = set()
    for local_rank in (0, 3, 7):
        configure_rank_miopen_cache(local_rank)
        expected_miopen = job_root / f"u_ssl_rank{local_rank}" / "miopen"
        expected_triton = persist_root / expected_tag / f"rank_{local_rank}" / "triton"
        expected_inductor = persist_root / expected_tag / f"rank_{local_rank}" / "inductor"

        assert os.environ["MIOPEN_USER_DB_PATH"] == str(expected_miopen)
        assert os.environ["MIOPEN_CUSTOM_CACHE_DIR"] == str(expected_miopen)
        assert os.environ["TRITON_CACHE_DIR"] == str(expected_triton)
        assert os.environ["TORCHINDUCTOR_CACHE_DIR"] == str(expected_inductor)
        assert os.environ["TORCHINDUCTOR_FX_GRAPH_CACHE"] == "1"

        assert expected_miopen.is_dir()
        assert expected_triton.is_dir()
        assert expected_inductor.is_dir()
        seen_triton.add(str(expected_triton))
        seen_inductor.add(str(expected_inductor))

    assert len(seen_triton) == 3
    assert len(seen_inductor) == 3

    # Explicit TORCHINDUCTOR_FX_GRAPH_CACHE override is preserved via setdefault.
    monkeypatch.setenv("TORCHINDUCTOR_FX_GRAPH_CACHE", "0")
    configure_rank_miopen_cache(1)
    assert os.environ["TORCHINDUCTOR_FX_GRAPH_CACHE"] == "0"


def test_configure_rank_miopen_cache_ephemeral_default_and_disabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """When PERSISTENT_COMPILE_CACHE is unset, 0, or root is empty, Triton/Inductor stay under JOB_LOCAL_ROOT."""
    job_root = tmp_path / "job_local"
    persist_root = tmp_path / "persist_compile"
    monkeypatch.setenv("JOB_LOCAL_ROOT", str(job_root))
    monkeypatch.delenv("COMPILE_CACHE_ROOT", raising=False)

    # Case 1: unset (default)
    monkeypatch.delenv("PERSISTENT_COMPILE_CACHE", raising=False)
    monkeypatch.setenv("PERSISTENT_COMPILE_CACHE_ROOT", str(persist_root))
    monkeypatch.delenv("TORCHINDUCTOR_FX_GRAPH_CACHE", raising=False)
    configure_rank_miopen_cache(2)
    assert os.environ["MIOPEN_USER_DB_PATH"] == str(job_root / "u_ssl_rank2" / "miopen")
    assert os.environ["TRITON_CACHE_DIR"] == str(job_root / "u_ssl_rank2" / "triton")
    assert os.environ["TORCHINDUCTOR_CACHE_DIR"] == str(job_root / "u_ssl_rank2" / "inductor")
    assert "TORCHINDUCTOR_FX_GRAPH_CACHE" not in os.environ

    # Case 2: explicitly disabled (PERSISTENT_COMPILE_CACHE=0) even with roots set
    monkeypatch.setenv("PERSISTENT_COMPILE_CACHE", "0")
    monkeypatch.setenv("PERSISTENT_COMPILE_CACHE_ROOT", str(persist_root))
    monkeypatch.setenv("COMPILE_CACHE_ROOT", str(tmp_path / "legacy"))
    configure_rank_miopen_cache(4)
    assert os.environ["TRITON_CACHE_DIR"] == str(job_root / "u_ssl_rank4" / "triton")
    assert os.environ["TORCHINDUCTOR_CACHE_DIR"] == str(job_root / "u_ssl_rank4" / "inductor")
    assert "TORCHINDUCTOR_FX_GRAPH_CACHE" not in os.environ

    # Case 3: PERSISTENT_COMPILE_CACHE=1 with empty root falls back to ephemeral
    monkeypatch.setenv("PERSISTENT_COMPILE_CACHE", "1")
    monkeypatch.setenv("PERSISTENT_COMPILE_CACHE_ROOT", "   ")
    monkeypatch.delenv("COMPILE_CACHE_ROOT", raising=False)
    configure_rank_miopen_cache(5)
    assert os.environ["TRITON_CACHE_DIR"] == str(job_root / "u_ssl_rank5" / "triton")
    assert os.environ["TORCHINDUCTOR_CACHE_DIR"] == str(job_root / "u_ssl_rank5" / "inductor")
    assert "TORCHINDUCTOR_FX_GRAPH_CACHE" not in os.environ


def test_persistent_compile_cache_tag_sanitization(monkeypatch: pytest.MonkeyPatch):
    """Tag sanitization replaces filesystem-unsafe characters and handles hip=None -> cpu."""
    monkeypatch.setattr(torch, "__version__", "2.7.0+rocm6.2.4/dev")
    monkeypatch.setattr(torch.version, "hip", "6.2.41134-abc/123")
    assert _persistent_compile_cache_tag() == "pt2.7.0_rocm6.2.4_dev_hip6.2.41134-abc_123"

    monkeypatch.setattr(torch, "__version__", "2.7.0+cpu")
    monkeypatch.setattr(torch.version, "hip", None)
    assert _persistent_compile_cache_tag() == "pt2.7.0_cpu_hipcpu"


def test_lumi_common_exports_persistent_compile_cache_env(tmp_path: Path):
    """lumi_init_env exports PERSISTENT_COMPILE_CACHE, PERSISTENT_COMPILE_CACHE_ROOT, and FX graph cache."""
    fake_sif = tmp_path / "dummy.sif"
    fake_sif.write_bytes(b"sif")
    custom_persist = tmp_path / "custom_compile_cache"
    lumi_common = REPO_ROOT / "slurm" / "lib" / "lumi_common.sh"

    env_default = os.environ.copy()
    for k in (
        "PERSISTENT_COMPILE_CACHE",
        "PERSISTENT_COMPILE_CACHE_ROOT",
        "TORCHINDUCTOR_FX_GRAPH_CACHE",
        "JOB_LOCAL_ROOT",
    ):
        env_default.pop(k, None)
    env_default["SIF_IMAGE"] = str(fake_sif)
    env_default["SLURM_TMPDIR"] = str(tmp_path / "slurm_tmp")
    env_default["PERSISTENT_COMPILE_CACHE_ROOT"] = str(custom_persist)

    cmd = (
        f'source "{lumi_common}" && lumi_init_env "test_p25" && '
        'printf "%s\\n%s\\n%s\\n%s\\n%s\\n" '
        '"${PERSISTENT_COMPILE_CACHE}" "${PERSISTENT_COMPILE_CACHE_ROOT}" '
        '"${TORCHINDUCTOR_FX_GRAPH_CACHE:-UNSET}" "${JOB_LOCAL_ROOT}" "${HOME}"'
    )
    out = subprocess.check_output(["bash", "-c", cmd], env=env_default, text=True).splitlines()
    assert out[0] == "1"
    assert out[1] == str(custom_persist)
    assert out[2] == "1"
    assert out[3].startswith(str(tmp_path / "slurm_tmp" / "test_p25_"))
    assert out[4] == f"{out[3]}/home"
    assert custom_persist.is_dir()

    # Disabled mode does not force TORCHINDUCTOR_FX_GRAPH_CACHE=1
    env_off = env_default.copy()
    env_off["PERSISTENT_COMPILE_CACHE"] = "0"
    out_off = subprocess.check_output(["bash", "-c", cmd], env=env_off, text=True).splitlines()
    assert out_off[0] == "0"
    assert out_off[2] == "UNSET"


def test_eval_cache_root_plumbing_in_evaluate_split_and_suite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """evaluate_split and run_suite_evaluation forward eval_cache_root (default, custom Path, None) to FastEvalSplitPlan.build."""
    torch.manual_seed(17)
    hf_dir = tmp_path / "tiny_hf"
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
    model = USSLAntiSpoofModel(
        w2vbert_path=str(hf_dir),
        load_pretrained_frontend=False,
        frozen_frontend=True,
        head_num=4,
        embed_dim=16,
        compression_dim=8,
        pooling_head_chunk_size=2,
        detection_head_type="probit_bce",
    ).eval()
    ckpt_path = tmp_path / "ckpt.pt"
    torch.save({"model": model.state_dict(), "config": cfg}, ckpt_path)

    pcm_root, manifest_dir = _build_synthetic_store_and_manifest(tmp_path, store_name="sp_a", seed=1)
    _build_synthetic_store_and_manifest(tmp_path, store_name="sp_b", seed=2)

    seen_eval_cache_roots: list[Any] = []
    orig_build = FastEvalSplitPlan.build

    @classmethod  # type: ignore[misc]
    def _spy_build(cls: type[FastEvalSplitPlan], *args: Any, **kwargs: Any) -> FastEvalSplitPlan:
        seen_eval_cache_roots.append(kwargs.get("eval_cache_root", "<MISSING>"))
        return orig_build.__func__(cls, *args, **kwargs)  # type: ignore[attr-defined]

    monkeypatch.setattr(FastEvalSplitPlan, "build", _spy_build)
    ctx = _cpu_ctx()
    custom_cache = tmp_path / "my_eval_cache"

    # 1. evaluate_split default -> DEFAULT_EVAL_CACHE_ROOT
    evaluate_split(
        model,
        "sp_a",
        ctx=ctx,
        manifest_root=manifest_dir,
        pcm_roots=(pcm_root,),
        store_registry=None,
        batch_size_4s=2,
        num_workers=0,
        fast_eval=True,
        use_bf16=False,
        run_official_asvspoof21=False,
    )
    assert seen_eval_cache_roots == [DEFAULT_EVAL_CACHE_ROOT]

    # 2. evaluate_split explicit custom path and None
    seen_eval_cache_roots.clear()
    evaluate_split(
        model,
        "sp_a",
        ctx=ctx,
        manifest_root=manifest_dir,
        pcm_roots=(pcm_root,),
        store_registry=None,
        eval_cache_root=custom_cache,
        batch_size_4s=2,
        num_workers=0,
        fast_eval=True,
        use_bf16=False,
        run_official_asvspoof21=False,
    )
    evaluate_split(
        model,
        "sp_a",
        ctx=ctx,
        manifest_root=manifest_dir,
        pcm_roots=(pcm_root,),
        store_registry=None,
        eval_cache_root=None,
        batch_size_4s=2,
        num_workers=0,
        fast_eval=True,
        use_bf16=False,
        run_official_asvspoof21=False,
    )
    assert seen_eval_cache_roots == [custom_cache, None]

    # 3. run_suite_evaluation forwards eval_cache_root to every split
    seen_eval_cache_roots.clear()
    run_suite_evaluation(
        ckpt_path,
        ctx=ctx,
        splits=["sp_a", "sp_b"],
        manifest_root=manifest_dir,
        pcm_roots=(pcm_root,),
        store_registry=None,
        eval_cache_root=custom_cache,
        batch_size_4s=2,
        num_workers=0,
        fast_eval=True,
        use_bf16=False,
    )
    assert seen_eval_cache_roots == [custom_cache, custom_cache]

    seen_eval_cache_roots.clear()
    run_suite_evaluation(
        ckpt_path,
        ctx=ctx,
        splits=["sp_a", "sp_b"],
        manifest_root=manifest_dir,
        pcm_roots=(pcm_root,),
        store_registry=None,
        eval_cache_root=None,
        batch_size_4s=2,
        num_workers=0,
        fast_eval=True,
        use_bf16=False,
    )
    assert seen_eval_cache_roots == [None, None]


def test_eval_cli_eval_cache_root_parsing_and_forwarding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """scripts/eval.py parses --eval-cache-root (default, custom path, 'none') and passes it to run_suite_evaluation."""
    mod = _load_eval_cli_module()

    assert mod._parse_eval_cache_root("none") is None
    assert mod._parse_eval_cache_root("NONE") is None
    assert mod._parse_eval_cache_root("off") is None
    assert mod._parse_eval_cache_root("false") is None
    assert mod._parse_eval_cache_root("") is None
    assert mod._parse_eval_cache_root(None) is None
    assert mod._parse_eval_cache_root(str(tmp_path / "cache_dir")) == tmp_path / "cache_dir"

    args_default = mod.parse_args(["--ckpt", str(tmp_path / "m.pt")])
    assert args_default.eval_cache_root == str(DEFAULT_EVAL_CACHE_ROOT)
    assert mod._parse_eval_cache_root(args_default.eval_cache_root) == DEFAULT_EVAL_CACHE_ROOT

    captured: list[dict[str, Any]] = []
    fake_ctx = _cpu_ctx()
    monkeypatch.setattr(mod, "init_distributed", lambda: fake_ctx)
    monkeypatch.setattr(mod, "destroy_distributed", lambda _ctx: None)
    monkeypatch.setattr(
        mod,
        "run_suite_evaluation",
        lambda ckpt, **kwargs: captured.append({"ckpt": ckpt, **kwargs}) or {},
    )

    custom_dir = tmp_path / "cli_eval_cache"
    assert mod.main(["--ckpt", str(tmp_path / "m.pt"), "--eval-cache-root", "none"]) == 0
    assert mod.main(["--ckpt", str(tmp_path / "m.pt"), "--eval-cache-root", str(custom_dir)]) == 0
    assert mod.main(["--ckpt", str(tmp_path / "m.pt")]) == 0

    assert [c["eval_cache_root"] for c in captured] == [None, custom_dir, DEFAULT_EVAL_CACHE_ROOT]
