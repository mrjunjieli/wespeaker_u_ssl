"""Tests for chunked inference (max verdict + Gaussian product fusion) and official metrics."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from transformers import Wav2Vec2BertConfig

from u_ssl_antispoof.data.dataset import EvalManifestDataset
from u_ssl_antispoof.evaluation.evaluator import load_suite_toml, resolve_split_manifest
from u_ssl_antispoof.evaluation.inference import fuse_gaussian_embeddings, infer_utterance_chunked
from u_ssl_antispoof.evaluation.metrics import (
    DEFAULT_21DF_KEYS_DIR,
    DEFAULT_21LA_KEYS_DIR,
    _resolve_asvspoof21_keys_dir,
    closed_set_source_metrics,
    detection_metrics,
    localization_50hz_metrics,
    open_set_source_metrics,
)
from u_ssl_antispoof.models.antispoof_model import USSLAntiSpoofModel


def test_exact_precision_weighted_gaussian_product_fusion():
    mus = torch.tensor([[1.0, -2.0], [3.0, 2.0]], dtype=torch.float32)
    variances = torch.tensor([[0.25, 1.0], [1.0, 0.25]], dtype=torch.float32)
    # Precision = [4, 1] and [1, 4] -> prec_sum = [5, 5], var_fused = [0.2, 0.2]
    # mu_fused = [0.2 * (4*1 + 1*3), 0.2 * (1*(-2) + 4*2)] = [1.4, 1.2]
    mu_f, var_f = fuse_gaussian_embeddings(mus, variances)
    assert torch.allclose(var_f, torch.tensor([0.2, 0.2]), atol=1e-6)
    assert torch.allclose(mu_f, torch.tensor([1.4, 1.2]), atol=1e-6)


def test_chunked_long_utterance_inference():
    """Verify short single-chunk and long multi-chunk inference with max verdict & Gaussian product fusion."""
    tiny_cfg = Wav2Vec2BertConfig(
        hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
        intermediate_size=64, conv_depthwise_kernel_size=7,
        feature_projection_input_dim=160, layerdrop=0.0, apply_spec_augment=False,
    )
    model = USSLAntiSpoofModel(
        custom_w2vbert_config=tiny_cfg,
        frozen_frontend=True,
        head_num=4, embed_dim=16, compression_dim=8, pooling_head_chunk_size=2,
        detection_head_type="probit_bce",
        enable_region=True, region_head_args={"hidden_dim": 16, "dilations": [1, 2]},
        enable_source=True, num_source_classes=10, source_head_args={"subcenters": 2, "k_top": 2},
    ).eval()

    # Short 2s utterance -> 1 chunk
    wav_short = torch.randn(32000)
    res_s = infer_utterance_chunked(model, wav_short, chunk_samples=64000, hop_samples=32000, use_bf16=False)
    assert res_s.num_chunks == 1
    assert res_s.det_logit == res_s.det_logit_mean
    assert res_s.embedding.shape == (16,)
    assert res_s.frame_logits is not None and res_s.frame_logits.shape[0] == 99
    assert res_s.source_logits is not None and res_s.source_logits.shape == (10,)
    assert res_s.source_alpha_conf is not None and 0.0 < res_s.source_alpha_conf <= 1.0

    # Long 10s utterance (160000 samples) -> 4 chunks (0..64k, 32k..96k, 64k..128k, 96k..160k)
    wav_long = torch.randn(160000)
    res_l = infer_utterance_chunked(model, wav_long, chunk_samples=64000, hop_samples=32000, use_bf16=False)
    assert res_l.num_chunks == 4
    assert res_l.det_logit >= res_l.det_logit_mean - 1e-6
    assert res_l.frame_logits is not None and res_l.frame_logits.shape[0] == 499
    assert torch.isfinite(res_l.embedding).all() and (res_l.embedding_var > 0).all()


def test_metrics_detection_localization_source():
    # Detection
    det = detection_metrics([-3.0, -2.0, 2.0, 3.0], [0, 0, 1, 1])
    assert det["eer_pct"] == 0.0
    assert det["auc"] == 1.0

    # 50 Hz Localization
    fl = [np.array([-2.0, -1.5, 2.5, 3.0, -1.0, -2.0, -2.0, -2.0])]
    ft = [np.array([0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0])]
    loc = localization_50hz_metrics(fl, ft)
    assert loc["seg_eer_20ms_pct"] == 0.0
    assert loc["frame_f1"] == 1.0

    # Closed-set + Open-set Source
    vocab = ["sysA", "sysB", "sysC"]
    logits = np.array([[5.0, 1.0, 0.0], [0.0, 5.0, 1.0], [0.0, 0.0, 5.0]])
    cs = closed_set_source_metrics(logits, ["sysA", "sysB", "sysC"], vocab)
    assert cs["top1_acc_pct"] == 100.0
    assert cs["macro_f1_pct"] == 100.0

    os_m = open_set_source_metrics(
        np.array([0.9, 0.85, 0.2, 0.1]),
        np.array([True, True, False, False]),
        pred_correct_on_seen=np.array([True, True, False, False]),
    )
    assert os_m["open_set_auroc"] == 1.0
    assert os_m["oscr_auc"] == 1.0


def test_chunked_inference_preserves_spoof_weighted_source_embedding():
    """Single-chunk infer_utterance_chunked must exactly match model.inference() when use_spoof_weighted_source=True."""
    torch.manual_seed(21)
    tiny_cfg = Wav2Vec2BertConfig(
        hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
        intermediate_size=64, conv_depthwise_kernel_size=7,
        feature_projection_input_dim=160, layerdrop=0.0, apply_spec_augment=False,
    )
    model = USSLAntiSpoofModel(
        custom_w2vbert_config=tiny_cfg,
        frozen_frontend=True,
        head_num=4, embed_dim=16, compression_dim=8, pooling_head_chunk_size=2,
        detection_head_type="probit_bce",
        enable_region=True, region_head_args={"hidden_dim": 16, "dilations": [1, 2]},
        enable_source=True, num_source_classes=10, source_head_args={"subcenters": 2, "k_top": 2},
        use_spoof_weighted_source=True,
    ).eval()

    wav = torch.randn(32000)
    direct = model.inference(wav.unsqueeze(0))
    chunked = infer_utterance_chunked(model, wav, chunk_samples=64000, hop_samples=32000, use_bf16=False)

    assert chunked.num_chunks == 1
    assert chunked.source_logits is not None
    assert chunked.source_embedding is not None
    assert torch.allclose(direct["source_embedding"].squeeze(0), chunked.source_embedding, atol=1e-5)
    assert torch.allclose(direct["source_logits"].squeeze(0), chunked.source_logits, atol=1e-5)
    assert np.isclose(float(direct["source_open_set_score"].item()), float(chunked.source_open_set_score), atol=1e-5)


def test_suite_manifest_resolution_and_official_asvspoof21_keys():
    """Verify all 3 official suites resolve to their canonical manifests and ASVspoof2021 keys exist."""
    if not DEFAULT_21LA_KEYS_DIR.parent.parent.exists():
        pytest.skip("ASVspoof 2021 official protocol assets not present")

    assert (DEFAULT_21LA_KEYS_DIR / "CM" / "trial_metadata.txt").is_file()
    assert (DEFAULT_21LA_KEYS_DIR / "ASV" / "trial_metadata.txt").is_file()
    assert (DEFAULT_21DF_KEYS_DIR / "CM" / "trial_metadata.txt").is_file()
    # Parent directory fallback must also resolve cleanly.
    assert _resolve_asvspoof21_keys_dir(DEFAULT_21LA_KEYS_DIR.parent.parent, "LA") == DEFAULT_21LA_KEYS_DIR
    assert _resolve_asvspoof21_keys_dir(DEFAULT_21DF_KEYS_DIR.parent.parent, "DF") == DEFAULT_21DF_KEYS_DIR

    for suite_name, expected_splits in (("df_arena14", 14), ("loc50hz", 3), ("source", 12)):
        cfg = load_suite_toml(suite_name)
        assert len(cfg["splits"]) == expected_splits
        for sp in cfg["splits"]:
            p = resolve_split_manifest(sp["name"], explicit_path=sp.get("manifest_path"))
            assert p.is_file(), f"Missing manifest for {suite_name}/{sp['name']}: {p}"
            if suite_name == "source":
                # Must resolve to outputs/triad/eval, NEVER shadowed by unlabeled assets/manifests/.
                assert "triad" in str(p) and "eval" in str(p)
            if suite_name == "loc50hz":
                assert "loc50hz" in str(p)


def test_eval_manifest_dataset_stratified_limit(tmp_path: Path):
    """Stratified --limit on class-sorted manifests must return both bonafide and spoof samples."""
    manifest = tmp_path / "sorted.jsonl"
    with manifest.open("w", encoding="utf-8") as fh:
        for i in range(50):
            fh.write(json.dumps({"utt": f"bona_{i}", "label": "bonafide"}) + "\n")
        for i in range(50):
            fh.write(json.dumps({"utt": f"spoof_{i}", "label": "spoof"}) + "\n")

    ds = EvalManifestDataset(manifest, store_name="dummy", limit=20)
    labels = [r["label"] for r in ds.rows]
    ds.close()
    assert len(labels) == 20
    assert labels.count("bonafide") == 10
    assert labels.count("spoof") == 10


def test_open_set_source_metrics_numpy2_trapezoid_compat(monkeypatch: pytest.MonkeyPatch):
    """open_set_source_metrics must prefer np.trapezoid on NumPy 2.x even when np.trapz is absent."""
    ref_trapz = getattr(np, "trapezoid", None) or np.trapz
    calls = {"trapezoid": 0}

    def _fake_trapezoid(y, x=None, dx=1.0, axis=-1):
        calls["trapezoid"] += 1
        return ref_trapz(y, x=x, dx=dx, axis=axis)

    monkeypatch.setattr(np, "trapezoid", _fake_trapezoid, raising=False)
    if hasattr(np, "trapz"):
        monkeypatch.delattr(np, "trapz")

    os_m = open_set_source_metrics(
        np.array([0.9, 0.85, 0.2, 0.1]),
        np.array([True, True, False, False]),
        pred_correct_on_seen=np.array([True, True, False, False]),
    )
    assert calls["trapezoid"] == 1
    assert os_m["open_set_auroc"] == 1.0
    assert os_m["oscr_auc"] == 1.0
