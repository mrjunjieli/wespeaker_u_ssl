"""Parity and edge-case tests for pure-GPU SeamlessM4TGpuFbank vs HuggingFace SeamlessM4TFeatureExtractor."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from transformers import AutoFeatureExtractor

from u_ssl_antispoof.frontends.seamless_fbank import (
    CENTER_OFFSET_SAMPLES,
    FRAME_HOP_SAMPLES,
    MIN_SAMPLES,
    RECEPTIVE_FIELD_SAMPLES,
    SeamlessM4TGpuFbank,
    w2vbert_output_frames,
    w2vbert_valid_frames,
)

import os
W2VBERT_DIR = Path(os.environ.get("U_SSL_W2VBERT_DIR", "/path/to/w2v-bert-2.0"))


@pytest.fixture(scope="module")
def hf_fe():
    if not W2VBERT_DIR.is_dir():
        pytest.skip(f"Local W2V-BERT model directory not found: {W2VBERT_DIR}")
    return AutoFeatureExtractor.from_pretrained(str(W2VBERT_DIR), local_files_only=True)


def test_geometry_metadata():
    assert MIN_SAMPLES == 560
    assert FRAME_HOP_SAMPLES == 320
    assert RECEPTIVE_FIELD_SAMPLES == 560       # 35.0 ms RF
    assert CENTER_OFFSET_SAMPLES == 280.0       # 17.5 ms center
    assert w2vbert_output_frames(560) == 1
    assert w2vbert_output_frames(720) == 2
    assert w2vbert_valid_frames(720) == 1
    assert w2vbert_output_frames(64000) == 199
    assert w2vbert_valid_frames(64000) == 199


@pytest.mark.parametrize("n_samples", [560, 719, 720, 879, 880, 16000, 32123, 64000, 176000])
def test_single_utterance_parity_vs_hf(hf_fe, n_samples: int):
    """Verify <= 1.9e-5 parity vs HF across odd/even lengths and >160000 (no silent truncation)."""
    rng = np.random.default_rng(1234 + n_samples)
    wav_np = rng.uniform(-0.8, 0.8, size=(n_samples,)).astype(np.float32)

    hf_out = hf_fe([wav_np], sampling_rate=16000, padding="longest", return_tensors="pt")
    fbank = SeamlessM4TGpuFbank()
    feat, mask = fbank(torch.from_numpy(wav_np).unsqueeze(0), torch.tensor([n_samples], dtype=torch.long))

    assert feat.shape == hf_out["input_features"].shape
    assert feat.shape[1] == ((n_samples - 400) // 320) + 1
    assert torch.equal(mask, hf_out["attention_mask"])
    max_diff = float((feat - hf_out["input_features"]).abs().max().item())
    assert max_diff <= 1.9e-5, f"n={n_samples}: max_diff={max_diff:.3e} > 1.9e-5"


def test_batched_variable_length_parity_vs_hf(hf_fe):
    """Verify batched variable-length waveforms with padding_value=1.0 and mixed odd/even fbank counts."""
    rng = np.random.default_rng(777)
    lengths = [560, 720, 16000, 24123, 48000, 64320]
    wav_list = [rng.uniform(-0.9, 0.9, size=(l,)).astype(np.float32) for l in lengths]

    hf_out = hf_fe(wav_list, sampling_rate=16000, padding="longest", return_tensors="pt")

    max_l = max(lengths)
    wav_batch = torch.zeros((len(lengths), max_l), dtype=torch.float32)
    for i, w in enumerate(wav_list):
        wav_batch[i, : len(w)] = torch.from_numpy(w)
    wav_lens = torch.tensor(lengths, dtype=torch.long)

    fbank = SeamlessM4TGpuFbank()
    feat, mask = fbank(wav_batch, wav_lens)

    assert feat.shape == hf_out["input_features"].shape
    assert torch.equal(mask, hf_out["attention_mask"])
    # Check padded positions strictly equal padding_value=1.0.
    max_diff = float((feat - hf_out["input_features"]).abs().max().item())
    assert max_diff <= 1.9e-5, f"batched max_diff={max_diff:.3e} > 1.9e-5"
    # Verify padded right tail of shortest utterance has padding_value=1.0
    assert torch.allclose(feat[0, 1:, :], torch.ones_like(feat[0, 1:, :]))


def test_ultrashort_and_silence_edge_cases():
    """Waveforms shorter than 560 samples or pure silence must produce finite outputs without NaN."""
    fbank = SeamlessM4TGpuFbank()
    short_wav = torch.randn(2, 120)
    feat, mask = fbank(short_wav, torch.tensor([120, 80]))
    assert feat.shape == (2, 1, 160)
    assert torch.isfinite(feat).all()
    assert torch.equal(mask, torch.ones((2, 1), dtype=torch.long))

    zero_wav = torch.zeros(2, 16000)
    feat_z, mask_z = fbank(zero_wav, torch.tensor([16000, 8000]))
    assert torch.isfinite(feat_z).all()
    assert mask_z[0].sum().item() == 49
    assert mask_z[1].sum().item() == 24
