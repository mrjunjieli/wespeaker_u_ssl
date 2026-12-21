"""Tests for PCM v2 + triad_v1 columnar reader, sampler, RawBoost/MUSAN-RIR, and GPU splice."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from u_ssl_antispoof.data.augment import (
    DEFAULT_MUSAN_LMDB,
    DEFAULT_RIR_LMDB,
    MusanRirAugmenter,
    apply_gpu_batch_splice,
    rawboost_augment,
)
from u_ssl_antispoof.data.columnar_index import DEFAULT_TRIAD_CACHE_ROOT, ColumnarTriadIndex
from u_ssl_antispoof.data.dataset import TriadTrainDataset, collate_audio_batch
from u_ssl_antispoof.data.sampler import BalancedBucketBatchSampler


def test_real_triad_v1_pcm_v2_and_sampler():
    train_cache = DEFAULT_TRIAD_CACHE_ROOT / "train"
    if not train_cache.exists():
        pytest.skip("triad_v1 columnar cache not present")

    idx = ColumnarTriadIndex.load_shard(train_cache, rank=0, world_size=1, max_rows=512)
    assert len(idx) == 512
    assert idx.num_methods == 238
    assert int(idx.global_method_counts.sum()) > 4_000_000

    sampler = BalancedBucketBatchSampler(
        idx, batch_size=8, steps_per_epoch=4, bonafide_ratio=0.5, corpus_temp=2.0, seed=7
    )
    batches = list(sampler)
    assert len(batches) == 4
    assert all(len(b) == 8 for b in batches)

    ds = TriadTrainDataset(idx, crop_samples=32000, random_crop=True, rawboost_prob=0.5)
    samples = [ds[i] for i in batches[0]]
    batch = collate_audio_batch(samples)
    ds.close()

    assert batch["wav"].shape[0] == 8
    assert batch["wav"].shape[1] <= 32000
    assert torch.isfinite(batch["wav"]).all()
    assert batch["frame_mask"].shape[1] == ((batch["wav"].shape[1] - 400) // 320) + 1


def test_rawboost_and_nvme_musan_rir():
    rng = np.random.default_rng(42)
    wav = rng.uniform(-0.5, 0.5, size=(16000,)).astype(np.float32)

    for algo in ("1", "2", "3", "1+2"):
        aug = rawboost_augment(wav, prob=1.0, algo=algo, rng=rng)
        assert aug.shape == wav.shape
        assert np.all(np.isfinite(aug))

    if DEFAULT_MUSAN_LMDB.exists() and DEFAULT_RIR_LMDB.exists():
        mr = MusanRirAugmenter(
            musan_lmdb=DEFAULT_MUSAN_LMDB, rir_lmdb=DEFAULT_RIR_LMDB,
            noise_prob=1.0, reverb_prob=1.0,
        )
        out = mr(wav, rng=rng)
        mr.close()
        assert out.shape == wav.shape
        assert np.all(np.isfinite(out))
        assert not np.allclose(out, wav)


def test_gpu_batch_splice_determinism_and_label_invariants():
    torch.manual_seed(10)
    bsz, wav_len = 8, 16000
    n_frames = ((wav_len - 400) // 320) + 1
    batch = {
        "wav": torch.randn(bsz, wav_len) * 0.2,
        "wav_len": torch.full((bsz,), wav_len, dtype=torch.long),
        "label": torch.tensor([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]),
        "detect_mask": torch.ones(bsz, dtype=torch.bool),
        "region_mask": torch.zeros(bsz, dtype=torch.bool),
        "frame_targets": torch.cat([torch.zeros(4, n_frames), torch.ones(4, n_frames)], dim=0),
        "frame_mask": torch.ones(bsz, n_frames, dtype=torch.bool),
        "method_id": torch.tensor([-1, -1, -1, -1, 10, 20, 30, 40], dtype=torch.long),
        "method_mask": torch.tensor([False, False, False, False, True, True, True, True]),
        "is_full_spoof_donor": torch.tensor([False, False, False, False, True, True, True, True]),
    }

    out1 = apply_gpu_batch_splice(batch, splice_prob=0.75, bona_splice_prob=0.25, seed=99, rank=0, global_step=5)
    out2 = apply_gpu_batch_splice(batch, splice_prob=0.75, bona_splice_prob=0.25, seed=99, rank=0, global_step=5)

    assert torch.equal(out1["wav"], out2["wav"])
    assert torch.equal(out1["frame_targets"], out2["frame_targets"])
    assert torch.isfinite(out1["wav"]).all()
    # Any bonafide recipient turned into partial spoof MUST have region_mask=True, label=1, and >=1 spoof frame.
    became_spoof = (batch["label"] <= 0.5) & (out1["label"] > 0.5)
    assert became_spoof.any()
    assert out1["region_mask"][became_spoof].all()
    assert out1["method_mask"][became_spoof].all()
    assert (out1["frame_targets"][became_spoof].sum(dim=1) >= 1.0).all()


def test_sampler_stratified_without_replacement_cycling_and_resume():
    """Verify 100% optimal unique coverage within/across epochs, exact class quota, and resume determinism."""
    class _DummyIndex:
        def __init__(self) -> None:
            self.rank = 0
            self.corpus_vocab = ("small_c", "big_c")
            # 20 bona + 20 spoof in small_c; 60 bona + 300 spoof in big_c -> 400 rows total
            c_ids = [0] * 40 + [1] * 360
            labels = [0.0] * 20 + [1.0] * 20 + [0.0] * 60 + [1.0] * 300
            self.corpus_id = np.array(c_ids, dtype=np.uint16)
            self.label = np.array(labels, dtype=np.float32)
            self.region_mask = np.zeros((400,), dtype=np.bool_)
            self.pcm_num_samples = np.full((400,), 32000, dtype=np.uint32)

        def __len__(self) -> int:
            return int(self.label.size)

    idx = _DummyIndex()
    # 10 batches x 10 = 100 draws/epoch, bonafide_ratio=0.40 -> exact 40 bona / 60 spoof per epoch
    sampler = BalancedBucketBatchSampler(
        idx,  # type: ignore[arg-type]
        batch_size=10,
        steps_per_epoch=10,
        bonafide_ratio=0.40,
        corpus_temp=1.5,
        replacement=False,
        seed=123,
    )

    seen_big_spoof: set[int] = set()
    big_spoof_total_draws = 0
    ep2_batches_seq: list[list[int]] = []

    for ep in range(3):
        sampler.set_epoch(ep)
        batches = list(sampler)
        flat = [i for b in batches for i in b]
        assert len(flat) == 100

        # Exact bonafide ratio preserved (within <= 1 sample rounding)
        n_bona = int(np.sum(idx.label[flat] <= 0.5))
        assert abs(n_bona - 40) <= 1

        # Big spoof stratum (rows 100..399, size 300) has quota < 60/epoch -> ZERO duplicates across all 3 epochs!
        ep_big_spoof = [i for i in flat if i >= 100]
        big_spoof_total_draws += len(ep_big_spoof)
        seen_big_spoof.update(ep_big_spoof)
        if ep == 2:
            ep2_batches_seq = batches

    assert len(seen_big_spoof) == big_spoof_total_draws  # zero collisions across 3 epochs!

    # Resume determinism: fresh sampler jumping directly to epoch=2 matches sequential epoch=2 verbatim!
    sampler_resumed = BalancedBucketBatchSampler(
        idx,  # type: ignore[arg-type]
        batch_size=10,
        steps_per_epoch=10,
        bonafide_ratio=0.40,
        corpus_temp=1.5,
        replacement=False,
        seed=123,
    )
    sampler_resumed.set_epoch(2)
    assert list(sampler_resumed) == ep2_batches_seq

    # Replacement=True fallback remains supported and deterministic.
    sampler_rep = BalancedBucketBatchSampler(
        idx,  # type: ignore[arg-type]
        batch_size=10,
        steps_per_epoch=10,
        bonafide_ratio=0.40,
        corpus_temp=1.5,
        replacement=True,
        seed=123,
    )
    b1 = list(sampler_rep)
    b2 = list(sampler_rep)
    assert b1 == b2 and len(b1) == 10
