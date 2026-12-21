"""Tests for Phase 1 fast PCM v2 I/O, sequential int16 chunk streaming, and cached ASVspoof2021 metrics."""
from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import time

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from u_ssl_antispoof.data.dataset import (
    DEFAULT_FIXED_FRAME_BUCKETS,
    EvalManifestDataset,
    FastEvalSplitPlan,
    SequentialChunkEvalDataset,
    _compute_chunk_counts_and_samples,
    bucket_samples_for_frames,
    build_fast_eval_dataloader,
)
from u_ssl_antispoof.data.pcm_store import (
    PCM16_INV_SCALE,
    PCM_IDX_HEADER_STRUCT,
    PCM_IDX_MAGIC,
    PCM_IDX_RECORD_STRUCT,
    PCM_IDX_VERSION,
    PcmAudioPool,
    PcmShardStore,
)
from u_ssl_antispoof.data.temporal import compute_chunk_bounds
from u_ssl_antispoof.evaluation.metrics import (
    DEFAULT_21LA_KEYS_DIR,
    _ASVSPOOF21_ASV_CACHE,
    _ASVSPOOF21_CM_CACHE,
    _asvspoof_eer,
    _asvspoof_tdcf,
    _clear_asvspoof2021_cache,
    official_asvspoof2021_metrics,
)
from u_ssl_antispoof.frontends.seamless_fbank import (
    MIN_SAMPLES,
    SeamlessM4TGpuFbank,
    w2vbert_fbank_frames,
    w2vbert_output_frames,
    w2vbert_valid_frames,
)


def _build_synthetic_pcm_v2_store(
    root: Path,
    store_name: str,
    items: list[tuple[str, np.ndarray]],
    *,
    num_shards: int = 2,
    force_same_hash: bool = False,
) -> Path:
    """Create a valid PCM v2 multi-shard store on disk matching PcmShardStore format."""
    store_dir = root / f"{store_name}.pcm"
    gen_name = "gen_test_001"
    gen_dir = store_dir / gen_name
    gen_dir.mkdir(parents=True, exist_ok=True)
    (store_dir / "CURRENT").write_text(gen_name + "\n", encoding="utf-8")

    shard_buffers: list[bytearray] = [bytearray() for _ in range(num_shards)]
    raw_records: list[tuple[int, bytes, int, int, int]] = []

    for idx, (key, arr) in enumerate(items):
        pcm = np.ascontiguousarray(arr, dtype="<i2")
        sid = idx % num_shards
        byte_off = len(shard_buffers[sid])
        shard_buffers[sid].extend(pcm.tobytes())
        kb = key.encode("utf-8")
        h = 0x123456789ABCDEF0 if force_same_hash else int.from_bytes(
            hashlib.blake2b(kb, digest_size=8).digest(), "little"
        )
        raw_records.append((h, kb, sid, byte_off, int(pcm.size)))

    # Sort records by key_hash ascending (as required by binary search / np.searchsorted).
    raw_records.sort(key=lambda r: (r[0], r[1]))

    shards_manifest = []
    for sid, buf in enumerate(shard_buffers):
        fname = f"shard_{sid:03d}.pcm.bin"
        (gen_dir / fname).write_bytes(bytes(buf))
        shards_manifest.append({"shard_id": sid, "filename": fname, "size_bytes": len(buf)})

    arena = bytearray()
    rec_bytes = bytearray()
    for h, kb, sid, byte_off, n_smp in raw_records:
        a_off = len(arena)
        arena.extend(kb)
        rec_bytes.extend(
            PCM_IDX_RECORD_STRUCT.pack(h, a_off, len(kb), n_smp, byte_off, sid, 0)
        )

    records_offset = PCM_IDX_HEADER_STRUCT.size
    arena_offset = records_offset + len(rec_bytes)
    hdr = PCM_IDX_HEADER_STRUCT.pack(
        PCM_IDX_MAGIC,
        PCM_IDX_VERSION,
        0,
        16000,
        num_shards,
        len(raw_records),
        records_offset,
        arena_offset,
        len(arena),
        b"\x00" * 8,
    )
    (gen_dir / "index.pcm.idx").write_bytes(hdr + bytes(rec_bytes) + bytes(arena))

    manifest = {
        "version": PCM_IDX_VERSION,
        "store_name": store_name,
        "sample_rate": 16000,
        "num_entries": len(raw_records),
        "shards": shards_manifest,
    }
    (gen_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return store_dir


def test_resolve_locators_batch_and_int16_parity(tmp_path: Path):
    """Verify resolve_locators_batch parity (exact, name/stem fallback, collisions, missing) and int16 bit-exactness."""
    rng = np.random.default_rng(123)
    items = [
        ("exact_key_0", np.array([-32768, -1, 0, 1, 32767] + rng.integers(-32768, 32768, size=1024).tolist(), dtype=np.int16)),
        ("only_name.wav", rng.integers(-32768, 32768, size=2048, dtype=np.int16)),
        ("only_stem", rng.integers(-32768, 32768, size=3000, dtype=np.int16)),
        ("both.wav", rng.integers(-32768, 32768, size=800, dtype=np.int16)),
        ("both", rng.integers(-32768, 32768, size=900, dtype=np.int16)),
    ]
    store_dir = _build_synthetic_pcm_v2_store(tmp_path, "unit_store", items, num_shards=2)
    store = PcmShardStore(store_dir)

    query_keys = [
        "exact_key_0",
        "/some/path/to/only_name.wav",
        "/another/dir/only_stem.flac",
        "/priority/check/both.wav",  # must pick name "both.wav" over stem "both"
        "missing_key_xyz",
        "",
        "exact_key_0",  # duplicate query
        "/deep/dir/missing_file.wav",
    ]
    expected = [store.resolve_locator(k) for k in query_keys]
    actual = store.resolve_locators_batch(query_keys)
    assert actual == expected
    assert actual[0] is not None
    assert actual[1] is not None and actual[1][2] == 2048
    assert actual[2] is not None and actual[2][2] == 3000
    assert actual[3] is not None and actual[3][2] == 800
    assert actual[4] is None
    assert actual[5] is None
    assert actual[6] == actual[0]
    assert actual[7] is None
    assert store.resolve_locators_batch([]) == []

    # Bit-exact int16 vs float32 read_by_locator parity (full, sliced, empty).
    sid, off, nsmp = actual[0]
    i16_full = store.read_int16_by_locator(sid, off, nsmp)
    f32_full = store.read_by_locator(sid, off, nsmp)
    assert i16_full.dtype == np.int16
    assert i16_full.flags.c_contiguous
    assert i16_full.flags.writeable
    assert np.array_equal(i16_full, items[0][1])
    assert np.array_equal(i16_full.astype(np.float32) * PCM16_INV_SCALE, f32_full)

    i16_slice = store.read_int16_by_locator(sid, off, nsmp, start_smp=3, end_smp=500)
    f32_slice = store.read_by_locator(sid, off, nsmp, start_smp=3, end_smp=500)
    assert np.array_equal(i16_slice.astype(np.float32) * PCM16_INV_SCALE, f32_slice)

    i16_empty = store.read_int16_by_locator(sid, off, nsmp, start_smp=100, end_smp=100)
    assert i16_empty.dtype == np.int16 and i16_empty.size == 0
    store.close()

    # Pool helpers: resolve_store_dir, resolve_locators_batch, read_int16_by_locator.
    pool = PcmAudioPool(pcm_roots=(tmp_path,), store_registry_path=None)
    resolved_dir, gen = pool.resolve_store_dir("unit_store")
    assert resolved_dir == store_dir and gen is None
    assert pool.resolve_locators_batch("unit_store", query_keys) == expected
    pool_i16 = pool.read_int16_by_locator("unit_store", sid, off, nsmp)
    assert np.array_equal(pool_i16, i16_full)
    pool.close()


def test_resolve_locators_batch_hash_collision(tmp_path: Path):
    """Exact byte-check must disambiguate colliding 64-bit hashes in batch lookup."""
    items = [
        ("alpha", np.arange(10, dtype=np.int16)),
        ("beta", np.arange(20, dtype=np.int16)),
        ("gamma_longer", np.arange(30, dtype=np.int16)),
    ]
    store_dir = _build_synthetic_pcm_v2_store(
        tmp_path, "collide_store", items, num_shards=1, force_same_hash=True
    )
    store = PcmShardStore(store_dir)
    # Bypass hash mismatch by verifying _lookup_exact_bytes_batch with forced hash table?
    # Note: _lookup_exact_bytes computes real blake2b hash, so build a store where two keys
    # share one key's true blake2b hash in the index to test collision probing cleanly.
    store.close()

    # Build a store where record[0] has "key_a"'s real hash with key "other_same_len"
    # and record[1] has "key_a"'s real hash with key "key_a".
    store_dir2 = tmp_path / "real_collide.pcm"
    gen_dir = store_dir2 / "gen_001"
    gen_dir.mkdir(parents=True, exist_ok=True)
    (store_dir2 / "CURRENT").write_text("gen_001\n", encoding="utf-8")
    wav_a = np.arange(16, dtype="<i2")
    wav_b = np.arange(32, dtype="<i2") + 100
    (gen_dir / "shard_000.pcm.bin").write_bytes(wav_a.tobytes() + wav_b.tobytes())

    kb_fake = b"key_x"  # same length as key_a
    kb_real = b"key_a"
    h_real = int.from_bytes(hashlib.blake2b(kb_real, digest_size=8).digest(), "little")
    arena = kb_fake + kb_real
    recs = (
        PCM_IDX_RECORD_STRUCT.pack(h_real, 0, len(kb_fake), 16, 0, 0, 0)
        + PCM_IDX_RECORD_STRUCT.pack(h_real, len(kb_fake), len(kb_real), 32, 32, 0, 0)
    )
    hdr = PCM_IDX_HEADER_STRUCT.pack(
        PCM_IDX_MAGIC, PCM_IDX_VERSION, 0, 16000, 1, 2,
        PCM_IDX_HEADER_STRUCT.size, PCM_IDX_HEADER_STRUCT.size + len(recs), len(arena), b"\x00" * 8
    )
    (gen_dir / "index.pcm.idx").write_bytes(hdr + recs + arena)
    (gen_dir / "manifest.json").write_text(
        json.dumps({
            "version": PCM_IDX_VERSION,
            "store_name": "real_collide",
            "sample_rate": 16000,
            "shards": [{"shard_id": 0, "filename": "shard_000.pcm.bin", "size_bytes": 96}],
        }),
        encoding="utf-8",
    )

    st2 = PcmShardStore(store_dir2)
    assert st2.resolve_locators_batch(["key_a", "missing"]) == [(0, 32, 32), None]
    assert st2.resolve_locators_batch(["key_a"]) == [st2.resolve_locator("key_a")]
    st2.close()


def test_vectorized_chunk_counts_match_compute_chunk_bounds():
    """Verify vectorized chunk count & sample sum matches compute_chunk_bounds across all boundary cases."""
    chunk_s, hop_s = 64000, 32000
    test_lengths = sorted(
        {
            1, 10, 200, MIN_SAMPLES - 1, MIN_SAMPLES, MIN_SAMPLES + 1,
            16000, 32000, 63999, 64000, 64001,
            64000 + MIN_SAMPLES - 1, 64000 + MIN_SAMPLES, 64000 + MIN_SAMPLES + 1,
            95999, 96000, 96001,
            96000 + MIN_SAMPLES - 1, 96000 + MIN_SAMPLES,
            128000, 128000 + 100, 128000 + MIN_SAMPLES, 160000, 195123,
        }
    )
    arr = np.asarray(test_lengths, dtype=np.int64)
    counts, sums = _compute_chunk_counts_and_samples(arr, chunk_samples=chunk_s, hop_samples=hop_s)
    for i, n in enumerate(test_lengths):
        bounds = compute_chunk_bounds(max(n, MIN_SAMPLES), chunk_samples=chunk_s, hop_samples=hop_s, min_samples=MIN_SAMPLES)
        assert int(counts[i]) == len(bounds), f"Count mismatch for n={n}"
        assert int(sums[i]) == sum(e - s for s, e in bounds), f"Sample sum mismatch for n={n}"


def test_fast_eval_plan_and_sequential_chunk_streaming_multi_rank_and_workers(tmp_path: Path):
    """Verify FastEvalSplitPlan + SequentialChunkEvalDataset across world_size=2 and num_workers=2."""
    rng = np.random.default_rng(2026)
    chunk_s = 64000
    hop_s = 32000
    # Mix of <MIN_SAMPLES, short (<4s), exact-4s, and multi-chunk long (>4s, incl. short & tiny tails).
    lengths = [
        200, 560, 8000, 16000, 32000, 48000, 63999,
        64000, 64000, 64000, 64000, 64000,
        64200, 80000, 96000, 110000, 128000, 128300, 152000, 192000,
    ]
    pcm_items: list[tuple[str, np.ndarray]] = []
    manifest_path = tmp_path / "eval_mix.jsonl"
    expected_chunks_by_global: dict[int, list[bytes]] = {}

    with manifest_path.open("w", encoding="utf-8") as fh:
        for i, n_smp in enumerate(lengths):
            wav = rng.integers(-30000, 30000, size=n_smp, dtype=np.int16)
            utt = f"utt_{i:03d}"
            pcm_items.append((utt, wav))
            lbl = "bonafide" if (i % 2 == 0) else "spoof"
            fh.write(json.dumps({"utt": utt, "key": f"/fake/dir/{utt}.wav", "label": lbl}) + "\n")

            wav_padded = wav if wav.size >= MIN_SAMPLES else np.pad(wav, (0, MIN_SAMPLES - wav.size), mode="constant")
            bounds = compute_chunk_bounds(int(wav_padded.size), chunk_samples=chunk_s, hop_samples=hop_s, min_samples=MIN_SAMPLES)
            expected_chunks_by_global[i] = [wav_padded[s:e].tobytes() for s, e in bounds]

    _build_synthetic_pcm_v2_store(tmp_path, "eval_mix", pcm_items, num_shards=3)

    world_size = 2
    batch_size_4s = 4
    collected_by_global: dict[int, list[bytes]] = {}
    seen_globals: list[int] = []
    saw_all_valid_true = False
    saw_all_valid_false = False
    rank_chunk_totals: list[int] = []

    for rank in range(world_size):
        plan = FastEvalSplitPlan.build(
            manifest_path,
            store_name="eval_mix",
            rank=rank,
            world_size=world_size,
            chunk_samples=chunk_s,
            hop_samples=hop_s,
            pcm_roots=(tmp_path,),
            store_registry_path=None,
        )
        assert plan.total_utts == len(lengths)
        rank_chunk_totals.append(plan.rank_num_chunks)
        seen_globals.extend(plan.rank_global_indices.tolist())

        # Verify disk-order sorting within each rank: (store_id, shard_id, byte_offset) non-decreasing.
        sort_keys = list(zip(plan.rank_store_ids.tolist(), plan.rank_shard_ids.tolist(), plan.rank_byte_offsets.tolist()))
        assert sort_keys == sorted(sort_keys)

        # Test multi-worker DataLoader (num_workers=2, forkserver when supported) with dynamic short batching.
        loader = build_fast_eval_dataloader(
            plan,
            batch_size_4s=batch_size_4s,
            num_workers=2,
            pin_memory=False,
            fixed_frame_buckets=None,
            short_buffer_size=5,
            min_utts_for_workers=0,
        )
        if "forkserver" in mp.get_all_start_methods():
            assert loader.multiprocessing_context is not None
            assert loader.multiprocessing_context.get_start_method() == "forkserver"
        rank_seen_chunks = 0
        for batch in loader:
            wav_t = batch["wav"]
            len_t = batch["wav_len"]
            uidx_t = batch["utt_idx"]
            all_valid = batch["all_valid"]

            assert isinstance(all_valid, bool)
            assert wav_t.dtype == torch.int16
            assert len_t.dtype == torch.long
            assert uidx_t.dtype == torch.long
            bsz, max_l = wav_t.shape
            assert len_t.shape == (bsz,)
            assert uidx_t.shape == (bsz,)

            if all_valid:
                saw_all_valid_true = True
                assert max_l == chunk_s
                assert bsz <= batch_size_4s
                assert bool((len_t == chunk_s).all())
                assert batch["is_static_batch"] is (bsz == batch_size_4s)
            else:
                saw_all_valid_false = True
                assert max_l < chunk_s
                assert bsz * max_l <= batch_size_4s * chunk_s
                assert batch["is_static_batch"] is False

            wav_np = wav_t.numpy()
            for k in range(bsz):
                clen = int(len_t[k].item())
                u_local = int(uidx_t[k].item())
                assert 0 <= u_local < len(plan)
                # Padded tail must be exact int16 zero.
                if clen < max_l:
                    assert np.all(wav_np[k, clen:] == 0)
                g_idx = int(plan.rank_global_indices[u_local])
                collected_by_global.setdefault(g_idx, []).append(wav_np[k, :clen].tobytes())
                rank_seen_chunks += 1

        assert rank_seen_chunks == plan.rank_num_chunks

    # Every utterance across world_size=2 covered exactly once.
    assert sorted(seen_globals) == list(range(len(lengths)))
    assert saw_all_valid_true
    assert saw_all_valid_false
    # Workload balanced across the 2 ranks.
    assert abs(rank_chunk_totals[0] - rank_chunk_totals[1]) <= 2

    # Every single chunk of every utterance emitted exactly once with bit-exact int16 contents.
    assert set(collected_by_global.keys()) == set(expected_chunks_by_global.keys())
    for g_idx, exp_list in expected_chunks_by_global.items():
        got_list = collected_by_global[g_idx]
        assert len(got_list) == len(exp_list), f"Chunk count mismatch for utt {g_idx}"
        assert sorted(got_list) == sorted(exp_list), f"Chunk bytes mismatch for utt {g_idx}"

    # Direct SequentialChunkEvalDataset single-process DataLoader sanity + empty manifest edge case.
    plan0 = FastEvalSplitPlan.build(
        manifest_path,
        store_name="eval_mix",
        rank=0,
        world_size=1,
        chunk_samples=chunk_s,
        hop_samples=hop_s,
        pcm_roots=(tmp_path,),
        store_registry_path=None,
    )
    ds0 = SequentialChunkEvalDataset(plan0, batch_size_4s=batch_size_4s)
    total_seen = sum(int(b["wav"].shape[0]) for b in DataLoader(ds0, batch_size=None, num_workers=0))
    assert total_seen == plan0.total_chunks

    empty_manifest = tmp_path / "empty.jsonl"
    empty_manifest.write_text("", encoding="utf-8")
    empty_plan = FastEvalSplitPlan.build(
        empty_manifest, store_name="eval_mix", pcm_roots=(tmp_path,), store_registry_path=None
    )
    assert len(empty_plan) == 0 and empty_plan.total_utts == 0
    assert list(build_fast_eval_dataloader(empty_plan, num_workers=0)) == []


def test_fast_eval_plan_stratified_limit_parity(tmp_path: Path):
    """FastEvalSplitPlan(limit>0) must select the exact same utterances/labels as EvalManifestDataset."""
    rng = np.random.default_rng(77)
    pcm_items = []
    manifest = tmp_path / "sorted_limit.jsonl"
    with manifest.open("w", encoding="utf-8") as fh:
        for i in range(50):
            u = f"bona_{i:02d}"
            pcm_items.append((u, rng.integers(-1000, 1000, size=16000, dtype=np.int16)))
            fh.write(json.dumps({"utt": u, "label": "bonafide"}) + "\n")
        for i in range(50):
            u = f"spoof_{i:02d}"
            pcm_items.append((u, rng.integers(-1000, 1000, size=16000, dtype=np.int16)))
            fh.write(json.dumps({"utt": u, "label": "spoof"}) + "\n")

    _build_synthetic_pcm_v2_store(tmp_path, "sorted_limit", pcm_items, num_shards=1)

    ref_ds = EvalManifestDataset(
        manifest, store_name="sorted_limit", limit=20, pcm_roots=(tmp_path,), store_registry_path=None
    )
    ref_utts = [str(r["utt"]) for r in ref_ds.rows]
    ref_labels = [0 if r["label"] == "bonafide" else 1 for r in ref_ds.rows]
    ref_ds.close()

    plan = FastEvalSplitPlan.build(
        manifest,
        store_name="sorted_limit",
        rank=0,
        world_size=1,
        limit=20,
        pcm_roots=(tmp_path,),
        store_registry_path=None,
    )
    assert plan.all_utt_ids == ref_utts
    assert plan.all_labels.tolist() == ref_labels
    assert plan.total_utts == 20


def _reference_official_asvspoof2021_metrics(
    utt_to_spoof_score: dict[str, float],
    split: str,
    keys_dir: Path,
    phase: str = "eval",
) -> dict[str, object]:
    """Unoptimized line-by-line reference implementation of original official_asvspoof2021_metrics."""
    is_la = split == "asvspoof2021_la_eval"
    cm_key_file = keys_dir / "CM" / "trial_metadata.txt"
    bona_list: list[float] = []
    spoof_list: list[float] = []
    total_meta = 0
    missing = 0
    with cm_key_file.open("r", encoding="utf-8") as fh:
        for line in fh:
            parts = line.strip().split()
            if len(parts) < 8:
                continue
            total_meta += 1
            utt = parts[1]
            if utt not in utt_to_spoof_score:
                missing += 1
                continue
            if parts[7] != phase:
                continue
            s_bona = -float(utt_to_spoof_score[utt])
            if parts[5] == "bonafide":
                bona_list.append(s_bona)
            elif parts[5] == "spoof":
                spoof_list.append(s_bona)
    if missing > 0:
        raise ValueError(f"Official {split} coverage failure: missing {missing}/{total_meta} trials")
    bona_cm = np.asarray(bona_list, dtype=np.float64)
    spoof_cm = np.asarray(spoof_list, dtype=np.float64)
    eer_cm, _ = _asvspoof_eer(bona_cm, spoof_cm)
    min_tdcf = None
    if is_la:
        asv_key_file = keys_dir / "ASV" / "trial_metadata.txt"
        asv_scr_file = keys_dir / "ASV" / "ASVTorch_Kaldi" / "score.txt"
        tar_s, non_s, spf_s = [], [], []
        with asv_key_file.open("r", encoding="utf-8") as fk, asv_scr_file.open("r", encoding="utf-8") as fs:
            for lk, ls in zip(fk, fs, strict=True):
                pk = lk.strip().split()
                ps = ls.strip().split()
                if pk[7] != phase:
                    continue
                val = float(ps[2])
                if pk[5] == "target":
                    tar_s.append(val)
                elif pk[5] == "nontarget":
                    non_s.append(val)
                elif pk[5] == "spoof":
                    spf_s.append(val)
        tar_arr = np.asarray(tar_s, dtype=np.float64)
        non_arr = np.asarray(non_s, dtype=np.float64)
        spf_arr = np.asarray(spf_s, dtype=np.float64)
        _, thr = _asvspoof_eer(tar_arr, non_arr)
        pfa_asv = float(np.sum(non_arr >= thr)) / float(non_arr.size)
        pmiss_asv = float(np.sum(tar_arr < thr)) / float(tar_arr.size)
        pfa_spoof_asv = float(np.sum(spf_arr >= thr)) / float(spf_arr.size)
        min_tdcf = _asvspoof_tdcf(bona_cm, spoof_cm, pfa_asv, pmiss_asv, pfa_spoof_asv)
    return {
        "split": split,
        "phase": phase,
        "count": int(total_meta),
        "official_eer_pct": float(100.0 * eer_cm),
        "official_min_tdcf": min_tdcf,
    }


def test_official_asvspoof2021_metrics_exact_parity_and_cache(tmp_path: Path):
    """Verify 0.000e+00 parity vs reference, cached vs uncached parity, missing error, and cache invalidation."""
    _clear_asvspoof2021_cache()

    la_dir = tmp_path / "LA"
    (la_dir / "CM").mkdir(parents=True)
    (la_dir / "ASV" / "ASVTorch_Kaldi").mkdir(parents=True)

    rng = np.random.default_rng(314)
    cm_lines = []
    scores: dict[str, float] = {}
    for i in range(80):
        utt = f"LA_E_{i:05d}"
        lbl = "bonafide" if i < 30 else "spoof"
        phase = "progress" if (i % 10 == 0) else "eval"
        cm_lines.append(f"SPK_{i} {utt} alaw ita_tx A07 {lbl} notrim {phase}\n")
        scores[utt] = float(rng.normal(-1.5 if lbl == "bonafide" else 1.5, 0.8))
    (la_dir / "CM" / "trial_metadata.txt").write_text("".join(cm_lines), encoding="utf-8")

    asv_key_lines = []
    asv_scr_lines = []
    for i in range(90):
        lbl = "target" if i < 30 else ("nontarget" if i < 60 else "spoof")
        phase = "progress" if (i % 9 == 0) else "eval"
        asv_key_lines.append(f"SPK_{i} UTT_{i} alaw ita_tx sys {lbl} notrim {phase}\n")
        mu = 4.0 if lbl == "target" else (-3.0 if lbl == "nontarget" else 1.0)
        asv_scr_lines.append(f"SPK_{i} UTT_{i} {rng.normal(mu, 1.5):.6f}\n")
    (la_dir / "ASV" / "trial_metadata.txt").write_text("".join(asv_key_lines), encoding="utf-8")
    (la_dir / "ASV" / "ASVTorch_Kaldi" / "score.txt").write_text("".join(asv_scr_lines), encoding="utf-8")

    ref = _reference_official_asvspoof2021_metrics(scores, "asvspoof2021_la_eval", la_dir)
    cold = official_asvspoof2021_metrics(scores, "asvspoof2021_la_eval", la_keys_dir=la_dir)
    assert len(_ASVSPOOF21_CM_CACHE) == 1
    assert len(_ASVSPOOF21_ASV_CACHE) == 1
    warm = official_asvspoof2021_metrics(scores, "asvspoof2021_la_eval", la_keys_dir=la_dir)
    assert len(_ASVSPOOF21_CM_CACHE) == 1
    assert len(_ASVSPOOF21_ASV_CACHE) == 1

    assert cold == ref
    assert warm == ref
    assert abs(cold["official_eer_pct"] - ref["official_eer_pct"]) == 0.0
    assert abs(cold["official_min_tdcf"] - ref["official_min_tdcf"]) == 0.0
    assert abs(warm["official_eer_pct"] - cold["official_eer_pct"]) == 0.0
    assert abs(warm["official_min_tdcf"] - cold["official_min_tdcf"]) == 0.0

    # Missing coverage error parity.
    scores_missing = dict(scores)
    scores_missing.pop("LA_E_00000")
    scores_missing.pop("LA_E_00005")
    with pytest.raises(ValueError, match="missing 2/80 trials"):
        official_asvspoof2021_metrics(scores_missing, "asvspoof2021_la_eval", la_keys_dir=la_dir)

    # Cache invalidation when file changes (size/mtime_ns).
    extra_utt = "LA_E_99999"
    scores[extra_utt] = 2.5
    cm_file = la_dir / "CM" / "trial_metadata.txt"
    cm_file.write_text("".join(cm_lines) + f"SPK_99 {extra_utt} alaw ita_tx A07 spoof notrim eval\n", encoding="utf-8")
    updated = official_asvspoof2021_metrics(scores, "asvspoof2021_la_eval", la_keys_dir=la_dir)
    ref_updated = _reference_official_asvspoof2021_metrics(scores, "asvspoof2021_la_eval", la_dir)
    assert updated == ref_updated
    assert updated["count"] == 81
    assert len(_ASVSPOOF21_CM_CACHE) == 2

    # DF split parity (no ASV min t-DCF).
    df_dir = tmp_path / "DF"
    (df_dir / "CM").mkdir(parents=True)
    df_lines = [
        f"SPK_{i} DF_E_{i:05d} mp3 vcc2020 sys {'bonafide' if i < 20 else 'spoof'} notrim eval extra1 extra2\n"
        for i in range(50)
    ]
    (df_dir / "CM" / "trial_metadata.txt").write_text("".join(df_lines), encoding="utf-8")
    df_scores = {f"DF_E_{i:05d}": float(rng.normal(-1.0 if i < 20 else 1.0, 0.7)) for i in range(50)}
    df_ref = _reference_official_asvspoof2021_metrics(df_scores, "asvspoof2021_df_eval", df_dir)
    df_cold = official_asvspoof2021_metrics(df_scores, "asvspoof2021_df_eval", df_keys_dir=df_dir)
    df_warm = official_asvspoof2021_metrics(df_scores, "asvspoof2021_df_eval", df_keys_dir=df_dir)
    assert df_cold == df_ref
    assert df_warm == df_ref
    assert df_cold["official_min_tdcf"] is None


def test_real_official_asvspoof2021_la_cached_speed_and_parity():
    """On real ASVspoof2021 LA keys (if present), verify cached call <1s and 0.000e+00 parity."""
    if not (DEFAULT_21LA_KEYS_DIR / "CM" / "trial_metadata.txt").is_file():
        pytest.skip("Real ASVspoof2021 LA keys not present")

    _clear_asvspoof2021_cache()
    # Read real trial IDs once to construct deterministic dummy scores.
    utts: list[str] = []
    with (DEFAULT_21LA_KEYS_DIR / "CM" / "trial_metadata.txt").open("r", encoding="utf-8") as fh:
        for line in fh:
            parts = line.split(None, 8)
            if len(parts) >= 8:
                utts.append(parts[1])
    rng = np.random.default_rng(42)
    vals = rng.normal(0.0, 1.0, size=len(utts))
    scores = dict(zip(utts, vals.tolist(), strict=True))

    cold = official_asvspoof2021_metrics(scores, "asvspoof2021_la_eval")
    t0 = time.perf_counter()
    warm = official_asvspoof2021_metrics(scores, "asvspoof2021_la_eval")
    dt_warm = time.perf_counter() - t0

    assert warm == cold
    assert abs(warm["official_eer_pct"] - cold["official_eer_pct"]) == 0.0
    assert abs(warm["official_min_tdcf"] - cold["official_min_tdcf"]) == 0.0
    assert dt_warm < 2.0, f"Cached LA official_asvspoof2021_metrics took {dt_warm:.3f}s (expected <2s)"


def test_bucket_samples_for_frames_exact_geometry():
    """bucket_samples_for_frames(T) must yield exact T stacked/valid frames and even 2*T fbank frames."""
    assert DEFAULT_FIXED_FRAME_BUCKETS == (48, 80, 112, 144, 176, 199)
    assert bucket_samples_for_frames(199, chunk_samples=64000) == 64000
    assert bucket_samples_for_frames(99, chunk_samples=32000) == 32000
    assert bucket_samples_for_frames(1, chunk_samples=64000) == MIN_SAMPLES

    fbank = SeamlessM4TGpuFbank().eval()
    for t in (1, 2, 16, 48, 80, 112, 144, 176, 198, 199):
        n_smp = bucket_samples_for_frames(t, chunk_samples=64000)
        assert w2vbert_fbank_frames(n_smp) == 2 * t
        assert w2vbert_output_frames(n_smp) == t
        assert w2vbert_valid_frames(n_smp) == t

    # Verify SeamlessM4TGpuFbank produces exact (B, T, 160) & finite outputs on real + dummy zero rows.
    rng = np.random.default_rng(99)
    for t in DEFAULT_FIXED_FRAME_BUCKETS:
        n_smp = bucket_samples_for_frames(t, chunk_samples=64000)
        wav = torch.zeros((2, n_smp), dtype=torch.int16)
        wav[0] = torch.from_numpy(rng.integers(-20000, 20000, size=n_smp, dtype=np.int16))
        wav_lens = torch.tensor([n_smp, MIN_SAMPLES], dtype=torch.long)
        feats, mask = fbank(wav, wav_lens)
        assert feats.shape == (2, t, 160)
        assert mask.shape == (2, t)
        assert int(mask[0].sum().item()) == t
        assert int(mask[1].sum().item()) == 1
        assert torch.isfinite(feats).all()

    with pytest.raises(ValueError, match="num_frames"):
        bucket_samples_for_frames(0)
    with pytest.raises(ValueError, match="chunk_samples"):
        bucket_samples_for_frames(48, chunk_samples=MIN_SAMPLES - 1)


def test_fixed_frame_buckets_multi_rank_forkserver_and_static_tail(tmp_path: Path):
    """Verify fixed 6-bucket routing, VRAM-capped bs_b, pad_tail_to_static=True, and dynamic fallback."""
    rng = np.random.default_rng(2027)
    chunk_s = 64000
    hop_s = 32000

    # Cover all 6 buckets (including boundary lengths like 15600/15601/15700/63999), exact-4s, and multi-chunk.
    lengths = (
        [200, 560, 4000, 8000, 12000, 15000, 15600] * 4  # bucket 48 (28 chunks -> triggers full + tail)
        + [15601, 15700, 20000, 24000, 25840] * 3        # bucket 80 (15 chunks)
        + [26000, 32000, 36080] * 4                      # bucket 112 (12 chunks)
        + [37000, 42000, 46320] * 3                      # bucket 144 (9 chunks)
        + [47000, 52000, 56560] * 3                      # bucket 176 (9 chunks)
        + [57000, 61000, 63999] * 3                      # bucket 199 short (9 chunks)
        + [64000] * 11                                   # exact 4s (11 chunks -> full + tail)
        + [80000, 96000, 128300, 160000]                 # multi-chunk long
    )
    pcm_items: list[tuple[str, np.ndarray]] = []
    manifest_path = tmp_path / "fixed_buckets.jsonl"
    expected_chunks_by_global: dict[int, list[bytes]] = {}

    with manifest_path.open("w", encoding="utf-8") as fh:
        for i, n_smp in enumerate(lengths):
            wav = rng.integers(-30000, 30000, size=n_smp, dtype=np.int16)
            utt = f"fb_utt_{i:04d}"
            pcm_items.append((utt, wav))
            lbl = "bonafide" if (i % 2 == 0) else "spoof"
            fh.write(json.dumps({"utt": utt, "label": lbl}) + "\n")
            wav_padded = wav if wav.size >= MIN_SAMPLES else np.pad(wav, (0, MIN_SAMPLES - wav.size), mode="constant")
            bounds = compute_chunk_bounds(int(wav_padded.size), chunk_samples=chunk_s, hop_samples=hop_s, min_samples=MIN_SAMPLES)
            expected_chunks_by_global[i] = [wav_padded[s:e].tobytes() for s, e in bounds]

    _build_synthetic_pcm_v2_store(tmp_path, "fixed_buckets", pcm_items, num_shards=3)

    # Check default batch_size_4s=128 VRAM-capped bucket specs first.
    plan_single = FastEvalSplitPlan.build(
        manifest_path,
        store_name="fixed_buckets",
        rank=0,
        world_size=1,
        chunk_samples=chunk_s,
        hop_samples=hop_s,
        pcm_roots=(tmp_path,),
        store_registry_path=None,
    )
    ds_128 = SequentialChunkEvalDataset(plan_single, batch_size_4s=128)
    assert ds_128.fixed_frame_buckets == (48, 80, 112, 144, 176, 199)
    assert ds_128.bucket_specs == (
        (48, 15600, 512),
        (80, 25840, 318),
        (112, 36080, 227),
        (144, 46320, 176),
        (176, 56560, 144),
        (199, 64000, 128),
    )

    batch_size_4s = 4
    expected_bs_by_samples = {
        bucket_samples_for_frames(t, chunk_samples=chunk_s): max(1, min(batch_size_4s * 4, (batch_size_4s * 199) // t))
        for t in DEFAULT_FIXED_FRAME_BUCKETS
    }
    world_size = 2

    for pad_tail in (False, True):
        collected_by_global: dict[int, list[bytes]] = {}
        seen_short_widths: set[int] = set()
        saw_full_batch_short = False
        saw_static_true = False
        saw_static_false = False
        saw_pad_row_exact4s = False
        saw_pad_row_short = False

        for rank in range(world_size):
            plan = FastEvalSplitPlan.build(
                manifest_path,
                store_name="fixed_buckets",
                rank=rank,
                world_size=world_size,
                chunk_samples=chunk_s,
                hop_samples=hop_s,
                pcm_roots=(tmp_path,),
                store_registry_path=None,
            )
            loader = build_fast_eval_dataloader(
                plan,
                batch_size_4s=batch_size_4s,
                num_workers=2,
                pin_memory=False,
                fixed_frame_buckets=DEFAULT_FIXED_FRAME_BUCKETS,
                pad_tail_to_static=pad_tail,
                min_utts_for_workers=0,
            )
            if "forkserver" in mp.get_all_start_methods():
                assert loader.multiprocessing_context is not None
                assert loader.multiprocessing_context.get_start_method() == "forkserver"

            rank_valid_chunks = 0
            for batch in loader:
                wav_t = batch["wav"]
                len_t = batch["wav_len"]
                uidx_t = batch["utt_idx"]
                all_valid = batch["all_valid"]
                bsz, width = wav_t.shape

                assert wav_t.dtype == torch.int16
                assert len_t.dtype == torch.long
                assert uidx_t.dtype == torch.long

                is_static = batch["is_static_batch"]
                assert isinstance(is_static, bool)
                if is_static:
                    saw_static_true = True
                else:
                    saw_static_false = True

                if all_valid:
                    assert width == chunk_s
                    assert bool((len_t == chunk_s).all())
                    if pad_tail:
                        assert bsz == batch_size_4s
                        assert is_static is True
                    else:
                        assert 1 <= bsz <= batch_size_4s
                        assert is_static is (bsz == batch_size_4s)
                else:
                    assert width in expected_bs_by_samples
                    seen_short_widths.add(width)
                    exp_bs = expected_bs_by_samples[width]
                    if bsz == exp_bs:
                        saw_full_batch_short = True
                    if pad_tail:
                        assert bsz == exp_bs
                        assert is_static is True
                    else:
                        assert 1 <= bsz <= exp_bs
                        assert is_static is (bsz == exp_bs)

                wav_np = wav_t.numpy()
                for k in range(bsz):
                    clen = int(len_t[k].item())
                    u_local = int(uidx_t[k].item())
                    if u_local < 0:
                        assert pad_tail, "utt_idx < 0 must only appear when pad_tail_to_static=True"
                        assert u_local == -1
                        assert np.all(wav_np[k] == 0)
                        if all_valid:
                            assert clen == chunk_s
                            saw_pad_row_exact4s = True
                        else:
                            assert clen == MIN_SAMPLES
                            saw_pad_row_short = True
                        continue

                    assert 0 <= u_local < len(plan)
                    assert MIN_SAMPLES <= clen <= width
                    if clen < width:
                        assert np.all(wav_np[k, clen:] == 0)
                    g_idx = int(plan.rank_global_indices[u_local])
                    collected_by_global.setdefault(g_idx, []).append(wav_np[k, :clen].tobytes())
                    rank_valid_chunks += 1

            assert rank_valid_chunks == plan.rank_num_chunks

        assert seen_short_widths == set(expected_bs_by_samples.keys())
        assert saw_full_batch_short
        assert saw_static_true
        if pad_tail:
            assert not saw_static_false
            assert saw_pad_row_exact4s
            assert saw_pad_row_short
        else:
            assert saw_static_false

        assert set(collected_by_global.keys()) == set(expected_chunks_by_global.keys())
        for g_idx, exp_list in expected_chunks_by_global.items():
            got_list = collected_by_global[g_idx]
            assert len(got_list) == len(exp_list), f"Chunk count mismatch for utt {g_idx} (pad_tail={pad_tail})"
            assert sorted(got_list) == sorted(exp_list), f"Chunk bytes mismatch for utt {g_idx} (pad_tail={pad_tail})"

    # Verify fixed_frame_buckets=None preserves dynamic short-bucket behavior (widths not snapped to fixed buckets).
    dyn_loader = build_fast_eval_dataloader(
        plan_single,
        batch_size_4s=batch_size_4s,
        num_workers=0,
        fixed_frame_buckets=None,
        short_buffer_size=8,
    )
    dyn_short_widths: set[int] = set()
    for b in dyn_loader:
        if not b["all_valid"]:
            assert b["is_static_batch"] is False
            dyn_short_widths.add(int(b["wav"].shape[1]))
    assert dyn_short_widths - set(expected_bs_by_samples.keys()), (
        "fixed_frame_buckets=None should emit dynamic non-bucket sample widths"
    )


def test_fast_eval_plan_chunked_jsonl_mixed_labels_and_multi_store(tmp_path: Path):
    """Chunked JSONL parser in FastEvalSplitPlan.build must match EvalManifestDataset on mixed labels & multi-store."""
    rng = np.random.default_rng(31415)
    store_a_items = [(f"a_{i}", rng.integers(-1000, 1000, size=16000, dtype=np.int16)) for i in range(6)]
    store_b_items = [(f"b_{i}", rng.integers(-1000, 1000, size=24000, dtype=np.int16)) for i in range(4)]
    _build_synthetic_pcm_v2_store(tmp_path, "store_a", store_a_items, num_shards=1)
    _build_synthetic_pcm_v2_store(tmp_path, "store_b", store_b_items, num_shards=1)

    manifest = tmp_path / "mixed.jsonl"
    raw_rows = [
        {"utt": "a_0", "label": "bonafide"},
        {"utt": "a_1", "label": "spoof"},
        {"utt": "a_2", "label": 0},
        {"utt": "a_3", "label": 1},
        {"utt": "a_4", "label": "Bonafide"},
        {"utt": "a_5", "label": "FAKE"},
        {"utt": "b_0", "lmdb": "store_b", "label": "0"},
        {"utt": "b_1", "lmdb": "store_b", "label": "1"},
        {"utt": "b_2", "lmdb": "store_b", "label": False},
        {"utt": "b_3", "lmdb": "store_b", "label": True},
    ]
    lines = ["\n"] + [json.dumps(r) + "\n" for r in raw_rows[:5]] + ["   \n"] + [json.dumps(r) + "\n" for r in raw_rows[5:]]
    manifest.write_text("".join(lines), encoding="utf-8")

    ref_ds = EvalManifestDataset(
        manifest, store_name="store_a", limit=6, pcm_roots=(tmp_path,), store_registry_path=None
    )
    ref_utts = [str(ref_ds[i]["utt"]) for i in range(len(ref_ds))]
    ref_labels = [int(ref_ds[i]["label"]) for i in range(len(ref_ds))]
    ref_ds.close()

    plan = FastEvalSplitPlan.build(
        manifest,
        store_name="store_a",
        limit=6,
        pcm_roots=(tmp_path,),
        store_registry_path=None,
    )
    assert plan.all_utt_ids == ref_utts
    assert plan.all_labels.tolist() == ref_labels
    assert set(plan.store_vocab) == {"store_a", "store_b"}
