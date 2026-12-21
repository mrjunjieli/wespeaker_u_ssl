"""Tests for hot-root-first PcmAudioPool resolution and zero-pickle columnar eval_v1 cache."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil

import numpy as np
import pytest

from u_ssl_antispoof.data import dataset as dataset_mod
from u_ssl_antispoof.data.dataset import FastEvalSplitPlan
from u_ssl_antispoof.data.eval_cache import (
    EVAL_CACHE_SCHEMA_VERSION,
    build_split_eval_cache,
    try_load_split_eval_cache,
)
from u_ssl_antispoof.data.pcm_store import (
    PCM_IDX_HEADER_STRUCT,
    PCM_IDX_MAGIC,
    PCM_IDX_RECORD_STRUCT,
    PCM_IDX_VERSION,
    PcmAudioPool,
)


def _build_synthetic_pcm_v2_store(
    root: Path,
    store_name: str,
    items: list[tuple[str, np.ndarray]],
    *,
    generation: str = "gen_test_001",
    store_sha256: str = "a" * 64,
    num_shards: int = 2,
) -> Path:
    """Create a valid PCM v2 multi-shard store on disk with explicit generation + SHA-256."""
    store_dir = root / f"{store_name}.pcm"
    gen_dir = store_dir / generation
    gen_dir.mkdir(parents=True, exist_ok=True)
    (store_dir / "CURRENT").write_text(generation + "\n", encoding="utf-8")

    shard_buffers: list[bytearray] = [bytearray() for _ in range(num_shards)]
    raw_records: list[tuple[int, bytes, int, int, int]] = []

    for idx, (key, arr) in enumerate(items):
        pcm = np.ascontiguousarray(arr, dtype="<i2")
        sid = idx % num_shards
        byte_off = len(shard_buffers[sid])
        shard_buffers[sid].extend(pcm.tobytes())
        kb = key.encode("utf-8")
        h = int.from_bytes(hashlib.blake2b(kb, digest_size=8).digest(), "little")
        raw_records.append((h, kb, sid, byte_off, int(pcm.size)))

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
        "store_sha256": store_sha256,
        "shards": shards_manifest,
    }
    (gen_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return store_dir


def _write_registry(
    reg_path: Path,
    entries: dict[str, dict[str, str]],
) -> Path:
    reg_path.write_text(json.dumps({"stores": entries}, indent=2), encoding="utf-8")
    return reg_path


def _assert_plans_identical(a: FastEvalSplitPlan, b: FastEvalSplitPlan) -> None:
    assert a.manifest_path == b.manifest_path
    assert a.store_name == b.store_name
    assert a.rank == b.rank
    assert a.world_size == b.world_size
    assert a.chunk_samples == b.chunk_samples
    assert a.hop_samples == b.hop_samples
    assert a.total_utts == b.total_utts
    assert a.total_chunks == b.total_chunks
    assert a.store_vocab == b.store_vocab
    assert a.all_utt_ids == b.all_utt_ids
    assert a.all_labels.dtype == b.all_labels.dtype
    assert np.array_equal(a.all_labels, b.all_labels)
    assert a.rank_utt_ids == b.rank_utt_ids
    assert a.rank_labels.dtype == b.rank_labels.dtype
    assert np.array_equal(a.rank_labels, b.rank_labels)
    assert a.rank_global_indices.dtype == b.rank_global_indices.dtype
    assert np.array_equal(a.rank_global_indices, b.rank_global_indices)
    assert a.rank_store_ids.dtype == b.rank_store_ids.dtype
    assert np.array_equal(a.rank_store_ids, b.rank_store_ids)
    assert a.rank_shard_ids.dtype == b.rank_shard_ids.dtype
    assert np.array_equal(a.rank_shard_ids, b.rank_shard_ids)
    assert a.rank_byte_offsets.dtype == b.rank_byte_offsets.dtype
    assert np.array_equal(a.rank_byte_offsets, b.rank_byte_offsets)
    assert a.rank_num_samples.dtype == b.rank_num_samples.dtype
    assert np.array_equal(a.rank_num_samples, b.rank_num_samples)
    assert a.rank_chunk_counts.dtype == b.rank_chunk_counts.dtype
    assert np.array_equal(a.rank_chunk_counts, b.rank_chunk_counts)
    assert a.rank_num_chunks == b.rank_num_chunks


def test_hot_root_first_pcm_resolution_and_sha_verification(tmp_path: Path) -> None:
    hot_root = tmp_path / "hot_pcm"
    cold_root = tmp_path / "cold_eval_pcm"
    hot_root.mkdir()
    cold_root.mkdir()

    rng = np.random.default_rng(123)
    wav_i16 = rng.integers(-20000, 20000, size=(16000,), dtype=np.int16)
    sha_ok = "1" * 64
    gen_ok = "gen_20261204_ok"

    cold_store = _build_synthetic_pcm_v2_store(
        cold_root,
        "asvspoof5_track1_eval",
        [("utt_001", wav_i16)],
        generation=gen_ok,
        store_sha256=sha_ok,
    )
    reg_path = _write_registry(
        tmp_path / "store_registry.json",
        {
            "asvspoof5_track1_eval": {
                "pcm_store": "asvspoof5_track1_eval",
                "pcm_dir": str(cold_store),
                "generation": gen_ok,
                "store_sha256": sha_ok,
                "tier": "cold",
            }
        },
    )

    # 1. Hot root empty -> resolves to cold root.
    pool = PcmAudioPool(pcm_roots=(hot_root, cold_root), store_registry_path=reg_path)
    try:
        resolved_dir, resolved_gen = pool.resolve_store_dir("asvspoof5_track1_eval")
        assert resolved_dir == cold_store
        assert resolved_gen == gen_ok
        st = pool.get_store("asvspoof5_track1_eval")
        assert st.gen_dir == cold_store / gen_ok
        assert st.store_sha256 == sha_ok
    finally:
        pool.close()

    # 2. Hot root absent, pcm_roots only lists hot_root -> falls back to registry entry["pcm_dir"].
    pool_hot_only = PcmAudioPool(pcm_roots=(hot_root,), store_registry_path=reg_path)
    try:
        resolved_dir, resolved_gen = pool_hot_only.resolve_store_dir("asvspoof5_track1_eval")
        assert resolved_dir == cold_store
        assert resolved_gen == gen_ok
    finally:
        pool_hot_only.close()

    # 3. Stage identical store onto hot_root -> hot overrides cold registry pcm_dir!
    hot_store = hot_root / "asvspoof5_track1_eval.pcm"
    shutil.copytree(cold_store, hot_store)
    pool_hot = PcmAudioPool(pcm_roots=(hot_root, cold_root), store_registry_path=reg_path)
    try:
        resolved_dir, resolved_gen = pool_hot.resolve_store_dir("asvspoof5_track1_eval")
        assert resolved_dir == hot_store
        assert resolved_gen == gen_ok
        st = pool_hot.get_store("asvspoof5_track1_eval")
        assert st.gen_dir == hot_store / gen_ok
        assert st.store_sha256 == sha_ok
        loc = st.resolve_locator("utt_001")
        assert loc is not None
        assert np.array_equal(st.read_int16_by_locator(*loc), wav_i16)
    finally:
        pool_hot.close()

    # 4. Hot has mismatched generation (gen_old instead of gen_ok) -> falls back to cold!
    shutil.rmtree(hot_store)
    _build_synthetic_pcm_v2_store(
        hot_root,
        "asvspoof5_track1_eval",
        [("utt_001", wav_i16)],
        generation="gen_stale_old",
        store_sha256=sha_ok,
    )
    pool_fallback = PcmAudioPool(pcm_roots=(hot_root, cold_root), store_registry_path=reg_path)
    try:
        resolved_dir, resolved_gen = pool_fallback.resolve_store_dir("asvspoof5_track1_eval")
        assert resolved_dir == cold_store
        assert resolved_gen == gen_ok
        assert pool_fallback.get_store("asvspoof5_track1_eval").gen_dir == cold_store / gen_ok
    finally:
        pool_fallback.close()

    # 5. Hot has matching generation dir, but corrupted store_sha256 -> PcmShardStore raises ValueError!
    shutil.rmtree(hot_store)
    _build_synthetic_pcm_v2_store(
        hot_root,
        "asvspoof5_track1_eval",
        [("utt_001", wav_i16)],
        generation=gen_ok,
        store_sha256="9" * 64,
    )
    pool_bad_sha = PcmAudioPool(pcm_roots=(hot_root, cold_root), store_registry_path=reg_path)
    try:
        with pytest.raises(ValueError, match="store_sha256 mismatch"):
            pool_bad_sha.get_store("asvspoof5_track1_eval")
    finally:
        pool_bad_sha.close()


def test_eval_cache_build_load_and_invalidation(tmp_path: Path) -> None:
    hot_root = tmp_path / "hot_pcm"
    cold_root = tmp_path / "cold_eval_pcm"
    cache_root = tmp_path / "eval_v1"
    hot_root.mkdir()
    cold_root.mkdir()

    rng = np.random.default_rng(7)
    items = [
        (f"utt_{i:03d}", rng.integers(-16000, 16000, size=(8000 + i * 3200,), dtype=np.int16))
        for i in range(10)
    ]
    gen_v1 = "gen_v1"
    sha_v1 = "a" * 64
    cold_store = _build_synthetic_pcm_v2_store(
        cold_root,
        "synth_eval",
        items,
        generation=gen_v1,
        store_sha256=sha_v1,
    )
    reg_path = _write_registry(
        tmp_path / "store_registry.json",
        {
            "synth_eval": {
                "pcm_store": "synth_eval",
                "pcm_dir": str(cold_store),
                "generation": gen_v1,
                "store_sha256": sha_v1,
            }
        },
    )

    manifest_path = tmp_path / "synth_eval.jsonl"
    rows = [
        {"utt": f"utt_{i:03d}", "label": "bonafide" if i % 2 == 0 else "spoof"}
        for i in range(10)
    ]
    manifest_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    meta = build_split_eval_cache(
        "synth_eval",
        manifest_path,
        eval_cache_root=cache_root,
        pcm_roots=(hot_root, cold_root),
        store_registry_path=reg_path,
    )
    assert meta["schema_version"] == EVAL_CACHE_SCHEMA_VERSION
    assert meta["split_name"] == "synth_eval"
    assert meta["num_rows"] == 10
    assert meta["store_vocab"] == ["synth_eval"]
    assert meta["store_meta"]["synth_eval"] == {"generation": gen_v1, "store_sha256": sha_v1}

    split_dir = cache_root / "synth_eval"
    expected_files = {
        "meta.json",
        "utt_ids.txt",
        "label.npy",
        "store_id.npy",
        "shard_id.npy",
        "byte_offset.npy",
        "num_samples.npy",
    }
    assert {p.name for p in split_dir.iterdir()} == expected_files
    # Ensure zero temp directories left behind in cache_root.
    assert [p.name for p in cache_root.iterdir()] == ["synth_eval"]

    # Validate exact zero-pickle dtypes.
    assert np.load(split_dir / "label.npy", allow_pickle=False).dtype == np.int8
    assert np.load(split_dir / "store_id.npy", allow_pickle=False).dtype == np.uint16
    assert np.load(split_dir / "shard_id.npy", allow_pickle=False).dtype == np.uint16
    assert np.load(split_dir / "byte_offset.npy", allow_pickle=False).dtype == np.uint64
    assert np.load(split_dir / "num_samples.npy", allow_pickle=False).dtype == np.uint32

    # Valid cache hit (cold root).
    loaded = try_load_split_eval_cache(
        "synth_eval",
        manifest_path,
        eval_cache_root=cache_root,
        pcm_roots=(hot_root, cold_root),
        store_registry_path=reg_path,
    )
    assert loaded is not None
    assert loaded.utt_ids == [f"utt_{i:03d}" for i in range(10)]
    assert np.array_equal(loaded.labels, np.array([i % 2 for i in range(10)], dtype=np.int8))

    # Stage same store onto hot_root -> cache MUST still hit seamlessly!
    shutil.copytree(cold_store, hot_root / "synth_eval.pcm")
    loaded_hot = try_load_split_eval_cache(
        "synth_eval",
        manifest_path,
        eval_cache_root=cache_root,
        pcm_roots=(hot_root, cold_root),
        store_registry_path=reg_path,
    )
    assert loaded_hot is not None
    shutil.rmtree(hot_root / "synth_eval.pcm")

    # Invalidation 1: manifest mtime_ns change.
    orig_stat = manifest_path.stat()
    os.utime(manifest_path, ns=(orig_stat.st_atime_ns, orig_stat.st_mtime_ns + 5_000_000))
    assert (
        try_load_split_eval_cache(
            "synth_eval",
            manifest_path,
            eval_cache_root=cache_root,
            pcm_roots=(hot_root, cold_root),
            store_registry_path=reg_path,
        )
        is None
    )
    # Restore mtime -> valid again.
    os.utime(manifest_path, ns=(orig_stat.st_atime_ns, orig_stat.st_mtime_ns))
    assert (
        try_load_split_eval_cache(
            "synth_eval",
            manifest_path,
            eval_cache_root=cache_root,
            pcm_roots=(hot_root, cold_root),
            store_registry_path=reg_path,
        )
        is not None
    )

    # Invalidation 2: manifest size change (even if mtime restored).
    orig_text = manifest_path.read_text(encoding="utf-8")
    manifest_path.write_text(orig_text + "\n", encoding="utf-8")
    os.utime(manifest_path, ns=(orig_stat.st_atime_ns, orig_stat.st_mtime_ns))
    assert (
        try_load_split_eval_cache(
            "synth_eval",
            manifest_path,
            eval_cache_root=cache_root,
            pcm_roots=(hot_root, cold_root),
            store_registry_path=reg_path,
        )
        is None
    )
    # Restore original manifest content & mtime.
    manifest_path.write_text(orig_text, encoding="utf-8")
    os.utime(manifest_path, ns=(orig_stat.st_atime_ns, orig_stat.st_mtime_ns))
    assert (
        try_load_split_eval_cache(
            "synth_eval",
            manifest_path,
            eval_cache_root=cache_root,
            pcm_roots=(hot_root, cold_root),
            store_registry_path=reg_path,
        )
        is not None
    )

    # Invalidation 3: store generation change.
    gen_v2 = "gen_v2"
    _build_synthetic_pcm_v2_store(
        cold_root,
        "synth_eval",
        items,
        generation=gen_v2,
        store_sha256=sha_v1,
    )
    _write_registry(
        reg_path,
        {
            "synth_eval": {
                "pcm_store": "synth_eval",
                "pcm_dir": str(cold_store),
                "generation": gen_v2,
                "store_sha256": sha_v1,
            }
        },
    )
    assert (
        try_load_split_eval_cache(
            "synth_eval",
            manifest_path,
            eval_cache_root=cache_root,
            pcm_roots=(hot_root, cold_root),
            store_registry_path=reg_path,
        )
        is None
    )

    # Rebuild atomically over existing cache with force=True -> valid again and no leftover temp dirs.
    meta2 = build_split_eval_cache(
        "synth_eval",
        manifest_path,
        eval_cache_root=cache_root,
        pcm_roots=(hot_root, cold_root),
        store_registry_path=reg_path,
        force=True,
    )
    assert meta2["store_meta"]["synth_eval"]["generation"] == gen_v2
    assert [p.name for p in cache_root.iterdir()] == ["synth_eval"]
    assert (
        try_load_split_eval_cache(
            "synth_eval",
            manifest_path,
            eval_cache_root=cache_root,
            pcm_roots=(hot_root, cold_root),
            store_registry_path=reg_path,
        )
        is not None
    )

    # Invalidation 4: store_sha256 change (with same generation).
    sha_v2 = "b" * 64
    _build_synthetic_pcm_v2_store(
        cold_root,
        "synth_eval",
        items,
        generation=gen_v2,
        store_sha256=sha_v2,
    )
    _write_registry(
        reg_path,
        {
            "synth_eval": {
                "pcm_store": "synth_eval",
                "pcm_dir": str(cold_store),
                "generation": gen_v2,
                "store_sha256": sha_v2,
            }
        },
    )
    assert (
        try_load_split_eval_cache(
            "synth_eval",
            manifest_path,
            eval_cache_root=cache_root,
            pcm_roots=(hot_root, cold_root),
            store_registry_path=reg_path,
        )
        is None
    )


@pytest.mark.parametrize("multi_store", [False, True])
def test_fast_eval_split_plan_cached_vs_uncached_parity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    multi_store: bool,
) -> None:
    hot_root = tmp_path / "hot_pcm"
    cold_root = tmp_path / "cold_eval_pcm"
    cache_root = tmp_path / "eval_v1"
    hot_root.mkdir()
    cold_root.mkdir()

    rng = np.random.default_rng(42)
    # Mix of short (< 4s), exact 4s, and multi-chunk (> 4s) waveforms.
    lengths = [
        4000, 16000, 32000, 64000, 80000, 96000, 130000, 48000,
        64000, 110000, 12000, 72000, 64000, 145000, 24000, 99000,
        15000, 64000, 105000, 36000,
    ]
    items_a = [
        (f"utt_{i:03d}", rng.integers(-25000, 25000, size=(lengths[i],), dtype=np.int16))
        for i in range(len(lengths))
    ]
    store_a = _build_synthetic_pcm_v2_store(
        cold_root,
        "parity_split",
        items_a,
        generation="gen_a",
        store_sha256="c" * 64,
        num_shards=3,
    )
    reg_entries = {
        "parity_split": {
            "pcm_store": "parity_split",
            "pcm_dir": str(store_a),
            "generation": "gen_a",
            "store_sha256": "c" * 64,
        }
    }

    rows = []
    if multi_store:
        items_b = [
            (f"aux_{i:03d}", rng.integers(-25000, 25000, size=(lengths[i],), dtype=np.int16))
            for i in range(len(lengths))
        ]
        store_b = _build_synthetic_pcm_v2_store(
            hot_root,
            "aux_store",
            items_b,
            generation="gen_b",
            store_sha256="d" * 64,
            num_shards=2,
        )
        reg_entries["aux_store"] = {
            "pcm_store": "aux_store",
            "pcm_dir": str(store_b),
            "generation": "gen_b",
            "store_sha256": "d" * 64,
        }
        for i in range(len(lengths)):
            use_aux = i >= 12
            rows.append(
                {
                    "utt": f"row_{i:03d}",
                    "lmdb": "aux_store" if use_aux else "parity_split",
                    "lmdb_key": f"aux_{i:03d}" if use_aux else f"utt_{i:03d}",
                    "label": 0 if (i % 3 == 0) else 1,
                }
            )
    else:
        for i in range(len(lengths)):
            rows.append(
                {
                    "utt": f"utt_{i:03d}",
                    "label": "bonafide" if (i % 3 == 0) else "spoof",
                }
            )

    reg_path = _write_registry(tmp_path / "store_registry.json", reg_entries)
    manifest_path = tmp_path / "parity_split.jsonl"
    manifest_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    build_split_eval_cache(
        "parity_split",
        manifest_path,
        eval_cache_root=cache_root,
        pcm_roots=(hot_root, cold_root),
        store_registry_path=reg_path,
    )

    for limit in (0, 8, 2):
        for world_size in (1, 2):
            for rank in range(world_size):
                uncached = FastEvalSplitPlan.build(
                    manifest_path,
                    store_name="parity_split",
                    rank=rank,
                    world_size=world_size,
                    limit=limit,
                    pcm_roots=(hot_root, cold_root),
                    store_registry_path=reg_path,
                    eval_cache_root=None,
                )

                # Verify cached build never touches JSONL parser!
                def _forbid_jsonl(*_args, **_kwargs):
                    raise AssertionError("Cache hit must not parse JSONL")

                with monkeypatch.context() as mp:
                    mp.setattr(dataset_mod, "parse_eval_manifest_columns", _forbid_jsonl)
                    cached = FastEvalSplitPlan.build(
                        manifest_path,
                        store_name="parity_split",
                        rank=rank,
                        world_size=world_size,
                        limit=limit,
                        pcm_roots=(hot_root, cold_root),
                        store_registry_path=reg_path,
                        eval_cache_root=cache_root,
                    )

                _assert_plans_identical(cached, uncached)


def test_eval_cache_empty_manifest_parity(tmp_path: Path) -> None:
    cache_root = tmp_path / "eval_v1"
    manifest_path = tmp_path / "empty_split.jsonl"
    manifest_path.write_text("", encoding="utf-8")

    meta = build_split_eval_cache(
        "empty_split",
        manifest_path,
        eval_cache_root=cache_root,
        pcm_roots=(tmp_path,),
        store_registry_path=None,
    )
    assert meta["num_rows"] == 0
    assert meta["store_vocab"] == []

    uncached = FastEvalSplitPlan.build(
        manifest_path,
        store_name="empty_split",
        rank=0,
        world_size=2,
        pcm_roots=(tmp_path,),
        store_registry_path=None,
        eval_cache_root=None,
    )
    cached = FastEvalSplitPlan.build(
        manifest_path,
        store_name="empty_split",
        rank=0,
        world_size=2,
        pcm_roots=(tmp_path,),
        store_registry_path=None,
        eval_cache_root=cache_root,
    )
    _assert_plans_identical(cached, uncached)
