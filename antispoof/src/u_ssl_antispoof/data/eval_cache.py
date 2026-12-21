"""Zero-pickle columnar evaluation split cache (JSON + ``.npy`` + UTF-8 text).

Eliminates repeated JSONL parsing and PCM v2 mmap binary-search locator lookups across
evaluation runs while guaranteeing 100% exact parity and automatic invalidation on any
manifest or PCM store generation/SHA-256 change.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any
import uuid

import numpy as np

from u_ssl_antispoof.data.pcm_store import (
    DEFAULT_COLD_PCM_ROOT,
    DEFAULT_HOT_PCM_ROOT,
    DEFAULT_STORE_REGISTRY,
    PcmAudioPool,
)

LOGGER = logging.getLogger(__name__)

DEFAULT_EVAL_CACHE_ROOT = Path(os.environ.get("U_SSL_DATA_ROOT", "/path/to/unispoof_data")) / "manifest_cache/eval_v1"
EVAL_CACHE_SCHEMA_VERSION = 1

_FAST_BINARY_LABEL_MAP: dict[Any, int] = {
    0: 0,
    1: 1,
    "0": 0,
    "1": 1,
    "bonafide": 0,
    "spoof": 1,
}


def coerce_binary_label(val: Any) -> int:
    """Convert heterogeneous JSONL label encodings to canonical binary ``0`` / ``1``."""
    if isinstance(val, (int, np.integer)):
        return 1 if int(val) != 0 else 0
    s = str(val).strip().lower()
    if s in ("0", "bonafide", "bona_fide", "bona-fide", "real", "human", "genuine"):
        return 0
    if s in ("1", "spoof", "fake", "synthetic", "deepfake", "manipulated"):
        return 1
    return 1 if float(val) > 0.5 else 0


def _validate_split_name(split_name: str) -> str:
    name = str(split_name).strip()
    if not name or "/" in name or "\\" in name or name in (".", ".."):
        raise ValueError(f"Invalid split_name for eval cache: {split_name!r}")
    return name


def parse_eval_manifest_columns(
    manifest_path: str | Path,
    *,
    store_name: str,
) -> tuple[list[str], list[int], list[str], list[str], bool]:
    """Stream-parse an evaluation JSONL manifest into parallel columns."""
    mpath = Path(manifest_path)
    sname = str(store_name)
    all_utts: list[str] = []
    all_labels_list: list[int] = []
    all_store_refs: list[str] = []
    all_keys: list[str] = []

    loads = json.loads
    get_fast_lbl = _FAST_BINARY_LABEL_MAP.get
    u_append = all_utts.append
    l_append = all_labels_list.append
    s_append = all_store_refs.append
    k_append = all_keys.append
    single_default_store = True

    with mpath.open("r", encoding="utf-8", buffering=1 << 20) as fh:
        while True:
            lines = fh.readlines(4 << 20)
            if not lines:
                break
            non_empty = [ln for ln in lines if ln and not ln.isspace()]
            if not non_empty:
                continue
            rows = loads("[" + ",".join(non_empty) + "]")
            for row in rows:
                utt = row["utt"]
                if type(utt) is not str:
                    utt = str(utt)
                u_append(utt)
                raw_lbl = row.get("label", 0)
                lv = get_fast_lbl(raw_lbl) if type(raw_lbl) in (str, int) else None
                l_append(lv if lv is not None else coerce_binary_label(raw_lbl))
                sref = row.get("lmdb")
                if sref:
                    sref_s = sref if type(sref) is str else str(sref)
                    if sref_s != sname:
                        single_default_store = False
                    s_append(sref_s)
                else:
                    s_append(sname)
                key = row.get("lmdb_key") or row.get("key") or utt
                k_append(key if type(key) is str else str(key))

    return all_utts, all_labels_list, all_store_refs, all_keys, single_default_store


def resolve_eval_manifest_locators(
    all_store_refs: Sequence[str],
    all_keys: Sequence[str],
    *,
    store_name: str,
    single_default_store: bool,
    pcm_roots: Sequence[str | Path] = (DEFAULT_HOT_PCM_ROOT, DEFAULT_COLD_PCM_ROOT),
    store_registry_path: str | Path | None = DEFAULT_STORE_REGISTRY,
) -> tuple[
    tuple[str, ...],
    dict[str, dict[str, str]],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Batch-resolve PCM v2 locators and capture resolved store generation + SHA-256 metadata."""
    total_utts = len(all_keys)
    sname = str(store_name)
    if total_utts == 0:
        return (
            (),
            {},
            np.empty((0,), dtype=np.int32),
            np.empty((0,), dtype=np.int32),
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=np.int64),
        )

    roots_tuple = tuple(Path(p) for p in pcm_roots)
    reg_path = Path(store_registry_path) if store_registry_path is not None else None
    store_meta: dict[str, dict[str, str]] = {}

    if single_default_store:
        store_vocab: tuple[str, ...] = (sname,)
        store_ids = np.zeros((total_utts,), dtype=np.int32)
        shard_ids = np.empty((total_utts,), dtype=np.int32)
        byte_offsets = np.empty((total_utts,), dtype=np.int64)
        num_samples = np.empty((total_utts,), dtype=np.int64)

        pool = PcmAudioPool(
            pcm_roots=roots_tuple,
            store_registry_path=reg_path,
            store_vocab=store_vocab,
        )
        try:
            st = pool.get_store(0)
            store_meta[sname] = {
                "generation": st.generation,
                "store_sha256": st.store_sha256,
            }
            locs = st.resolve_locators_batch(all_keys)
            for i, (k, loc) in enumerate(zip(all_keys, locs, strict=True)):
                if loc is None:
                    raise KeyError(f"Key {k!r} not found in PCM v2 store {sname!r}")
                shard_ids[i] = loc[0]
                byte_offsets[i] = loc[1]
                num_samples[i] = loc[2]
        finally:
            pool.close()
        return store_vocab, store_meta, store_ids, shard_ids, byte_offsets, num_samples

    store_to_indices: dict[str, list[int]] = {}
    for idx, sref in enumerate(all_store_refs):
        grp = store_to_indices.get(sref)
        if grp is None:
            store_to_indices[sref] = [idx]
        else:
            grp.append(idx)

    store_vocab = tuple(sorted(store_to_indices.keys()))
    store_ids = np.empty((total_utts,), dtype=np.int32)
    shard_ids = np.empty((total_utts,), dtype=np.int32)
    byte_offsets = np.empty((total_utts,), dtype=np.int64)
    num_samples = np.empty((total_utts,), dtype=np.int64)

    pool = PcmAudioPool(
        pcm_roots=roots_tuple,
        store_registry_path=reg_path,
        store_vocab=store_vocab,
    )
    try:
        for sid, sref in enumerate(store_vocab):
            st = pool.get_store(sid)
            store_meta[sref] = {
                "generation": st.generation,
                "store_sha256": st.store_sha256,
            }
            idxs = store_to_indices[sref]
            sub_keys = [all_keys[i] for i in idxs]
            locs = st.resolve_locators_batch(sub_keys)
            for i, k, loc in zip(idxs, sub_keys, locs, strict=True):
                if loc is None:
                    raise KeyError(f"Key {k!r} not found in PCM v2 store {sref!r}")
                store_ids[i] = sid
                shard_ids[i] = loc[0]
                byte_offsets[i] = loc[1]
                num_samples[i] = loc[2]
    finally:
        pool.close()

    return store_vocab, store_meta, store_ids, shard_ids, byte_offsets, num_samples


@dataclass(frozen=True)
class LoadedEvalCache:
    """Validated zero-pickle columnar evaluation split loaded from disk."""

    split_name: str
    manifest_path: Path
    utt_ids: list[str]
    labels: np.ndarray        # int8
    store_ids: np.ndarray     # uint16
    shard_ids: np.ndarray     # uint16
    byte_offsets: np.ndarray  # uint64
    num_samples: np.ndarray   # uint32
    store_vocab: tuple[str, ...]
    meta: dict[str, Any]


def build_split_eval_cache(
    split_name: str,
    manifest_path: str | Path,
    *,
    eval_cache_root: str | Path = DEFAULT_EVAL_CACHE_ROOT,
    pcm_roots: Sequence[str | Path] = (DEFAULT_HOT_PCM_ROOT, DEFAULT_COLD_PCM_ROOT),
    store_registry_path: str | Path | None = DEFAULT_STORE_REGISTRY,
    store_name: str | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Build (or reuse if up-to-date) a zero-pickle columnar eval cache for one split.

    Writes atomically into ``<eval_cache_root>/<split_name>/`` containing only:
    ``meta.json``, ``utt_ids.txt``, ``label.npy`` (``int8``), ``store_id.npy`` (``uint16``),
    ``shard_id.npy`` (``uint16``), ``byte_offset.npy`` (``uint64``), and
    ``num_samples.npy`` (``uint32``).
    """
    sp_name = _validate_split_name(split_name)
    mpath = Path(manifest_path)
    if not mpath.is_file():
        raise FileNotFoundError(f"Manifest not found for split={sp_name!r}: {mpath}")
    sname = str(store_name) if store_name else sp_name
    cache_root = Path(eval_cache_root)

    if not force:
        existing = try_load_split_eval_cache(
            sp_name,
            mpath,
            eval_cache_root=cache_root,
            pcm_roots=pcm_roots,
            store_registry_path=store_registry_path,
        )
        if existing is not None:
            return dict(existing.meta)

    st = mpath.stat()
    manifest_size = int(st.st_size)
    manifest_mtime_ns = int(st.st_mtime_ns)

    all_utts, all_labels_list, all_store_refs, all_keys, single_default_store = (
        parse_eval_manifest_columns(mpath, store_name=sname)
    )
    for utt in all_utts:
        if "\n" in utt or "\r" in utt:
            raise ValueError(f"Utterance ID contains newline character in {mpath}: {utt!r}")

    store_vocab, store_meta, store_ids_i32, shard_ids_i32, byte_offsets_i64, num_samples_i64 = (
        resolve_eval_manifest_locators(
            all_store_refs,
            all_keys,
            store_name=sname,
            single_default_store=single_default_store,
            pcm_roots=pcm_roots,
            store_registry_path=store_registry_path,
        )
    )

    total_utts = len(all_utts)
    if len(store_vocab) > np.iinfo(np.uint16).max:
        raise ValueError(f"store_vocab size {len(store_vocab)} exceeds uint16 capacity")
    if total_utts > 0:
        if int(shard_ids_i32.min()) < 0 or int(shard_ids_i32.max()) > np.iinfo(np.uint16).max:
            raise ValueError(
                f"shard_id range [{shard_ids_i32.min()}, {shard_ids_i32.max()}] exceeds uint16 capacity"
            )
        if int(byte_offsets_i64.min()) < 0:
            raise ValueError(f"Negative byte_offset encountered: {byte_offsets_i64.min()}")
        if int(num_samples_i64.min()) <= 0 or int(num_samples_i64.max()) > np.iinfo(np.uint32).max:
            raise ValueError(
                f"num_samples range [{num_samples_i64.min()}, {num_samples_i64.max()}] invalid for uint32"
            )

    label_arr = np.ascontiguousarray(all_labels_list, dtype=np.int8)
    store_id_arr = np.ascontiguousarray(store_ids_i32, dtype=np.uint16)
    shard_id_arr = np.ascontiguousarray(shard_ids_i32, dtype=np.uint16)
    byte_offset_arr = np.ascontiguousarray(byte_offsets_i64, dtype=np.uint64)
    num_samples_arr = np.ascontiguousarray(num_samples_i64, dtype=np.uint32)

    meta: dict[str, Any] = {
        "schema_version": EVAL_CACHE_SCHEMA_VERSION,
        "split_name": sp_name,
        "manifest_path": str(mpath),
        "manifest_size": manifest_size,
        "manifest_mtime_ns": manifest_mtime_ns,
        "num_rows": total_utts,
        "store_vocab": list(store_vocab),
        "store_meta": store_meta,
    }

    cache_root.mkdir(parents=True, exist_ok=True)
    target_dir = cache_root / sp_name
    tmp_dir = Path(tempfile.mkdtemp(prefix=f".tmp_{sp_name}_", dir=str(cache_root)))
    backup_dir: Path | None = None
    try:
        try:
            os.chmod(tmp_dir, 0o750)
        except OSError:
            pass
        utt_text = ("\n".join(all_utts) + "\n") if all_utts else ""
        (tmp_dir / "utt_ids.txt").write_text(utt_text, encoding="utf-8")
        np.save(tmp_dir / "label.npy", label_arr, allow_pickle=False)
        np.save(tmp_dir / "store_id.npy", store_id_arr, allow_pickle=False)
        np.save(tmp_dir / "shard_id.npy", shard_id_arr, allow_pickle=False)
        np.save(tmp_dir / "byte_offset.npy", byte_offset_arr, allow_pickle=False)
        np.save(tmp_dir / "num_samples.npy", num_samples_arr, allow_pickle=False)
        (tmp_dir / "meta.json").write_text(
            json.dumps(meta, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

        if target_dir.exists():
            backup_dir = cache_root / f".old_{sp_name}_{os.getpid()}_{uuid.uuid4().hex[:8]}"
            os.replace(target_dir, backup_dir)
        os.replace(tmp_dir, target_dir)
    except BaseException:
        if backup_dir is not None and backup_dir.exists() and not target_dir.exists():
            try:
                os.replace(backup_dir, target_dir)
            except OSError:
                pass
        raise
    finally:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
        if backup_dir is not None and backup_dir.exists():
            shutil.rmtree(backup_dir, ignore_errors=True)

    return meta


def try_load_split_eval_cache(
    split_name: str,
    manifest_path: str | Path,
    *,
    eval_cache_root: str | Path | None = DEFAULT_EVAL_CACHE_ROOT,
    pcm_roots: Sequence[str | Path] = (DEFAULT_HOT_PCM_ROOT, DEFAULT_COLD_PCM_ROOT),
    store_registry_path: str | Path | None = DEFAULT_STORE_REGISTRY,
) -> LoadedEvalCache | None:
    """Attempt to load and strictly validate a cached split; return ``None`` on miss or drift."""
    if eval_cache_root is None:
        return None
    try:
        sp_name = _validate_split_name(split_name)
    except ValueError:
        return None

    split_dir = Path(eval_cache_root) / sp_name
    meta_path = split_dir / "meta.json"
    if not meta_path.is_file():
        return None

    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        LOGGER.debug("Eval cache meta unreadable for %s: %s", sp_name, exc)
        return None
    if not isinstance(meta, dict):
        return None

    if int(meta.get("schema_version", -1)) != EVAL_CACHE_SCHEMA_VERSION:
        LOGGER.debug("Eval cache schema mismatch for %s", sp_name)
        return None
    if str(meta.get("split_name", "")) != sp_name:
        LOGGER.debug("Eval cache split_name mismatch for %s", sp_name)
        return None

    mpath = Path(manifest_path)
    try:
        st = mpath.stat()
    except OSError:
        return None
    if int(meta.get("manifest_size", -1)) != int(st.st_size):
        LOGGER.debug("Eval cache manifest size mismatch for %s", sp_name)
        return None
    if int(meta.get("manifest_mtime_ns", -1)) != int(st.st_mtime_ns):
        LOGGER.debug("Eval cache manifest mtime_ns mismatch for %s", sp_name)
        return None

    try:
        num_rows = int(meta["num_rows"])
    except (KeyError, TypeError, ValueError):
        return None
    if num_rows < 0:
        return None

    store_vocab_raw = meta.get("store_vocab")
    store_meta_raw = meta.get("store_meta")
    if not isinstance(store_vocab_raw, list) or not isinstance(store_meta_raw, dict):
        return None
    store_vocab = tuple(str(s) for s in store_vocab_raw)
    if num_rows > 0 and not store_vocab:
        return None

    # Validate every referenced PCM v2 store resolves with matching generation + store_sha256.
    if store_vocab:
        roots_tuple = tuple(Path(p) for p in pcm_roots)
        reg_path = Path(store_registry_path) if store_registry_path is not None else None
        pool = PcmAudioPool(
            pcm_roots=roots_tuple,
            store_registry_path=reg_path,
            store_vocab=store_vocab,
        )
        try:
            for sid, sref in enumerate(store_vocab):
                exp = store_meta_raw.get(sref)
                if not isinstance(exp, dict):
                    LOGGER.debug("Eval cache missing store_meta for %s/%s", sp_name, sref)
                    return None
                exp_gen = str(exp.get("generation", "")).strip()
                exp_sha = str(exp.get("store_sha256", "")).strip()
                try:
                    store = pool.get_store(sid)
                except (FileNotFoundError, ValueError, OSError) as exc:
                    LOGGER.debug("Eval cache store resolution failed for %s/%s: %s", sp_name, sref, exc)
                    return None
                if store.generation != exp_gen or store.store_sha256 != exp_sha:
                    LOGGER.debug(
                        "Eval cache store drift for %s/%s: actual=(%s,%s) != cached=(%s,%s)",
                        sp_name,
                        sref,
                        store.generation,
                        store.store_sha256,
                        exp_gen,
                        exp_sha,
                    )
                    return None
        finally:
            pool.close()

    try:
        labels = np.load(split_dir / "label.npy", allow_pickle=False)
        store_ids = np.load(split_dir / "store_id.npy", allow_pickle=False)
        shard_ids = np.load(split_dir / "shard_id.npy", allow_pickle=False)
        byte_offsets = np.load(split_dir / "byte_offset.npy", allow_pickle=False)
        num_samples = np.load(split_dir / "num_samples.npy", allow_pickle=False)
        utt_text = (split_dir / "utt_ids.txt").read_text(encoding="utf-8")
    except (OSError, ValueError) as exc:
        LOGGER.debug("Eval cache array/text load failed for %s: %s", sp_name, exc)
        return None

    expected_specs = (
        (labels, np.dtype(np.int8)),
        (store_ids, np.dtype(np.uint16)),
        (shard_ids, np.dtype(np.uint16)),
        (byte_offsets, np.dtype(np.uint64)),
        (num_samples, np.dtype(np.uint32)),
    )
    for arr, exp_dtype in expected_specs:
        if arr.ndim != 1 or arr.shape[0] != num_rows or arr.dtype != exp_dtype:
            LOGGER.debug("Eval cache column shape/dtype mismatch for %s", sp_name)
            return None

    if num_rows == 0:
        if utt_text != "":
            return None
        utt_ids: list[str] = []
    else:
        trimmed = utt_text[:-1] if utt_text.endswith("\n") else utt_text
        utt_ids = trimmed.split("\n")
        if len(utt_ids) != num_rows:
            LOGGER.debug("Eval cache utt_ids row count mismatch for %s", sp_name)
            return None
        if int(store_ids.max()) >= len(store_vocab) or int(num_samples.min()) <= 0:
            LOGGER.debug("Eval cache locator bounds invalid for %s", sp_name)
            return None

    return LoadedEvalCache(
        split_name=sp_name,
        manifest_path=mpath,
        utt_ids=utt_ids,
        labels=labels,
        store_ids=store_ids,
        shard_ids=shard_ids,
        byte_offsets=byte_offsets,
        num_samples=num_samples,
        store_vocab=store_vocab,
        meta=meta,
    )
