"""Standalone zero-decode 16 kHz int16 PCM v2 multi-shard reader and store pool.

Directly reads verified PCM v2 stores (hot on fast NVMe storage and cold eval
on ``/scratch``) using O(1) ``os.pread`` locator reads and O(log N) mmap binary search with
zero Python dict allocation and zero ``spoofllm`` imports.
"""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping, Sequence
import hashlib
import json
import mmap
import os
from pathlib import Path
import struct
import threading
from typing import Any
import weakref

import numpy as np

DEFAULT_HOT_PCM_ROOT = Path(os.environ.get("U_SSL_FLASH_DATA_ROOT", "/path/to/unispoof_data")) / "hot_pcm"
DEFAULT_COLD_PCM_ROOT = Path(os.environ.get("U_SSL_DATA_ROOT", "/path/to/unispoof_data")) / "cold_eval_pcm"
DEFAULT_STORE_REGISTRY = Path(os.environ.get("U_SSL_DATA_ROOT", "/path/to/unispoof_data")) / "store_registry.json"

PCM_IDX_MAGIC: bytes = b"SPCMIDX2"
PCM_IDX_VERSION: int = 2
PCM16_SCALE: float = 32768.0
PCM16_INV_SCALE: np.float32 = np.float32(1.0 / 32768.0)

PCM_IDX_HEADER_STRUCT = struct.Struct("<8sIIIIQQQQ8s")
PCM_IDX_RECORD_STRUCT = struct.Struct("<QQIIQII")
PCM_IDX_RECORD_DTYPE = np.dtype(
    [
        ("key_hash", "<u8"),
        ("arena_off", "<u8"),
        ("key_len", "<u4"),
        ("num_samples", "<u4"),
        ("byte_offset", "<u8"),
        ("shard_id", "<u4"),
        ("flags", "<u4"),
    ],
    align=False,
)

KSDATAFORMAT_SUBTYPE_PCM: bytes = bytes(
    [
        0x01, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x10, 0x00,
        0x80, 0x00, 0x00, 0xAA,
        0x00, 0x38, 0x9B, 0x71,
    ]
)
_WAV_FMT_STRUCT = struct.Struct("<HHIIHH")
_WAV_EXT_STRUCT = struct.Struct("<HHI16s")
_WAV_U32_STRUCT = struct.Struct("<I")

_LIVE_STORES_LOCK = threading.Lock()
_LIVE_STORES: weakref.WeakSet[PcmShardStore] = weakref.WeakSet()


def _reset_pcm_stores_after_fork() -> None:
    global _LIVE_STORES_LOCK
    _LIVE_STORES_LOCK = threading.Lock()
    for store in list(_LIVE_STORES):
        try:
            store._on_fork_child()
        except Exception:
            pass


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_pcm_stores_after_fork)


def _hash_key_u64(key_bytes: bytes) -> int:
    return int.from_bytes(hashlib.blake2b(key_bytes, digest_size=8).digest(), "little")


def pcm16_bytes_to_float32(raw: bytes | bytearray | memoryview) -> np.ndarray:
    """Bit-exact ``int16 -> float32`` conversion matching ``soundfile`` (``* 2**-15``)."""
    n_bytes = len(raw)
    if n_bytes == 0:
        return np.empty((0,), dtype=np.float32)
    if (n_bytes & 1) != 0:
        raise ValueError(f"PCM16 byte buffer length must be even, got {n_bytes}")
    out = np.frombuffer(raw, dtype="<i2").astype(np.float32)
    out *= PCM16_INV_SCALE
    return out


def parse_wav_pcm16_16k_mono(payload: bytes | bytearray | memoryview) -> tuple[int, int] | None:
    """Fast RIFF/WAVE parser returning ``(data_offset, num_samples)`` iff native 16 kHz mono PCM16."""
    mv = memoryview(payload)
    if mv.ndim != 1 or mv.format != "B":
        mv = mv.cast("B")
    total_len = len(mv)
    if total_len < 44 or mv[0:4] != b"RIFF" or mv[8:12] != b"WAVE":
        return None
    riff_size = _WAV_U32_STRUCT.unpack_from(mv, 4)[0]
    riff_limit = total_len if riff_size == 0xFFFFFFFF else 8 + riff_size
    if riff_limit < 12 or riff_limit > total_len:
        return None

    pos = 12
    fmt_ok = False
    data_loc: tuple[int, int] | None = None
    while pos + 8 <= riff_limit:
        cid = bytes(mv[pos : pos + 4])
        csize = _WAV_U32_STRUCT.unpack_from(mv, pos + 4)[0]
        cstart = pos + 8
        cend = cstart + csize
        if cend > riff_limit:
            return None
        if cid == b"fmt " and csize >= 16:
            afmt, ch, sr, br, ba, bps = _WAV_FMT_STRUCT.unpack_from(mv, cstart)
            if ch != 1 or sr != 16000 or ba != 2 or bps != 16 or br != 32000:
                return None
            if afmt == 1:
                fmt_ok = True
            elif afmt == 0xFFFE and csize >= 40:
                cb_sz, vbits, _, guid = _WAV_EXT_STRUCT.unpack_from(mv, cstart + 16)
                if cb_sz >= 22 and vbits == 16 and guid == KSDATAFORMAT_SUBTYPE_PCM:
                    fmt_ok = True
                else:
                    return None
            else:
                return None
        elif cid == b"data":
            if csize == 0 or (csize & 1) != 0:
                return None
            data_loc = (cstart, csize // 2)
        pos = cend + (csize & 1)
    if not fmt_ok or data_loc is None:
        return None
    return data_loc


def _strip_store_suffix(text: str) -> str:
    raw = str(text).rstrip("/")
    for suffix in (".pcm.bin", ".pcm.idx", ".pcm", ".lmdb"):
        if raw.endswith(suffix):
            return raw[: -len(suffix)]
    return raw


def _key_candidates(key: str) -> list[str]:
    """Generate unambiguous canonical key candidates matching PCM v2 store conventions."""
    cands = [key]
    p = Path(key)
    name = p.name
    stem = p.stem
    for extra in (name, stem):
        if extra and extra not in cands:
            cands.append(extra)
    return cands


def _parse_current_descriptor(current_path: Path) -> str:
    text = current_path.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"Empty CURRENT descriptor: {current_path}")
    if text.startswith("{"):
        obj = json.loads(text)
        gen = str(obj.get("generation", "")).strip()
        if not gen:
            raise ValueError(f"CURRENT missing generation: {current_path}")
        return gen
    return text


def _resolve_generation_dir(path: str | Path, expected_generation: str | None = None) -> Path:
    p = Path(path)
    if expected_generation:
        if p.is_dir() and p.name == expected_generation and (p / "manifest.json").is_file():
            return p
        store_dir = p if p.name.endswith(".pcm") else Path(f"{_strip_store_suffix(str(p))}.pcm")
        gen_dir = store_dir / expected_generation
        if not (gen_dir / "manifest.json").is_file():
            raise FileNotFoundError(f"Pinned PCM v2 generation not found: {gen_dir}")
        return gen_dir

    if p.is_file() and p.name == "manifest.json":
        return p.parent
    if p.is_dir() and (p / "manifest.json").is_file():
        return p
    store_dir = p if p.name.endswith(".pcm") else Path(f"{_strip_store_suffix(str(p))}.pcm")
    current = store_dir / "CURRENT"
    if not current.is_file():
        raise FileNotFoundError(f"PCM v2 store not found at {store_dir} (missing CURRENT)")
    gen_name = _parse_current_descriptor(current)
    gen_dir = store_dir / gen_name
    if not (gen_dir / "manifest.json").is_file():
        raise FileNotFoundError(f"PCM v2 generation not found: {gen_dir}")
    return gen_dir


def _pread_exact(fd: int, nbytes: int, offset: int) -> bytes:
    if nbytes <= 0:
        return b""
    chunk = os.pread(fd, nbytes, offset)
    if len(chunk) == nbytes:
        return chunk
    if not chunk:
        raise EOFError(f"Unexpected EOF in os.pread(offset={offset}, nbytes={nbytes})")
    buf = bytearray(nbytes)
    mv = memoryview(buf)
    pos = len(chunk)
    mv[:pos] = chunk
    while pos < nbytes:
        more = os.pread(fd, nbytes - pos, offset + pos)
        if not more:
            raise EOFError(f"Short os.pread(offset={offset}, expected={nbytes}, got={pos})")
        mv[pos : pos + len(more)] = more
        pos += len(more)
    return bytes(buf)


class PcmShardStore:
    """Fork-safe, thread-safe, zero-dict mmap-indexed PCM v2 multi-shard reader."""

    def __init__(
        self,
        path: str | Path,
        *,
        expected_generation: str | None = None,
        expected_store_sha256: str | None = None,
    ) -> None:
        self.gen_dir = _resolve_generation_dir(path, expected_generation=expected_generation)
        self.store_dir = self.gen_dir.parent
        self.manifest_path = self.gen_dir / "manifest.json"
        self.idx_path = self.gen_dir / "index.pcm.idx"
        self.manifest: dict[str, Any] = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        if int(self.manifest.get("version", -1)) != PCM_IDX_VERSION:
            raise ValueError(f"Unsupported PCM manifest version in {self.manifest_path}")

        self.generation = self.gen_dir.name
        self.store_sha256 = str(self.manifest.get("store_sha256", "")).strip()
        if expected_store_sha256 and self.store_sha256 != expected_store_sha256:
            raise ValueError(
                f"PCM store_sha256 mismatch for {self.gen_dir}: "
                f"actual={self.store_sha256} != expected={expected_store_sha256}"
            )

        self.store_name = str(self.manifest.get("store_name") or self.store_dir.name.removesuffix(".pcm"))
        self.sample_rate = int(self.manifest.get("sample_rate", 16000))
        shards_raw = self.manifest["shards"]
        self._shard_paths: list[Path] = []
        self._shard_sizes: list[int] = []
        for expected_id, entry in enumerate(shards_raw):
            assert int(entry["shard_id"]) == expected_id
            sp = self.gen_dir / str(entry["filename"])
            sz = int(sp.stat().st_size)
            if sz != int(entry["size_bytes"]):
                raise ValueError(f"Shard {sp} size mismatch: {sz} != {entry['size_bytes']}")
            self._shard_paths.append(sp)
            self._shard_sizes.append(sz)
        self.num_shards = len(self._shard_paths)

        # Validate index header without loading a dict.
        with self.idx_path.open("rb") as fh:
            hdr_raw = fh.read(PCM_IDX_HEADER_STRUCT.size)
        (
            magic,
            version,
            _flags,
            _sr,
            num_shards,
            num_entries,
            records_offset,
            arena_offset,
            arena_size,
            _sha_prefix,
        ) = PCM_IDX_HEADER_STRUCT.unpack(hdr_raw)
        if magic != PCM_IDX_MAGIC or int(version) != PCM_IDX_VERSION:
            raise ValueError(f"Invalid PCM v2 index header in {self.idx_path}")
        if int(num_shards) != self.num_shards:
            raise ValueError(f"Index num_shards {num_shards} != manifest {self.num_shards}")

        self._num_entries = int(num_entries)
        self._records_offset = int(records_offset)
        self._arena_offset = int(arena_offset)
        self._arena_size = int(arena_size)

        self._lock = threading.RLock()
        self._idx_fd: int | None = None
        self._idx_mmap: mmap.mmap | None = None
        self._idx_records: np.ndarray | None = None
        self._idx_hashes: np.ndarray | None = None
        self._idx_arena_mv: memoryview | None = None
        self._idx_pid: int | None = None
        self._shard_fds: dict[int, int] = {}
        self._handle_pid: int | None = None

        with _LIVE_STORES_LOCK:
            _LIVE_STORES.add(self)

    def __len__(self) -> int:
        return self._num_entries

    def _on_fork_child(self) -> None:
        self._lock = threading.RLock()
        self._close_handles_locked()

    def _close_handles_locked(self) -> None:
        self._idx_hashes = None
        self._idx_records = None
        if self._idx_arena_mv is not None:
            try:
                self._idx_arena_mv.release()
            except Exception:
                pass
            self._idx_arena_mv = None
        if self._idx_mmap is not None:
            try:
                self._idx_mmap.close()
            except Exception:
                pass
            self._idx_mmap = None
        if self._idx_fd is not None:
            try:
                os.close(self._idx_fd)
            except OSError:
                pass
            self._idx_fd = None
        self._idx_pid = None

        for fd in self._shard_fds.values():
            try:
                os.close(fd)
            except OSError:
                pass
        self._shard_fds.clear()
        self._handle_pid = None

    def _ensure_index_open(self) -> tuple[np.ndarray, np.ndarray, memoryview]:
        pid = os.getpid()
        if self._idx_pid == pid and self._idx_records is not None and self._idx_hashes is not None and self._idx_arena_mv is not None:
            return self._idx_records, self._idx_hashes, self._idx_arena_mv
        with self._lock:
            if self._idx_pid == pid and self._idx_records is not None and self._idx_hashes is not None and self._idx_arena_mv is not None:
                return self._idx_records, self._idx_hashes, self._idx_arena_mv
            self._close_handles_locked()
            fd = os.open(str(self.idx_path), os.O_RDONLY)
            mm = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
            recs = np.frombuffer(
                mm, dtype=PCM_IDX_RECORD_DTYPE, count=self._num_entries, offset=self._records_offset
            )
            hashes = recs["key_hash"]
            arena_mv = memoryview(mm)[self._arena_offset : self._arena_offset + self._arena_size]
            self._idx_fd = fd
            self._idx_mmap = mm
            self._idx_records = recs
            self._idx_hashes = hashes
            self._idx_arena_mv = arena_mv
            self._idx_pid = pid
            return recs, hashes, arena_mv

    def _ensure_shard_fd(self, shard_id: int) -> int:
        sid = int(shard_id)
        if sid < 0 or sid >= self.num_shards:
            raise IndexError(f"shard_id={sid} out of range [0, {self.num_shards})")
        pid = os.getpid()
        if self._handle_pid == pid and sid in self._shard_fds:
            return self._shard_fds[sid]
        with self._lock:
            if self._handle_pid != pid:
                for fd in self._shard_fds.values():
                    try:
                        os.close(fd)
                    except OSError:
                        pass
                self._shard_fds.clear()
                self._handle_pid = pid
            if sid in self._shard_fds:
                return self._shard_fds[sid]
            fd = os.open(str(self._shard_paths[sid]), os.O_RDONLY)
            self._shard_fds[sid] = fd
            return fd

    def _lookup_exact_bytes(self, key_b: bytes) -> tuple[int, int, int] | None:
        if self._num_entries == 0 or not key_b:
            return None
        recs, hashes, arena_mv = self._ensure_index_open()
        h = _hash_key_u64(key_b)
        idx = int(np.searchsorted(hashes, np.uint64(h), side="left"))
        k_len_target = len(key_b)
        while idx < self._num_entries and int(hashes[idx]) == h:
            rec = recs[idx]
            k_len = int(rec["key_len"])
            if k_len == k_len_target:
                a_off = int(rec["arena_off"])
                if arena_mv[a_off : a_off + k_len] == key_b:
                    return (int(rec["shard_id"]), int(rec["byte_offset"]), int(rec["num_samples"]))
            idx += 1
        return None

    def _lookup_exact_bytes_batch(self, key_bytes_list: Sequence[bytes]) -> list[tuple[int, int, int] | None]:
        n = len(key_bytes_list)
        if n == 0:
            return []
        if self._num_entries == 0:
            return [None] * n

        recs, hashes, arena_mv = self._ensure_index_open()
        num_entries = self._num_entries
        blake2b = hashlib.blake2b
        from_bytes = int.from_bytes
        q_hashes = np.fromiter(
            (from_bytes(blake2b(kb, digest_size=8).digest(), "little") if kb else 0 for kb in key_bytes_list),
            dtype=np.uint64,
            count=n,
        )
        idxs = np.searchsorted(hashes, q_hashes, side="left")
        in_bounds = idxs < num_entries
        safe_idxs = np.where(in_bounds, idxs, 0)
        cand_positions = np.flatnonzero(in_bounds & (hashes[safe_idxs] == q_hashes))

        results: list[tuple[int, int, int] | None] = [None] * n
        if cand_positions.size == 0:
            return results

        key_lens = recs["key_len"]
        arena_offs = recs["arena_off"]
        shard_ids = recs["shard_id"]
        byte_offs = recs["byte_offset"]
        num_smps = recs["num_samples"]

        for i in cand_positions.tolist():
            kb = key_bytes_list[i]
            k_len_target = len(kb)
            if k_len_target == 0:
                continue
            h = int(q_hashes[i])
            idx = int(idxs[i])
            while idx < num_entries and int(hashes[idx]) == h:
                k_len = int(key_lens[idx])
                if k_len == k_len_target:
                    a_off = int(arena_offs[idx])
                    if arena_mv[a_off : a_off + k_len] == kb:
                        results[i] = (int(shard_ids[idx]), int(byte_offs[idx]), int(num_smps[idx]))
                        break
                idx += 1
        return results

    def resolve_locator(self, key: str) -> tuple[int, int, int] | None:
        text = str(key)
        loc = self._lookup_exact_bytes(text.encode("utf-8"))
        if loc is not None:
            return loc
        for cand in _key_candidates(text)[1:]:
            loc = self._lookup_exact_bytes(cand.encode("utf-8"))
            if loc is not None:
                return loc
        return None

    def resolve_locators_batch(self, keys: Sequence[str]) -> list[tuple[int, int, int] | None]:
        """Vectorized batch locator resolution matching :meth:`resolve_locator` byte-exact."""
        n = len(keys)
        if n == 0:
            return []
        if self._num_entries == 0:
            return [None] * n

        texts = [str(k) for k in keys]
        results = self._lookup_exact_bytes_batch([t.encode("utf-8") for t in texts])
        missing_idx = [i for i, loc in enumerate(results) if loc is None]
        if not missing_idx:
            return results

        fallback_cands: dict[int, list[str]] = {}
        max_extra = 0
        for i in missing_idx:
            cands = _key_candidates(texts[i])[1:]
            if cands:
                fallback_cands[i] = cands
                if len(cands) > max_extra:
                    max_extra = len(cands)

        for cand_rank in range(max_extra):
            active_idx: list[int] = []
            active_kb: list[bytes] = []
            for i in missing_idx:
                if results[i] is not None:
                    continue
                cands = fallback_cands.get(i)
                if cands is not None and cand_rank < len(cands):
                    active_idx.append(i)
                    active_kb.append(cands[cand_rank].encode("utf-8"))
            if not active_idx:
                break
            sub_res = self._lookup_exact_bytes_batch(active_kb)
            for i, loc in zip(active_idx, sub_res, strict=True):
                if loc is not None:
                    results[i] = loc
        return results

    def _read_raw_by_locator(
        self,
        shard_id: int,
        byte_offset: int,
        num_samples: int,
        *,
        start_smp: int = 0,
        end_smp: int | None = None,
    ) -> bytes:
        sid = int(shard_id)
        off = int(byte_offset)
        n_smp = int(num_samples)
        if sid < 0 or sid >= self.num_shards:
            raise IndexError(f"PCM shard_id={sid} out of range [0, {self.num_shards})")
        if off < 0 or (off & 1) != 0 or n_smp <= 0:
            raise ValueError(f"Invalid PCM locator: shard={sid}, offset={off}, num_samples={n_smp}")
        if off + n_smp * 2 > self._shard_sizes[sid]:
            raise ValueError(
                f"PCM locator out of bounds for shard {sid}: {off + n_smp * 2} > {self._shard_sizes[sid]}"
            )
        s0 = max(0, min(int(start_smp), n_smp))
        s1 = n_smp if end_smp is None else max(s0, min(int(end_smp), n_smp))
        if s1 <= s0:
            return b""
        fd = self._ensure_shard_fd(sid)
        return _pread_exact(fd, (s1 - s0) * 2, off + s0 * 2)

    def read_int16_by_locator(
        self,
        shard_id: int,
        byte_offset: int,
        num_samples: int,
        *,
        start_smp: int = 0,
        end_smp: int | None = None,
    ) -> np.ndarray:
        """Direct O(1) ``os.pread`` slice returning contiguous writable 16 kHz ``np.int16``."""
        raw = self._read_raw_by_locator(
            shard_id, byte_offset, num_samples, start_smp=start_smp, end_smp=end_smp
        )
        if not raw:
            return np.empty((0,), dtype=np.int16)
        return np.frombuffer(raw, dtype="<i2").astype(np.int16, copy=True)

    def read_by_locator(
        self,
        shard_id: int,
        byte_offset: int,
        num_samples: int,
        *,
        start_smp: int = 0,
        end_smp: int | None = None,
    ) -> np.ndarray:
        """Direct O(1) ``os.pread`` slice decode to writable 16 kHz float32."""
        raw = self._read_raw_by_locator(
            shard_id, byte_offset, num_samples, start_smp=start_smp, end_smp=end_smp
        )
        return pcm16_bytes_to_float32(raw)

    def get(self, key: str) -> np.ndarray:
        loc = self.resolve_locator(key)
        if loc is None:
            raise KeyError(f"Key {key!r} not found in PCM v2 store {self.store_dir}")
        return self.read_by_locator(loc[0], loc[1], loc[2])

    def get_slice(self, key: str, start_smp: int = 0, end_smp: int | None = None) -> np.ndarray:
        loc = self.resolve_locator(key)
        if loc is None:
            raise KeyError(f"Key {key!r} not found in PCM v2 store {self.store_dir}")
        return self.read_by_locator(loc[0], loc[1], loc[2], start_smp=start_smp, end_smp=end_smp)

    def close(self) -> None:
        with self._lock:
            self._close_handles_locked()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def load_store_registry(path: str | Path = DEFAULT_STORE_REGISTRY) -> dict[str, dict[str, Any]]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    stores = raw.get("stores", raw)
    out: dict[str, dict[str, Any]] = {}
    for k, v in stores.items():
        if isinstance(v, Mapping):
            out[_strip_store_suffix(str(k))] = dict(v)
        elif isinstance(v, str):
            out[_strip_store_suffix(str(k))] = {"pcm_store": _strip_store_suffix(v)}
    return out


class PcmAudioPool:
    """Process-safe per-worker pool resolving logical store names / paths to PCM v2 stores."""

    def __init__(
        self,
        *,
        pcm_roots: Sequence[str | Path] = (DEFAULT_HOT_PCM_ROOT, DEFAULT_COLD_PCM_ROOT),
        store_registry_path: str | Path | None = DEFAULT_STORE_REGISTRY,
        store_vocab: Sequence[str] | None = None,
        cache_size: int = 48,
    ) -> None:
        self.pcm_roots = tuple(Path(r) for r in pcm_roots)
        self.store_registry_path = Path(store_registry_path) if store_registry_path else None
        self.registry: dict[str, dict[str, Any]] = (
            load_store_registry(self.store_registry_path)
            if self.store_registry_path and self.store_registry_path.is_file()
            else {}
        )
        self.store_vocab: tuple[str, ...] = tuple(str(s) for s in store_vocab) if store_vocab else ()
        self.cache_size = max(1, int(cache_size))
        self._stores: OrderedDict[str, PcmShardStore] = OrderedDict()
        self._pid: int | None = os.getpid()

    def _reset_if_forked(self) -> None:
        pid = os.getpid()
        if self._pid != pid:
            for st in self._stores.values():
                st.close()
            self._stores.clear()
            self._pid = pid

    def _resolve_store_dir(self, store_ref: str) -> tuple[Path, str | None]:
        stem = _strip_store_suffix(Path(store_ref).name)
        entry = self.registry.get(stem)
        if entry is not None:
            phys = _strip_store_suffix(str(entry.get("pcm_store", stem)))
            raw_gen = entry.get("generation")
            gen = str(raw_gen).strip() if raw_gen else None
            for root in self.pcm_roots:
                cand = root / f"{phys}.pcm"
                if not (cand / "CURRENT").is_file():
                    continue
                if gen is not None and not (cand / gen / "manifest.json").is_file():
                    continue
                return cand, gen
            pcm_dir = entry.get("pcm_dir")
            if pcm_dir and Path(pcm_dir).is_dir():
                return Path(pcm_dir), gen
            raise FileNotFoundError(
                f"PCM v2 store not found for ref={store_ref!r} (stem={stem!r}, generation={gen!r}) "
                f"under roots={self.pcm_roots} or registry pcm_dir={pcm_dir!r}"
            )

        for root in self.pcm_roots:
            cand = root / f"{stem}.pcm"
            if (cand / "CURRENT").is_file():
                return cand, None
        raise FileNotFoundError(
            f"PCM v2 store not found for ref={store_ref!r} (stem={stem!r}) under roots={self.pcm_roots}"
        )

    def resolve_store_dir(self, store_ref: str | int) -> tuple[Path, str | None]:
        """Resolve a logical store name/index/path to ``(pcm_store_dir, pinned_generation)``."""
        ref_str = self.store_vocab[int(store_ref)] if isinstance(store_ref, int) else str(store_ref)
        return self._resolve_store_dir(ref_str)

    def get_store(self, store_ref: str | int) -> PcmShardStore:
        self._reset_if_forked()
        ref_str = self.store_vocab[int(store_ref)] if isinstance(store_ref, int) else str(store_ref)
        cached = self._stores.get(ref_str)
        if cached is not None:
            self._stores.move_to_end(ref_str)
            return cached
        pcm_dir, gen = self._resolve_store_dir(ref_str)
        stem = _strip_store_suffix(Path(ref_str).name)
        entry = self.registry.get(stem)
        raw_sha = entry.get("store_sha256") if entry is not None else None
        expected_sha = str(raw_sha).strip() if raw_sha else None
        store = PcmShardStore(
            pcm_dir,
            expected_generation=gen,
            expected_store_sha256=expected_sha,
        )
        self._stores[ref_str] = store
        while len(self._stores) > self.cache_size:
            _, old = self._stores.popitem(last=False)
            old.close()
        return store

    def resolve_locators_batch(
        self,
        store_ref: str | int,
        keys: Sequence[str],
    ) -> list[tuple[int, int, int] | None]:
        return self.get_store(store_ref).resolve_locators_batch(keys)

    def read_int16_by_locator(
        self,
        store_ref: str | int,
        shard_id: int,
        byte_offset: int,
        num_samples: int,
        *,
        start_smp: int = 0,
        end_smp: int | None = None,
    ) -> np.ndarray:
        return self.get_store(store_ref).read_int16_by_locator(
            shard_id, byte_offset, num_samples, start_smp=start_smp, end_smp=end_smp
        )

    def read_by_locator(
        self,
        store_ref: str | int,
        shard_id: int,
        byte_offset: int,
        num_samples: int,
        *,
        start_smp: int = 0,
        end_smp: int | None = None,
    ) -> np.ndarray:
        return self.get_store(store_ref).read_by_locator(
            shard_id, byte_offset, num_samples, start_smp=start_smp, end_smp=end_smp
        )

    def get(self, store_ref: str | int, key: str) -> np.ndarray:
        return self.get_store(store_ref).get(key)

    def close(self) -> None:
        for st in self._stores.values():
            st.close()
        self._stores.clear()
        self._pid = None

    def __getstate__(self) -> dict[str, Any]:
        return {
            "pcm_roots": self.pcm_roots,
            "store_registry_path": self.store_registry_path,
            "store_vocab": self.store_vocab,
            "cache_size": self.cache_size,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__init__(
            pcm_roots=state["pcm_roots"],
            store_registry_path=state["store_registry_path"],
            store_vocab=state["store_vocab"],
            cache_size=state["cache_size"],
        )

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
