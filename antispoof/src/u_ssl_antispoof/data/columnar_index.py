"""Standalone zero-dict rank-sharded reader for ``triad_v1`` columnar manifest caches.

Reads directly from ``${U_SSL_DATA_ROOT}/manifest_cache/triad_v1/{train,dev}``
with ZERO Python dict lists per row, <150 MB/rank RSS, and 100% 14-byte PCM v2 locators.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_TRIAD_CACHE_ROOT = Path(os.environ.get("U_SSL_DATA_ROOT", "/path/to/unispoof_data")) / "manifest_cache/triad_v1"


def resolve_cache_generation_dir(cache_dir: str | Path) -> Path:
    root = Path(cache_dir)
    current = root / "CURRENT"
    if current.is_file():
        rel = current.read_text(encoding="utf-8").strip()
        if not rel:
            raise ValueError(f"Empty CURRENT pointer in {root}")
        gen_dir = (root / rel).resolve() if not Path(rel).is_absolute() else Path(rel)
        if not (gen_dir / "meta.json").is_file() or not (gen_dir / "runtime_columns").is_dir():
            raise FileNotFoundError(f"Incomplete columnar cache generation: {gen_dir}")
        return gen_dir
    if (root / "meta.json").is_file() and (root / "runtime_columns").is_dir():
        return root
    raise FileNotFoundError(f"Columnar cache not found at {root}")


def _compact_span_csr(
    full_starts: np.ndarray,
    full_ends: np.ndarray,
    full_offsets: np.ndarray,
    owned_indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = int(owned_indices.size)
    if n == 0:
        return (
            np.zeros((1,), dtype=np.int64),
            np.empty((0,), dtype=np.float64),
            np.empty((0,), dtype=np.float64),
        )
    s0 = full_offsets[owned_indices].astype(np.int64, copy=False)
    s1 = full_offsets[owned_indices + 1].astype(np.int64, copy=False)
    counts = s1 - s0
    total_spans = int(counts.sum())
    local_offsets = np.empty((n + 1,), dtype=np.int64)
    local_offsets[0] = 0
    np.cumsum(counts, out=local_offsets[1:])
    if total_spans == 0:
        return local_offsets, np.empty((0,), dtype=np.float64), np.empty((0,), dtype=np.float64)
    out_starts = np.empty((total_spans,), dtype=np.float64)
    out_ends = np.empty((total_spans,), dtype=np.float64)
    for pos in np.flatnonzero(counts > 0).tolist():
        out_starts[int(local_offsets[pos]) : int(local_offsets[pos + 1])] = full_starts[
            int(s0[pos]) : int(s1[pos])
        ]
        out_ends[int(local_offsets[pos]) : int(local_offsets[pos + 1])] = full_ends[
            int(s0[pos]) : int(s1[pos])
        ]
    return local_offsets, out_starts, out_ends


class ColumnarTriadIndex:
    """Zero-dict rank-sharded columnar manifest index backed strictly by contiguous NumPy arrays."""

    def __init__(
        self,
        *,
        generation_dir: Path,
        meta: dict[str, Any],
        rank: int,
        world_size: int,
        store_vocab: tuple[str, ...],
        store_id: np.ndarray,
        corpus_vocab: tuple[str, ...],
        corpus_id: np.ndarray,
        label: np.ndarray,
        dur_s: np.ndarray,
        detect_mask: np.ndarray,
        region_mask: np.ndarray,
        native_annotated: np.ndarray,
        span_offsets: np.ndarray,
        span_starts: np.ndarray,
        span_ends: np.ndarray,
        method_vocab: tuple[str, ...],
        method_id: np.ndarray,
        method_mask: np.ndarray,
        arch_vocab: tuple[str, ...],
        arch_id: np.ndarray,
        arch_mask: np.ndarray,
        family_vocab: tuple[str, ...],
        family_id: np.ndarray,
        family_mask: np.ndarray,
        is_full_spoof_donor: np.ndarray,
        pcm_shard_id: np.ndarray,
        pcm_byte_offset: np.ndarray,
        pcm_num_samples: np.ndarray,
        global_method_counts: np.ndarray,
    ) -> None:
        self.generation_dir = Path(generation_dir)
        self.meta = dict(meta)
        self.rank = int(rank)
        self.world_size = int(world_size)

        self.store_vocab = tuple(store_vocab)
        self.store_id = np.ascontiguousarray(store_id, dtype=np.uint16)
        self.corpus_vocab = tuple(corpus_vocab)
        self.corpus_id = np.ascontiguousarray(corpus_id, dtype=np.uint16)
        self.label = np.ascontiguousarray(label, dtype=np.float32)
        self.dur_s = np.ascontiguousarray(dur_s, dtype=np.float64)
        self.detect_mask = np.ascontiguousarray(detect_mask, dtype=np.bool_)
        self.region_mask = np.ascontiguousarray(region_mask, dtype=np.bool_)
        self.native_annotated = np.ascontiguousarray(native_annotated, dtype=np.bool_)
        self.span_offsets = np.ascontiguousarray(span_offsets, dtype=np.int64)
        self.span_starts = np.ascontiguousarray(span_starts, dtype=np.float64)
        self.span_ends = np.ascontiguousarray(span_ends, dtype=np.float64)

        self.method_vocab = tuple(method_vocab)
        self.method_id = np.ascontiguousarray(method_id, dtype=np.int32)
        self.method_mask = np.ascontiguousarray(method_mask, dtype=np.bool_)
        self.arch_vocab = tuple(arch_vocab)
        self.arch_id = np.ascontiguousarray(arch_id, dtype=np.int32)
        self.arch_mask = np.ascontiguousarray(arch_mask, dtype=np.bool_)
        self.family_vocab = tuple(family_vocab)
        self.family_id = np.ascontiguousarray(family_id, dtype=np.int32)
        self.family_mask = np.ascontiguousarray(family_mask, dtype=np.bool_)
        self.is_full_spoof_donor = np.ascontiguousarray(is_full_spoof_donor, dtype=np.bool_)

        self.pcm_shard_id = np.ascontiguousarray(pcm_shard_id, dtype=np.uint16)
        self.pcm_byte_offset = np.ascontiguousarray(pcm_byte_offset, dtype=np.uint64)
        self.pcm_num_samples = np.ascontiguousarray(pcm_num_samples, dtype=np.uint32)
        self.global_method_counts = np.ascontiguousarray(global_method_counts, dtype=np.int64)

    def __len__(self) -> int:
        return int(self.label.shape[0])

    @property
    def num_methods(self) -> int:
        return len(self.method_vocab)

    def get_spans(self, pos: int) -> list[tuple[float, float]] | None:
        if not bool(self.native_annotated[pos]):
            return None
        s0 = int(self.span_offsets[pos])
        s1 = int(self.span_offsets[pos + 1])
        if s1 <= s0:
            return []
        return [(float(self.span_starts[j]), float(self.span_ends[j])) for j in range(s0, s1)]

    def get_pcm_locator(self, pos: int) -> tuple[int, int, int, int]:
        """Return ``(store_id, shard_id, byte_offset, num_samples)``."""
        return (
            int(self.store_id[pos]),
            int(self.pcm_shard_id[pos]),
            int(self.pcm_byte_offset[pos]),
            int(self.pcm_num_samples[pos]),
        )

    def summary(self) -> dict[str, Any]:
        n_bona = int(np.sum(self.label <= 0.5))
        n_spoof = int(np.sum(self.label > 0.5))
        return {
            "generation_dir": str(self.generation_dir),
            "rank": self.rank,
            "world_size": self.world_size,
            "local_rows": len(self),
            "total_rows": int(self.meta.get("num_rows", len(self))),
            "bonafide": n_bona,
            "spoof": n_spoof,
            "region_rows": int(np.sum(self.region_mask)),
            "method_rows": int(np.sum(self.method_mask)),
            "num_methods": len(self.method_vocab),
            "num_corpora": len(self.corpus_vocab),
        }

    @classmethod
    def load_shard(
        cls,
        cache_dir: str | Path,
        *,
        rank: int = 0,
        world_size: int = 1,
        max_rows: int = 0,
    ) -> ColumnarTriadIndex:
        """Load rank-sharded ``ordinal % world_size == rank`` columns with 100% PCM v2 locators."""
        rank = int(rank)
        world_size = int(world_size)
        if world_size <= 0 or rank < 0 or rank >= world_size:
            raise ValueError(f"Invalid rank={rank}, world_size={world_size}")

        gen_dir = resolve_cache_generation_dir(cache_dir)
        meta = json.loads((gen_dir / "meta.json").read_text(encoding="utf-8"))
        if not bool(meta.get("has_pcm_locators", False)):
            raise ValueError(f"Columnar cache {gen_dir} does not have PCM v2 locators")

        col_dir = gen_dir / "runtime_columns"
        vocabs = json.loads((col_dir / "vocabs.json").read_text(encoding="utf-8"))
        num_rows = int(meta["num_rows"])
        if max_rows > 0:
            num_rows = min(num_rows, int(max_rows))

        owned = np.arange(rank, num_rows, world_size, dtype=np.int64)
        if owned.size == 0:
            raise ValueError(f"rank={rank}/{world_size} owns 0 rows (num_rows={num_rows})")

        # Compute exact global method counts from full mmap arrays (fast bincount, zero copies)
        # so all ranks share identical Logit Adjustment class priors!
        full_method_id = np.load(col_dir / "method_id.npy", mmap_mode="r", allow_pickle=False)
        full_method_mask = np.load(col_dir / "method_mask.npy", mmap_mode="r", allow_pickle=False)
        n_methods = len(vocabs["method_vocab"])
        valid_m = full_method_id[full_method_mask]
        valid_m = valid_m[(valid_m >= 0) & (valid_m < n_methods)]
        global_method_counts = np.bincount(valid_m, minlength=n_methods).astype(np.int64)

        def _slice(name: str) -> np.ndarray:
            arr = np.load(col_dir / f"{name}.npy", mmap_mode="r", allow_pickle=False)
            return np.ascontiguousarray(arr[rank:num_rows:world_size])

        span_offsets, span_starts, span_ends = _compact_span_csr(
            np.load(col_dir / "span_starts.npy", mmap_mode="r", allow_pickle=False),
            np.load(col_dir / "span_ends.npy", mmap_mode="r", allow_pickle=False),
            np.load(col_dir / "span_offsets.npy", mmap_mode="r", allow_pickle=False),
            owned,
        )

        pcm_num_samples = _slice("pcm_num_samples")
        if int(np.count_nonzero(pcm_num_samples == 0)) > 0:
            raise ValueError(f"Unresolved PCM locators detected in {gen_dir}")

        return cls(
            generation_dir=gen_dir,
            meta=meta,
            rank=rank,
            world_size=world_size,
            store_vocab=tuple(str(x) for x in vocabs["store_vocab"]),
            store_id=_slice("store_id"),
            corpus_vocab=tuple(str(x) for x in vocabs["corpus_vocab"]),
            corpus_id=_slice("corpus_id"),
            label=_slice("label"),
            dur_s=_slice("dur_s"),
            detect_mask=_slice("detect_mask"),
            region_mask=_slice("region_mask"),
            native_annotated=_slice("native_annotated"),
            span_offsets=span_offsets,
            span_starts=span_starts,
            span_ends=span_ends,
            method_vocab=tuple(str(x) for x in vocabs["method_vocab"]),
            method_id=_slice("method_id"),
            method_mask=_slice("method_mask"),
            arch_vocab=tuple(str(x) for x in vocabs["arch_vocab"]),
            arch_id=_slice("arch_id"),
            arch_mask=_slice("arch_mask"),
            family_vocab=tuple(str(x) for x in vocabs["family_vocab"]),
            family_id=_slice("family_id"),
            family_mask=_slice("family_mask"),
            is_full_spoof_donor=_slice("is_full_spoof_donor"),
            pcm_shard_id=_slice("pcm_shard_id"),
            pcm_byte_offset=_slice("pcm_byte_offset"),
            pcm_num_samples=pcm_num_samples,
            global_method_counts=global_method_counts,
        )
