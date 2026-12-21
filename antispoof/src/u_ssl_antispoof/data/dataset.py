"""Training, dev, and held-out evaluation datasets + collation for u_ssl_antispoof."""
from __future__ import annotations

from bisect import bisect_left
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
import json
import multiprocessing as mp
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, IterableDataset

from u_ssl_antispoof.data.augment import MusanRirAugmenter, rawboost_augment
from u_ssl_antispoof.data.columnar_index import ColumnarTriadIndex
from u_ssl_antispoof.data.eval_cache import (
    DEFAULT_EVAL_CACHE_ROOT,
    coerce_binary_label,
    parse_eval_manifest_columns,
    resolve_eval_manifest_locators,
    try_load_split_eval_cache,
)
from u_ssl_antispoof.data.pcm_store import (
    DEFAULT_COLD_PCM_ROOT,
    DEFAULT_HOT_PCM_ROOT,
    DEFAULT_STORE_REGISTRY,
    PcmAudioPool,
)
from u_ssl_antispoof.data.temporal import W2VBertFrameGrid, compute_chunk_bounds
from u_ssl_antispoof.frontends.seamless_fbank import (
    FRAME_HOP_SAMPLES,
    MIN_SAMPLES,
    SAMPLE_RATE,
    w2vbert_output_frames,
)

DEFAULT_FIXED_FRAME_BUCKETS: tuple[int, ...] = (48, 80, 112, 144, 176, 199)


def bucket_samples_for_frames(num_frames: int, *, chunk_samples: int = 64000) -> int:
    """Exact waveform sample length yielding ``num_frames`` stacked 50 Hz frames (even fbank count).

    Uses ``num_frames * 320 + 240`` so :class:`SeamlessM4TGpuFbank` produces ``2 * num_frames``
    10 ms fbank frames and ``num_frames`` stacked 50 Hz frames without odd-frame padding.
    When ``num_frames == w2vbert_output_frames(chunk_samples)`` (e.g. ``199`` for 4 s), returns
    ``chunk_samples`` (``64000``) so the top short bucket matches the exact-4s shape.
    """
    t = int(num_frames)
    c_smp = int(chunk_samples)
    if t < 1:
        raise ValueError(f"num_frames must be >= 1, got {t}")
    if c_smp < MIN_SAMPLES:
        raise ValueError(f"chunk_samples must be >= {MIN_SAMPLES}, got {c_smp}")
    if t == w2vbert_output_frames(c_smp):
        return c_smp
    return t * FRAME_HOP_SAMPLES + (MIN_SAMPLES - FRAME_HOP_SAMPLES)


def _resolve_fixed_frame_buckets(
    fixed_frame_buckets: Sequence[int] | None,
    *,
    chunk_samples: int,
    batch_size_4s: int,
) -> tuple[tuple[int, int, int], ...] | None:
    """Resolve fixed short-chunk buckets to sorted ``(num_frames, bucket_samples, batch_size)`` tuples."""
    if fixed_frame_buckets is None:
        return None
    t_4s = w2vbert_output_frames(chunk_samples)
    raw_frames = sorted({int(t) for t in fixed_frame_buckets})
    if not raw_frames:
        raise ValueError("fixed_frame_buckets must be non-empty when not None")
    if raw_frames[0] < 1:
        raise ValueError(f"fixed_frame_buckets entries must be >= 1, got {raw_frames}")
    frames = [t for t in raw_frames if t <= t_4s]
    if not frames or frames[-1] < t_4s:
        frames.append(t_4s)
    max_bs = min(max(batch_size_4s, 512), batch_size_4s * 4)
    resolved: list[tuple[int, int, int]] = []
    for t_b in frames:
        b_smp = bucket_samples_for_frames(t_b, chunk_samples=chunk_samples)
        bs_b = max(1, min(max_bs, (batch_size_4s * t_4s) // t_b))
        resolved.append((t_b, b_smp, bs_b))
    return tuple(resolved)


class TriadTrainDataset(Dataset):
    """PCM v2 O(1)-locator training/dev dataset reading from :class:`ColumnarTriadIndex`."""

    def __init__(
        self,
        index: ColumnarTriadIndex,
        *,
        crop_samples: int = 64000,
        random_crop: bool = True,
        pcm_roots: Sequence[str | Path] = (DEFAULT_HOT_PCM_ROOT, DEFAULT_COLD_PCM_ROOT),
        store_registry_path: str | Path | None = DEFAULT_STORE_REGISTRY,
        rawboost_prob: float = 0.0,
        rawboost_algo: str = "random",
        musan_rir: MusanRirAugmenter | None = None,
        seed: int = 42,
    ) -> None:
        self.index = index
        self.crop_samples = int(crop_samples)
        self.random_crop = bool(random_crop)
        self.rawboost_prob = float(rawboost_prob)
        self.rawboost_algo = str(rawboost_algo)
        self.musan_rir = musan_rir
        self.seed = int(seed)
        self.grid = W2VBertFrameGrid()
        self._pcm_pool = PcmAudioPool(
            pcm_roots=pcm_roots,
            store_registry_path=store_registry_path,
            store_vocab=index.store_vocab,
        )
        self._worker_rng: np.random.Generator | None = None

    def _rng(self, idx: int) -> np.random.Generator:
        if self._worker_rng is None:
            wi = torch.utils.data.get_worker_info()
            wid = wi.id if wi is not None else 0
            self._worker_rng = np.random.default_rng(self.seed + 1009 * wid + 7919 * self.index.rank)
        return self._worker_rng

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, pos: int) -> dict[str, Any]:
        p = int(pos)
        rng = self._rng(p)
        store_id, shard_id, byte_offset, n_smp = self.index.get_pcm_locator(p)

        # Crop window selection (O(1) sliced pread — reads ONLY the cropped slice!).
        if self.crop_samples > 0 and n_smp > self.crop_samples:
            if self.random_crop:
                start_smp = int(rng.integers(0, n_smp - self.crop_samples + 1))
            else:
                start_smp = (n_smp - self.crop_samples) // 2
            end_smp = start_smp + self.crop_samples
        else:
            start_smp = 0
            end_smp = n_smp

        wav = self._pcm_pool.read_by_locator(
            store_id, shard_id, byte_offset, n_smp, start_smp=start_smp, end_smp=end_smp
        )
        if wav.size < MIN_SAMPLES:
            wav = np.pad(wav, (0, MIN_SAMPLES - wav.size), mode="constant")

        if self.musan_rir is not None:
            wav = self.musan_rir(wav, rng=rng)
        if self.rawboost_prob > 0.0:
            wav = rawboost_augment(
                wav, prob=self.rawboost_prob, algo=self.rawboost_algo, sample_rate=SAMPLE_RATE, rng=rng
            )

        orig_label = float(self.index.label[p])
        spans = self.index.get_spans(p)
        frame_targets, crop_label = self.grid.rasterize_spans(
            int(wav.size),
            spans,
            crop_start_smp=start_smp,
            default_label=orig_label,
        )

        # Preserve full-spoof attribution only if the crop still contains spoof.
        m_mask = bool(self.index.method_mask[p]) and (crop_label > 0.5)
        m_id = int(self.index.method_id[p]) if m_mask else -1

        return {
            "wav": torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32)),
            "wav_len": int(wav.size),
            "label": float(crop_label),
            "detect_mask": bool(self.index.detect_mask[p]),
            "region_mask": bool(self.index.region_mask[p]),
            "frame_targets": torch.from_numpy(frame_targets),
            "method_id": m_id,
            "method_mask": m_mask,
            "is_full_spoof_donor": bool(self.index.is_full_spoof_donor[p]) and (crop_label > 0.5),
            "pos": p,
        }

    def close(self) -> None:
        self._pcm_pool.close()
        if self.musan_rir is not None:
            self.musan_rir.close()


def collate_audio_batch(samples: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    """Pad variable-length waveforms and 50 Hz frame targets cleanly for W2V-BERT."""
    bsz = len(samples)
    grid = W2VBertFrameGrid()
    wav_lens = [int(s["wav_len"]) for s in samples]
    max_wav_len = max(max(wav_lens), MIN_SAMPLES)
    max_frames = grid.num_frames(max_wav_len)

    wavs = torch.zeros((bsz, max_wav_len), dtype=torch.float32)
    frame_targets = torch.zeros((bsz, max_frames), dtype=torch.float32)
    frame_mask = torch.zeros((bsz, max_frames), dtype=torch.bool)

    for i, s in enumerate(samples):
        w = s["wav"]
        l = int(w.shape[0])
        wavs[i, :l] = w
        ft = s["frame_targets"]
        t_valid = min(grid.num_valid_frames(l), int(ft.shape[0]), max_frames)
        frame_targets[i, :t_valid] = ft[:t_valid]
        frame_mask[i, :t_valid] = True

    return {
        "wav": wavs,
        "wav_len": torch.tensor(wav_lens, dtype=torch.long),
        "label": torch.tensor([s["label"] for s in samples], dtype=torch.float32),
        "detect_mask": torch.tensor([s["detect_mask"] for s in samples], dtype=torch.bool),
        "region_mask": torch.tensor([s["region_mask"] for s in samples], dtype=torch.bool),
        "frame_targets": frame_targets,
        "frame_mask": frame_mask,
        "method_id": torch.tensor([s["method_id"] for s in samples], dtype=torch.long),
        "method_mask": torch.tensor([s["method_mask"] for s in samples], dtype=torch.bool),
        "is_full_spoof_donor": torch.tensor([s["is_full_spoof_donor"] for s in samples], dtype=torch.bool),
        "pos": torch.tensor([s["pos"] for s in samples], dtype=torch.long),
    }


def _coerce_binary_label(val: Any) -> int:
    return coerce_binary_label(val)


def _stratified_limit_indices(labels: Sequence[int] | np.ndarray, limit: int) -> list[int]:
    """Deterministic stratified stride selection preserving class balance when ``limit > 0``."""
    n = len(labels)
    cap = int(limit)
    if cap <= 0 or n <= cap:
        return list(range(n))

    def _stride_select(indices: list[int], k: int) -> list[int]:
        if k <= 0 or not indices:
            return []
        if k >= len(indices):
            return list(indices)
        pos = np.linspace(0, len(indices) - 1, num=k, dtype=np.int64)
        return [indices[int(p)] for p in pos.tolist()]

    if isinstance(labels, np.ndarray):
        bona_idx = np.flatnonzero(labels == 0).tolist()
        spoof_idx = np.flatnonzero(labels != 0).tolist()
    else:
        bona_idx = [i for i, y in enumerate(labels) if int(y) == 0]
        spoof_idx = [i for i, y in enumerate(labels) if int(y) != 0]
    if bona_idx and spoof_idx:
        target_bona = min(len(bona_idx), cap // 2)
        target_spoof = min(len(spoof_idx), cap - target_bona)
        rem = cap - (target_bona + target_spoof)
        if rem > 0:
            if len(bona_idx) - target_bona >= rem:
                target_bona += rem
            else:
                target_spoof = min(len(spoof_idx), target_spoof + rem)
        return sorted(_stride_select(bona_idx, target_bona) + _stride_select(spoof_idx, target_spoof))
    return _stride_select(list(range(n)), cap)


class EvalManifestDataset(Dataset):
    """Held-out evaluation dataset reading JSONL split manifests backed by PCM v2 stores."""

    def __init__(
        self,
        manifest_path: str | Path,
        *,
        store_name: str,
        rank: int = 0,
        world_size: int = 1,
        limit: int = 0,
        pcm_roots: Sequence[str | Path] = (DEFAULT_HOT_PCM_ROOT, DEFAULT_COLD_PCM_ROOT),
        store_registry_path: str | Path | None = DEFAULT_STORE_REGISTRY,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        self.store_name = str(store_name)
        all_rows: list[dict[str, Any]] = []
        with self.manifest_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    all_rows.append(json.loads(line))
        if limit > 0 and len(all_rows) > int(limit):
            row_labels = [_coerce_binary_label(r.get("label", 0)) for r in all_rows]
            chosen = _stratified_limit_indices(row_labels, int(limit))
            all_rows = [all_rows[i] for i in chosen]
        self.total_rows = len(all_rows)
        self.rows = [all_rows[i] for i in range(int(rank), len(all_rows), int(world_size))]
        self._pcm_pool = PcmAudioPool(
            pcm_roots=pcm_roots,
            store_registry_path=store_registry_path,
        )

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.rows[int(idx)]
        store_ref = str(row.get("lmdb") or self.store_name)
        key = str(row.get("lmdb_key") or row.get("key") or row["utt"])
        wav = self._pcm_pool.get(store_ref, key)
        if wav.size < MIN_SAMPLES:
            wav = np.pad(wav, (0, MIN_SAMPLES - wav.size), mode="constant")
        return {
            "utt": str(row["utt"]),
            "wav": torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32)),
            "wav_len": int(wav.size),
            "label": _coerce_binary_label(row.get("label", 0)),
            "source_system": row.get("source_system") or row.get("attack") or row.get("method"),
            "region_spans": row.get("region_spans"),
            "dur_s": float(row.get("dur_s") or (float(wav.size) / float(SAMPLE_RATE))),
        }

    def close(self) -> None:
        self._pcm_pool.close()


def _compute_chunk_counts_and_samples(
    num_samples: np.ndarray,
    *,
    chunk_samples: int = 64000,
    hop_samples: int = 32000,
    min_samples: int = MIN_SAMPLES,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact vectorized chunk count & total chunk-sample workload matching :func:`compute_chunk_bounds`."""
    c_smp = int(chunk_samples)
    h_smp = int(hop_samples)
    m_smp = int(min_samples)
    if h_smp <= 0 or h_smp > c_smp:
        raise ValueError(f"Invalid chunk/hop: chunk={c_smp}, hop={h_smp}")

    n_arr = np.maximum(np.asarray(num_samples, dtype=np.int64), m_smp)
    n = n_arr.size
    counts = np.ones((n,), dtype=np.int32)
    total_samples = n_arr.copy()

    long_mask = n_arr > c_smp
    if np.any(long_mask):
        nl = n_arr[long_mask]
        k_full = (nl - c_smp) // h_smp
        end_last_full = k_full * h_smp + c_smp
        exact_end = end_last_full == nl

        start_next = (k_full + 1) * h_smp
        tail_len = nl - start_next
        short_tail = (~exact_end) & (tail_len < m_smp)

        c_long = np.where(exact_end, k_full + 1, k_full + 2)
        s_long = np.where(
            exact_end,
            (k_full + 1) * c_smp,
            np.where(
                short_tail,
                (k_full + 2) * c_smp,
                (k_full + 1) * c_smp + tail_len,
            ),
        )
        counts[long_mask] = c_long.astype(np.int32)
        total_samples[long_mask] = s_long
    return counts, total_samples


@dataclass
class FastEvalSplitPlan:
    """Balanced, disk-sorted evaluation plan for fast Detection-only PCM v2 streaming."""

    manifest_path: Path
    store_name: str
    rank: int
    world_size: int
    chunk_samples: int
    hop_samples: int
    total_utts: int
    total_chunks: int
    all_utt_ids: list[str]
    all_labels: np.ndarray
    rank_utt_ids: list[str]
    rank_labels: np.ndarray
    rank_global_indices: np.ndarray
    rank_store_ids: np.ndarray
    rank_shard_ids: np.ndarray
    rank_byte_offsets: np.ndarray
    rank_num_samples: np.ndarray
    rank_chunk_counts: np.ndarray
    rank_num_chunks: int
    store_vocab: tuple[str, ...]
    pcm_roots: tuple[Path, ...]
    store_registry_path: Path | None

    def __len__(self) -> int:
        return len(self.rank_utt_ids)

    @classmethod
    def build(
        cls,
        manifest_path: str | Path,
        *,
        store_name: str,
        rank: int = 0,
        world_size: int = 1,
        limit: int = 0,
        chunk_samples: int = 64000,
        hop_samples: int = 32000,
        pcm_roots: Sequence[str | Path] = (DEFAULT_HOT_PCM_ROOT, DEFAULT_COLD_PCM_ROOT),
        store_registry_path: str | Path | None = DEFAULT_STORE_REGISTRY,
        eval_cache_root: str | Path | None = DEFAULT_EVAL_CACHE_ROOT,
    ) -> FastEvalSplitPlan:
        mpath = Path(manifest_path)
        sname = str(store_name)
        r = int(rank)
        ws = int(world_size)
        if ws < 1:
            raise ValueError(f"world_size must be >= 1, got {ws}")
        if r < 0 or r >= ws:
            raise ValueError(f"rank={r} out of range [0, {ws})")
        c_smp = int(chunk_samples)
        h_smp = int(hop_samples)
        if h_smp <= 0 or h_smp > c_smp:
            raise ValueError(f"Invalid chunk/hop: chunk={c_smp}, hop={h_smp}")

        roots_tuple = tuple(Path(p) for p in pcm_roots)
        reg_path = Path(store_registry_path) if store_registry_path is not None else None

        cached = (
            try_load_split_eval_cache(
                sname,
                mpath,
                eval_cache_root=eval_cache_root,
                pcm_roots=roots_tuple,
                store_registry_path=reg_path,
            )
            if eval_cache_root is not None
            else None
        )

        if cached is not None:
            all_utts = cached.utt_ids
            all_labels = cached.labels.astype(np.int64, copy=False)
            store_vocab = cached.store_vocab
            store_ids = cached.store_ids.astype(np.int32, copy=False)
            shard_ids = cached.shard_ids.astype(np.int32, copy=False)
            byte_offsets = cached.byte_offsets.astype(np.int64, copy=False)
            num_samples = cached.num_samples.astype(np.int64, copy=False)

            if limit > 0 and len(all_utts) > int(limit):
                chosen = _stratified_limit_indices(all_labels, int(limit))
                chosen_arr = np.asarray(chosen, dtype=np.int64)
                all_utts = [all_utts[i] for i in chosen]
                all_labels = np.ascontiguousarray(all_labels[chosen_arr], dtype=np.int64)
                store_ids = np.ascontiguousarray(store_ids[chosen_arr], dtype=np.int32)
                shard_ids = np.ascontiguousarray(shard_ids[chosen_arr], dtype=np.int32)
                byte_offsets = np.ascontiguousarray(byte_offsets[chosen_arr], dtype=np.int64)
                num_samples = np.ascontiguousarray(num_samples[chosen_arr], dtype=np.int64)
                if len(store_vocab) > 1 and store_ids.size > 0:
                    used_sids = np.unique(store_ids)
                    if used_sids.size < len(store_vocab):
                        remap = np.empty((len(store_vocab),), dtype=np.int32)
                        remap[used_sids] = np.arange(used_sids.size, dtype=np.int32)
                        store_ids = remap[store_ids]
                        store_vocab = tuple(store_vocab[int(sid)] for sid in used_sids.tolist())

            total_utts = len(all_utts)
            if total_utts == 0:
                return cls(
                    manifest_path=mpath,
                    store_name=sname,
                    rank=r,
                    world_size=ws,
                    chunk_samples=c_smp,
                    hop_samples=h_smp,
                    total_utts=0,
                    total_chunks=0,
                    all_utt_ids=[],
                    all_labels=all_labels,
                    rank_utt_ids=[],
                    rank_labels=np.empty((0,), dtype=np.int64),
                    rank_global_indices=np.empty((0,), dtype=np.int64),
                    rank_store_ids=np.empty((0,), dtype=np.int32),
                    rank_shard_ids=np.empty((0,), dtype=np.int32),
                    rank_byte_offsets=np.empty((0,), dtype=np.int64),
                    rank_num_samples=np.empty((0,), dtype=np.int64),
                    rank_chunk_counts=np.empty((0,), dtype=np.int32),
                    rank_num_chunks=0,
                    store_vocab=(),
                    pcm_roots=roots_tuple,
                    store_registry_path=reg_path,
                )
        else:
            all_utts, all_labels_list, all_store_refs, all_keys, single_default_store = (
                parse_eval_manifest_columns(mpath, store_name=sname)
            )
            if limit > 0 and len(all_utts) > int(limit):
                chosen = _stratified_limit_indices(all_labels_list, int(limit))
                all_utts = [all_utts[i] for i in chosen]
                all_labels_list = [all_labels_list[i] for i in chosen]
                all_store_refs = [all_store_refs[i] for i in chosen]
                all_keys = [all_keys[i] for i in chosen]

            total_utts = len(all_utts)
            all_labels = np.asarray(all_labels_list, dtype=np.int64)

            if total_utts == 0:
                return cls(
                    manifest_path=mpath,
                    store_name=sname,
                    rank=r,
                    world_size=ws,
                    chunk_samples=c_smp,
                    hop_samples=h_smp,
                    total_utts=0,
                    total_chunks=0,
                    all_utt_ids=[],
                    all_labels=all_labels,
                    rank_utt_ids=[],
                    rank_labels=np.empty((0,), dtype=np.int64),
                    rank_global_indices=np.empty((0,), dtype=np.int64),
                    rank_store_ids=np.empty((0,), dtype=np.int32),
                    rank_shard_ids=np.empty((0,), dtype=np.int32),
                    rank_byte_offsets=np.empty((0,), dtype=np.int64),
                    rank_num_samples=np.empty((0,), dtype=np.int64),
                    rank_chunk_counts=np.empty((0,), dtype=np.int32),
                    rank_num_chunks=0,
                    store_vocab=(),
                    pcm_roots=roots_tuple,
                    store_registry_path=reg_path,
                )

            store_vocab, _store_meta, store_ids, shard_ids, byte_offsets, num_samples = (
                resolve_eval_manifest_locators(
                    all_store_refs,
                    all_keys,
                    store_name=sname,
                    single_default_store=single_default_store,
                    pcm_roots=roots_tuple,
                    store_registry_path=reg_path,
                )
            )

        chunk_counts, chunk_total_samples = _compute_chunk_counts_and_samples(
            num_samples,
            chunk_samples=c_smp,
            hop_samples=h_smp,
            min_samples=MIN_SAMPLES,
        )
        total_chunks = int(chunk_counts.sum())

        # Balance workload across ranks via descending chunk-count serpentine round-robin.
        if ws == 1:
            rank_globals = np.arange(total_utts, dtype=np.int64)
        else:
            global_idx = np.arange(total_utts, dtype=np.int64)
            order = np.lexsort((global_idx, -chunk_total_samples, -chunk_counts))
            pos = np.arange(total_utts, dtype=np.int64)
            block = pos // ws
            lane = pos % ws
            assigned_rank = np.where((block & 1) == 0, lane, (ws - 1) - lane)
            rank_globals = order[assigned_rank == r]

        # Sort this rank's utterances by (store_id, shard_id, byte_offset) for sequential HDD reads.
        if rank_globals.size > 1:
            disk_order = np.lexsort(
                (
                    rank_globals,
                    byte_offsets[rank_globals],
                    shard_ids[rank_globals],
                    store_ids[rank_globals],
                )
            )
            rank_globals = rank_globals[disk_order]

        rank_utt_ids = [all_utts[int(g)] for g in rank_globals.tolist()]
        rank_labels = all_labels[rank_globals]
        rank_store_ids = store_ids[rank_globals]
        rank_shard_ids = shard_ids[rank_globals]
        rank_byte_offsets = byte_offsets[rank_globals]
        rank_num_samples = num_samples[rank_globals]
        rank_chunk_counts = chunk_counts[rank_globals]
        rank_num_chunks = int(rank_chunk_counts.sum())

        return cls(
            manifest_path=mpath,
            store_name=sname,
            rank=r,
            world_size=ws,
            chunk_samples=c_smp,
            hop_samples=h_smp,
            total_utts=total_utts,
            total_chunks=total_chunks,
            all_utt_ids=all_utts,
            all_labels=all_labels,
            rank_utt_ids=rank_utt_ids,
            rank_labels=rank_labels,
            rank_global_indices=rank_globals,
            rank_store_ids=rank_store_ids,
            rank_shard_ids=rank_shard_ids,
            rank_byte_offsets=rank_byte_offsets,
            rank_num_samples=rank_num_samples,
            rank_chunk_counts=rank_chunk_counts,
            rank_num_chunks=rank_num_chunks,
            store_vocab=store_vocab,
            pcm_roots=roots_tuple,
            store_registry_path=reg_path,
        )


def _worker_contiguous_bounds(chunk_counts: np.ndarray, worker_id: int, num_workers: int) -> tuple[int, int]:
    """Partition ``[0, N)`` into ``num_workers`` contiguous chunk-balanced slices."""
    n = int(chunk_counts.size)
    if n == 0:
        return 0, 0
    if num_workers <= 1:
        return 0, n
    cum = np.cumsum(chunk_counts, dtype=np.int64)
    total = int(cum[-1])
    start = 0 if worker_id == 0 else int(np.searchsorted(cum, (total * worker_id) // num_workers, side="right"))
    end = n if worker_id + 1 >= num_workers else int(np.searchsorted(cum, (total * (worker_id + 1)) // num_workers, side="right"))
    return start, end


def _flush_short_chunk_buffer(
    buf: list[tuple[int, int, np.ndarray]],
    *,
    max_batch_samples: int,
) -> Iterator[dict[str, Any]]:
    """Length-sort buffered short chunks and emit dynamically packed int16 padded batches."""
    if not buf:
        return
    buf.sort(key=lambda item: item[0])
    m = len(buf)
    i = 0
    while i < m:
        j = i + 1
        while j < m and (j - i + 1) * buf[j][0] <= max_batch_samples:
            j += 1
        batch_items = buf[i:j]
        bsz = len(batch_items)
        max_len = batch_items[-1][0]
        wav_np = np.zeros((bsz, max_len), dtype=np.int16)
        len_np = np.empty((bsz,), dtype=np.int64)
        utt_np = np.empty((bsz,), dtype=np.int64)
        for k, (clen, uidx, carr) in enumerate(batch_items):
            wav_np[k, :clen] = carr
            len_np[k] = clen
            utt_np[k] = uidx
        yield {
            "wav": torch.from_numpy(wav_np),
            "wav_len": torch.from_numpy(len_np),
            "utt_idx": torch.from_numpy(utt_np),
            "all_valid": False,
            "is_static_batch": False,
        }
        i = j
    buf.clear()


class SequentialChunkEvalDataset(IterableDataset):
    """Sequential PCM v2 int16 reader emitting exact-4s and fixed-frame-bucketed (or dynamic) short batches."""

    def __init__(
        self,
        plan: FastEvalSplitPlan,
        *,
        batch_size_4s: int = 128,
        fixed_frame_buckets: Sequence[int] | None = DEFAULT_FIXED_FRAME_BUCKETS,
        pad_tail_to_static: bool = False,
        short_buffer_size: int | None = None,
        max_short_batch_samples: int | None = None,
    ) -> None:
        super().__init__()
        self.plan: FastEvalSplitPlan | None = plan
        self._chunk_samples = int(plan.chunk_samples)
        self._hop_samples = int(plan.hop_samples)
        self._rank_store_ids = plan.rank_store_ids
        self._rank_shard_ids = plan.rank_shard_ids
        self._rank_byte_offsets = plan.rank_byte_offsets
        self._rank_num_samples = plan.rank_num_samples
        self._rank_chunk_counts = plan.rank_chunk_counts
        self._store_vocab = plan.store_vocab
        self._pcm_roots = plan.pcm_roots
        self._store_registry_path = plan.store_registry_path
        self.batch_size_4s = max(1, int(batch_size_4s))
        self.pad_tail_to_static = bool(pad_tail_to_static)
        self._bucket_specs = _resolve_fixed_frame_buckets(
            fixed_frame_buckets,
            chunk_samples=self._chunk_samples,
            batch_size_4s=self.batch_size_4s,
        )
        self.fixed_frame_buckets: tuple[int, ...] | None = (
            tuple(t_b for t_b, _, _ in self._bucket_specs) if self._bucket_specs is not None else None
        )
        self.bucket_specs: tuple[tuple[int, int, int], ...] | None = self._bucket_specs
        self.short_buffer_size = (
            max(1, int(short_buffer_size))
            if short_buffer_size is not None
            else max(256, 4 * self.batch_size_4s)
        )
        self.max_short_batch_samples = (
            max(self._chunk_samples, int(max_short_batch_samples))
            if max_short_batch_samples is not None
            else self.batch_size_4s * self._chunk_samples
        )

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        # Avoid pickling large all_utt_ids/rank_utt_ids string lists into forkserver workers.
        state["plan"] = None
        return state

    def __iter__(self) -> Iterator[dict[str, Any]]:
        wi = torch.utils.data.get_worker_info()
        worker_id = wi.id if wi is not None else 0
        num_workers = wi.num_workers if wi is not None else 1

        u_start, u_end = _worker_contiguous_bounds(self._rank_chunk_counts, worker_id, num_workers)
        if u_start >= u_end:
            return

        c_smp = self._chunk_samples
        h_smp = self._hop_samples
        bsz_4s = self.batch_size_4s
        pad_tail = self.pad_tail_to_static
        bucket_specs = self._bucket_specs
        max_short_smp = self.max_short_batch_samples
        short_buf_cap = self.short_buffer_size

        store_ids = self._rank_store_ids
        shard_ids = self._rank_shard_ids
        byte_offsets = self._rank_byte_offsets
        num_samples = self._rank_num_samples

        pool = PcmAudioPool(
            pcm_roots=self._pcm_roots,
            store_registry_path=self._store_registry_path,
            store_vocab=self._store_vocab,
        )
        try:
            full_wav = np.empty((bsz_4s, c_smp), dtype=np.int16)
            full_utt = np.empty((bsz_4s,), dtype=np.int64)
            n_full = 0

            if bucket_specs is not None:
                num_buckets = len(bucket_specs)
                bucket_sample_bounds = [b_smp for _, b_smp, _ in bucket_specs]
                bucket_batch_sizes = [bs_b for _, _, bs_b in bucket_specs]
                bucket_wavs: list[np.ndarray | None] = [None] * num_buckets
                bucket_lens: list[np.ndarray | None] = [None] * num_buckets
                bucket_utts: list[np.ndarray | None] = [None] * num_buckets
                bucket_counts: list[int] = [0] * num_buckets
                short_buf: list[tuple[int, int, np.ndarray]] = []
            else:
                bucket_sample_bounds = []
                bucket_batch_sizes = []
                bucket_wavs = []
                bucket_lens = []
                bucket_utts = []
                bucket_counts = []
                short_buf = []

            for u_idx in range(u_start, u_end):
                wav = pool.read_int16_by_locator(
                    int(store_ids[u_idx]),
                    int(shard_ids[u_idx]),
                    int(byte_offsets[u_idx]),
                    int(num_samples[u_idx]),
                )
                if wav.size < MIN_SAMPLES:
                    wav = np.pad(wav, (0, MIN_SAMPLES - wav.size), mode="constant", constant_values=0)

                bounds = compute_chunk_bounds(
                    int(wav.size),
                    chunk_samples=c_smp,
                    hop_samples=h_smp,
                    min_samples=MIN_SAMPLES,
                )
                multi_chunk = len(bounds) > 1
                for s, e in bounds:
                    clen = e - s
                    if clen == c_smp:
                        full_wav[n_full] = wav[s:e]
                        full_utt[n_full] = u_idx
                        n_full += 1
                        if n_full == bsz_4s:
                            yield {
                                "wav": torch.from_numpy(full_wav),
                                "wav_len": torch.full((bsz_4s,), c_smp, dtype=torch.long),
                                "utt_idx": torch.from_numpy(full_utt),
                                "all_valid": True,
                                "is_static_batch": True,
                            }
                            full_wav = np.empty((bsz_4s, c_smp), dtype=np.int16)
                            full_utt = np.empty((bsz_4s,), dtype=np.int64)
                            n_full = 0
                    elif bucket_specs is not None:
                        bi = bisect_left(bucket_sample_bounds, clen)
                        w_buf = bucket_wavs[bi]
                        if w_buf is None:
                            bs_b = bucket_batch_sizes[bi]
                            b_smp = bucket_sample_bounds[bi]
                            w_buf = np.zeros((bs_b, b_smp), dtype=np.int16)
                            l_buf = np.empty((bs_b,), dtype=np.int64)
                            u_buf = np.empty((bs_b,), dtype=np.int64)
                            bucket_wavs[bi] = w_buf
                            bucket_lens[bi] = l_buf
                            bucket_utts[bi] = u_buf
                        else:
                            l_buf = bucket_lens[bi]
                            u_buf = bucket_utts[bi]
                            assert l_buf is not None and u_buf is not None
                        cnt = bucket_counts[bi]
                        w_buf[cnt, :clen] = wav[s:e]
                        l_buf[cnt] = clen
                        u_buf[cnt] = u_idx
                        cnt += 1
                        if cnt == bucket_batch_sizes[bi]:
                            yield {
                                "wav": torch.from_numpy(w_buf),
                                "wav_len": torch.from_numpy(l_buf),
                                "utt_idx": torch.from_numpy(u_buf),
                                "all_valid": False,
                                "is_static_batch": True,
                            }
                            bucket_wavs[bi] = None
                            bucket_lens[bi] = None
                            bucket_utts[bi] = None
                            bucket_counts[bi] = 0
                        else:
                            bucket_counts[bi] = cnt
                    else:
                        seg = np.array(wav[s:e], dtype=np.int16, copy=True) if multi_chunk else wav[s:e]
                        short_buf.append((clen, u_idx, seg))
                        if len(short_buf) >= short_buf_cap:
                            yield from _flush_short_chunk_buffer(short_buf, max_batch_samples=max_short_smp)

            if n_full > 0:
                if pad_tail and n_full < bsz_4s:
                    full_wav[n_full:] = 0
                    full_utt[n_full:] = -1
                    yield {
                        "wav": torch.from_numpy(full_wav),
                        "wav_len": torch.full((bsz_4s,), c_smp, dtype=torch.long),
                        "utt_idx": torch.from_numpy(full_utt),
                        "all_valid": True,
                        "is_static_batch": True,
                    }
                else:
                    yield {
                        "wav": torch.from_numpy(np.ascontiguousarray(full_wav[:n_full])),
                        "wav_len": torch.full((n_full,), c_smp, dtype=torch.long),
                        "utt_idx": torch.from_numpy(np.ascontiguousarray(full_utt[:n_full])),
                        "all_valid": True,
                        "is_static_batch": False,
                    }

            if bucket_specs is not None:
                for bi in range(len(bucket_specs)):
                    cnt = bucket_counts[bi]
                    if cnt <= 0:
                        continue
                    w_buf = bucket_wavs[bi]
                    l_buf = bucket_lens[bi]
                    u_buf = bucket_utts[bi]
                    assert w_buf is not None and l_buf is not None and u_buf is not None
                    if pad_tail and cnt < bucket_batch_sizes[bi]:
                        # w_buf[cnt:] is already int16 zeros from np.zeros allocation.
                        l_buf[cnt:] = MIN_SAMPLES
                        u_buf[cnt:] = -1
                        yield {
                            "wav": torch.from_numpy(w_buf),
                            "wav_len": torch.from_numpy(l_buf),
                            "utt_idx": torch.from_numpy(u_buf),
                            "all_valid": False,
                            "is_static_batch": True,
                        }
                    else:
                        yield {
                            "wav": torch.from_numpy(np.ascontiguousarray(w_buf[:cnt])),
                            "wav_len": torch.from_numpy(np.ascontiguousarray(l_buf[:cnt])),
                            "utt_idx": torch.from_numpy(np.ascontiguousarray(u_buf[:cnt])),
                            "all_valid": False,
                            "is_static_batch": False,
                        }
            elif short_buf:
                yield from _flush_short_chunk_buffer(short_buf, max_batch_samples=max_short_smp)
        finally:
            pool.close()


def build_fast_eval_dataloader(
    plan: FastEvalSplitPlan,
    *,
    batch_size_4s: int = 128,
    num_workers: int = 4,
    pin_memory: bool = False,
    fixed_frame_buckets: Sequence[int] | None = DEFAULT_FIXED_FRAME_BUCKETS,
    pad_tail_to_static: bool = False,
    short_buffer_size: int | None = None,
    max_short_batch_samples: int | None = None,
    prefetch_factor: int = 2,
    min_utts_for_workers: int = 256,
) -> DataLoader:
    """Build a sequential int16 chunk ``DataLoader`` for fast Detection-only evaluation."""
    ds = SequentialChunkEvalDataset(
        plan,
        batch_size_4s=batch_size_4s,
        fixed_frame_buckets=fixed_frame_buckets,
        pad_tail_to_static=pad_tail_to_static,
        short_buffer_size=short_buffer_size,
        max_short_batch_samples=max_short_batch_samples,
    )
    eff_workers = max(0, int(num_workers)) if len(plan) >= int(min_utts_for_workers) else 0
    kwargs: dict[str, Any] = {
        "batch_size": None,
        "num_workers": eff_workers,
        "pin_memory": bool(pin_memory),
    }
    if eff_workers > 0:
        kwargs["prefetch_factor"] = max(1, int(prefetch_factor))
        if "forkserver" in mp.get_all_start_methods():
            kwargs["multiprocessing_context"] = "forkserver"
    return DataLoader(ds, **kwargs)
