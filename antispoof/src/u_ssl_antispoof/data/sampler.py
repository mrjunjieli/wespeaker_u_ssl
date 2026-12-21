"""Balanced, corpus-temperature-weighted, length-bucketed quota batch sampler."""
from __future__ import annotations

from collections.abc import Iterator

import numpy as np
from torch.utils.data import Sampler

from u_ssl_antispoof.data.columnar_index import ColumnarTriadIndex


def _mix_u64(*parts: int) -> int:
    """Deterministic 64-bit SplitMix hash for per-stratum cycle seeding."""
    mask = (1 << 64) - 1
    x = 0xD1B54A32D192ED03
    for p in parts:
        x = ((x ^ (int(p) & mask)) * 0x9E3779B97F4A7C15) & mask
        x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & mask
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & mask
    return int((x ^ (x >> 31)) & mask)


def _allocate_largest_remainder(probs: np.ndarray, total: int) -> np.ndarray:
    """Allocate integer quotas summing strictly to ``total`` via largest-remainder rounding."""
    if probs.size == 0 or total <= 0:
        return np.zeros((probs.size,), dtype=np.int64)
    raw = probs.astype(np.float64) * float(total)
    base = np.floor(raw).astype(np.int64)
    rem = int(total - int(base.sum()))
    if rem > 0:
        frac = raw - base.astype(np.float64)
        # Stable tie-break by descending fractional part, then descending probability.
        order = np.lexsort((-probs, -frac))
        base[order[:rem]] += 1
    elif rem < 0:
        # Guard against floating-point overshoot.
        order = np.argsort(base)[::-1]
        for idx in order[: -rem]:
            if base[idx] > 0:
                base[idx] -= 1
    return base


class BalancedBucketBatchSampler(Sampler[list[int]]):
    """Deterministic per-epoch balanced + corpus-temperature + length-bucketed batch sampler.

    Balances:
      1. Bonafide vs. spoof class ratio (target ``bonafide_ratio``, default 0.35),
      2. Corpus sampling temperature (``count ** (1 / corpus_temp)``, preventing dominant corpora
         like SpoofCeleb from starving ASVspoof19/PartialSpoof/HAD/LAV-DF),
      3. Optional localization task boost (``region_boost`` when ``enable_region=True``),
      4. Stratified without-replacement cycling across epochs (``replacement=False``, default):
         each homogeneous ``(corpus, is_spoof, is_region)`` stratum advances deterministically
         through shuffled full-pass cycles ``[epoch * q_g, (epoch + 1) * q_g)``, eliminating
         within- and cross-epoch Poisson collisions while remaining 100% stateless/resume-safe,
      5. Length bucketing within megabatches (sorting by ``pcm_num_samples`` before batching,
         then shuffling batches) to minimize padding waste in variable-length W2V-BERT batches.
    """

    def __init__(
        self,
        index: ColumnarTriadIndex,
        *,
        batch_size: int,
        steps_per_epoch: int = 0,
        bonafide_ratio: float = 0.35,
        corpus_temp: float = 2.0,
        region_boost: float = 1.0,
        bucket_megabatch_mult: int = 32,
        seed: int = 42,
        drop_last: bool = True,
        replacement: bool = False,
    ) -> None:
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        self.index = index
        self.batch_size = int(batch_size)
        self.bonafide_ratio = float(bonafide_ratio)
        self.corpus_temp = max(0.1, float(corpus_temp))
        self.region_boost = max(1.0, float(region_boost))
        self.bucket_megabatch_mult = max(1, int(bucket_megabatch_mult))
        self.seed = int(seed)
        self.drop_last = bool(drop_last)
        self.replacement = bool(replacement)
        self.epoch = 0

        n_local = len(index)
        if steps_per_epoch > 0:
            self.num_batches = int(steps_per_epoch)
        else:
            self.num_batches = (
                n_local // self.batch_size if self.drop_last else (n_local + self.batch_size - 1) // self.batch_size
            )
        self.num_batches = max(1, self.num_batches)

        # Precompute sampling probabilities per local row once.
        self._probs = self._compute_weights()
        self._lengths = index.pcm_num_samples.astype(np.int64, copy=False)
        self._strata_keys: list[int] = []
        self._strata_members: list[np.ndarray] = []
        self._strata_quotas: np.ndarray = np.empty((0,), dtype=np.int64)
        if not self.replacement and n_local > 0:
            self._build_strata()

    def _compute_weights(self) -> np.ndarray:
        n = len(self.index)
        if n == 0:
            return np.empty((0,), dtype=np.float64)

        # 1. Corpus temperature weight: P(corpus c) ~ count_c ** (1 / T)
        n_corp = max(1, len(self.index.corpus_vocab))
        corp_counts = np.bincount(self.index.corpus_id, minlength=n_corp).astype(np.float64)
        corp_weights = np.zeros_like(corp_counts)
        nz = corp_counts > 0
        corp_weights[nz] = np.power(corp_counts[nz], 1.0 / self.corpus_temp) / corp_counts[nz]
        w = corp_weights[self.index.corpus_id]

        # 2. Optional localization boost for Triad mode.
        if self.region_boost > 1.0:
            w = np.where(self.index.region_mask, w * self.region_boost, w)

        # 3. Class quota normalization (bonafide vs spoof).
        is_bona = self.index.label <= 0.5
        is_spoof = ~is_bona
        sum_bona = float(w[is_bona].sum())
        sum_spoof = float(w[is_spoof].sum())
        if sum_bona > 0.0 and sum_spoof > 0.0 and 0.0 < self.bonafide_ratio < 1.0:
            w = np.where(
                is_bona,
                w * (self.bonafide_ratio / sum_bona),
                w * ((1.0 - self.bonafide_ratio) / sum_spoof),
            )

        total = float(w.sum())
        if total <= 0.0 or not np.isfinite(total):
            return np.full((n,), 1.0 / float(n), dtype=np.float64)
        return w / total

    def _build_strata(self) -> None:
        """Partition local rows into exact equal-weight ``(corpus, is_spoof, is_region)`` strata."""
        is_spoof = (self.index.label > 0.5).astype(np.int64)
        is_reg = self.index.region_mask.astype(np.int64) if self.region_boost > 1.0 else np.zeros_like(is_spoof)
        # Unique integer stratum key per row.
        keys = self.index.corpus_id.astype(np.int64) * 4 + is_spoof * 2 + is_reg
        order = np.argsort(keys, kind="mergesort")
        sorted_keys = keys[order]
        uniq_keys, split_pos = np.unique(sorted_keys, return_index=True)
        groups = np.split(order, split_pos[1:])

        strata_keys: list[int] = []
        strata_members: list[np.ndarray] = []
        strata_probs: list[float] = []
        for k, members in zip(uniq_keys.tolist(), groups, strict=True):
            if members.size == 0:
                continue
            p_g = float(self._probs[members].sum())
            if p_g <= 0.0:
                continue
            strata_keys.append(int(k))
            strata_members.append(np.ascontiguousarray(members, dtype=np.int64))
            strata_probs.append(p_g)

        p_arr = np.asarray(strata_probs, dtype=np.float64)
        p_arr = p_arr / float(p_arr.sum())
        total_draws = self.num_batches * self.batch_size
        self._strata_keys = strata_keys
        self._strata_members = strata_members
        self._strata_quotas = _allocate_largest_remainder(p_arr, total_draws)

    def _draw_stratified_without_replacement(self, rng: np.random.Generator) -> np.ndarray:
        """Draw ``total_draws`` indices advancing each stratum's deterministic cycle cursor."""
        total_draws = self.num_batches * self.batch_size
        drawn = np.empty((total_draws,), dtype=np.int64)
        write_pos = 0
        for g_key, members, quota in zip(
            self._strata_keys, self._strata_members, self._strata_quotas.tolist(), strict=True
        ):
            q = int(quota)
            if q <= 0:
                continue
            m = int(members.size)
            start_cursor = self.epoch * q
            end_cursor = start_cursor + q
            c_first = start_cursor // m
            c_last = (end_cursor - 1) // m
            for cycle in range(c_first, c_last + 1):
                c_rng = np.random.default_rng(_mix_u64(self.seed, self.index.rank, g_key, cycle))
                perm = c_rng.permutation(m)
                lo = max(start_cursor, cycle * m) - cycle * m
                hi = min(end_cursor, (cycle + 1) * m) - cycle * m
                take = hi - lo
                drawn[write_pos : write_pos + take] = members[perm[lo:hi]]
                write_pos += take
        assert write_pos == total_draws
        # Mix all strata uniformly before megabatch length-bucketing.
        rng.shuffle(drawn)
        return drawn

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.num_batches

    def __iter__(self) -> Iterator[list[int]]:
        n_local = len(self.index)
        total_draws = self.num_batches * self.batch_size
        rng = np.random.default_rng(self.seed + 100003 * self.epoch + 997 * self.index.rank)
        if self.replacement or not self._strata_members:
            drawn = rng.choice(n_local, size=total_draws, replace=True, p=self._probs)
        else:
            drawn = self._draw_stratified_without_replacement(rng)

        mega_size = self.batch_size * self.bucket_megabatch_mult
        batches: list[list[int]] = []
        for start in range(0, total_draws, mega_size):
            chunk = drawn[start : start + mega_size]
            # Sort within megabatch by sample length (with tiny random jitter for tie diversity).
            lens = self._lengths[chunk].astype(np.float64) + rng.uniform(0.0, 320.0, size=chunk.size)
            ordered = chunk[np.argsort(lens, kind="mergesort")]
            for b0 in range(0, ordered.size, self.batch_size):
                b = ordered[b0 : b0 + self.batch_size]
                if b.size == self.batch_size or not self.drop_last:
                    batches.append(b.tolist())

        # Shuffle batch order across the epoch so short/long batches interleave evenly.
        order = rng.permutation(len(batches))
        for idx in order.tolist():
            yield batches[idx]
