"""Waveform and GPU-batch augmentations: RawBoost, NVMe MUSAN/RIR LMDB, and GPU Batch Splice.

All components are standalone (zero ``spoofllm`` / ``torchaudio.io.AudioEffector`` imports):
  - ``rawboost_augment``: NumPy/SciPy RawBoost (Algo 1, 2, 3, 1+2) preserving length & finiteness.
  - ``MusanRirAugmenter``: fork-safe reader for NVMe MUSAN (``musan_chunk4s/lmdb``) and RIR
    (``rirs/lmdb``) LMDBs using fast RIFF PCM16 decode with ``soundfile`` fallback.
  - ``apply_gpu_batch_splice``: deterministic, zero-sync GPU partial-spoof & bonafide-control
    splicing aligned to the exact W2V-BERT 50 Hz frame grid (``T = ((n - 400) // 320) + 1``).
"""
from __future__ import annotations

import io
import math
import os
from pathlib import Path
import pickle
from typing import Any

import lmdb
import numpy as np
from scipy import signal
import soundfile as sf
import torch

from u_ssl_antispoof.data.pcm_store import parse_wav_pcm16_16k_mono, pcm16_bytes_to_float32
from u_ssl_antispoof.frontends.seamless_fbank import (
    FBANK_FRAME_LENGTH,
    FBANK_HOP_LENGTH,
    FRAME_HOP_SAMPLES,
    MIN_SAMPLES,
    SAMPLE_RATE,
)

DEFAULT_MUSAN_LMDB = Path(os.environ.get("U_SSL_AUG_ROOT", "/path/to/aug_lmdb")) / "musan_chunk4s/lmdb"
DEFAULT_RIR_LMDB = Path(os.environ.get("U_SSL_AUG_ROOT", "/path/to/aug_lmdb")) / "rirs/lmdb"

_EPS = 1e-12


# ---------------------------------------------------------------------------
# 1. RawBoost (NumPy / SciPy)
# ---------------------------------------------------------------------------

def _as_rng(rng: np.random.Generator | int | None) -> np.random.Generator:
    return rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)


def _rms(x: np.ndarray) -> float:
    arr = np.asarray(x, dtype=np.float64)
    return float(np.sqrt(np.mean(arr * arr) + _EPS))


def _finish_wav(y: np.ndarray) -> np.ndarray:
    y = np.nan_to_num(np.asarray(y, dtype=np.float32), copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak > 1.0:
        y = y / peak * 0.99
    return np.asarray(y, dtype=np.float32)


def rawboost_algo1(wav: np.ndarray, *, sample_rate: int = SAMPLE_RATE, rng: np.random.Generator) -> np.ndarray:
    x = np.asarray(wav, dtype=np.float32).reshape(-1)
    if x.size == 0:
        return x
    taps = int(rng.integers(31, 130)) | 1
    coeff = np.zeros((taps,), dtype=np.float64)
    nyq = float(sample_rate) * 0.5
    for _ in range(int(rng.integers(2, 6))):
        low = float(rng.uniform(40.0, max(80.0, nyq * 0.75)))
        width = float(rng.uniform(120.0, max(121.0, nyq * 0.35)))
        high = min(nyq * 0.98, low + width)
        if high <= low + 20.0:
            continue
        band = signal.firwin(taps, [low, high], pass_zero=False, fs=sample_rate, window="hann")
        coeff += float(10.0 ** (rng.uniform(-12.0, 12.0) / 20.0)) * band
    coeff[taps // 2] += float(rng.uniform(0.35, 1.0))
    coeff /= max(float(np.sum(np.abs(coeff))), _EPS)

    y = signal.lfilter(coeff.astype(np.float32), np.array([1.0], dtype=np.float32), x).astype(np.float32)
    z = float(rng.uniform(0.6, 1.4)) * y
    a2 = float(rng.uniform(-0.18, 0.18))
    a3 = float(rng.uniform(-0.08, 0.25))
    distorted = z + a2 * z * np.abs(z) + a3 * np.power(z, 3)
    mix = float(rng.uniform(0.65, 1.0))
    return _finish_wav(mix * distorted + (1.0 - mix) * x)


def rawboost_algo2(wav: np.ndarray, *, rng: np.random.Generator) -> np.ndarray:
    x = np.asarray(wav, dtype=np.float32).reshape(-1)
    n = int(x.size)
    if n == 0:
        return x
    density = float(rng.uniform(4.0e-4, 4.0e-3))
    keep = rng.random(n) < density
    if not bool(keep.any()):
        keep[int(rng.integers(0, n))] = True
    ref = max(_rms(x), 1e-4)
    env = np.maximum(np.abs(x), 0.1 * ref)
    impulses = np.zeros((n,), dtype=np.float32)
    impulses[keep] = (
        rng.standard_normal(int(np.sum(keep))).astype(np.float32)
        * env[keep]
        * float(rng.uniform(0.25, 1.1))
    )
    decay_len = int(rng.integers(4, 65))
    tau = float(rng.uniform(2.0, 18.0))
    decay = np.exp(-np.arange(decay_len, dtype=np.float32) / tau)
    noise = signal.lfilter(decay, np.array([1.0], dtype=np.float32), impulses).astype(np.float32)
    return _finish_wav(x + noise)


def rawboost_algo3(wav: np.ndarray, *, sample_rate: int = SAMPLE_RATE, rng: np.random.Generator) -> np.ndarray:
    x = np.asarray(wav, dtype=np.float32).reshape(-1)
    n = int(x.size)
    if n == 0:
        return x
    white = rng.standard_normal(n).astype(np.float32)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n, d=1.0 / float(sample_rate))
    color = float(rng.uniform(-1.8, 1.8))
    weights = np.ones_like(freqs, dtype=np.float64)
    if freqs.size > 1:
        norm_f = np.maximum(freqs[1:] / max(freqs[-1], _EPS), 1e-4)
        weights[1:] = np.clip(np.power(norm_f, color * 0.5), 0.05, 20.0)
    noise = np.fft.irfft(spec * weights, n=n).astype(np.float32)
    target_rms = max(_rms(x), 1e-4) / float(10.0 ** (rng.uniform(10.0, 35.0) / 20.0))
    noise = noise / max(_rms(noise), _EPS) * target_rms
    return _finish_wav(x + noise)


def rawboost_augment(
    wav: np.ndarray,
    *,
    prob: float = 0.5,
    algo: str = "random",
    sample_rate: int = SAMPLE_RATE,
    rng: np.random.Generator | int | None = None,
) -> np.ndarray:
    x = np.asarray(wav, dtype=np.float32).reshape(-1)
    if float(prob) <= 0.0 or x.size == 0:
        return x
    gen = _as_rng(rng)
    if float(gen.random()) >= float(prob):
        return x
    mode = str(algo).lower()
    if mode in ("random", "algo5", "5"):
        mode = str(gen.choice(["1", "2", "3", "1+2"]))
    if mode == "1":
        return rawboost_algo1(x, sample_rate=sample_rate, rng=gen)
    if mode == "2":
        return rawboost_algo2(x, rng=gen)
    if mode == "3":
        return rawboost_algo3(x, sample_rate=sample_rate, rng=gen)
    if mode in ("1+2", "12"):
        return rawboost_algo2(rawboost_algo1(x, sample_rate=sample_rate, rng=gen), rng=gen)
    raise ValueError(f"Unsupported RawBoost algo={algo!r}")


# ---------------------------------------------------------------------------
# 2. Fork-Safe NVMe MUSAN + RIR LMDB Augmenter
# ---------------------------------------------------------------------------

def _decode_lmdb_wav(payload: bytes) -> np.ndarray:
    parsed = parse_wav_pcm16_16k_mono(payload)
    if parsed is not None:
        off, n_smp = parsed
        return pcm16_bytes_to_float32(memoryview(payload)[off : off + n_smp * 2])
    wav, _sr = sf.read(io.BytesIO(payload), dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav[:, 0]
    return np.asarray(wav, dtype=np.float32).reshape(-1)


class _LmdbWavBank:
    """Lazy, fork-safe read-only LMDB WAV bank for MUSAN / RIR."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._env: lmdb.Environment | None = None
        self._keys: list[bytes] | None = None
        self._pid: int | None = None

    def _ensure_open(self) -> tuple[lmdb.Environment, list[bytes]]:
        pid = os.getpid()
        if self._pid == pid and self._env is not None and self._keys is not None:
            return self._env, self._keys
        self.close()
        env = lmdb.open(
            str(self.path),
            readonly=True,
            lock=False,
            readahead=False,
            meminit=False,
        )
        with env.begin(write=False) as txn:
            raw_keys = txn.get(b"__keys__")
            if raw_keys is not None:
                loaded = pickle.loads(raw_keys)
                keys = [k.encode("utf-8") if isinstance(k, str) else bytes(k) for k in loaded]
            else:
                keys = [bytes(k) for k, _ in txn.cursor() if k != b"__keys__"]
        self._env = env
        self._keys = keys
        self._pid = pid
        return env, keys

    def sample(self, rng: np.random.Generator) -> np.ndarray:
        env, keys = self._ensure_open()
        if not keys:
            return np.zeros((16000,), dtype=np.float32)
        key = keys[int(rng.integers(0, len(keys)))]
        with env.begin(write=False) as txn:
            payload = txn.get(key)
        if payload is None:
            return np.zeros((16000,), dtype=np.float32)
        return _decode_lmdb_wav(payload)

    def close(self) -> None:
        if self._env is not None:
            try:
                self._env.close()
            except Exception:
                pass
        self._env = None
        self._keys = None
        self._pid = None

    def __getstate__(self) -> dict[str, Any]:
        return {"path": self.path}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__init__(state["path"])


class MusanRirAugmenter:
    """Additive MUSAN noise + FFT RIR reverberation reading directly from NVMe LMDBs."""

    def __init__(
        self,
        *,
        musan_lmdb: str | Path | None = DEFAULT_MUSAN_LMDB,
        rir_lmdb: str | Path | None = DEFAULT_RIR_LMDB,
        noise_prob: float = 0.0,
        reverb_prob: float = 0.0,
        snr_db_range: tuple[float, float] = (5.0, 20.0),
    ) -> None:
        self.noise_prob = float(noise_prob)
        self.reverb_prob = float(reverb_prob)
        self.snr_lo = float(snr_db_range[0])
        self.snr_hi = float(snr_db_range[1])
        self._musan = (
            _LmdbWavBank(musan_lmdb)
            if musan_lmdb is not None and self.noise_prob > 0.0 and Path(musan_lmdb).exists()
            else None
        )
        self._rir = (
            _LmdbWavBank(rir_lmdb)
            if rir_lmdb is not None and self.reverb_prob > 0.0 and Path(rir_lmdb).exists()
            else None
        )

    def _add_noise(self, wav: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        assert self._musan is not None
        noise = self._musan.sample(rng)
        n = int(wav.size)
        if noise.size == 0 or n == 0:
            return wav
        if noise.size < n:
            reps = (n + noise.size - 1) // noise.size
            noise = np.tile(noise, reps)[:n]
        elif noise.size > n:
            start = int(rng.integers(0, noise.size - n + 1))
            noise = noise[start : start + n]
        sig_rms = max(_rms(wav), 1e-4)
        n_rms = max(_rms(noise), _EPS)
        snr_db = float(rng.uniform(self.snr_lo, self.snr_hi))
        scale = sig_rms / (n_rms * float(10.0 ** (snr_db / 20.0)))
        return _finish_wav(wav + noise * scale)

    def _add_reverb(self, wav: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        assert self._rir is not None
        rir = self._rir.sample(rng)
        if rir.size == 0 or wav.size == 0:
            return wav
        rir_norm = float(np.sqrt(np.sum(rir.astype(np.float64) ** 2) + _EPS))
        rir = (rir.astype(np.float64) / rir_norm).astype(np.float32)
        rev = signal.fftconvolve(wav, rir, mode="full")[: wav.size]
        # Preserve original RMS energy cleanly.
        orig_rms = max(_rms(wav), 1e-4)
        rev_rms = max(_rms(rev), _EPS)
        return _finish_wav(rev * (orig_rms / rev_rms))

    def __call__(self, wav: np.ndarray, rng: np.random.Generator | int | None = None) -> np.ndarray:
        x = np.asarray(wav, dtype=np.float32).reshape(-1)
        if x.size == 0 or (self._musan is None and self._rir is None):
            return x
        gen = _as_rng(rng)
        if self._rir is not None and float(gen.random()) < self.reverb_prob:
            x = self._add_reverb(x, gen)
        if self._musan is not None and float(gen.random()) < self.noise_prob:
            x = self._add_noise(x, gen)
        return x

    def close(self) -> None:
        if self._musan is not None:
            self._musan.close()
        if self._rir is not None:
            self._rir.close()


# ---------------------------------------------------------------------------
# 3. Deterministic Vectorized GPU Batch Splice (W2V-BERT 50 Hz Geometry)
# ---------------------------------------------------------------------------

def _mix_seed_u63(seed: int, rank: int, global_step: int) -> int:
    mask = (1 << 64) - 1
    x = (
        ((int(seed) & mask) * 0x9E3779B97F4A7C15)
        ^ ((int(rank) & mask) * 0xBF58476D1CE4E5B9)
        ^ ((int(global_step) & mask) * 0x94D049BB133111EB)
        ^ 0xD1B54A32D192ED03
    ) & mask
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & mask
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & mask
    x = (x ^ (x >> 31)) & mask
    return int(x & ((1 << 63) - 1))


@torch.no_grad()
def apply_gpu_batch_splice(
    batch: dict[str, Any],
    *,
    splice_prob: float,
    bona_splice_prob: float,
    seed: int,
    rank: int,
    global_step: int,
    sample_rate: int = SAMPLE_RATE,
    min_splice_s: float = 0.16,
    max_splice_s: float = 1.5,
    crossfade_ms_range: tuple[float, float] = (5.0, 15.0),
) -> dict[str, Any]:
    """Deterministic, zero-sync GPU partial-spoof & bonafide-control batch splicing.

    Aligned to the exact W2V-BERT 50 Hz frame grid (canonical 20 ms cell ``[t*320, (t+1)*320)``,
    valid frames ``((wav_len - 400) // 160 + 1) // 2``).
    """
    sp_p = float(splice_prob)
    bsp_p = float(bona_splice_prob)
    if sp_p <= 0.0 and bsp_p <= 0.0:
        return batch
    if sp_p + bsp_p > 1.0 + 1e-9:
        raise ValueError(f"splice_prob ({sp_p}) + bona_splice_prob ({bsp_p}) must be <= 1.0")

    wav: torch.Tensor = batch["wav"]
    bsz, max_len = int(wav.shape[0]), int(wav.shape[1])
    if bsz < 2 or max_len < max(640, MIN_SAMPLES):
        return batch

    device = wav.device
    wav_f32 = wav.float()
    wav_len = batch["wav_len"].to(device=device, dtype=torch.long)
    frame_targets = batch["frame_targets"].to(device=device, dtype=torch.float32)
    frame_mask = batch["frame_mask"].to(device=device, dtype=torch.bool)
    region_mask = batch["region_mask"].to(device=device, dtype=torch.bool)
    label = batch["label"].to(device=device, dtype=torch.float32)
    detect_mask = batch["detect_mask"].to(device=device, dtype=torch.bool)
    method_id = batch["method_id"].to(device=device, dtype=torch.long)
    method_mask = batch["method_mask"].to(device=device, dtype=torch.bool)
    is_full_spoof_donor = batch["is_full_spoof_donor"].to(device=device, dtype=torch.bool)

    gen = torch.Generator(device=device)
    gen.manual_seed(_mix_seed_u63(seed, rank, global_step))

    wav_finite = torch.isfinite(wav_f32).all(dim=1)
    len_ok = wav_len >= 640
    elig_recipient = (label <= 0.5) & detect_mask & len_ok & wav_finite
    no_bona_frames = ~(region_mask & ((frame_targets < 0.5) & frame_mask).any(dim=1))
    elig_spoof_donor = (
        (label > 0.5) & method_mask & is_full_spoof_donor & no_bona_frames & len_ok & wav_finite
    )
    elig_bona_donor = (label <= 0.5) & detect_mask & len_ok & wav_finite

    rand_spoof = torch.rand((bsz, bsz), device=device, dtype=torch.float32, generator=gen)
    spoof_donor_idx = torch.where(elig_spoof_donor.unsqueeze(0), rand_spoof, -1.0).argmax(dim=1)
    has_spoof_donor = elig_spoof_donor.any()

    rand_bona = torch.rand((bsz, bsz), device=device, dtype=torch.float32, generator=gen)
    not_self = ~torch.eye(bsz, dtype=torch.bool, device=device)
    valid_bona_pair = elig_bona_donor.unsqueeze(0) & not_self
    bona_donor_idx = torch.where(valid_bona_pair, rand_bona, -1.0).argmax(dim=1)
    has_bona_donor = valid_bona_pair.any(dim=1)

    u_mode = torch.rand((bsz,), device=device, dtype=torch.float32, generator=gen)
    do_partial = elig_recipient & has_spoof_donor & (u_mode < sp_p)
    do_bona = (
        elig_recipient & has_bona_donor & (~do_partial) & (u_mode >= sp_p) & (u_mode < sp_p + bsp_p)
    )
    donor_idx = torch.where(do_partial, spoof_donor_idx, bona_donor_idx)

    min_smp = max(1, int(round(min_splice_s * sample_rate)))
    max_smp = max(min_smp, int(round(max_splice_s * sample_rate)))
    host_len = wav_len.clamp(min=1, max=max_len)
    donor_len = host_len[donor_idx]

    host_cap = torch.where(
        host_len > min_smp, (host_len.float() * 0.85).round().long().clamp(min=1), host_len
    )
    upper = torch.minimum(torch.minimum(torch.full_like(host_len, max_smp), donor_len), host_cap).clamp(min=1)
    lower = torch.minimum(torch.full_like(host_len, min_smp), upper).clamp(min=1)
    u_len = torch.rand((bsz,), device=device, dtype=torch.float32, generator=gen)
    splice_len = torch.minimum(lower + (u_len * (upper - lower + 1).float()).long(), upper)

    slack = (host_len - splice_len).clamp(min=0)
    margin = torch.minimum(slack // 4, torch.full_like(slack, max(1, int(round(0.02 * sample_rate)))))
    lo_pos = torch.where((slack - margin) >= margin, margin, torch.zeros_like(margin))
    hi_pos = slack - lo_pos
    u_pos = torch.rand((bsz,), device=device, dtype=torch.float32, generator=gen)
    start_smp = torch.minimum(lo_pos + (u_pos * (hi_pos - lo_pos + 1).float()).long(), hi_pos)
    end_smp = start_smp + splice_len

    donor_slack = (donor_len - splice_len).clamp(min=0)
    u_dpos = torch.rand((bsz,), device=device, dtype=torch.float32, generator=gen)
    donor_start = torch.minimum((u_dpos * (donor_slack + 1).float()).long(), donor_slack)

    # Exact W2V-BERT 50 Hz valid frame rasterization.
    n_frames = int(frame_targets.shape[1])
    t_frame = torch.arange(n_frames, device=device, dtype=torch.long).unsqueeze(0)
    eff_len = wav_len.clamp(min=MIN_SAMPLES)
    n_valid = (((eff_len - FBANK_FRAME_LENGTH) // FBANK_HOP_LENGTH) + 1) // 2
    valid_frame = (t_frame < n_valid.unsqueeze(1)) & frame_mask
    f_start = t_frame * FRAME_HOP_SAMPLES
    f_end = torch.minimum(f_start + FRAME_HOP_SAMPLES, wav_len.unsqueeze(1))
    frame_overlap = (
        torch.minimum(f_end, end_smp.unsqueeze(1)) > torch.maximum(f_start, start_smp.unsqueeze(1))
    ) & valid_frame

    do_partial = do_partial & frame_overlap.any(dim=1)
    do_any = do_partial | do_bona

    u_cf = torch.rand((bsz,), device=device, dtype=torch.float32, generator=gen)
    cf_ms = float(crossfade_ms_range[0]) + u_cf * float(crossfade_ms_range[1] - crossfade_ms_range[0])
    fade_target = (cf_ms * (1e-3 * float(sample_rate))).round().long()
    max_fade = splice_len // 3
    fade_l = torch.where(start_smp > 0, torch.minimum(fade_target, max_fade), torch.zeros_like(fade_target))
    fade_r = torch.where(end_smp < host_len, torch.minimum(fade_target, max_fade), torch.zeros_like(fade_target))

    t_idx = torch.arange(max_len, device=device, dtype=torch.long).unsqueeze(0)
    start_col = start_smp.unsqueeze(1)
    end_col = end_smp.unsqueeze(1)
    in_splice = (t_idx >= start_col) & (t_idx < end_col)
    src_t = (t_idx - start_col + donor_start.unsqueeze(1)).clamp_(0, max_len - 1)
    donor_aligned = torch.gather(wav_f32[donor_idx], dim=1, index=src_t)

    # Loudness matching clamped to [0.25, 4.0] with peak guard at 0.99.
    seg_count = splice_len.float().clamp(min=1.0)
    donor_seg = torch.where(in_splice, donor_aligned, torch.zeros_like(donor_aligned))
    host_seg = torch.where(in_splice, wav_f32, torch.zeros_like(wav_f32))
    donor_rms = torch.sqrt(donor_seg.square().sum(dim=1) / seg_count)
    host_seg_rms = torch.sqrt(host_seg.square().sum(dim=1) / seg_count)
    host_full_rms = torch.sqrt(wav_f32.square().sum(dim=1) / host_len.float().clamp(min=1.0))
    target_rms = torch.where(host_seg_rms > 1e-6, host_seg_rms, host_full_rms)
    valid_rms = (donor_rms > 1e-6) & (target_rms > 1e-6)
    gain = torch.where(
        valid_rms, (target_rms / donor_rms.clamp(min=1e-6)).clamp(0.25, 4.0), torch.ones_like(donor_rms)
    )
    donor_scaled = donor_seg * gain.unsqueeze(1)
    seg_peak = donor_scaled.abs().amax(dim=1)
    peak_scale = torch.where(
        seg_peak > 0.99, 0.99 / seg_peak.clamp(min=1e-6), torch.ones_like(seg_peak)
    )
    donor_scaled = donor_scaled * peak_scale.unsqueeze(1)

    inv_fade_l = torch.where(fade_l > 0, 1.0 / fade_l.clamp(min=1).float(), torch.zeros_like(fade_l, dtype=torch.float32))
    inv_fade_r = torch.where(fade_r > 0, 1.0 / fade_r.clamp(min=1).float(), torch.zeros_like(fade_r, dtype=torch.float32))
    frac_l = torch.where(
        (fade_l > 0).unsqueeze(1),
        (((t_idx - start_col).float() + 0.5) * inv_fade_l.unsqueeze(1)).clamp(0.0, 1.0),
        in_splice.float(),
    )
    frac_r = torch.where(
        (fade_r > 0).unsqueeze(1),
        (((end_col - t_idx).float() - 0.5) * inv_fade_r.unsqueeze(1)).clamp(0.0, 1.0),
        in_splice.float(),
    )
    w_donor = torch.where(in_splice, 0.5 - 0.5 * torch.cos(math.pi * torch.minimum(frac_l, frac_r)), torch.zeros_like(frac_l))
    blended = torch.where(in_splice, ((1.0 - w_donor) * wav_f32 + w_donor * donor_scaled).clamp(-1.0, 1.0), wav_f32)

    out = dict(batch)
    out["wav"] = torch.where(do_any.unsqueeze(1), blended, wav_f32).to(dtype=wav.dtype)
    out["frame_targets"] = torch.where(
        do_partial.unsqueeze(1),
        frame_overlap.float(),
        torch.where(do_bona.unsqueeze(1), torch.zeros_like(frame_targets), frame_targets),
    )
    out["label"] = torch.where(
        do_partial, torch.ones_like(label), torch.where(do_bona, torch.zeros_like(label), label)
    )
    out["region_mask"] = region_mask | do_any
    out["is_full_spoof_donor"] = is_full_spoof_donor & (~do_any)
    out["method_id"] = torch.where(
        do_partial, method_id[donor_idx], torch.where(do_bona, torch.zeros_like(method_id), method_id)
    )
    out["method_mask"] = torch.where(
        do_partial, torch.ones_like(method_mask), torch.where(do_bona, torch.zeros_like(method_mask), method_mask)
    )
    return out
