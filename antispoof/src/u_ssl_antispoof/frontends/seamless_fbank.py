"""Pure-GPU SeamlessM4T log-mel filterbank, masked ddof=1 CMVN, and 2x frame stacking.

Exact GPU port of HuggingFace ``SeamlessM4TFeatureExtractor`` (used by ``facebook/w2v-bert-2.0``):
  - Kaldi scaling ``waveform * 32768.0`` (2**15)
  - 25 ms (400-sample) analysis frame, 10 ms (160-sample) hop, 512-point FFT, ``center=False``
  - Per-frame DC offset removal BEFORE pre-emphasis (``0.97``, first sample scaled by ``0.03``)
  - Symmetric Povey window (``hann(400, sym=True) ** 0.85``)
  - 80 Kaldi mel bins in [20 Hz, 8000 Hz], floor ``1.192092955078125e-07``, natural log
  - Masked per-utterance, per-mel-bin CMVN with ``ddof=1`` over valid fbank frames
  - Right padding with ``padding_value=1.0`` to an even frame count (``pad_to_multiple_of=2``)
  - 2x frame stacking ``(B, T_even // 2, 160)`` with ``attention_mask = fbank_mask[:, 1::2]``

Temporal geometry (16 kHz):
  - ``MIN_SAMPLES = 560`` (35.0 ms -> 2 fbank frames -> 1 stacked frame, required for ``ddof=1``)
  - Stacked tensor frame count: ``T = ((n - 400) // 320) + 1`` for ``n >= 560``
  - Canonical 50 Hz frame hop: ``320`` samples (20.0 ms)
  - Effective receptive field per stacked frame: ``560`` samples (35.0 ms)
  - Effective receptive-field center offset: ``280.0`` samples (17.5 ms)
  - Zero silent truncation (no ``max_input_samples=160000`` clamp).
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SAMPLE_RATE: int = 16000
FBANK_FRAME_LENGTH: int = 400
FBANK_HOP_LENGTH: int = 160
FBANK_FFT_LENGTH: int = 512
NUM_MEL_BINS: int = 80
STRIDE: int = 2
MIN_SAMPLES: int = FBANK_FRAME_LENGTH + FBANK_HOP_LENGTH  # 560 samples -> 2 fbank frames -> 1 stacked frame

# Separate stacked 50 Hz temporal geometry metadata (hop != RF != center).
FRAME_HOP_SAMPLES: int = FBANK_HOP_LENGTH * STRIDE  # 320 samples (20.0 ms)
RECEPTIVE_FIELD_SAMPLES: int = FBANK_FRAME_LENGTH + (STRIDE - 1) * FBANK_HOP_LENGTH  # 560 samples (35.0 ms)
CENTER_OFFSET_SAMPLES: float = 0.5 * float(RECEPTIVE_FIELD_SAMPLES)  # 280.0 samples (17.5 ms)

MEL_FLOOR: float = 1.192092955078125e-07
PREEMPHASIS: float = 0.97
CMVN_EPS: float = 1e-7
PADDING_VALUE: float = 1.0


def _hz_to_kaldi_mel(freq: np.ndarray | float) -> np.ndarray:
    return 1127.0 * np.log(1.0 + np.asarray(freq, dtype=np.float64) / 700.0)


def _kaldi_mel_to_hz(mel: np.ndarray | float) -> np.ndarray:
    return 700.0 * (np.exp(np.asarray(mel, dtype=np.float64) / 1127.0) - 1.0)


def build_seamless_mel_filters(
    *,
    num_frequency_bins: int = FBANK_FFT_LENGTH // 2 + 1,
    num_mel_filters: int = NUM_MEL_BINS,
    min_frequency: float = 20.0,
    max_frequency: float = SAMPLE_RATE // 2,
    sampling_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Build exact Kaldi triangular mel filterbank matching HF ``mel_filter_bank(..., mel_scale='kaldi')``."""
    mel_min = float(_hz_to_kaldi_mel(min_frequency))
    mel_max = float(_hz_to_kaldi_mel(max_frequency))
    mel_freqs = np.linspace(mel_min, mel_max, num_mel_filters + 2, dtype=np.float64)

    fft_freqs = np.linspace(0.0, float(sampling_rate) * 0.5, num_frequency_bins, dtype=np.float64)
    fft_mels = _hz_to_kaldi_mel(fft_freqs)

    # Triangularize in mel space (matching HF triangularize_in_mel_space=True, norm=None).
    f_diff = np.diff(mel_freqs)
    slopes = np.expand_dims(mel_freqs, 0) - np.expand_dims(fft_mels, 1)  # (F, M + 2)
    down_slopes = (-1.0 * slopes[:, :-2]) / f_diff[:-1]
    up_slopes = slopes[:, 2:] / f_diff[1:]
    fb = np.maximum(0.0, np.minimum(down_slopes, up_slopes))
    return fb.astype(np.float64)


def build_povey_window(frame_length: int = FBANK_FRAME_LENGTH) -> np.ndarray:
    """Symmetric Povey window matching HF ``window_function(400, 'povey', periodic=False)``."""
    n = np.arange(frame_length, dtype=np.float64)
    hann = 0.5 - 0.5 * np.cos(2.0 * math.pi * n / float(frame_length - 1))
    return np.power(hann, 0.85).astype(np.float64)


def w2vbert_fbank_frames(num_samples: int) -> int:
    """Exact 10 ms fbank frame count before 2x stacking (for ``num_samples >= 400``)."""
    n = int(num_samples)
    if n < FBANK_FRAME_LENGTH:
        return 0
    return ((n - FBANK_FRAME_LENGTH) // FBANK_HOP_LENGTH) + 1


def w2vbert_output_frames(num_samples: int) -> int:
    """Exact stacked 50 Hz tensor frame count ``T = ((n - 400) // 320) + 1`` for ``n >= 560``."""
    n = max(int(num_samples), MIN_SAMPLES)
    return ((n - FBANK_FRAME_LENGTH) // FRAME_HOP_SAMPLES) + 1


def w2vbert_valid_frames(num_samples: int) -> int:
    """Exact number of unmasked stacked frames (``attention_mask.sum()``) matching HF SeamlessM4T."""
    n = max(int(num_samples), MIN_SAMPLES)
    return w2vbert_fbank_frames(n) // STRIDE


class SeamlessM4TGpuFbank(nn.Module):
    """Pure-GPU SeamlessM4T feature extractor matching HuggingFace to <= 1.9e-5."""

    def __init__(
        self,
        *,
        sample_rate: int = SAMPLE_RATE,
        num_mel_bins: int = NUM_MEL_BINS,
        frame_length: int = FBANK_FRAME_LENGTH,
        hop_length: int = FBANK_HOP_LENGTH,
        fft_length: int = FBANK_FFT_LENGTH,
        stride: int = STRIDE,
        padding_value: float = PADDING_VALUE,
        preemphasis: float = PREEMPHASIS,
        mel_floor: float = MEL_FLOOR,
        cmvn_eps: float = CMVN_EPS,
        do_normalize_per_mel_bins: bool = True,
    ) -> None:
        super().__init__()
        if sample_rate != SAMPLE_RATE:
            raise ValueError(f"SeamlessM4TGpuFbank expects sample_rate={SAMPLE_RATE}, got {sample_rate}")
        if stride != 2:
            raise ValueError(f"SeamlessM4TGpuFbank expects stride=2, got {stride}")
        self.sample_rate = int(sample_rate)
        self.num_mel_bins = int(num_mel_bins)
        self.frame_length = int(frame_length)
        self.hop_length = int(hop_length)
        self.fft_length = int(fft_length)
        self.stride = int(stride)
        self.padding_value = float(padding_value)
        self.preemphasis = float(preemphasis)
        self.mel_floor = float(mel_floor)
        self.cmvn_eps = float(cmvn_eps)
        self.do_normalize_per_mel_bins = bool(do_normalize_per_mel_bins)
        self.min_samples = self.frame_length + (self.stride - 1) * self.hop_length  # 560

        mel_filters = build_seamless_mel_filters(
            num_frequency_bins=self.fft_length // 2 + 1,
            num_mel_filters=self.num_mel_bins,
            min_frequency=20.0,
            max_frequency=self.sample_rate // 2,
            sampling_rate=self.sample_rate,
        )
        window = build_povey_window(self.frame_length)
        self.register_buffer("mel_filters", torch.from_numpy(mel_filters), persistent=False)
        self.register_buffer("window", torch.from_numpy(window), persistent=False)

    @property
    def output_dim(self) -> int:
        return self.num_mel_bins * self.stride

    def forward(
        self,
        wavs: torch.Tensor,
        wav_lens: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute stacked SeamlessM4T features and attention mask entirely on GPU.

        Args:
            wavs: Tensor ``[B, L]`` (or ``[L]``) at 16 kHz — either ``torch.int16`` on exact
                Kaldi 16-bit scale or floating-point normalized in ``[-1, 1]``.
            wav_lens: Optional LongTensor ``[B]`` with valid sample counts per utterance.
                If omitted, assumes all utterances have length ``L``.

        Returns:
            ``(input_features, attention_mask)`` where:
              - ``input_features``: FloatTensor ``[B, T, 160]`` with ``T = ((max_L - 400) // 320) + 1``
              - ``attention_mask``: LongTensor ``[B, T]`` with ``1`` for valid frames and ``0`` for pad.
        """
        if wavs.ndim == 1:
            wavs = wavs.unsqueeze(0)
        if wavs.ndim != 2:
            raise ValueError(f"Expected 1D or 2D wavs tensor, got shape {tuple(wavs.shape)}")

        bsz, cur_len = wavs.shape
        device = wavs.device

        if wav_lens is None:
            wav_lens_t = torch.full((bsz,), cur_len, dtype=torch.long, device=device)
        else:
            wav_lens_t = wav_lens.to(device=device, dtype=torch.long).reshape(bsz)

        # Enforce min_samples >= 560 (zero-pad waveform if shorter so ddof=1 CMVN has >= 2 frames).
        if cur_len < self.min_samples:
            wavs = F.pad(wavs, (0, self.min_samples - cur_len), value=0)
            cur_len = self.min_samples
        eff_lens = wav_lens_t.clamp(min=self.min_samples, max=cur_len)

        # Run FFT & log-mel in float64 (matching HF spectrogram's internal float64 precision;
        # full-rate native FP64 on LUMI MI250X), then cast to float32 for masked ddof=1 CMVN.
        with torch.autocast(device_type=device.type, enabled=False):
            if wavs.dtype == torch.int16:
                x = wavs.to(dtype=torch.float64)  # int16 is already on exact Kaldi 16-bit scale
            else:
                x = wavs.to(dtype=torch.float64) * 32768.0  # Kaldi 16-bit scaling

            # Unfold into [B, T_fbank_max, 400] without centering (matches center=False).
            frames = x.unfold(dimension=1, size=self.frame_length, step=self.hop_length)
            # Remove DC offset per frame before preemphasis.
            frames = frames - frames.mean(dim=-1, keepdim=True)
            # Pre-emphasis: buffer[1:] -= preemph * buffer[:-1]; buffer[0] *= (1 - preemph)
            if self.preemphasis > 0.0:
                first = frames[..., :1] * (1.0 - self.preemphasis)
                rest = frames[..., 1:] - self.preemphasis * frames[..., :-1]
                frames = torch.cat([first, rest], dim=-1)
            # Symmetric Povey window.
            frames = frames * self.window

            # 512-point real FFT -> power spectrum [B, T_fbank_max, 257].
            spec = torch.fft.rfft(frames, n=self.fft_length, dim=-1)
            power = spec.real.square() + spec.imag.square()

            # Mel projection + floor + natural log -> [B, T_fbank_max, 80] cast to float32 (matching HF).
            mel = torch.matmul(power, self.mel_filters)
            mel = torch.log(mel.clamp_min(self.mel_floor)).to(dtype=torch.float32)

            t_fbank_max = int(mel.shape[1])
            fbank_lens = ((eff_lens - self.frame_length) // self.hop_length) + 1  # [B], >= 2
            t_idx = torch.arange(t_fbank_max, device=device, dtype=torch.long).unsqueeze(0)
            fbank_mask = t_idx < fbank_lens.unsqueeze(1)  # [B, T_fbank_max]

            if self.do_normalize_per_mel_bins:
                m_f = fbank_mask.unsqueeze(-1).float()
                count = fbank_lens.float().view(bsz, 1, 1)  # >= 2.0
                mean = (mel * m_f).sum(dim=1, keepdim=True) / count
                diff = (mel - mean) * m_f
                var = diff.square().sum(dim=1, keepdim=True) / (count - 1.0)  # ddof=1
                mel = (mel - mean) / torch.sqrt(var + self.cmvn_eps)

            # Pad to even number of fbank frames with padding_value=1.0 (matches HF pad_to_multiple_of=2).
            if (t_fbank_max % self.stride) != 0:
                pad_extra = self.stride - (t_fbank_max % self.stride)
                mel = F.pad(mel, (0, 0, 0, pad_extra), value=self.padding_value)
                fbank_mask = F.pad(fbank_mask, (0, pad_extra), value=False)
                t_even = t_fbank_max + pad_extra
            else:
                t_even = t_fbank_max

            # Fill all padded positions (right padding for shorter utterances + odd-frame pad) with padding_value=1.0.
            mel = torch.where(fbank_mask.unsqueeze(-1), mel, torch.full_like(mel, self.padding_value))

            # Stack stride=2 adjacent fbank frames: [B, T_even // 2, 160].
            t_stacked = t_even // self.stride
            input_features = mel.reshape(bsz, t_stacked, self.num_mel_bins * self.stride)

            # Exact HF attention_mask = fbank_mask[:, indices % 2 == 1].
            attention_mask = fbank_mask[:, 1::self.stride].to(dtype=torch.long)

        return input_features, attention_mask
