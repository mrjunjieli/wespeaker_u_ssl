"""W2V-BERT 2.0 50 Hz temporal geometry, span rasterization, and chunking utilities.

Explicitly separates:
  - Canonical 50 Hz cell hop: ``320`` samples (20.0 ms)
  - Effective stacked fbank receptive field: ``560`` samples (35.0 ms)
  - Effective receptive-field center offset: ``280.0`` samples (17.5 ms)
  - Frame count formula: ``T = ((n - 400) // 320) + 1`` for ``n >= 560``
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from u_ssl_antispoof.frontends.seamless_fbank import (
    CENTER_OFFSET_SAMPLES,
    FRAME_HOP_SAMPLES,
    MIN_SAMPLES,
    RECEPTIVE_FIELD_SAMPLES,
    SAMPLE_RATE,
    w2vbert_output_frames,
    w2vbert_valid_frames,
)


@dataclass(frozen=True)
class W2VBertFrameGrid:
    """Canonical 50 Hz W2V-BERT 2.0 frame grid with separate RF (35 ms) and center (17.5 ms) metadata."""

    sample_rate: int = SAMPLE_RATE
    hop_samples: int = FRAME_HOP_SAMPLES            # 320 samples (20.0 ms)
    receptive_field_samples: int = RECEPTIVE_FIELD_SAMPLES  # 560 samples (35.0 ms)
    center_offset_samples: float = CENTER_OFFSET_SAMPLES    # 280.0 samples (17.5 ms)
    origin_samples: int = 0
    min_samples: int = MIN_SAMPLES                  # 560 samples

    def num_frames(self, num_samples: int) -> int:
        return w2vbert_output_frames(num_samples)

    def num_valid_frames(self, num_samples: int) -> int:
        return w2vbert_valid_frames(num_samples)

    def rasterize_spans(
        self,
        num_samples: int,
        spans_s: Sequence[tuple[float, float]] | None,
        *,
        crop_start_smp: int = 0,
        default_label: float = 0.0,
    ) -> tuple[np.ndarray, float]:
        """Rasterize second-domain spoof spans onto the crop's W2V-BERT 50 Hz frame grid.

        Returns ``(frame_targets [T], crop_label)`` where:
          - If ``spans_s is None`` (unannotated full-clip row): all frames get ``default_label``.
          - If ``spans_s == []`` (explicit bonafide): all frames get ``0.0``, ``crop_label = 0.0``.
          - Otherwise: frame ``i`` covering canonical cell ``[crop_start + i*320, crop_start + (i+1)*320)``
            is marked ``1.0`` iff it has positive overlap with any spoof span.
            ``crop_label = 1.0`` iff any valid frame is ``1.0``, else ``0.0``.
        """
        n_smp = max(int(num_samples), self.min_samples)
        n_frames = self.num_frames(n_smp)
        n_valid = self.num_valid_frames(n_smp)
        targets = np.zeros((n_frames,), dtype=np.float32)

        if spans_s is None:
            if float(default_label) > 0.5:
                targets[:n_valid] = 1.0
                return targets, 1.0
            return targets, 0.0

        if not spans_s:
            return targets, 0.0

        crop_end_smp = int(crop_start_smp) + int(num_samples)
        idx = np.arange(n_valid, dtype=np.int64)
        f_start = int(crop_start_smp) + idx * self.hop_samples
        f_end = np.minimum(f_start + self.hop_samples, crop_end_smp)

        hit = np.zeros((n_valid,), dtype=np.bool_)
        for a_s, b_s in spans_s:
            s_a = int(round(float(a_s) * self.sample_rate))
            s_b = int(round(float(b_s) * self.sample_rate))
            if s_b <= crop_start_smp or s_a >= crop_end_smp:
                continue
            hit |= np.minimum(f_end, s_b) > np.maximum(f_start, s_a)

        targets[:n_valid] = hit.astype(np.float32)
        crop_label = 1.0 if bool(hit.any()) else 0.0
        return targets, crop_label


def compute_chunk_bounds(
    num_samples: int,
    *,
    chunk_samples: int = 64000,
    hop_samples: int = 32000,
    min_samples: int = MIN_SAMPLES,
) -> list[tuple[int, int]]:
    """Compute overlapping ``(start_smp, end_smp)`` chunks covering ``[0, num_samples)``.

    Short utterances (``<= chunk_samples``) produce a single chunk ``[(0, num_samples)]``.
    """
    n = int(num_samples)
    if n <= chunk_samples:
        return [(0, n)]
    if hop_samples <= 0 or hop_samples > chunk_samples:
        raise ValueError(f"Invalid chunk/hop: chunk={chunk_samples}, hop={hop_samples}")

    bounds: list[tuple[int, int]] = []
    start = 0
    while start < n:
        end = min(start + chunk_samples, n)
        if end - start < min_samples and bounds:
            # Extend backward to ensure tail chunk has >= min_samples (or full chunk_samples).
            start = max(0, n - chunk_samples)
            end = n
            if bounds[-1] != (start, end):
                bounds.append((start, end))
            break
        bounds.append((start, end))
        if end >= n:
            break
        start += hop_samples
    return bounds
