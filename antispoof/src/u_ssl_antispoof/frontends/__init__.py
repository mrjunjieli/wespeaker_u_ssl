"""Frontend modules for u_ssl_antispoof."""
from __future__ import annotations

from u_ssl_antispoof.frontends.seamless_fbank import (
    CENTER_OFFSET_SAMPLES,
    FRAME_HOP_SAMPLES,
    MIN_SAMPLES,
    RECEPTIVE_FIELD_SAMPLES,
    SAMPLE_RATE,
    SeamlessM4TGpuFbank,
    w2vbert_output_frames,
    w2vbert_valid_frames,
)
from u_ssl_antispoof.frontends.w2vbert import W2VBertFrontend

__all__ = [
    "CENTER_OFFSET_SAMPLES",
    "FRAME_HOP_SAMPLES",
    "MIN_SAMPLES",
    "RECEPTIVE_FIELD_SAMPLES",
    "SAMPLE_RATE",
    "SeamlessM4TGpuFbank",
    "W2VBertFrontend",
    "w2vbert_output_frames",
    "w2vbert_valid_frames",
]
