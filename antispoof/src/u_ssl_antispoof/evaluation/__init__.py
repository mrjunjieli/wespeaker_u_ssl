"""Evaluation, calibration, chunked inference, and official metrics."""
from __future__ import annotations

from u_ssl_antispoof.evaluation.calibration import (
    ScoreCalibrator,
    cllr_from_loglr,
    fit_prior_weighted_calibrator,
)
from u_ssl_antispoof.evaluation.evaluator import evaluate_split, load_suite_toml, run_suite_evaluation
from u_ssl_antispoof.evaluation.inference import (
    UtteranceInferenceResult,
    fuse_gaussian_embeddings,
    infer_utterance_chunked,
)
from u_ssl_antispoof.evaluation.metrics import (
    closed_set_source_metrics,
    detection_metrics,
    eer,
    localization_50hz_metrics,
    min_dcf,
    official_asvspoof2021_metrics,
    open_set_source_metrics,
)

__all__ = [
    "ScoreCalibrator",
    "UtteranceInferenceResult",
    "closed_set_source_metrics",
    "cllr_from_loglr",
    "detection_metrics",
    "eer",
    "evaluate_split",
    "fit_prior_weighted_calibrator",
    "fuse_gaussian_embeddings",
    "infer_utterance_chunked",
    "load_suite_toml",
    "localization_50hz_metrics",
    "min_dcf",
    "official_asvspoof2021_metrics",
    "open_set_source_metrics",
    "run_suite_evaluation",
]
