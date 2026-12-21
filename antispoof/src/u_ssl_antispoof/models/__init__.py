"""Model components for u_ssl_antispoof."""
from __future__ import annotations

from u_ssl_antispoof.models.antispoof_model import USSLAntiSpoofModel, build_model_from_config
from u_ssl_antispoof.models.detection_heads import (
    BaseDetectionHead,
    LinearDetectionHead,
    MSEp2sgradHead,
    OCSoftmaxHead,
    ProbitBCEHead,
    build_detection_head,
)
from u_ssl_antispoof.models.gaussian_diag import GaussianDiag, GaussianDiagOutput
from u_ssl_antispoof.models.region_head import FrameTCNRegionHead
from u_ssl_antispoof.models.source_head import (
    ArcMarginInterTopKSubcenterUncertaintyHead,
    safe_spoof_weighted_pool,
)

__all__ = [
    "ArcMarginInterTopKSubcenterUncertaintyHead",
    "BaseDetectionHead",
    "FrameTCNRegionHead",
    "GaussianDiag",
    "GaussianDiagOutput",
    "LinearDetectionHead",
    "MSEp2sgradHead",
    "OCSoftmaxHead",
    "ProbitBCEHead",
    "USSLAntiSpoofModel",
    "build_detection_head",
    "safe_spoof_weighted_pool",
]
