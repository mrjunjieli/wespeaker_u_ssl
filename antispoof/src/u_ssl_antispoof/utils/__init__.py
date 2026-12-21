"""Utility modules for u_ssl_antispoof."""
from __future__ import annotations

from u_ssl_antispoof.utils.config import apply_dotted_overrides, deep_merge, load_yaml_config
from u_ssl_antispoof.utils.distributed import DistContext, barrier, destroy_distributed, init_distributed
from u_ssl_antispoof.utils.logging import setup_logger

__all__ = [
    "DistContext",
    "apply_dotted_overrides",
    "barrier",
    "deep_merge",
    "destroy_distributed",
    "init_distributed",
    "load_yaml_config",
    "setup_logger",
]
