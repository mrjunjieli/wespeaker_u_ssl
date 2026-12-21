"""Data loading, PCM v2 store access, columnar indexing, augmentation, and sampling."""
from __future__ import annotations

from u_ssl_antispoof.data.augment import (
    DEFAULT_MUSAN_LMDB,
    DEFAULT_RIR_LMDB,
    MusanRirAugmenter,
    apply_gpu_batch_splice,
    rawboost_augment,
)
from u_ssl_antispoof.data.columnar_index import DEFAULT_TRIAD_CACHE_ROOT, ColumnarTriadIndex
from u_ssl_antispoof.data.dataset import EvalManifestDataset, TriadTrainDataset, collate_audio_batch
from u_ssl_antispoof.data.pcm_store import (
    DEFAULT_COLD_PCM_ROOT,
    DEFAULT_HOT_PCM_ROOT,
    DEFAULT_STORE_REGISTRY,
    PcmAudioPool,
    PcmShardStore,
    load_store_registry,
)
from u_ssl_antispoof.data.sampler import BalancedBucketBatchSampler
from u_ssl_antispoof.data.temporal import W2VBertFrameGrid, compute_chunk_bounds

__all__ = [
    "BalancedBucketBatchSampler",
    "ColumnarTriadIndex",
    "DEFAULT_COLD_PCM_ROOT",
    "DEFAULT_HOT_PCM_ROOT",
    "DEFAULT_MUSAN_LMDB",
    "DEFAULT_RIR_LMDB",
    "DEFAULT_STORE_REGISTRY",
    "DEFAULT_TRIAD_CACHE_ROOT",
    "EvalManifestDataset",
    "MusanRirAugmenter",
    "PcmAudioPool",
    "PcmShardStore",
    "TriadTrainDataset",
    "W2VBertFrameGrid",
    "apply_gpu_batch_splice",
    "collate_audio_batch",
    "compute_chunk_bounds",
    "load_store_registry",
    "rawboost_augment",
]
