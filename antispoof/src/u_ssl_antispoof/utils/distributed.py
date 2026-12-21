"""Clean PyTorch DDP and LUMI per-rank cache isolation utilities."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
import inspect
import os
from pathlib import Path
import re

import torch
import torch.distributed as dist


@dataclass(frozen=True)
class DistContext:
    rank: int
    local_rank: int
    world_size: int
    device: torch.device
    is_distributed: bool

    @property
    def is_main(self) -> bool:
        return self.rank == 0


def _persistent_compile_cache_tag() -> str:
    """Return a filesystem-safe version tag scoping Triton/Inductor caches to PyTorch + HIP versions."""
    hip_ver = getattr(getattr(torch, "version", None), "hip", None) or "cpu"
    raw = f"pt{torch.__version__}_hip{hip_ver}"
    sanitized = re.sub(r"[^A-Za-z0-9._-]+", "_", raw).strip("_")
    return sanitized or "default"


def configure_rank_miopen_cache(local_rank: int, global_rank: int | None = None) -> None:
    """Isolate MIOpen / Triton / TorchInductor caches per rank to prevent DB/cache contention on LUMI.

    MIOpen SQLite DBs always stay in fast node-local ``JOB_LOCAL_ROOT`` / ``/tmp`` keyed by ``local_rank``.
    When ``PERSISTENT_COMPILE_CACHE=1`` and ``PERSISTENT_COMPILE_CACHE_ROOT`` is non-empty,
    Triton and TorchInductor caches are routed to
    ``<PERSISTENT_COMPILE_CACHE_ROOT>/<pt_hip_tag>/rank_<global_rank>/{triton,inductor}``
    (using ``global_rank`` so multi-node jobs never collide on Lustre across nodes sharing ``local_rank``)
    and ``TORCHINDUCTOR_FX_GRAPH_CACHE`` defaults to ``"1"``.
    For backward compatibility, ``COMPILE_CACHE_ROOT`` (when ``PERSISTENT_COMPILE_CACHE`` is not ``"0"``)
    routes to ``<COMPILE_CACHE_ROOT>/rank_<global_rank>/{triton,inductor}``.
    Otherwise, all caches remain ephemeral under ``JOB_LOCAL_ROOT/u_ssl_rank<local_rank>/``.
    """
    base = os.environ.get("JOB_LOCAL_ROOT") or os.environ.get("SLURM_TMPDIR") or "/tmp"
    rank_root = Path(base) / f"u_ssl_rank{local_rank}"
    miopen_dir = rank_root / "miopen"
    cache_rank = int(local_rank) if global_rank is None else int(global_rank)

    persistent_flag = os.environ.get("PERSISTENT_COMPILE_CACHE", "0").strip()
    persistent_root = os.environ.get("PERSISTENT_COMPILE_CACHE_ROOT", "").strip()
    legacy_compile_root = os.environ.get("COMPILE_CACHE_ROOT", "").strip()
    if persistent_flag == "1" and persistent_root:
        tag = _persistent_compile_cache_tag()
        compile_rank_root = Path(persistent_root) / tag / f"rank_{cache_rank}"
        triton_dir = compile_rank_root / "triton"
        inductor_dir = compile_rank_root / "inductor"
        os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
    elif os.environ.get("PERSISTENT_COMPILE_CACHE", "").strip() != "0" and legacy_compile_root:
        compile_rank_root = Path(legacy_compile_root) / f"rank_{cache_rank}"
        triton_dir = compile_rank_root / "triton"
        inductor_dir = compile_rank_root / "inductor"
    else:
        triton_dir = rank_root / "triton"
        inductor_dir = rank_root / "inductor"

    miopen_dir.mkdir(parents=True, exist_ok=True)
    triton_dir.mkdir(parents=True, exist_ok=True)
    inductor_dir.mkdir(parents=True, exist_ok=True)
    os.environ["MIOPEN_USER_DB_PATH"] = str(miopen_dir)
    os.environ["MIOPEN_CUSTOM_CACHE_DIR"] = str(miopen_dir)
    os.environ["TRITON_CACHE_DIR"] = str(triton_dir)
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(inductor_dir)


def init_distributed(timeout_minutes: int = 30) -> DistContext:
    """Initialize PyTorch DDP from ``torchrun`` env vars (or single-process fallback)."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    configure_rank_miopen_cache(local_rank, global_rank=rank)

    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        backend = "nccl"
    else:
        device = torch.device("cpu")
        backend = "gloo"

    is_dist = world_size > 1
    if is_dist and not dist.is_initialized():
        init_kwargs: dict[str, object] = {
            "backend": backend,
            "timeout": timedelta(minutes=int(timeout_minutes)),
        }
        if backend == "nccl" and "device_id" in inspect.signature(dist.init_process_group).parameters:
            init_kwargs["device_id"] = device
        dist.init_process_group(**init_kwargs)  # type: ignore[arg-type]
        rank = dist.get_rank()
        world_size = dist.get_world_size()

    return DistContext(
        rank=rank,
        local_rank=local_rank,
        world_size=world_size,
        device=device,
        is_distributed=is_dist,
    )


def barrier(ctx: DistContext) -> None:
    if ctx.is_distributed and dist.is_initialized():
        dist.barrier()


def destroy_distributed(ctx: DistContext) -> None:
    if ctx.is_distributed and dist.is_initialized():
        dist.destroy_process_group()
