#!/usr/bin/env python3
"""Build zero-pickle columnar ``eval_v1`` caches for evaluation suites or splits."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from u_ssl_antispoof.data.dataset import FastEvalSplitPlan
from u_ssl_antispoof.data.eval_cache import DEFAULT_EVAL_CACHE_ROOT, build_split_eval_cache
from u_ssl_antispoof.data.pcm_store import (
    DEFAULT_COLD_PCM_ROOT,
    DEFAULT_HOT_PCM_ROOT,
    DEFAULT_STORE_REGISTRY,
)
from u_ssl_antispoof.evaluation.evaluator import (
    DEFAULT_MANIFEST_ROOT,
    load_suite_toml,
    resolve_split_manifest,
)


def _dir_size_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Materialize zero-pickle columnar eval_v1 caches for official evaluation suites."
    )
    p.add_argument(
        "--suite",
        type=str,
        default="df_arena14",
        help="Suite name or TOML path (e.g. df_arena14, loc50hz, source).",
    )
    p.add_argument(
        "--splits",
        nargs="+",
        default=None,
        help="Explicit split names overriding --suite.",
    )
    p.add_argument("--manifest-root", type=Path, default=DEFAULT_MANIFEST_ROOT)
    p.add_argument("--eval-cache-root", type=Path, default=DEFAULT_EVAL_CACHE_ROOT)
    p.add_argument(
        "--pcm-roots",
        nargs="+",
        type=Path,
        default=[DEFAULT_HOT_PCM_ROOT, DEFAULT_COLD_PCM_ROOT],
        help="Ordered PCM v2 store roots (checked hot-first).",
    )
    p.add_argument(
        "--store-registry",
        type=str,
        default=str(DEFAULT_STORE_REGISTRY),
        help="Path to store_registry.json, or 'none' to disable.",
    )
    p.add_argument("--force", action="store_true", help="Rebuild even if a valid cache already exists.")
    p.add_argument(
        "--no-verify-load",
        action="store_true",
        help="Skip FastEvalSplitPlan.build() load timing check after building.",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    reg_arg = str(args.store_registry).strip()
    store_registry_path: Path | None = (
        None if not reg_arg or reg_arg.lower() in ("none", "off", "false") else Path(reg_arg)
    )

    if args.splits:
        split_specs = [{"name": s, "manifest_path": None} for s in args.splits]
        suite_id = "custom"
    else:
        suite_cfg = load_suite_toml(args.suite)
        suite_id = str(suite_cfg.get("suite", {}).get("id", args.suite))
        split_specs = list(suite_cfg.get("splits", []))

    print(
        f"Building eval_v1 cache for suite={suite_id} ({len(split_specs)} splits) -> {args.eval_cache_root}"
    )

    total_rows = 0
    total_bytes = 0
    total_build_s = 0.0
    total_load_s = 0.0

    for sp in split_specs:
        sp_name = str(sp["name"])
        mpath = resolve_split_manifest(
            sp_name,
            manifest_root=args.manifest_root,
            explicit_path=sp.get("manifest_path"),
        )
        t0 = time.perf_counter()
        meta = build_split_eval_cache(
            sp_name,
            mpath,
            eval_cache_root=args.eval_cache_root,
            pcm_roots=args.pcm_roots,
            store_registry_path=store_registry_path,
            force=args.force,
        )
        build_s = time.perf_counter() - t0
        split_dir = args.eval_cache_root / sp_name
        sz = _dir_size_bytes(split_dir)

        load_str = ""
        if not args.no_verify_load:
            tl0 = time.perf_counter()
            plan = FastEvalSplitPlan.build(
                mpath,
                store_name=sp_name,
                rank=0,
                world_size=1,
                pcm_roots=args.pcm_roots,
                store_registry_path=store_registry_path,
                eval_cache_root=args.eval_cache_root,
            )
            load_s = time.perf_counter() - tl0
            if plan.total_utts != int(meta["num_rows"]):
                raise RuntimeError(
                    f"Loaded row count mismatch for {sp_name}: {plan.total_utts} != {meta['num_rows']}"
                )
            total_load_s += load_s
            load_str = f" | load={load_s*1000:6.1f}ms"

        total_rows += int(meta["num_rows"])
        total_bytes += sz
        total_build_s += build_s
        print(
            f"  {sp_name:26s} | rows={int(meta['num_rows']):7d} | "
            f"size={sz / (1024 * 1024):6.2f} MiB | build={build_s:5.2f}s{load_str}"
        )

    summary_load = f" | total_load={total_load_s:.3f}s" if not args.no_verify_load else ""
    print(
        f"DONE suite={suite_id} | splits={len(split_specs)} | total_rows={total_rows} | "
        f"total_disk={total_bytes / (1024 * 1024):.2f} MiB ({total_bytes} bytes) | "
        f"total_build={total_build_s:.2f}s{summary_load}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
