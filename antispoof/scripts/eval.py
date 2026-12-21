#!/usr/bin/env python3
"""CLI evaluation entrypoint for official DF-Arena-14, loc50hz, and source_v1 suites."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from u_ssl_antispoof.data.eval_cache import DEFAULT_EVAL_CACHE_ROOT
from u_ssl_antispoof.evaluation.evaluator import DEFAULT_MANIFEST_ROOT, run_suite_evaluation
from u_ssl_antispoof.utils.distributed import destroy_distributed, init_distributed


def _parse_eval_cache_root(raw: str | Path | None) -> Path | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text or text.lower() in ("none", "off", "false"):
        return None
    return Path(text)


def _parse_fixed_buckets(raw: str) -> tuple[int, ...] | None:
    text = str(raw).strip()
    if not text or text.lower() in ("none", "off", "false"):
        return None
    parts = [p.strip() for p in text.split(",") if p.strip()]
    if not parts:
        return None
    buckets = tuple(int(p) for p in parts)
    if any(b <= 0 for b in buckets):
        raise ValueError(f"--fixed-buckets values must be positive integers, got {raw!r}")
    return buckets


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate u_ssl_antispoof checkpoint on official suites.")
    p.add_argument("--ckpt", type=Path, required=True, help="Checkpoint path (.pt).")
    p.add_argument("--suite", type=str, default="df_arena14", help="Suite name/path: df_arena14, loc50hz, source.")
    p.add_argument("--splits", nargs="+", default=None, help="Explicit split names overriding --suite.")
    p.add_argument("--manifest-root", type=Path, default=DEFAULT_MANIFEST_ROOT)
    p.add_argument(
        "--eval-cache-root",
        type=str,
        default=str(DEFAULT_EVAL_CACHE_ROOT),
        help="Columnar eval cache directory, or 'none' to disable.",
    )
    p.add_argument("--calibrator", type=Path, default=None, help="Optional ScoreCalibrator JSON.")
    p.add_argument("--chunk-samples", type=int, default=64000)
    p.add_argument("--hop-samples", type=int, default=32000)
    p.add_argument("--batch-size-4s", type=int, default=128, help="Exact-4s chunk batch size for fast detection eval.")
    p.add_argument("--num-workers", type=int, default=4, help="DataLoader worker count for fast detection eval.")
    p.add_argument("--no-fast-eval", action="store_true", help="Disable fast batched detection-only eval path.")
    p.add_argument(
        "--fixed-buckets",
        type=str,
        default="48,80,112,144,176,199",
        help="Comma-separated fixed frame-length buckets for short chunks, or 'none' for dynamic batching.",
    )
    p.add_argument(
        "--compile",
        action="store_true",
        help="Enable torch.compile on the Detection-only fast eval core.",
    )
    p.add_argument(
        "--compile-mode",
        type=str,
        default="default",
        help="torch.compile mode (e.g. default, reduce-overhead, max-autotune-no-cudagraphs).",
    )
    p.add_argument(
        "--bf16-weights",
        action="store_true",
        help="Cast W2V-BERT encoder weights to BF16 during fast eval (fbank stays FP64, pooling/head stay FP32).",
    )
    p.add_argument("--limit", type=int, default=0, help="Optional per-split utterance cap (0 = full).")
    p.add_argument("--out-json", type=Path, default=None)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    fixed_buckets = _parse_fixed_buckets(args.fixed_buckets)
    eval_cache_root = _parse_eval_cache_root(args.eval_cache_root)
    ctx = init_distributed()
    try:
        run_suite_evaluation(
            args.ckpt,
            ctx=ctx,
            suite=args.suite,
            splits=args.splits,
            manifest_root=args.manifest_root,
            eval_cache_root=eval_cache_root,
            calibrator_path=args.calibrator,
            chunk_samples=args.chunk_samples,
            hop_samples=args.hop_samples,
            batch_size_4s=args.batch_size_4s,
            num_workers=args.num_workers,
            fast_eval=not args.no_fast_eval,
            fixed_frame_buckets=fixed_buckets,
            compile_eval=args.compile,
            compile_mode=args.compile_mode,
            bf16_weights=args.bf16_weights,
            limit=args.limit,
            out_json=args.out_json,
        )
    finally:
        destroy_distributed(ctx)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
