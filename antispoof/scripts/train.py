#!/usr/bin/env python3
"""CLI training entrypoint for u_ssl_antispoof (S1 frozen / S2 joint FT / S3 LMFT)."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from u_ssl_antispoof.training.trainer import run_training
from u_ssl_antispoof.utils.config import apply_dotted_overrides, load_yaml_config
from u_ssl_antispoof.utils.distributed import destroy_distributed, init_distributed


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train W2V-BERT 2.0 + GaussianDiag anti-spoofing model.")
    p.add_argument("--config", type=Path, required=True, help="Path to YAML config (e.g. configs/triad_s1_frozen.yaml).")
    p.add_argument("--exp-dir", type=Path, default=None, help="Override experiment output directory.")
    p.add_argument("--init-from", type=Path, default=None, help="Stage-to-stage weight initialization checkpoint.")
    p.add_argument("--resume", type=Path, default=None, help="Exact resume checkpoint (model + optimizer + schedulers).")
    p.add_argument("--smoke-steps", type=int, default=None, help="Stop early after N optimizer steps (smoke/benchmark).")
    p.add_argument("--override", "-o", action="append", default=None, help="Dotted YAML override, e.g. train.batch_size=32.")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_yaml_config(args.config)
    cfg = apply_dotted_overrides(cfg, args.override)
    if args.exp_dir is not None:
        cfg["exp_dir"] = str(args.exp_dir)
    if args.init_from is not None:
        cfg.setdefault("train", {})["init_from"] = str(args.init_from)
    if args.resume is not None:
        cfg.setdefault("train", {})["resume"] = str(args.resume)
    if args.smoke_steps is not None:
        cfg.setdefault("train", {})["smoke_steps"] = int(args.smoke_steps)

    ctx = init_distributed()
    try:
        run_training(cfg, ctx)
    finally:
        destroy_distributed(ctx)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
