#!/usr/bin/env python3
"""CLI checkpoint averaging utility (WeDefense-style)."""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from u_ssl_antispoof.training.checkpoint import average_checkpoints


def _epoch_sort_key(p: Path) -> tuple[int, str]:
    m = re.search(r"epoch(\d+)", p.name)
    return (int(m.group(1)) if m else -1, p.name)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Average the last N epoch checkpoints into avg_model.pt.")
    p.add_argument("--src-dir", type=Path, required=True, help="Directory containing model_epoch*.pt checkpoints.")
    p.add_argument("--dst-model", type=Path, required=True, help="Output averaged checkpoint path.")
    p.add_argument("--num", type=int, default=3, help="Number of latest checkpoints to average.")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    ckpts = sorted(args.src_dir.glob("model_epoch*.pt"), key=_epoch_sort_key)
    if not ckpts:
        raise FileNotFoundError(f"No model_epoch*.pt checkpoints found under {args.src_dir}")
    selected = ckpts[-max(1, int(args.num)) :]
    out = average_checkpoints(selected, args.dst_model)
    print(f"Averaged {len(selected)} checkpoints ({[c.name for c in selected]}) -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
