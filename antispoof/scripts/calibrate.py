#!/usr/bin/env python3
"""Fit sign-aligned prior-weighted L-BFGS score calibrator on triad_v1 dev split."""
from __future__ import annotations

import argparse
import copy
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from u_ssl_antispoof.data.columnar_index import DEFAULT_TRIAD_CACHE_ROOT, ColumnarTriadIndex
from u_ssl_antispoof.data.dataset import TriadTrainDataset, collate_audio_batch
from u_ssl_antispoof.evaluation.calibration import cllr_from_loglr, fit_prior_weighted_calibrator
from u_ssl_antispoof.evaluation.metrics import eer
from u_ssl_antispoof.models.antispoof_model import build_model_from_config


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fit prior-weighted L-BFGS calibrator on dev set.")
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--dev-cache", type=Path, default=DEFAULT_TRIAD_CACHE_ROOT / "dev")
    p.add_argument("--out-json", type=Path, required=True)
    p.add_argument("--prior", type=float, default=0.5)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--crop-samples", type=int, default=0, help="0 = use config data.dev_crop_samples (default 64000).")
    p.add_argument("--max-rows", type=int, default=0, help="Deterministic permuted cap over full dev cache (0 = full).")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(str(args.ckpt), map_location="cpu", weights_only=False)
    cfg = copy.deepcopy(ckpt.get("config", {}) or {})
    m_cfg = cfg.get("model")
    if not isinstance(m_cfg, dict):
        m_cfg = {}
        cfg["model"] = m_cfg
    fe_cfg = m_cfg.get("frontend")
    if not isinstance(fe_cfg, dict):
        fe_cfg = {}
        m_cfg["frontend"] = fe_cfg
    fe_cfg["load_pretrained"] = False
    method_vocab = ckpt.get("method_vocab")
    model = build_model_from_config(cfg, num_source_classes=len(method_vocab) if method_vocab else 238)
    state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state_dict, strict=True)
    del state_dict, ckpt
    model = model.to(device).eval()

    dev_idx = ColumnarTriadIndex.load_shard(args.dev_cache, rank=0, world_size=1, max_rows=0)
    crop_samples = int(args.crop_samples) if int(args.crop_samples) > 0 else int(cfg.get("data", {}).get("dev_crop_samples", 64000))
    ds = TriadTrainDataset(dev_idx, crop_samples=crop_samples, random_crop=False)
    sampler = None
    if int(args.max_rows) > 0 and len(ds) > int(args.max_rows):
        perm = np.random.default_rng(int(args.seed)).permutation(len(ds))[: int(args.max_rows)].tolist()
        sampler = perm
    loader = DataLoader(ds, batch_size=args.batch_size, sampler=sampler, shuffle=False, num_workers=4, collate_fn=collate_audio_batch)

    scores_list, labels_list = [], []
    amp_enabled = device.type == "cuda"
    with torch.no_grad():
        for batch in loader:
            wavs = batch["wav"].to(device, non_blocking=True)
            wav_lens = batch["wav_len"].to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                out = model.inference(wavs, wav_lens)
            m = batch["detect_mask"].numpy().astype(bool)
            if m.any():
                scores_list.append(out["det_logits"].float().cpu().numpy()[m])
                labels_list.append((batch["label"].numpy()[m] > 0.5).astype(np.int64))
    ds.close()

    scores = np.concatenate(scores_list)
    labels = np.concatenate(labels_list)
    cal = fit_prior_weighted_calibrator(scores, labels, prior=args.prior)
    cal_scores = cal.transform(scores)
    cal.save_json(args.out_json)
    print(
        f"Calibrated dev (n={labels.size}): EER={100.0*eer(cal_scores, labels):.3f}% | "
        f"raw_Cllr={cllr_from_loglr(scores, labels):.4f} -> cal_Cllr={cllr_from_loglr(cal_scores, labels):.4f} | "
        f"scale={cal.scale:.5f} shift={cal.shift:.5f} -> {args.out_json}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
