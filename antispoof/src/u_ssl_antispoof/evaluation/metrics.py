"""Standalone anti-spoofing metrics: Detection (EER/minDCF/Cllr/ASVspoof2021), Localization (50Hz), Source (Closed+Open-Set)."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import os
from pathlib import Path
import threading
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

from u_ssl_antispoof.evaluation.calibration import cllr_from_loglr, fit_prior_weighted_calibrator

DEFAULT_21LA_KEYS_DIR = Path(os.environ.get("U_SSL_ASSETS_ROOT", "/path/to/assets")) / "protocols/asvspoof2021_la_keys/keys/LA"
DEFAULT_21DF_KEYS_DIR = Path(os.environ.get("U_SSL_ASSETS_ROOT", "/path/to/assets")) / "protocols/asvspoof2021_df_keys/keys/DF"

ASVSPOOF21_P_SPOOF = 0.05
ASVSPOOF21_COST_MODEL = {
    "Pspoof": ASVSPOOF21_P_SPOOF,
    "Ptar": (1.0 - ASVSPOOF21_P_SPOOF) * 0.99,
    "Pnon": (1.0 - ASVSPOOF21_P_SPOOF) * 0.01,
    "Cmiss": 1.0,
    "Cfa": 10.0,
    "Cfa_spoof": 10.0,
}


# ---------------------------------------------------------------------------
# 1. Core Detection Metrics (higher score = spoof, pos_label = 1)
# ---------------------------------------------------------------------------

def eer(scores: Sequence[float] | np.ndarray, labels: Sequence[int] | np.ndarray) -> float:
    """Equal Error Rate in [0, 1] (pos_label=1 spoof)."""
    y = np.asarray(labels, dtype=np.int64)
    s = np.nan_to_num(np.asarray(scores, dtype=np.float64), nan=0.0, posinf=50.0, neginf=-50.0)
    fpr, tpr, _ = roc_curve(y, s, pos_label=1)
    fnr = 1.0 - tpr
    diff = fpr - fnr
    exact = np.where(np.isclose(diff, 0.0, atol=1e-15))[0]
    if exact.size:
        idx = int(exact[0])
        return float(0.5 * (fpr[idx] + fnr[idx]))
    crossings = np.where(diff[:-1] * diff[1:] < 0.0)[0]
    if crossings.size:
        idx = int(crossings[0])
        alpha = -diff[idx] / (diff[idx + 1] - diff[idx])
        return float(fpr[idx] + alpha * (fpr[idx + 1] - fpr[idx]))
    idx = int(np.nanargmin(np.abs(diff)))
    return float(0.5 * (fpr[idx] + fnr[idx]))


def min_dcf(
    scores: Sequence[float] | np.ndarray,
    labels: Sequence[int] | np.ndarray,
    p_target: float = 0.01,
) -> float:
    order = np.argsort(np.asarray(scores, dtype=np.float64))[::-1]
    y = np.asarray(labels, dtype=np.int64)[order]
    tar = int(np.sum(y == 1))
    non = int(np.sum(y == 0))
    if tar == 0 or non == 0:
        return float("nan")
    p_miss = np.r_[1.0, 1.0 - np.cumsum(y == 1) / float(tar)]
    p_fa = np.r_[0.0, np.cumsum(y == 0) / float(non)]
    dcf = float(p_target) * p_miss + (1.0 - float(p_target)) * p_fa
    return float(np.min(dcf) / min(float(p_target), 1.0 - float(p_target)))


def detection_metrics(
    scores: Sequence[float] | np.ndarray,
    labels: Sequence[int] | np.ndarray,
) -> dict[str, Any]:
    s = np.nan_to_num(np.asarray(scores, dtype=np.float64), nan=0.0, posinf=50.0, neginf=-50.0)
    y = np.asarray(labels, dtype=np.int64)
    n_bona = int(np.sum(y == 0))
    n_spoof = int(np.sum(y == 1))
    if n_bona == 0 or n_spoof == 0:
        return {"n": int(y.size), "n_bonafide": n_bona, "n_spoof": n_spoof, "eer_pct": float("nan")}
    e = eer(s, y)
    cal = fit_prior_weighted_calibrator(s, y, prior=0.5)
    min_cllr = cllr_from_loglr(cal.transform(s), y)
    return {
        "n": int(y.size),
        "n_bonafide": n_bona,
        "n_spoof": n_spoof,
        "eer": float(e),
        "eer_pct": float(100.0 * e),
        "auc": float(roc_auc_score(y, s)),
        "min_dcf_0p01": float(min_dcf(s, y, 0.01)),
        "cllr": float(cllr_from_loglr(s, y)),
        "min_cllr": float(min_cllr),
    }


# ---------------------------------------------------------------------------
# 2. Standalone Exact Official ASVspoof2021 LA / DF Scorers
# ---------------------------------------------------------------------------

def _asvspoof_det_curve(target_scores: np.ndarray, nontarget_scores: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = target_scores.size + nontarget_scores.size
    all_s = np.concatenate((target_scores, nontarget_scores))
    labels = np.concatenate((np.ones(target_scores.size), np.zeros(nontarget_scores.size)))
    idx = np.argsort(all_s, kind="mergesort")
    labels = labels[idx]
    tar_sums = np.cumsum(labels)
    non_sums = nontarget_scores.size - (np.arange(1, n + 1) - tar_sums)
    frr = np.concatenate((np.atleast_1d(0.0), tar_sums / float(target_scores.size)))
    far = np.concatenate((np.atleast_1d(1.0), non_sums / float(nontarget_scores.size)))
    thresholds = np.concatenate((np.atleast_1d(all_s[idx[0]] - 0.001), all_s[idx]))
    return frr, far, thresholds


def _asvspoof_eer(target_scores: np.ndarray, nontarget_scores: np.ndarray) -> tuple[float, float]:
    frr, far, thresholds = _asvspoof_det_curve(target_scores, nontarget_scores)
    min_idx = int(np.argmin(np.abs(frr - far)))
    return float(0.5 * (frr[min_idx] + far[min_idx])), float(thresholds[min_idx])


def _asvspoof_tdcf(
    bona_cm: np.ndarray,
    spoof_cm: np.ndarray,
    pfa_asv: float,
    pmiss_asv: float,
    pfa_spoof_asv: float,
) -> float:
    cm = ASVSPOOF21_COST_MODEL
    pmiss_cm, pfa_cm, _ = _asvspoof_det_curve(bona_cm, spoof_cm)
    c0 = cm["Ptar"] * cm["Cmiss"] * pmiss_asv + cm["Pnon"] * cm["Cfa"] * pfa_asv
    c1 = cm["Ptar"] * cm["Cmiss"] - c0
    c2 = cm["Pspoof"] * cm["Cfa_spoof"] * pfa_spoof_asv
    tdcf = c0 + c1 * pmiss_cm + c2 * pfa_cm
    tdcf_default = c0 + min(c1, c2)
    return float(np.min(tdcf / tdcf_default))


def _resolve_asvspoof21_keys_dir(keys_dir: Path, track: str) -> Path:
    """Accept either ``.../keys/{LA,DF}`` or parent ``.../asvspoof2021_{la,df}_keys``."""
    base = Path(keys_dir)
    if (base / "CM" / "trial_metadata.txt").is_file():
        return base
    nested = base / "keys" / track
    if (nested / "CM" / "trial_metadata.txt").is_file():
        return nested
    return base


@dataclass(frozen=True)
class _Asvspoof21CmIndex:
    total_meta: int
    all_utts: tuple[str, ...]
    unique_utts: frozenset[str]
    has_duplicate_utts: bool
    bona_utts: tuple[str, ...]
    spoof_utts: tuple[str, ...]


_ASVSPOOF21_CACHE_LOCK = threading.Lock()
_ASVSPOOF21_CM_CACHE: dict[tuple[str, str, int, int], _Asvspoof21CmIndex] = {}
_ASVSPOOF21_ASV_CACHE: dict[tuple[str, str, int, int, int, int], tuple[float, float, float]] = {}


def _clear_asvspoof2021_cache() -> None:
    """Clear in-process ASVspoof2021 CM/ASV metadata caches (primarily for tests)."""
    with _ASVSPOOF21_CACHE_LOCK:
        _ASVSPOOF21_CM_CACHE.clear()
        _ASVSPOOF21_ASV_CACHE.clear()


def _load_asvspoof21_cm_index(keys_dir: Path, phase: str) -> _Asvspoof21CmIndex:
    cm_key_file = keys_dir / "CM" / "trial_metadata.txt"
    if not cm_key_file.is_file():
        raise FileNotFoundError(f"Official CM key metadata missing: {cm_key_file}")

    st = cm_key_file.stat()
    cache_key = (str(keys_dir), phase, int(st.st_mtime_ns), int(st.st_size))
    with _ASVSPOOF21_CACHE_LOCK:
        cached = _ASVSPOOF21_CM_CACHE.get(cache_key)
    if cached is not None:
        return cached

    all_utts_list: list[str] = []
    bona_utts_list: list[str] = []
    spoof_utts_list: list[str] = []
    with cm_key_file.open("r", encoding="utf-8") as fh:
        for line in fh:
            parts = line.split(None, 8)
            if len(parts) < 8:
                continue
            utt = parts[1]
            all_utts_list.append(utt)
            if parts[7] == phase:
                lbl = parts[5]
                if lbl == "bonafide":
                    bona_utts_list.append(utt)
                elif lbl == "spoof":
                    spoof_utts_list.append(utt)

    all_utts = tuple(all_utts_list)
    unique_utts = frozenset(all_utts_list)
    idx = _Asvspoof21CmIndex(
        total_meta=len(all_utts),
        all_utts=all_utts,
        unique_utts=unique_utts,
        has_duplicate_utts=(len(unique_utts) != len(all_utts)),
        bona_utts=tuple(bona_utts_list),
        spoof_utts=tuple(spoof_utts_list),
    )
    with _ASVSPOOF21_CACHE_LOCK:
        _ASVSPOOF21_CM_CACHE[cache_key] = idx
    return idx


def _load_asvspoof21_la_asv_constants(keys_dir: Path, phase: str) -> tuple[float, float, float]:
    asv_key_file = keys_dir / "ASV" / "trial_metadata.txt"
    asv_scr_file = keys_dir / "ASV" / "ASVTorch_Kaldi" / "score.txt"
    st_k = asv_key_file.stat()
    st_s = asv_scr_file.stat()
    cache_key = (
        str(keys_dir),
        phase,
        int(st_k.st_mtime_ns),
        int(st_k.st_size),
        int(st_s.st_mtime_ns),
        int(st_s.st_size),
    )
    with _ASVSPOOF21_CACHE_LOCK:
        cached = _ASVSPOOF21_ASV_CACHE.get(cache_key)
    if cached is not None:
        return cached

    tar_s: list[float] = []
    non_s: list[float] = []
    spf_s: list[float] = []
    with asv_key_file.open("r", encoding="utf-8") as fk, asv_scr_file.open("r", encoding="utf-8") as fs:
        for lk, ls in zip(fk, fs, strict=True):
            if phase not in lk:
                continue
            pk = lk.split(None, 8)
            if pk[7] != phase:
                continue
            ps = ls.split(None, 3)
            val = float(ps[2])
            lbl = pk[5]
            if lbl == "target":
                tar_s.append(val)
            elif lbl == "nontarget":
                non_s.append(val)
            elif lbl == "spoof":
                spf_s.append(val)
    tar_arr = np.asarray(tar_s, dtype=np.float64)
    non_arr = np.asarray(non_s, dtype=np.float64)
    spf_arr = np.asarray(spf_s, dtype=np.float64)
    _, thr = _asvspoof_eer(tar_arr, non_arr)
    pfa_asv = float(np.sum(non_arr >= thr)) / float(non_arr.size)
    pmiss_asv = float(np.sum(tar_arr < thr)) / float(tar_arr.size)
    pfa_spoof_asv = float(np.sum(spf_arr >= thr)) / float(spf_arr.size)
    consts = (pfa_asv, pmiss_asv, pfa_spoof_asv)
    with _ASVSPOOF21_CACHE_LOCK:
        _ASVSPOOF21_ASV_CACHE[cache_key] = consts
    return consts


def official_asvspoof2021_metrics(
    utt_to_spoof_score: dict[str, float],
    split: str,
    *,
    la_keys_dir: Path = DEFAULT_21LA_KEYS_DIR,
    df_keys_dir: Path = DEFAULT_21DF_KEYS_DIR,
    phase: str = "eval",
) -> dict[str, Any]:
    """Exact official ASVspoof2021 LA / DF EER (+ LA min t-DCF).

    Input ``utt_to_spoof_score`` uses positive-spoof convention (negated internally to match
    official ASVspoof bonafide-positive convention).
    """
    if split == "asvspoof2021_la_eval":
        keys_dir = _resolve_asvspoof21_keys_dir(Path(la_keys_dir), "LA")
        is_la = True
    elif split == "asvspoof2021_df_eval":
        keys_dir = _resolve_asvspoof21_keys_dir(Path(df_keys_dir), "DF")
        is_la = False
    else:
        raise ValueError(f"Unsupported official ASVspoof2021 split: {split}")

    cm_idx = _load_asvspoof21_cm_index(keys_dir, phase)
    if isinstance(utt_to_spoof_score, dict):
        all_present = cm_idx.unique_utts <= utt_to_spoof_score.keys()
    else:
        all_present = all(u in utt_to_spoof_score for u in cm_idx.unique_utts)
    if not all_present:
        if cm_idx.has_duplicate_utts:
            missing = sum(1 for u in cm_idx.all_utts if u not in utt_to_spoof_score)
        else:
            missing = len(cm_idx.unique_utts.difference(utt_to_spoof_score))
        raise ValueError(f"Official {split} coverage failure: missing {missing}/{cm_idx.total_meta} trials")

    # Official convention: higher = bonafide => negate positive-spoof score.
    bona_cm = -np.fromiter(
        (utt_to_spoof_score[u] for u in cm_idx.bona_utts),
        dtype=np.float64,
        count=len(cm_idx.bona_utts),
    )
    spoof_cm = -np.fromiter(
        (utt_to_spoof_score[u] for u in cm_idx.spoof_utts),
        dtype=np.float64,
        count=len(cm_idx.spoof_utts),
    )
    eer_cm, _ = _asvspoof_eer(bona_cm, spoof_cm)

    min_tdcf: float | None = None
    if is_la:
        pfa_asv, pmiss_asv, pfa_spoof_asv = _load_asvspoof21_la_asv_constants(keys_dir, phase)
        min_tdcf = _asvspoof_tdcf(bona_cm, spoof_cm, pfa_asv, pmiss_asv, pfa_spoof_asv)

    return {
        "split": split,
        "phase": phase,
        "count": int(cm_idx.total_meta),
        "official_eer_pct": float(100.0 * eer_cm),
        "official_min_tdcf": min_tdcf,
    }


# ---------------------------------------------------------------------------
# 3. 50 Hz Localization Metrics (segEER @ 20ms & 160ms, frame F1)
# ---------------------------------------------------------------------------

def resample_frame_logits_max(
    logits: np.ndarray,
    *,
    src_hop_s: float = 0.02,
    dst_hop_s: float = 0.16,
) -> np.ndarray:
    arr = np.asarray(logits, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        return np.empty((0,), dtype=np.float64)
    ratio = max(1, int(round(dst_hop_s / src_hop_s)))
    n_dst = (arr.size + ratio - 1) // ratio
    out = np.empty((n_dst,), dtype=np.float64)
    for i in range(n_dst):
        out[i] = float(np.max(arr[i * ratio : (i + 1) * ratio]))
    return out


def localization_50hz_metrics(
    frame_logits_list: Sequence[np.ndarray],
    frame_targets_list: Sequence[np.ndarray],
    *,
    threshold: float = 0.0,
) -> dict[str, Any]:
    """Compute 20 ms segEER, 160 ms max-pooled segEER, and 20 ms frame F1."""
    s20_parts: list[np.ndarray] = []
    t20_parts: list[np.ndarray] = []
    s160_parts: list[np.ndarray] = []
    t160_parts: list[np.ndarray] = []

    for l_arr, t_arr in zip(frame_logits_list, frame_targets_list, strict=True):
        l = np.asarray(l_arr, dtype=np.float64).reshape(-1)
        t = (np.asarray(t_arr, dtype=np.float64).reshape(-1) > 0.5).astype(np.int64)
        n = min(l.size, t.size)
        if n == 0:
            continue
        l, t = l[:n], t[:n]
        s20_parts.append(l)
        t20_parts.append(t)
        s160_parts.append(resample_frame_logits_max(l, src_hop_s=0.02, dst_hop_s=0.16))
        t160_parts.append((resample_frame_logits_max(t.astype(np.float64), src_hop_s=0.02, dst_hop_s=0.16) > 0.5).astype(np.int64))

    if not s20_parts:
        return {"n_utts": 0, "seg_eer_20ms_pct": float("nan"), "seg_eer_160ms_pct": float("nan"), "frame_f1": float("nan")}

    s20 = np.concatenate(s20_parts)
    t20 = np.concatenate(t20_parts)
    s160 = np.concatenate(s160_parts)
    t160 = np.concatenate(t160_parts)

    eer_20 = float(100.0 * eer(s20, t20)) if np.unique(t20).size == 2 else float("nan")
    eer_160 = float(100.0 * eer(s160, t160)) if np.unique(t160).size == 2 else float("nan")
    pred = s20 > float(threshold)
    ref = t20 == 1
    tp = int(np.sum(pred & ref))
    fp = int(np.sum(pred & ~ref))
    fn = int(np.sum(~pred & ref))
    prec = float(tp) / float(max(1, tp + fp))
    rec = float(tp) / float(max(1, tp + fn))
    f1 = 0.0 if (prec + rec) == 0.0 else (2.0 * prec * rec / (prec + rec))
    return {
        "n_utts": int(len(s20_parts)),
        "n_frames_20ms": int(s20.size),
        "seg_eer_20ms_pct": eer_20,
        "seg_eer_160ms_pct": eer_160,
        "frame_precision": prec,
        "frame_recall": rec,
        "frame_f1": float(f1),
    }


# ---------------------------------------------------------------------------
# 4. Closed-Set & Open-Set Source Tracking Metrics (Macro-F1, Top-1/5, OSCR, AUROC)
# ---------------------------------------------------------------------------

def closed_set_source_metrics(
    logits: np.ndarray,
    true_systems: Sequence[str | None],
    vocab: Sequence[str],
) -> dict[str, Any]:
    scores = np.asarray(logits, dtype=np.float64)
    vocab_list = [str(v) for v in vocab]
    v2i = {v: i for i, v in enumerate(vocab_list)}

    kept_idx: list[int] = []
    kept_true: list[int] = []
    kept_pred: list[int] = []
    for i, sys_name in enumerate(true_systems):
        if sys_name is None:
            continue
        s = str(sys_name).strip()
        if s not in v2i:
            continue
        kept_idx.append(i)
        kept_true.append(v2i[s])
        kept_pred.append(int(np.argmax(scores[i])))

    if not kept_idx:
        return {"n": 0, "macro_f1_pct": None, "top1_acc_pct": None, "top5_acc_pct": None}

    true_arr = np.asarray(kept_true, dtype=np.int64)
    pred_arr = np.asarray(kept_pred, dtype=np.int64)
    kept_scores = scores[kept_idx]

    top1 = float(100.0 * np.mean(pred_arr == true_arr))
    k5 = min(5, scores.shape[1])
    top5_idx = np.argsort(-kept_scores, axis=1, kind="mergesort")[:, :k5]
    top5 = float(100.0 * np.mean(np.any(top5_idx == true_arr[:, None], axis=1)))

    union_cls = sorted(set(kept_true) | set(kept_pred))
    f1s: list[float] = []
    for c in union_cls:
        tp = int(np.sum((pred_arr == c) & (true_arr == c)))
        fp = int(np.sum((pred_arr == c) & (true_arr != c)))
        fn = int(np.sum((pred_arr != c) & (true_arr == c)))
        p = float(tp) / float(max(1, tp + fp))
        r = float(tp) / float(max(1, tp + fn))
        f1s.append(0.0 if (p + r) == 0.0 else (2.0 * p * r / (p + r)))

    return {
        "n": int(len(kept_idx)),
        "macro_f1_pct": float(100.0 * np.mean(f1s)),
        "top1_acc_pct": top1,
        "top5_acc_pct": top5,
    }


def open_set_source_metrics(
    open_set_scores: np.ndarray,
    is_seen_mask: np.ndarray,
    *,
    pred_correct_on_seen: np.ndarray | None = None,
) -> dict[str, Any]:
    """Open-Set AUROC (seen=1 vs unseen=0) and OSCR AUC (Dhamija et al., NeurIPS 2018)."""
    s = np.asarray(open_set_scores, dtype=np.float64).reshape(-1)
    seen = np.asarray(is_seen_mask, dtype=bool).reshape(-1)
    n_seen = int(np.sum(seen))
    n_unseen = int(np.sum(~seen))
    if n_seen == 0 or n_unseen == 0:
        return {"n_seen": n_seen, "n_unseen": n_unseen, "open_set_auroc": None, "oscr_auc": None}

    auroc = float(roc_auc_score(seen.astype(np.int64), s))
    oscr_auc: float | None = None
    if pred_correct_on_seen is not None:
        correct = np.asarray(pred_correct_on_seen, dtype=bool).reshape(-1)
        s_seen = s[seen]
        c_seen = correct[seen]
        s_unseen = s[~seen]
        thresholds = np.unique(np.concatenate([s_seen, s_unseen]))[::-1]
        fprs = np.array([float(np.mean(s_unseen >= t)) for t in thresholds], dtype=np.float64)
        ccrs = np.array([float(np.mean(c_seen & (s_seen >= t))) for t in thresholds], dtype=np.float64)
        fprs = np.r_[0.0, fprs, 1.0]
        ccrs = np.r_[0.0, ccrs, float(np.mean(c_seen))]
        order = np.argsort(fprs, kind="mergesort")
        oscr_auc = float((np.trapezoid if hasattr(np, "trapezoid") else np.trapz)(ccrs[order], fprs[order]))

    return {
        "n_seen": n_seen,
        "n_unseen": n_unseen,
        "open_set_auroc": auroc,
        "oscr_auc": oscr_auc,
    }
