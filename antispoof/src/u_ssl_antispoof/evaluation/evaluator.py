"""Distributed official-suite evaluator for DF-Arena-14, loc50hz, and source_v1."""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
import copy
import json
import math
import os
from pathlib import Path
import time
try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib  # type: ignore[no-redef]
from typing import Any

import numpy as np
import torch
import torch.distributed as dist

from u_ssl_antispoof.data.dataset import (
    DEFAULT_FIXED_FRAME_BUCKETS,
    EvalManifestDataset,
    FastEvalSplitPlan,
    build_fast_eval_dataloader,
)
from u_ssl_antispoof.data.eval_cache import DEFAULT_EVAL_CACHE_ROOT
from u_ssl_antispoof.data.pcm_store import (
    DEFAULT_COLD_PCM_ROOT,
    DEFAULT_HOT_PCM_ROOT,
    DEFAULT_STORE_REGISTRY,
)
from u_ssl_antispoof.data.temporal import W2VBertFrameGrid
from u_ssl_antispoof.evaluation.calibration import ScoreCalibrator
from u_ssl_antispoof.evaluation.inference import infer_utterance_chunked
from u_ssl_antispoof.evaluation.metrics import (
    DEFAULT_21DF_KEYS_DIR,
    DEFAULT_21LA_KEYS_DIR,
    closed_set_source_metrics,
    detection_metrics,
    eer,
    localization_50hz_metrics,
    official_asvspoof2021_metrics,
    open_set_source_metrics,
)
from u_ssl_antispoof.models.antispoof_model import build_model_from_config
from u_ssl_antispoof.utils.distributed import DistContext, barrier
from u_ssl_antispoof.utils.logging import setup_logger

DEFAULT_MANIFEST_ROOT = Path(os.environ.get("U_SSL_ASSETS_ROOT", "/path/to/assets")) / "manifests"
DEFAULT_SUITE_OUTPUTS_ROOT = Path(os.environ.get("U_SSL_SUITE_ROOT", "."))
DEFAULT_SUITE_DIR = Path(__file__).resolve().parents[3] / "configs" / "suites"
OFFICIAL_ASVSPOOF21_SPLITS = frozenset({"asvspoof2021_la_eval", "asvspoof2021_df_eval"})


def _extract_dotted_metric(obj: dict[str, Any], key_path: str) -> float | None:
    cur: Any = obj
    for part in key_path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    if cur is None:
        return None
    val = float(cur)
    return val if math.isfinite(val) else None


def resolve_split_manifest(
    split_name: str,
    manifest_root: Path = DEFAULT_MANIFEST_ROOT,
    explicit_path: str | None = None,
    suite_outputs_root: Path = DEFAULT_SUITE_OUTPUTS_ROOT,
) -> Path:
    if explicit_path:
        ep = Path(explicit_path)
        if ep.is_file():
            return ep
        # Preserve relative directory structure (e.g. outputs/loc50hz/..., outputs/triad/eval/...)
        # before ever falling back to bare filename so triad source manifests are never silently
        # shadowed by unlabeled detection manifests in assets/manifests/.
        for base in (manifest_root, suite_outputs_root):
            cand = base / ep
            if cand.is_file():
                return cand
        if ep.parent == Path("."):
            cand = manifest_root / ep.name
            if cand.is_file():
                return cand
        raise FileNotFoundError(
            f"Explicit manifest {explicit_path!r} for split={split_name!r} not found "
            f"(checked cwd, {manifest_root}, {suite_outputs_root})"
        )
    for name in (f"{split_name}.jsonl", f"{split_name}_arena_eval.jsonl"):
        p = manifest_root / name
        if p.is_file():
            return p
    raise FileNotFoundError(f"Manifest for split={split_name!r} not found under {manifest_root}")


def load_suite_toml(suite_name_or_path: str | Path) -> dict[str, Any]:
    p = Path(suite_name_or_path)
    if not p.is_file():
        stem = str(suite_name_or_path).removesuffix(".toml")
        for cand_name in (f"{stem}.toml", f"{stem}_v1.toml"):
            cand = DEFAULT_SUITE_DIR / cand_name
            if cand.is_file():
                p = cand
                break
    if not p.is_file():
        raise FileNotFoundError(f"Suite TOML not found: {suite_name_or_path}")
    return tomllib.loads(p.read_text(encoding="utf-8"))


def _compute_split_metrics(
    *,
    split_name: str,
    manifest_path: Path,
    infer_elapsed_s: float,
    utt_ids: Sequence[str],
    raw_scores: np.ndarray,
    labels: np.ndarray,
    calibrator: ScoreCalibrator | None,
    limit: int,
    run_official_asvspoof21: bool,
    la_keys_dir: Path,
    df_keys_dir: Path,
    reg_frame_logits: list[np.ndarray] | None = None,
    reg_frame_targets: list[np.ndarray] | None = None,
    src_rows: list[dict[str, Any]] | None = None,
    method_vocab: Sequence[str] | None = None,
    return_per_utt_scores: bool = False,
) -> dict[str, Any]:
    """Pure CPU metric scoring for a gathered split (safe to run in a background thread)."""
    t_score0 = time.perf_counter()
    raw_scores_f64 = np.asarray(raw_scores, dtype=np.float64)
    labels_i64 = np.asarray(labels, dtype=np.int64)
    scores_f64 = calibrator.transform(raw_scores_f64) if calibrator is not None else raw_scores_f64

    det_res = detection_metrics(scores_f64, labels_i64)
    if calibrator is None or calibrator.scale > 0.0:
        det_res["raw_eer_pct"] = float(det_res.get("eer_pct", float("nan")))
    elif int(det_res.get("n_bonafide", 0)) > 0 and int(det_res.get("n_spoof", 0)) > 0:
        det_res["raw_eer_pct"] = float(100.0 * eer(raw_scores_f64, labels_i64))
    else:
        det_res["raw_eer_pct"] = float("nan")

    out: dict[str, Any] = {
        "split": split_name,
        "manifest_path": str(manifest_path),
        "n": int(labels_i64.size),
        "elapsed_s": 0.0,
        "detection": det_res,
    }

    if run_official_asvspoof21 and split_name in OFFICIAL_ASVSPOOF21_SPLITS and limit == 0:
        utt_map = {str(u): float(s) for u, s in zip(utt_ids, scores_f64.tolist(), strict=True)}
        off = official_asvspoof2021_metrics(
            utt_map, split_name, la_keys_dir=la_keys_dir, df_keys_dir=df_keys_dir
        )
        out["official"] = off
        out["headline_eer_pct"] = float(off["official_eer_pct"])
    else:
        out["headline_eer_pct"] = float(det_res.get("eer_pct", float("nan")))

    # Optional 50 Hz localization metrics.
    if reg_frame_logits and reg_frame_targets:
        out["region"] = localization_50hz_metrics(reg_frame_logits, reg_frame_targets)

    # Optional closed-set & open-set source tracking metrics.
    if src_rows and method_vocab:
        src_logits = np.stack([r["source_logits"] for r in src_rows], axis=0)
        true_sys = [r["source_system"] for r in src_rows]
        closed = closed_set_source_metrics(src_logits, true_sys, method_vocab)
        vocab_set = set(method_vocab)
        spoof_idx = [i for i, r in enumerate(src_rows) if int(r["label"]) == 1 and r["source_system"]]
        if spoof_idx:
            seen_mask = np.array([str(src_rows[i]["source_system"]) in vocab_set for i in spoof_idx], dtype=bool)
            os_scores = np.array([float(src_rows[i]["source_open_set_score"]) for i in spoof_idx], dtype=np.float64)
            v2i = {v: k for k, v in enumerate(method_vocab)}
            pred_ids = np.argmax(src_logits[spoof_idx], axis=1)
            correct_seen = np.array(
                [
                    (str(src_rows[i]["source_system"]) in v2i)
                    and (int(pred_ids[j]) == v2i[str(src_rows[i]["source_system"])])
                    for j, i in enumerate(spoof_idx)
                ],
                dtype=bool,
            )
            open_m = open_set_source_metrics(os_scores, seen_mask, pred_correct_on_seen=correct_seen)
        else:
            open_m = {}
        out["attribution"] = {"closed_set": closed, "open_set": open_m}

    if return_per_utt_scores:
        out["per_utt_raw_scores"] = {
            str(u): float(s) for u, s in zip(utt_ids, raw_scores_f64.tolist(), strict=True)
        }

    out["elapsed_s"] = round(float(infer_elapsed_s) + (time.perf_counter() - t_score0), 2)
    return out


def _evaluate_split_inference(
    model: torch.nn.Module,
    split_name: str,
    *,
    ctx: DistContext,
    manifest_root: Path = DEFAULT_MANIFEST_ROOT,
    explicit_manifest: str | None = None,
    pcm_roots: Sequence[str | Path] = (DEFAULT_HOT_PCM_ROOT, DEFAULT_COLD_PCM_ROOT),
    store_registry: str | Path | None = DEFAULT_STORE_REGISTRY,
    eval_cache_root: str | Path | None = DEFAULT_EVAL_CACHE_ROOT,
    chunk_samples: int = 64000,
    hop_samples: int = 32000,
    chunk_batch_size: int = 16,
    batch_size_4s: int = 128,
    num_workers: int = 4,
    fast_eval: bool = True,
    fixed_frame_buckets: tuple[int, ...] | None = DEFAULT_FIXED_FRAME_BUCKETS,
    compile_eval: bool = False,
    compile_mode: str = "default",
    bf16_weights: bool = False,
    pad_tail_to_static: bool | None = None,
    limit: int = 0,
    use_bf16: bool = True,
    calibrator: ScoreCalibrator | None = None,
    method_vocab: Sequence[str] | None = None,
    run_official_asvspoof21: bool = True,
    la_keys_dir: Path = DEFAULT_21LA_KEYS_DIR,
    df_keys_dir: Path = DEFAULT_21DF_KEYS_DIR,
    return_per_utt_scores: bool = False,
) -> Callable[[], dict[str, Any]] | None:
    """Run distributed inference + gather for one split and return a CPU scoring callable on rank 0."""
    t0 = time.perf_counter()
    manifest_path = resolve_split_manifest(split_name, manifest_root=manifest_root, explicit_path=explicit_manifest)

    use_fast_path = (
        bool(fast_eval)
        and not getattr(model, "enable_region", False)
        and not getattr(model, "enable_source", False)
        and callable(getattr(model, "inference_detection_fast", None))
    )

    if use_fast_path:
        plan = FastEvalSplitPlan.build(
            manifest_path,
            store_name=split_name,
            rank=ctx.rank,
            world_size=ctx.world_size,
            limit=limit,
            chunk_samples=chunk_samples,
            hop_samples=hop_samples,
            pcm_roots=pcm_roots,
            store_registry_path=store_registry,
            eval_cache_root=eval_cache_root,
        )
        n_local = len(plan)
        local_raw_scores = np.full((n_local,), -np.inf, dtype=np.float64)
        local_chunk_hits = np.zeros((n_local,), dtype=np.int64)
        amp_enabled = bool(use_bf16 and ctx.device.type == "cuda" and not bf16_weights)

        model.eval()
        if callable(getattr(model, "prepare_fast_eval", None)):
            already_prepared = (
                bool(getattr(model, "_fast_eval_prepared", False))
                and bool(getattr(model, "_fast_eval_compiled", False)) == bool(compile_eval)
                and (
                    not compile_eval
                    or getattr(model, "_fast_eval_compile_mode", None) == str(compile_mode)
                )
                and bool(getattr(model, "_encoder_cast_to_bf16", False)) == bool(bf16_weights)
            )
            if not already_prepared:
                model.prepare_fast_eval(  # type: ignore[operator]
                    compile_encoder=compile_eval,
                    compile_mode=compile_mode,
                    bf16_weights=bf16_weights,
                )

        effective_pad_tail = bool(pad_tail_to_static) if pad_tail_to_static is not None else False
        if n_local > 0:
            loader = build_fast_eval_dataloader(
                plan,
                batch_size_4s=batch_size_4s,
                num_workers=num_workers,
                pin_memory=(ctx.device.type == "cuda"),
                fixed_frame_buckets=fixed_frame_buckets,
                pad_tail_to_static=effective_pad_tail,
                min_utts_for_workers=256,
            )
            with torch.no_grad():
                for batch in loader:
                    wavs = batch["wav"].to(ctx.device, non_blocking=True)
                    wav_lens = batch["wav_len"].to(ctx.device, non_blocking=True)
                    all_valid = bool(batch["all_valid"])
                    is_static_batch = bool(batch.get("is_static_batch", True))
                    with torch.autocast(
                        device_type=ctx.device.type,
                        dtype=torch.bfloat16,
                        enabled=amp_enabled,
                    ):
                        logits = model.inference_detection_fast(  # type: ignore[operator]
                            wavs,
                            wav_lens,
                            all_valid=all_valid,
                            allow_compiled=is_static_batch,
                        )
                    logits_np = logits.float().cpu().numpy().astype(np.float64, copy=False)
                    utt_idx_np = batch["utt_idx"].numpy()
                    valid_rows = utt_idx_np >= 0
                    if not np.all(valid_rows):
                        utt_idx_np = utt_idx_np[valid_rows]
                        logits_np = logits_np[valid_rows]
                    if utt_idx_np.size > 0:
                        np.maximum.at(local_raw_scores, utt_idx_np, logits_np)
                        np.add.at(local_chunk_hits, utt_idx_np, 1)

            if np.any(local_chunk_hits < 1):
                n_missing = int(np.sum(local_chunk_hits < 1))
                raise RuntimeError(
                    f"Fast eval chunk coverage failure on rank {ctx.rank} for split={split_name!r}: "
                    f"{n_missing}/{n_local} assigned utterances received 0 chunks"
                )
            if not np.array_equal(local_chunk_hits, plan.rank_chunk_counts):
                n_mismatch = int(np.sum(local_chunk_hits != plan.rank_chunk_counts))
                raise RuntimeError(
                    f"Fast eval chunk count mismatch on rank {ctx.rank} for split={split_name!r}: "
                    f"{n_mismatch}/{n_local} utterances differed from planned chunk counts"
                )

        if ctx.is_distributed and dist.is_initialized():
            local_cnt = torch.tensor([n_local], dtype=torch.int64, device=ctx.device)
            all_cnts = [torch.zeros((1,), dtype=torch.int64, device=ctx.device) for _ in range(ctx.world_size)]
            dist.all_gather(all_cnts, local_cnt)
            counts = [int(c.item()) for c in all_cnts]
            max_n = max(counts) if counts else 0

            idx_gather: list[torch.Tensor] | None = None
            score_gather: list[torch.Tensor] | None = None
            if max_n > 0:
                idx_send = torch.full((max_n,), -1, dtype=torch.int64, device=ctx.device)
                score_send = torch.zeros((max_n,), dtype=torch.float64, device=ctx.device)
                if n_local > 0:
                    idx_send[:n_local] = torch.from_numpy(
                        np.ascontiguousarray(plan.rank_global_indices, dtype=np.int64)
                    ).to(ctx.device)
                    score_send[:n_local] = torch.from_numpy(
                        np.ascontiguousarray(local_raw_scores, dtype=np.float64)
                    ).to(ctx.device)
                if ctx.is_main:
                    idx_gather = [
                        torch.empty((max_n,), dtype=torch.int64, device=ctx.device)
                        for _ in range(ctx.world_size)
                    ]
                    score_gather = [
                        torch.empty((max_n,), dtype=torch.float64, device=ctx.device)
                        for _ in range(ctx.world_size)
                    ]
                dist.gather(idx_send, gather_list=idx_gather, dst=0)
                dist.gather(score_send, gather_list=score_gather, dst=0)

            if not ctx.is_main:
                return None

            all_raw_scores = np.full((plan.total_utts,), -np.inf, dtype=np.float64)
            seen_global = np.zeros((plan.total_utts,), dtype=bool)
            if max_n > 0:
                assert idx_gather is not None and score_gather is not None
                for r, cnt in enumerate(counts):
                    if cnt <= 0:
                        continue
                    g_idx = idx_gather[r][:cnt].cpu().numpy()
                    g_scr = score_gather[r][:cnt].cpu().numpy()
                    all_raw_scores[g_idx] = g_scr
                    seen_global[g_idx] = True
            if not np.all(seen_global):
                n_unseen = int(np.sum(~seen_global))
                raise RuntimeError(
                    f"Fast eval distributed gather missing {n_unseen}/{plan.total_utts} "
                    f"utterances for split={split_name!r}"
                )
        else:
            if not ctx.is_main:
                return None
            if n_local != plan.total_utts:
                raise RuntimeError(
                    f"Fast eval single-rank coverage mismatch for split={split_name!r}: "
                    f"got {n_local} != expected {plan.total_utts}"
                )
            all_raw_scores = np.full((plan.total_utts,), -np.inf, dtype=np.float64)
            if n_local > 0:
                all_raw_scores[plan.rank_global_indices] = local_raw_scores

        infer_elapsed_s = time.perf_counter() - t0
        all_utt_ids = plan.all_utt_ids
        all_labels = plan.all_labels
        return lambda: _compute_split_metrics(
            split_name=split_name,
            manifest_path=manifest_path,
            infer_elapsed_s=infer_elapsed_s,
            utt_ids=all_utt_ids,
            raw_scores=all_raw_scores,
            labels=all_labels,
            calibrator=calibrator,
            limit=limit,
            run_official_asvspoof21=run_official_asvspoof21,
            la_keys_dir=la_keys_dir,
            df_keys_dir=df_keys_dir,
            return_per_utt_scores=return_per_utt_scores,
        )

    # Legacy / Triad fallback (used when enable_region=True, enable_source=True, or fast_eval=False).
    ds = EvalManifestDataset(
        manifest_path,
        store_name=split_name,
        rank=ctx.rank,
        world_size=ctx.world_size,
        limit=limit,
        pcm_roots=pcm_roots,
        store_registry_path=store_registry,
    )

    model.eval()
    local_rows: list[dict[str, Any]] = []
    grid = W2VBertFrameGrid()

    for i in range(len(ds)):
        item = ds[i]
        res = infer_utterance_chunked(
            model,  # type: ignore[arg-type]
            item["wav"],
            chunk_samples=chunk_samples,
            hop_samples=hop_samples,
            chunk_batch_size=chunk_batch_size,
            device=ctx.device,
            use_bf16=use_bf16,
        )
        raw_score = float(res.det_logit)
        rec: dict[str, Any] = {
            "utt": item["utt"],
            "label": int(item["label"]),
            "raw_score": raw_score,
            "num_chunks": int(res.num_chunks),
            "source_system": item["source_system"],
        }
        if res.frame_logits is not None and item["region_spans"] is not None:
            spans = [(float(a), float(b)) for a, b in item["region_spans"]]
            ft, _ = grid.rasterize_spans(int(item["wav_len"]), spans, default_label=float(item["label"]))
            t_min = min(int(res.frame_logits.shape[0]), int(ft.shape[0]))
            rec["frame_logits"] = res.frame_logits[:t_min].numpy().astype(np.float32)
            rec["frame_targets"] = ft[:t_min].astype(np.float32)
        if res.source_logits is not None:
            rec["source_logits"] = res.source_logits.numpy().astype(np.float32)
            rec["source_alpha_conf"] = res.source_alpha_conf
            rec["source_open_set_score"] = res.source_open_set_score
        local_rows.append(rec)
    ds.close()

    if ctx.is_distributed and dist.is_initialized():
        gathered: list[list[dict[str, Any]] | None] = [None for _ in range(ctx.world_size)]
        dist.all_gather_object(gathered, local_rows)
        all_rows = [r for part in gathered if part for r in part]
    else:
        all_rows = local_rows

    if not ctx.is_main:
        return None

    infer_elapsed_s = time.perf_counter() - t0
    utt_ids = [str(r["utt"]) for r in all_rows]
    raw_scores = np.array([r["raw_score"] for r in all_rows], dtype=np.float64)
    labels = np.array([r["label"] for r in all_rows], dtype=np.int64)
    reg_rows = [r for r in all_rows if "frame_logits" in r and "frame_targets" in r]
    reg_frame_logits = [r["frame_logits"] for r in reg_rows] if reg_rows else None
    reg_frame_targets = [r["frame_targets"] for r in reg_rows] if reg_rows else None
    src_rows = [r for r in all_rows if "source_logits" in r] or None

    return lambda: _compute_split_metrics(
        split_name=split_name,
        manifest_path=manifest_path,
        infer_elapsed_s=infer_elapsed_s,
        utt_ids=utt_ids,
        raw_scores=raw_scores,
        labels=labels,
        calibrator=calibrator,
        limit=limit,
        run_official_asvspoof21=run_official_asvspoof21,
        la_keys_dir=la_keys_dir,
        df_keys_dir=df_keys_dir,
        reg_frame_logits=reg_frame_logits,
        reg_frame_targets=reg_frame_targets,
        src_rows=src_rows,
        method_vocab=method_vocab,
        return_per_utt_scores=return_per_utt_scores,
    )


def evaluate_split(
    model: torch.nn.Module,
    split_name: str,
    *,
    ctx: DistContext,
    manifest_root: Path = DEFAULT_MANIFEST_ROOT,
    explicit_manifest: str | None = None,
    pcm_roots: Sequence[str | Path] = (DEFAULT_HOT_PCM_ROOT, DEFAULT_COLD_PCM_ROOT),
    store_registry: str | Path | None = DEFAULT_STORE_REGISTRY,
    eval_cache_root: str | Path | None = DEFAULT_EVAL_CACHE_ROOT,
    chunk_samples: int = 64000,
    hop_samples: int = 32000,
    chunk_batch_size: int = 16,
    batch_size_4s: int = 128,
    num_workers: int = 4,
    fast_eval: bool = True,
    fixed_frame_buckets: tuple[int, ...] | None = DEFAULT_FIXED_FRAME_BUCKETS,
    compile_eval: bool = False,
    compile_mode: str = "default",
    bf16_weights: bool = False,
    pad_tail_to_static: bool | None = None,
    limit: int = 0,
    use_bf16: bool = True,
    calibrator: ScoreCalibrator | None = None,
    method_vocab: Sequence[str] | None = None,
    run_official_asvspoof21: bool = True,
    la_keys_dir: Path = DEFAULT_21LA_KEYS_DIR,
    df_keys_dir: Path = DEFAULT_21DF_KEYS_DIR,
    return_per_utt_scores: bool = False,
) -> dict[str, Any]:
    """Distributed chunked evaluation of a single official split."""
    score_fn = _evaluate_split_inference(
        model,
        split_name,
        ctx=ctx,
        manifest_root=manifest_root,
        explicit_manifest=explicit_manifest,
        pcm_roots=pcm_roots,
        store_registry=store_registry,
        eval_cache_root=eval_cache_root,
        chunk_samples=chunk_samples,
        hop_samples=hop_samples,
        chunk_batch_size=chunk_batch_size,
        batch_size_4s=batch_size_4s,
        num_workers=num_workers,
        fast_eval=fast_eval,
        fixed_frame_buckets=fixed_frame_buckets,
        compile_eval=compile_eval,
        compile_mode=compile_mode,
        bf16_weights=bf16_weights,
        pad_tail_to_static=pad_tail_to_static,
        limit=limit,
        use_bf16=use_bf16,
        calibrator=calibrator,
        method_vocab=method_vocab,
        run_official_asvspoof21=run_official_asvspoof21,
        la_keys_dir=la_keys_dir,
        df_keys_dir=df_keys_dir,
        return_per_utt_scores=return_per_utt_scores,
    )
    if score_fn is None:
        return {}
    return score_fn()


def _finalize_split_summary_fields(
    res: dict[str, Any],
    sp: Mapping[str, Any],
) -> tuple[float, float | None]:
    h_eer = float(res.get("headline_eer_pct", float("nan")))
    m_key = str(sp.get("metric_key", ""))
    # Map TOML attribution.macro_f1_pct -> attribution.closed_set.macro_f1_pct
    if m_key == "attribution.macro_f1_pct":
        m_key = "attribution.closed_set.macro_f1_pct"
    if m_key == "official.official_eer_pct" and "official" not in res:
        m_val: float | None = h_eer if math.isfinite(h_eer) else None
    elif m_key:
        m_val = _extract_dotted_metric(res, m_key)
    else:
        m_val = h_eer if math.isfinite(h_eer) else None
    res["primary_metric_key"] = m_key or "headline_eer_pct"
    res["primary_metric_val"] = m_val
    return h_eer, m_val


def run_suite_evaluation(
    ckpt_path: str | Path,
    *,
    ctx: DistContext,
    suite: str = "df_arena14",
    splits: Sequence[str] | None = None,
    manifest_root: Path = DEFAULT_MANIFEST_ROOT,
    pcm_roots: Sequence[str | Path] = (DEFAULT_HOT_PCM_ROOT, DEFAULT_COLD_PCM_ROOT),
    store_registry: str | Path | None = DEFAULT_STORE_REGISTRY,
    eval_cache_root: str | Path | None = DEFAULT_EVAL_CACHE_ROOT,
    calibrator_path: str | Path | None = None,
    chunk_samples: int = 64000,
    hop_samples: int = 32000,
    batch_size_4s: int = 128,
    num_workers: int = 4,
    fast_eval: bool = True,
    fixed_frame_buckets: tuple[int, ...] | None = DEFAULT_FIXED_FRAME_BUCKETS,
    compile_eval: bool = False,
    compile_mode: str = "default",
    bf16_weights: bool = False,
    use_bf16: bool = True,
    limit: int = 0,
    out_json: str | Path | None = None,
) -> dict[str, Any]:
    logger = setup_logger("u_ssl_eval", rank=ctx.rank)
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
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
    num_methods = len(method_vocab) if method_vocab else 238

    model = build_model_from_config(cfg, num_source_classes=num_methods)
    state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state_dict, strict=True)
    del state_dict, ckpt
    model = model.to(ctx.device)
    model.eval()
    if (
        bool(fast_eval)
        and not getattr(model, "enable_region", False)
        and not getattr(model, "enable_source", False)
        and callable(getattr(model, "prepare_fast_eval", None))
    ):
        model.prepare_fast_eval(
            compile_encoder=compile_eval,
            compile_mode=compile_mode,
            bf16_weights=bf16_weights,
        )

    calibrator = ScoreCalibrator.load_json(calibrator_path) if calibrator_path else None

    if splits:
        split_specs = [{"name": s, "manifest_path": None} for s in splits]
        suite_id = "custom"
        suite_primary_metric = "eer_pct"
    else:
        suite_cfg = load_suite_toml(suite)
        suite_meta = suite_cfg.get("suite", {})
        suite_id = str(suite_meta.get("id", suite))
        suite_primary_metric = str(suite_meta.get("primary_metric", "eer_pct"))
        split_specs = list(suite_cfg.get("splits", []))

    pending_futures: list[tuple[dict[str, Any], Future[dict[str, Any]]]] = []
    executor: ThreadPoolExecutor | None = ThreadPoolExecutor(max_workers=1) if ctx.is_main else None
    summary: dict[str, Any] = {}
    try:
        for sp in split_specs:
            # Fail fast if an earlier background scoring task raised an exception.
            if ctx.is_main:
                for _, done_fut in pending_futures:
                    if done_fut.done():
                        exc = done_fut.exception()
                        if exc is not None:
                            raise exc

            sp_name = str(sp["name"])
            if ctx.is_main:
                logger.info("Evaluating split=%s (suite=%s)...", sp_name, suite_id)
            score_fn = _evaluate_split_inference(
                model,
                sp_name,
                ctx=ctx,
                manifest_root=manifest_root,
                explicit_manifest=sp.get("manifest_path"),
                pcm_roots=pcm_roots,
                store_registry=store_registry,
                eval_cache_root=eval_cache_root,
                chunk_samples=chunk_samples,
                hop_samples=hop_samples,
                batch_size_4s=batch_size_4s,
                num_workers=num_workers,
                fast_eval=fast_eval,
                fixed_frame_buckets=fixed_frame_buckets,
                compile_eval=compile_eval,
                compile_mode=compile_mode,
                bf16_weights=bf16_weights,
                limit=limit,
                use_bf16=use_bf16,
                calibrator=calibrator,
                method_vocab=method_vocab,
            )
            if ctx.is_main and score_fn is not None:
                assert executor is not None

                def _score_and_log(
                    fn: Callable[[], dict[str, Any]] = score_fn,
                    sp_info: dict[str, Any] = sp,
                    name: str = sp_name,
                ) -> dict[str, Any]:
                    res = fn()
                    h_eer, m_val = _finalize_split_summary_fields(res, sp_info)
                    logger.info(
                        "Split %-26s | n=%6d | %s=%s | EER=%.3f%% | time=%.1fs",
                        name,
                        res.get("n", 0),
                        res["primary_metric_key"],
                        f"{m_val:.3f}" if m_val is not None else "n/a",
                        h_eer,
                        res.get("elapsed_s", 0.0),
                    )
                    return res

                pending_futures.append((sp, executor.submit(_score_and_log)))

        if ctx.is_main:
            per_split: dict[str, Any] = {}
            headline_eers: list[float] = []
            primary_vals: list[float] = []
            for sp, fut in pending_futures:
                sp_name = str(sp["name"])
                res = fut.result()
                per_split[sp_name] = res
                h_eer = float(res.get("headline_eer_pct", float("nan")))
                if math.isfinite(h_eer):
                    headline_eers.append(h_eer)
                m_val = res.get("primary_metric_val")
                if m_val is not None:
                    primary_vals.append(float(m_val))

            mean_eer = float(np.mean(headline_eers)) if headline_eers else float("nan")
            mean_primary = float(np.mean(primary_vals)) if primary_vals else float("nan")
            summary = {
                "ckpt": str(ckpt_path),
                "suite": suite_id,
                "primary_metric": suite_primary_metric,
                "mean_primary_metric": mean_primary,
                "num_splits_evaluated": len(per_split),
                "mean_headline_eer_pct": mean_eer,
                "splits": per_split,
            }
            logger.info(
                "Suite %s complete | mean_%s=%.3f | mean_headline_eer_pct=%.3f%%",
                suite_id,
                suite_primary_metric,
                mean_primary,
                mean_eer,
            )
            if out_json is not None:
                p = Path(out_json)
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    except BaseException:
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)
        raise
    finally:
        if executor is not None:
            executor.shutdown(wait=True)

    barrier(ctx)
    return summary
