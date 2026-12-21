"""Chunked long-utterance inference with max verdict and precision-weighted Gaussian product fusion.

For utterances with ``num_samples > chunk_samples``:
  1. Splits into overlapping chunks ``(start_k, end_k)`` covering ``[0, N)``.
  2. Detection verdict fusion: ``max_k det_logit_k`` (any-spoof semantics for partial spoofs).
  3. Embedding fusion: exact closed-form diagonal Gaussian product:
       ``prec_fused = sum_k (1 / var_k)``
       ``var_fused  = 1 / prec_fused``
       ``mu_fused   = var_fused * sum_k (mu_k / var_k)``
  4. Optional 50 Hz frame-logit stitching: max-overlap stitching onto the full utterance grid.
  5. Optional source logits & open-set confidence factor computed from ``(mu_fused, var_fused)``.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from u_ssl_antispoof.data.temporal import W2VBertFrameGrid, compute_chunk_bounds
from u_ssl_antispoof.frontends.seamless_fbank import MIN_SAMPLES
from u_ssl_antispoof.models.antispoof_model import USSLAntiSpoofModel


@dataclass
class UtteranceInferenceResult:
    det_logit: float
    det_logit_mean: float
    num_chunks: int
    embedding: torch.Tensor              # [D]
    embedding_var: torch.Tensor          # [D]
    frame_logits: torch.Tensor | None    # [T_full] if enable_region
    source_logits: torch.Tensor | None   # [C] if enable_source
    source_alpha_conf: float | None
    source_open_set_score: float | None
    source_embedding: torch.Tensor | None = None  # [D] spoof-conditioned fused source embedding when enabled


def fuse_gaussian_embeddings(
    mus: torch.Tensor,
    variances: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact diagonal Gaussian product fusion over ``K`` chunks ``[K, D] -> ([D], [D])``."""
    if mus.ndim != 2 or variances.ndim != 2 or mus.shape != variances.shape:
        raise ValueError(f"Expected matching [K, D] tensors, got {tuple(mus.shape)} vs {tuple(variances.shape)}")
    v = variances.float().clamp_min(float(eps))
    prec = 1.0 / v  # [K, D]
    prec_sum = prec.sum(dim=0).clamp_min(float(eps))  # [D]
    var_fused = 1.0 / prec_sum
    mu_fused = var_fused * (prec * mus.float()).sum(dim=0)
    return mu_fused, var_fused


@torch.no_grad()
def infer_utterance_chunked(
    model: USSLAntiSpoofModel,
    wav: torch.Tensor,
    *,
    chunk_samples: int = 64000,
    hop_samples: int = 32000,
    chunk_batch_size: int = 16,
    device: torch.device | None = None,
    use_bf16: bool = True,
) -> UtteranceInferenceResult:
    """Run margin-free inference on an arbitrary-length 1D waveform with chunked fusion."""
    if wav.ndim != 1:
        wav = wav.reshape(-1)
    n_smp = int(wav.shape[0])
    if n_smp < MIN_SAMPLES:
        wav = torch.nn.functional.pad(wav, (0, MIN_SAMPLES - n_smp), value=0.0)
        n_smp = MIN_SAMPLES

    dev = device if device is not None else next(model.parameters()).device
    bounds = compute_chunk_bounds(
        n_smp, chunk_samples=chunk_samples, hop_samples=hop_samples, min_samples=MIN_SAMPLES
    )

    det_logits_all: list[torch.Tensor] = []
    mus_all: list[torch.Tensor] = []
    src_mus_all: list[torch.Tensor] = []
    vars_all: list[torch.Tensor] = []
    chunk_frame_logits: list[tuple[int, int, torch.Tensor]] = []

    amp_enabled = bool(use_bf16 and dev.type == "cuda")

    for b0 in range(0, len(bounds), max(1, int(chunk_batch_size))):
        sub_bounds = bounds[b0 : b0 + max(1, int(chunk_batch_size))]
        max_c = max(e - s for s, e in sub_bounds)
        c_wavs = torch.zeros((len(sub_bounds), max_c), dtype=torch.float32, device=dev)
        c_lens = torch.zeros((len(sub_bounds),), dtype=torch.long, device=dev)
        for i, (s, e) in enumerate(sub_bounds):
            seg = wav[s:e]
            c_wavs[i, : e - s] = seg.to(device=dev, dtype=torch.float32)
            c_lens[i] = e - s

        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp_enabled):
            out = model.inference(c_wavs, c_lens)

        det_logits_all.append(out["det_logits"].float().cpu())
        mus_all.append(out["embedding"].float().cpu())
        vars_all.append(out["embedding_var"].float().cpu())
        if "source_embedding" in out:
            src_mus_all.append(out["source_embedding"].float().cpu())

        if "frame_logits" in out:
            fl = out["frame_logits"].float().cpu()
            fm = out["frame_mask"].bool().cpu()
            for i, (s, e) in enumerate(sub_bounds):
                n_val = int(fm[i].sum().item())
                chunk_frame_logits.append((s, e, fl[i, :n_val]))

    det_cat = torch.cat(det_logits_all, dim=0)  # [K]
    mu_cat = torch.cat(mus_all, dim=0)          # [K, D]
    var_cat = torch.cat(vars_all, dim=0)        # [K, D]

    det_max = float(det_cat.max().item())
    det_mean = float(det_cat.mean().item())
    mu_fused, var_fused = fuse_gaussian_embeddings(mu_cat, var_cat)

    stitched_frames: torch.Tensor | None = None
    if chunk_frame_logits:
        grid = W2VBertFrameGrid()
        t_full = grid.num_valid_frames(n_smp)
        stitched = torch.full((t_full,), float("-inf"), dtype=torch.float32)
        filled = torch.zeros((t_full,), dtype=torch.bool)
        for s_smp, _e_smp, fl_vec in chunk_frame_logits:
            f0 = s_smp // grid.hop_samples
            t_c = int(fl_vec.shape[0])
            f1 = min(f0 + t_c, t_full)
            if f1 > f0:
                sl = fl_vec[: f1 - f0]
                stitched[f0:f1] = torch.maximum(stitched[f0:f1], sl)
                filled[f0:f1] = True
        stitched = torch.where(filled, stitched, torch.zeros_like(stitched))
        stitched_frames = stitched

    source_logits: torch.Tensor | None = None
    source_embed_fused: torch.Tensor | None = None
    alpha_conf: float | None = None
    open_set_score: float | None = None
    if model.source_head is not None:
        if src_mus_all:
            src_mu_cat = torch.cat(src_mus_all, dim=0)  # [K, D]
            source_embed_fused, _ = fuse_gaussian_embeddings(src_mu_cat, var_cat)
        else:
            source_embed_fused = mu_fused
        mu_dev = source_embed_fused.unsqueeze(0).to(device=dev)
        var_dev = var_fused.unsqueeze(0).to(device=dev)
        source_logits = model.source_head.inference_logits(mu_dev, var_dev).squeeze(0).float().cpu()
        os_info = model.source_head.open_set_confidence(mu_dev, var_dev)
        alpha_conf = float(os_info["alpha_conf"].item())
        open_set_score = float(os_info["open_set_score"].item())

    return UtteranceInferenceResult(
        det_logit=det_max,
        det_logit_mean=det_mean,
        num_chunks=len(bounds),
        embedding=mu_fused,
        embedding_var=var_fused,
        frame_logits=stitched_frames,
        source_logits=source_logits,
        source_alpha_conf=alpha_conf,
        source_open_set_score=open_set_score,
        source_embedding=source_embed_fused,
    )
