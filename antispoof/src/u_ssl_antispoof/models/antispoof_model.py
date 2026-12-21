"""Unified single-forward DDP anti-spoofing model: W2V-BERT 2.0 + GaussianDiag + Pluggable Heads."""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from u_ssl_antispoof.frontends.w2vbert import DEFAULT_W2VBERT_DIR, W2VBertFrontend
from u_ssl_antispoof.models.detection_heads import (
    BaseDetectionHead,
    LinearDetectionHead,
    MSEp2sgradHead,
    OCSoftmaxHead,
    ProbitBCEHead,
    build_detection_head,
)
from u_ssl_antispoof.models.gaussian_diag import GaussianDiag
from u_ssl_antispoof.models.region_head import FrameTCNRegionHead
from u_ssl_antispoof.models.source_head import (
    ArcMarginInterTopKSubcenterUncertaintyHead,
    safe_spoof_weighted_pool,
)


class USSLAntiSpoofModel(nn.Module):
    """Unified W2V-BERT 2.0 + GaussianDiag anti-spoofing model supporting Detection-only and Triad modes.

    All heads execute inside a single ``forward()`` call so PyTorch DDP sees 0 unused parameters
    in both Stage 1 (frozen W2V-BERT) and Stage 2/3 (joint fine-tuning with gradient checkpointing).
    """

    def __init__(
        self,
        *,
        w2vbert_path: str = DEFAULT_W2VBERT_DIR,
        frozen_frontend: bool = True,
        gradient_checkpointing: bool = False,
        layerdrop: float = 0.0,
        load_pretrained_frontend: bool = True,
        custom_w2vbert_config: Any = None,
        fast_encoder: bool = True,
        # GaussianDiag pooling args
        head_num: int = 64,
        embed_dim: int = 256,
        compression_dim: int = 128,
        pooling_head_chunk_size: int = 8,
        pooling_checkpoint: bool = True,
        # Pluggable detection head
        detection_head_type: str = "probit_bce",
        detection_head_args: dict[str, Any] | None = None,
        # Optional 50 Hz localization head
        enable_region: bool = False,
        region_head_args: dict[str, Any] | None = None,
        # Optional 238-class source attribution head
        enable_source: bool = False,
        num_source_classes: int = 238,
        source_head_args: dict[str, Any] | None = None,
        use_spoof_weighted_source: bool = False,
    ) -> None:
        super().__init__()
        self.enable_region = bool(enable_region)
        self.enable_source = bool(enable_source)
        self.use_spoof_weighted_source = bool(use_spoof_weighted_source and enable_region and enable_source)

        self.frontend = W2VBertFrontend(
            model_path=w2vbert_path,
            frozen=frozen_frontend,
            gradient_checkpointing=gradient_checkpointing,
            layerdrop=layerdrop,
            load_pretrained=load_pretrained_frontend,
            custom_config=custom_w2vbert_config,
            fast_encoder=fast_encoder,
        )
        feat_dim = self.frontend.output_size()
        layer_num = self.frontend.num_hidden_states

        self.pooling = GaussianDiag(
            feat_dim=feat_dim,
            layer_num=layer_num,
            head_num=head_num,
            embed_dim=embed_dim,
            compression_dim=compression_dim,
            pooling_head_chunk_size=pooling_head_chunk_size,
            pooling_checkpoint=pooling_checkpoint,
        )

        self.detection_head: BaseDetectionHead = build_detection_head(
            detection_head_type,
            embed_dim,
            **(detection_head_args or {}),
        )

        if self.enable_region:
            r_args = dict(region_head_args or {})
            self.region_head: FrameTCNRegionHead | None = FrameTCNRegionHead(
                feat_dim=feat_dim,
                layer_num=layer_num,
                hidden_dim=int(r_args.get("hidden_dim", 256)),
                dilations=tuple(int(d) for d in r_args.get("dilations", (1, 2, 4))),
                kernel_size=int(r_args.get("kernel_size", 3)),
                dropout=float(r_args.get("dropout", 0.1)),
            )
        else:
            self.region_head = None

        if self.enable_source:
            s_args = dict(source_head_args or {})
            self.source_head: ArcMarginInterTopKSubcenterUncertaintyHead | None = (
                ArcMarginInterTopKSubcenterUncertaintyHead(
                    in_features=embed_dim,
                    num_classes=int(num_source_classes),
                    scale=float(s_args.get("scale", 32.0)),
                    margin=float(s_args.get("margin", 0.2)),
                    easy_margin=bool(s_args.get("easy_margin", False)),
                    subcenters=int(s_args.get("subcenters", 3)),
                    mp=float(s_args.get("mp", 0.06)),
                    k_top=int(s_args.get("k_top", 5)),
                    do_lm=bool(s_args.get("do_lm", False)),
                    use_uncertainty_scale=bool(s_args.get("use_uncertainty_scale", True)),
                    tau_la=float(s_args.get("tau_la", 1.0)),
                    bona_repulsion_margin=float(s_args.get("bona_repulsion_margin", 0.2)),
                    open_set_var_beta=float(s_args.get("open_set_var_beta", 1.0)),
                )
            )
            if self.use_spoof_weighted_source:
                self.spoof_cond_proj: nn.Module | None = nn.Linear(compression_dim, embed_dim)
            else:
                self.spoof_cond_proj = None
        else:
            self.source_head = None
            self.spoof_cond_proj = None

        # Plain Python fast-eval state (zero state_dict keys, cleared on train(True) / _apply).
        self._compiled_det_core_all_valid: Any = None
        self._compiled_det_core_masked: Any = None
        self._fast_eval_prepared: bool = False
        self._fast_eval_compiled: bool = False
        self._fast_eval_compile_mode: str | None = None
        self._encoder_cast_to_bf16: bool = False
        self._encoder_orig_dtype: torch.dtype | None = None

    def _clear_fast_eval_wrappers(self) -> None:
        self._compiled_det_core_all_valid = None
        self._compiled_det_core_masked = None
        self._fast_eval_prepared = False
        self._fast_eval_compiled = False
        self._fast_eval_compile_mode = None

    def train(self, mode: bool = True) -> USSLAntiSpoofModel:
        if mode:
            self._clear_fast_eval_wrappers()
            if self._encoder_cast_to_bf16 and self._encoder_orig_dtype is not None:
                self.frontend.encoder.to(dtype=self._encoder_orig_dtype)
                self._encoder_cast_to_bf16 = False
                self._encoder_orig_dtype = None
        return super().train(mode)

    def _apply(self, fn, recurse: bool = True):
        self._clear_fast_eval_wrappers()
        return super()._apply(fn, recurse=recurse)

    def prepare_fast_eval(
        self,
        *,
        compile_encoder: bool = False,
        compile_mode: str = "default",
        bf16_weights: bool = False,
    ) -> None:
        """Prepare eval-only caches and optional ``torch.compile`` wrappers for Detection-only fast eval.

        When ``bf16_weights=True``, casts only ``self.frontend.encoder`` parameters to
        ``torch.bfloat16`` (keeping ``fbank`` FP64 and ``pooling`` + ``detection_head`` FP32).
        This mode is intended for evaluation only; calling ``train(True)`` clears all compiled
        wrappers/caches and restores the encoder's original parameter dtype.
        """
        self.eval()
        self._clear_fast_eval_wrappers()
        self.frontend.invalidate_eval_cache()
        if hasattr(self.detection_head, "invalidate_eval_cache"):
            self.detection_head.invalidate_eval_cache()  # type: ignore[operator]

        if self.enable_region or self.enable_source:
            self._fast_eval_prepared = True
            return

        if bf16_weights:
            if not self._encoder_cast_to_bf16:
                first_param = next(self.frontend.encoder.parameters(), None)
                self._encoder_orig_dtype = first_param.dtype if first_param is not None else torch.float32
            self.frontend.encoder.to(dtype=torch.bfloat16)
            self._encoder_cast_to_bf16 = True
        elif self._encoder_cast_to_bf16 and self._encoder_orig_dtype is not None:
            self.frontend.encoder.to(dtype=self._encoder_orig_dtype)
            self._encoder_cast_to_bf16 = False
            self._encoder_orig_dtype = None

        self.frontend.prepare_fast_eval_caches()
        if isinstance(self.detection_head, ProbitBCEHead):
            self.detection_head.prepare_fast_eval_caches(self.pooling.pooling_fc.weight)

        self._fast_eval_prepared = True
        if compile_encoder:
            mode_str = str(compile_mode)
            self._compiled_det_core_all_valid = torch.compile(
                self._detection_core_all_valid,
                mode=mode_str,
                dynamic=False,
            )
            self._compiled_det_core_masked = torch.compile(
                self._detection_core_masked,
                mode=mode_str,
                dynamic=False,
            )
            self._fast_eval_compiled = True
            self._fast_eval_compile_mode = mode_str

    @property
    def projection(self) -> nn.Module | None:
        """WeDefense-compatible alias for MarginScheduler (points to source_head when enabled)."""
        return self.source_head

    def forward(
        self,
        wavs: torch.Tensor,
        wav_lens: torch.Tensor | None = None,
        *,
        labels: torch.Tensor | None = None,
        detect_mask: torch.Tensor | None = None,
        method_id: torch.Tensor | None = None,
        method_mask: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        hidden_states, frame_mask = self.frontend(wavs, wav_lens)
        pool_out = self.pooling(hidden_states, frame_mask)

        det_out = self.detection_head(
            pool_out.embedding,
            pool_out.embedding_var,
            labels=labels,
            detect_mask=detect_mask,
            var_bn=pool_out.var_bn,
            pooling_fc_weight=self.pooling.pooling_fc.weight,
        )

        result: dict[str, Any] = {
            "det_logits": det_out["logits"],
            "det_out": det_out,
            "embedding": pool_out.embedding,
            "embedding_var": pool_out.embedding_var,
            "frame_mask": frame_mask,
            "frame_logprec_mean": pool_out.frame_logprec_mean,
            "logprec_l2": pool_out.logprec_l2,
        }

        frame_logits: torch.Tensor | None = None
        if self.region_head is not None:
            frame_logits = self.region_head(
                hidden_states,
                pool_out.frame_logprec_mean,
                frame_mask,
            )
            result["frame_logits"] = frame_logits

        if self.source_head is not None:
            src_embed = pool_out.embedding
            if self.spoof_cond_proj is not None and frame_logits is not None:
                # Safe spoof-weighted conditioning (clamp(-15,15) + log(clamp_min(p, 1e-6))).
                spoof_ctx = safe_spoof_weighted_pool(
                    pool_out.value, frame_logits.detach(), frame_mask
                )
                src_embed = src_embed + self.spoof_cond_proj(spoof_ctx.to(dtype=src_embed.dtype))

            bona_mask: torch.Tensor | None = None
            if labels is not None:
                lbl_dev = labels.to(device=src_embed.device)
                is_bona = (lbl_dev >= 0.0) & (lbl_dev <= 0.5)
                if detect_mask is not None:
                    bona_mask = is_bona & detect_mask.to(device=src_embed.device, dtype=torch.bool)
                else:
                    bona_mask = is_bona

            src_out = self.source_head(
                src_embed,
                pool_out.embedding_var,
                labels=method_id,
                source_mask=method_mask,
                bonafide_mask=bona_mask,
            )
            result["source_logits"] = src_out["logits"]
            result["source_out"] = src_out
            result["source_embedding"] = src_embed

        return result

    @torch.no_grad()
    def inference(
        self,
        wavs: torch.Tensor,
        wav_lens: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Margin-free, LA-free inference returning detection logits, embeddings, variances, and optional region/source outputs."""
        hidden_states, frame_mask = self.frontend(wavs, wav_lens)
        pool_out = self.pooling(hidden_states, frame_mask)
        det_logits = self.detection_head.inference_logits(
            pool_out.embedding,
            pool_out.embedding_var,
            var_bn=pool_out.var_bn,
            pooling_fc_weight=self.pooling.pooling_fc.weight,
        )
        out: dict[str, torch.Tensor] = {
            "det_logits": det_logits,
            "embedding": pool_out.embedding,
            "embedding_var": pool_out.embedding_var,
            "frame_mask": frame_mask,
        }
        frame_logits: torch.Tensor | None = None
        if self.region_head is not None:
            frame_logits = self.region_head(
                hidden_states, pool_out.frame_logprec_mean, frame_mask
            )
            out["frame_logits"] = frame_logits
        if self.source_head is not None:
            src_embed = pool_out.embedding
            if self.spoof_cond_proj is not None and frame_logits is not None:
                spoof_ctx = safe_spoof_weighted_pool(pool_out.value, frame_logits, frame_mask)
                src_embed = src_embed + self.spoof_cond_proj(spoof_ctx.to(dtype=src_embed.dtype))
            out["source_embedding"] = src_embed
            out["source_logits"] = self.source_head.inference_logits(src_embed, pool_out.embedding_var)
            os_info = self.source_head.open_set_confidence(src_embed, pool_out.embedding_var)
            out["source_alpha_conf"] = os_info["alpha_conf"]
            out["source_open_set_score"] = os_info["open_set_score"]
        return out

    def _run_detection_core(
        self,
        input_features: torch.Tensor,
        frame_mask: torch.Tensor | None,
        *,
        all_valid: bool,
    ) -> torch.Tensor:
        """Compile-friendly Detection-only core (streaming KV encoder + GaussianDiag + detection head)."""
        key, value = self.frontend.forward_streaming_kv_from_features(
            input_features,
            None if all_valid else frame_mask,
            self.pooling.weights_k,
            self.pooling.weights_v,
            all_valid=all_valid,
        )
        # ProbitBCEHead uses exact (var_bn, pooling_fc.weight), and built-in non-probit
        # heads do not consume embedding_var. Only compute embedding_var for custom heads.
        needs_embed_var = not isinstance(
            self.detection_head,
            (ProbitBCEHead, OCSoftmaxHead, LinearDetectionHead, MSEp2sgradHead),
        )
        pool_out = self.pooling.forward_from_kv(
            key,
            value,
            None if all_valid else frame_mask,
            compute_embedding_var=needs_embed_var,
            eval_chunk_size=16,
            all_valid=all_valid,
        )
        det_logits = self.detection_head.inference_logits(
            pool_out.embedding,
            pool_out.embedding_var,
            var_bn=pool_out.var_bn,
            pooling_fc_weight=self.pooling.pooling_fc.weight,
        )
        return det_logits.float()

    def _detection_core_all_valid(self, input_features: torch.Tensor) -> torch.Tensor:
        return self._run_detection_core(input_features, None, all_valid=True)

    def _detection_core_masked(
        self,
        input_features: torch.Tensor,
        frame_mask: torch.Tensor,
    ) -> torch.Tensor:
        return self._run_detection_core(input_features, frame_mask, all_valid=False)

    @torch.no_grad()
    def inference_detection_fast(
        self,
        wavs: torch.Tensor,
        wav_lens: torch.Tensor | None = None,
        *,
        all_valid: bool = False,
        allow_compiled: bool = True,
    ) -> torch.Tensor:
        """Fast, lossless Detection-only inference returning 1D fp32 spoof logits ``[B]`` (higher = spoof).

        Supports both ``torch.int16`` (exact Kaldi scale) and floating-point waveforms.
        ``SeamlessM4TGpuFbank`` executes eagerly in FP64 outside any ``torch.compile`` graph;
        the Conformer encoder, ``GaussianDiag`` pooling, and detection head run inside the
        compiled (or eager) detection core. Pass ``allow_compiled=False`` for unpadded EOF
        partial tail batches so they execute eagerly with zero Dynamo recompiles and zero
        dummy tail compute. When ``enable_region`` or ``enable_source`` is active, cleanly
        falls back to :meth:`inference`.
        """
        if self.enable_region or self.enable_source:
            return self.inference(wavs, wav_lens)["det_logits"].float()

        input_features, attention_mask = self.frontend.fbank(wavs, wav_lens)
        frame_mask = attention_mask.bool()
        effective_all_valid = bool(all_valid) and self.frontend._can_use_all_valid(int(wavs.shape[-1]))

        if effective_all_valid:
            if allow_compiled and self._compiled_det_core_all_valid is not None:
                return self._compiled_det_core_all_valid(input_features)
            return self._detection_core_all_valid(input_features)

        if allow_compiled and self._compiled_det_core_masked is not None:
            return self._compiled_det_core_masked(input_features, frame_mask)
        return self._detection_core_masked(input_features, frame_mask)


def build_model_from_config(cfg: dict[str, Any], *, num_source_classes: int = 238) -> USSLAntiSpoofModel:
    """Construct :class:`USSLAntiSpoofModel` from a parsed YAML config dictionary."""
    m_cfg = cfg.get("model", {})
    fe_cfg = m_cfg.get("frontend", {})
    pool_cfg = m_cfg.get("pooling", {})
    det_cfg = m_cfg.get("detection_head", {})
    reg_cfg = m_cfg.get("region_head", {})
    src_cfg = m_cfg.get("source_head", {})

    return USSLAntiSpoofModel(
        w2vbert_path=str(fe_cfg.get("model_path", DEFAULT_W2VBERT_DIR)),
        frozen_frontend=bool(fe_cfg.get("frozen", True)),
        gradient_checkpointing=bool(fe_cfg.get("gradient_checkpointing", False)),
        layerdrop=float(fe_cfg.get("layerdrop", 0.0)),
        load_pretrained_frontend=bool(fe_cfg.get("load_pretrained", True)),
        fast_encoder=bool(fe_cfg.get("fast_encoder", True)),
        head_num=int(pool_cfg.get("head_num", 64)),
        embed_dim=int(pool_cfg.get("embed_dim", 256)),
        compression_dim=int(pool_cfg.get("compression_dim", 128)),
        pooling_head_chunk_size=int(pool_cfg.get("pooling_head_chunk_size", 8)),
        pooling_checkpoint=bool(pool_cfg.get("pooling_checkpoint", True)),
        detection_head_type=str(det_cfg.get("type", "probit_bce")),
        detection_head_args=dict(det_cfg.get("args", {})),
        enable_region=bool(m_cfg.get("enable_region", False)),
        region_head_args=dict(reg_cfg),
        enable_source=bool(m_cfg.get("enable_source", False)),
        num_source_classes=int(num_source_classes),
        source_head_args=dict(src_cfg),
        use_spoof_weighted_source=bool(m_cfg.get("use_spoof_weighted_source", False)),
    )
