"""Intact 24-layer W2V-BERT 2.0 frontend with pure-GPU SeamlessM4T fbank.

Design invariants:
  - Uses intact 24-layer ``Wav2Vec2BertModel`` (zero layer pruning, outputs 25 hidden states).
  - Enforces ``layerdrop = 0.0`` and ``apply_spec_augment = False`` to eliminate DDP unused params.
  - Deletes unused ``masked_spec_embed`` parameter so DDP reports 0 unused parameters.
  - Pure-GPU ``SeamlessM4TGpuFbank`` inside ``forward()`` (zero CPU processor transfers, zero
    ``max_input_samples=160000`` silent truncation).
  - Supports Stage 1 frozen mode (``encoder.eval()`` preserved even when outer model calls
    ``.train(True)``) and Stage 2/3 full fine-tuning with ``gradient_checkpointing(use_reentrant=False)``.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import Wav2Vec2BertConfig, Wav2Vec2BertModel

from u_ssl_antispoof.frontends.seamless_fbank import SeamlessM4TGpuFbank

DEFAULT_W2VBERT_DIR = os.environ.get("U_SSL_W2VBERT_DIR", "facebook/w2v-bert-2.0")


class W2VBertFrontend(nn.Module):
    """Pure-GPU W2V-BERT 2.0 frontend returning all 25 hidden states and a boolean frame mask."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_W2VBERT_DIR,
        *,
        frozen: bool = True,
        gradient_checkpointing: bool = False,
        layerdrop: float = 0.0,
        conformer_conv_dropout: float | None = None,
        attention_dropout: float | None = None,
        hidden_dropout: float | None = None,
        load_pretrained: bool = True,
        custom_config: Wav2Vec2BertConfig | None = None,
        fast_encoder: bool = True,
    ) -> None:
        super().__init__()
        self.model_path = str(model_path)
        self.frozen_encoder = bool(frozen)
        self.fast_encoder = bool(fast_encoder)
        self._grad_ckpt_enabled = bool(gradient_checkpointing)
        self.fbank = SeamlessM4TGpuFbank()

        if custom_config is not None:
            config = custom_config
            config.layerdrop = float(layerdrop)
            config.apply_spec_augment = False
            if conformer_conv_dropout is not None:
                config.conformer_conv_dropout = float(conformer_conv_dropout)
            if attention_dropout is not None:
                config.attention_dropout = float(attention_dropout)
            if hidden_dropout is not None:
                config.hidden_dropout = float(hidden_dropout)
            self.encoder = Wav2Vec2BertModel(config)
        else:
            local_only = os.path.isdir(self.model_path)
            config = Wav2Vec2BertConfig.from_pretrained(
                self.model_path,
                local_files_only=local_only,
            )
            config.layerdrop = float(layerdrop)
            config.apply_spec_augment = False
            if conformer_conv_dropout is not None:
                config.conformer_conv_dropout = float(conformer_conv_dropout)
            if attention_dropout is not None:
                config.attention_dropout = float(attention_dropout)
            if hidden_dropout is not None:
                config.hidden_dropout = float(hidden_dropout)

            if load_pretrained:
                self.encoder = Wav2Vec2BertModel.from_pretrained(
                    self.model_path,
                    config=config,
                    local_files_only=local_only,
                )
            else:
                self.encoder = Wav2Vec2BertModel(config)

        # Strip unused masked_spec_embed so DDP has 0 unused parameters in full fine-tuning.
        if hasattr(self.encoder, "masked_spec_embed"):
            delattr(self.encoder, "masked_spec_embed")

        self.d_model = int(self.encoder.config.hidden_size)
        self.num_layers = int(self.encoder.config.num_hidden_layers)
        self.num_hidden_states = self.num_layers + 1  # feature_projection + N conformer layers

        if gradient_checkpointing and not self.frozen_encoder:
            self.encoder.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )

        if self.frozen_encoder:
            self.freeze_encoder()
        else:
            self.unfreeze_encoder()

        # Plain Python eval caches (zero state_dict keys, invalidated on train(True) / _apply).
        self._qkv_cache: dict[int, tuple[tuple[Any, ...], torch.Tensor, torch.Tensor | None]] = {}
        self._dist_idx_cache: dict[tuple[int, int, int, torch.device], torch.Tensor] = {}
        self._prepared_qkv: list[tuple[torch.Tensor, torch.Tensor | None]] | None = None

    @torch.no_grad()
    def prepare_fast_eval_caches(self) -> None:
        """Precompute fused QKV weights for all layers (zero dict/version checks in compiled eval)."""
        enc = self.encoder.encoder
        prepared: list[tuple[torch.Tensor, torch.Tensor | None]] = []
        for layer in enc.layers:
            attn = layer.self_attn
            pos_type = getattr(attn, "position_embeddings_type", None)
            if pos_type not in ("relative_key", None):
                prepared.append((torch.empty(0), None))
                continue
            lq, lk, lv = attn.linear_q, attn.linear_k, attn.linear_v
            wq, wk, wv = lq.weight.detach(), lk.weight.detach(), lv.weight.detach()
            bq, bk, bv = lq.bias, lk.bias, lv.bias
            w_qkv = torch.cat([wq, wk, wv], dim=0).contiguous()
            if bq is not None or bk is not None or bv is not None:
                zeros = wq.new_zeros(wq.shape[0])
                b_qkv: torch.Tensor | None = torch.cat(
                    [
                        bq.detach() if bq is not None else zeros,
                        bk.detach() if bk is not None else zeros,
                        bv.detach() if bv is not None else zeros,
                    ],
                    dim=0,
                ).contiguous()
            else:
                b_qkv = None
            prepared.append((w_qkv, b_qkv))
        self._prepared_qkv = prepared
        self._qkv_cache.clear()

    def invalidate_eval_cache(self) -> None:
        """Clear cached fused QKV weights and relative-position index tables."""
        self._qkv_cache.clear()
        self._dist_idx_cache.clear()
        self._prepared_qkv = None

    def freeze_encoder(self) -> None:
        self.frozen_encoder = True
        for p in self.encoder.parameters():
            p.requires_grad = False
        self.encoder.eval()

    def unfreeze_encoder(self) -> None:
        self.frozen_encoder = False
        for p in self.encoder.parameters():
            p.requires_grad = True

    def train(self, mode: bool = True) -> W2VBertFrontend:
        if mode:
            self.invalidate_eval_cache()
        super().train(mode)
        if self.frozen_encoder:
            self.encoder.eval()
        else:
            self.encoder.train(mode)
        return self

    def _apply(self, fn, recurse: bool = True):
        self.invalidate_eval_cache()
        return super()._apply(fn, recurse=recurse)

    def output_size(self) -> int:
        return self.d_model

    def _can_use_all_valid(self, cur_len: int) -> bool:
        """Return True iff stacked fbank output has no odd-frame trailing pad (zero GPU sync)."""
        eff_len = max(int(cur_len), self.fbank.min_samples)
        fbank_max = ((eff_len - self.fbank.frame_length) // self.fbank.hop_length) + 1
        return (fbank_max % self.fbank.stride) == 0

    def _get_fused_qkv(
        self,
        layer_idx: int,
        attn: nn.Module,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return concatenated ``(w_qkv [3H, H], b_qkv [3H] | None)``, precomputed or lazily cached in eval."""
        if self._prepared_qkv is not None:
            return self._prepared_qkv[layer_idx]

        lq, lk, lv = attn.linear_q, attn.linear_k, attn.linear_v
        wq, wk, wv = lq.weight, lk.weight, lv.weight
        bq, bk, bv = lq.bias, lk.bias, lv.bias

        if not self.encoder.training and not torch.is_grad_enabled():
            cache_key = (
                wq.data_ptr(), wq._version,
                wk.data_ptr(), wk._version,
                wv.data_ptr(), wv._version,
                bq.data_ptr() if bq is not None else 0,
                bq._version if bq is not None else 0,
                bk.data_ptr() if bk is not None else 0,
                bk._version if bk is not None else 0,
                bv.data_ptr() if bv is not None else 0,
                bv._version if bv is not None else 0,
                wq.device,
                wq.dtype,
            )
            cached = self._qkv_cache.get(layer_idx)
            if cached is not None and cached[0] == cache_key:
                return cached[1], cached[2]

            w_qkv = torch.cat([wq, wk, wv], dim=0)
            if bq is not None or bk is not None or bv is not None:
                zeros = wq.new_zeros(wq.shape[0])
                b_qkv: torch.Tensor | None = torch.cat(
                    [
                        bq if bq is not None else zeros,
                        bk if bk is not None else zeros,
                        bv if bv is not None else zeros,
                    ],
                    dim=0,
                )
            else:
                b_qkv = None
            self._qkv_cache[layer_idx] = (cache_key, w_qkv, b_qkv)
            return w_qkv, b_qkv

        w_qkv = torch.cat([wq, wk, wv], dim=0)
        if bq is not None or bk is not None or bv is not None:
            zeros = wq.new_zeros(wq.shape[0])
            b_qkv = torch.cat(
                [
                    bq if bq is not None else zeros,
                    bk if bk is not None else zeros,
                    bv if bv is not None else zeros,
                ],
                dim=0,
            )
        else:
            b_qkv = None
        return w_qkv, b_qkv

    @staticmethod
    def _build_rel_dist_idx(
        seq_len: int,
        left_max: int,
        right_max: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Construct ``[1, 1, L, L]`` clamped relative-position indices via pure tensor ops."""
        pos_l = torch.arange(seq_len, dtype=torch.long, device=device).view(-1, 1)
        pos_r = torch.arange(seq_len, dtype=torch.long, device=device).view(1, -1)
        dist = torch.clamp(pos_r - pos_l, -left_max, right_max) + left_max
        return dist.view(1, 1, seq_len, seq_len)

    def _get_rel_dist_idx(
        self,
        seq_len: int,
        left_max: int,
        right_max: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Return cached ``[1, 1, L, L]`` clamped relative-position indices for ``relative_key``."""
        key = (seq_len, left_max, right_max, device)
        idx = self._dist_idx_cache.get(key)
        if idx is None:
            idx = self._build_rel_dist_idx(seq_len, left_max, right_max, device)
            if len(self._dist_idx_cache) >= 64:
                self._dist_idx_cache.clear()
            self._dist_idx_cache[key] = idx
        return idx

    @staticmethod
    def _fast_conv_module(
        conv_module: nn.Module,
        hidden_states: torch.Tensor,
        conv_pad_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Lossless Conformer conv module replacing Conv1d(k=1) with F.linear and dropping 2/4 transposes."""
        x = conv_module.layer_norm(hidden_states)
        if conv_pad_mask is not None:
            x = x.masked_fill(conv_pad_mask, 0.0)

        # Pointwise conv1 (k=1) in [B, T, C] -> [B, T, 2C] + GLU -> [B, T, C].
        x = F.linear(
            x,
            conv_module.pointwise_conv1.weight.squeeze(-1),
            conv_module.pointwise_conv1.bias,
        )
        x = F.glu(x, dim=-1)

        # Single transpose pair around causal depthwise Conv1d.
        x = x.transpose(1, 2)
        x = F.pad(x, (conv_module.depthwise_conv.kernel_size[0] - 1, 0))
        x = conv_module.depthwise_conv(x)
        x = x.transpose(1, 2)

        x = conv_module.depthwise_layer_norm(x)
        x = conv_module.activation(x)

        # Pointwise conv2 (k=1) directly in [B, T, C] -> [B, T, C].
        x = F.linear(
            x,
            conv_module.pointwise_conv2.weight.squeeze(-1),
            conv_module.pointwise_conv2.bias,
        )
        x = conv_module.dropout(x)
        return x

    def _fast_self_attention(
        self,
        layer_idx: int,
        attn: nn.Module,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        relative_position_embeddings: torch.Tensor | None = None,
        dist_idx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Lossless Conformer self-attention with fused QKV and F.linear + gather relative_key."""
        pos_type = getattr(attn, "position_embeddings_type", None)
        if pos_type not in ("relative_key", None):
            out, _ = attn(
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                relative_position_embeddings=relative_position_embeddings,
                output_attentions=False,
            )
            return out

        batch_size, seq_len, _ = hidden_states.size()
        num_heads = attn.num_heads
        head_size = attn.head_size

        is_eval_no_grad = (not self.encoder.training) and (not torch.is_grad_enabled())
        if is_eval_no_grad:
            w_qkv, b_qkv = self._get_fused_qkv(layer_idx, attn)
            qkv = F.linear(hidden_states, w_qkv, b_qkv)
            q, k, v = qkv.chunk(3, dim=-1)
        else:
            # In training, avoid per-layer torch.cat([wq, wk, wv]) copies & slice grads.
            q = attn.linear_q(hidden_states)
            k = attn.linear_k(hidden_states)
            v = attn.linear_v(hidden_states)

        query = q.view(batch_size, seq_len, num_heads, head_size).transpose(1, 2)
        key = k.view(batch_size, seq_len, num_heads, head_size).transpose(1, 2)
        value = v.view(batch_size, seq_len, num_heads, head_size).transpose(1, 2)

        scale = math.sqrt(head_size)
        scores = torch.matmul(query, key.transpose(-2, -1)) / scale

        if pos_type == "relative_key":
            if dist_idx is None:
                if self._prepared_qkv is not None:
                    dist_idx = self._build_rel_dist_idx(
                        seq_len,
                        int(attn.left_max_position_embeddings),
                        int(attn.right_max_position_embeddings),
                        hidden_states.device,
                    )
                else:
                    dist_idx = self._get_rel_dist_idx(
                        seq_len,
                        int(attn.left_max_position_embeddings),
                        int(attn.right_max_position_embeddings),
                        hidden_states.device,
                    )
            if is_eval_no_grad:
                # Eval-only F.linear + gather: optimal read-only path (zero backward).
                rel_weight = attn.distance_embedding.weight
                if rel_weight.dtype != query.dtype:
                    rel_weight = rel_weight.to(dtype=query.dtype)
                rel_all = F.linear(query, rel_weight)  # [B, H, L, P]
                rel_scores = torch.gather(
                    rel_all,
                    dim=-1,
                    index=dist_idx.expand(batch_size, num_heads, seq_len, seq_len),
                )
            else:
                # Training path: pure GEMM einsum avoids 20M-element scatter_add_ atomic contention
                # from torch.gather backward while keeping identical forward/backward math.
                pos_emb = attn.distance_embedding(dist_idx.squeeze(0).squeeze(0))
                if pos_emb.dtype != query.dtype:
                    pos_emb = pos_emb.to(dtype=query.dtype)
                rel_scores = torch.einsum("bhld,lrd->bhlr", query, pos_emb)
            scores = scores + (rel_scores / scale)

        if attention_mask is not None:
            scores = scores + attention_mask

        probs = torch.softmax(scores, dim=-1)
        probs = attn.dropout(probs)
        out = torch.matmul(probs, value)
        out = out.transpose(1, 2).reshape(batch_size, seq_len, num_heads * head_size)
        out = attn.linear_out(out)
        return out

    def _fast_encoder_layer(
        self,
        layer_idx: int,
        layer: nn.Module,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None,
        relative_position_embeddings: torch.Tensor | None,
        conv_pad_mask: torch.Tensor | None,
        dist_idx: torch.Tensor | None,
    ) -> torch.Tensor:
        # 1. Feed-Forward 1
        residual = hidden_states
        hidden_states = layer.ffn1_layer_norm(hidden_states)
        hidden_states = layer.ffn1(hidden_states)
        hidden_states = hidden_states * 0.5 + residual

        # 2. Self-Attention
        residual = hidden_states
        hidden_states = layer.self_attn_layer_norm(hidden_states)
        hidden_states = self._fast_self_attention(
            layer_idx,
            layer.self_attn,
            hidden_states,
            attention_mask=attention_mask,
            relative_position_embeddings=relative_position_embeddings,
            dist_idx=dist_idx,
        )
        hidden_states = layer.self_attn_dropout(hidden_states)
        hidden_states = hidden_states + residual

        # 3. Conformer Convolution
        residual = hidden_states
        hidden_states = self._fast_conv_module(
            layer.conv_module,
            hidden_states,
            conv_pad_mask=conv_pad_mask,
        )
        hidden_states = residual + hidden_states

        # 4. Feed-Forward 2 + final LayerNorm
        residual = hidden_states
        hidden_states = layer.ffn2_layer_norm(hidden_states)
        hidden_states = layer.ffn2(hidden_states)
        hidden_states = hidden_states * 0.5 + residual
        hidden_states = layer.final_layer_norm(hidden_states)
        return hidden_states

    def _run_fast_encoder_setup_from_features(
        self,
        input_features: torch.Tensor,
        frame_mask: torch.Tensor | None,
        *,
        all_valid: bool,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        enc_model = self.encoder
        enc = enc_model.encoder
        proj_dtype = enc_model.feature_projection.projection.weight.dtype
        if input_features.dtype != proj_dtype:
            input_features = input_features.to(dtype=proj_dtype)
        hidden_states, _ = enc_model.feature_projection(input_features)

        if all_valid or frame_mask is None:
            extended_attention_mask: torch.Tensor | None = None
            conv_pad_mask: torch.Tensor | None = None
        else:
            conv_pad_mask = ~frame_mask.unsqueeze(-1)
            hidden_states = hidden_states.masked_fill(conv_pad_mask, 0.0)
            extended_attention_mask = (
                1.0 - frame_mask[:, None, None, :].to(dtype=hidden_states.dtype)
            ) * torch.finfo(hidden_states.dtype).min

        hidden_states = enc.dropout(hidden_states)
        relative_position_embeddings = (
            enc.embed_positions(hidden_states) if enc.embed_positions is not None else None
        )

        dist_idx: torch.Tensor | None = None
        if len(enc.layers) > 0:
            first_attn = enc.layers[0].self_attn
            if getattr(first_attn, "position_embeddings_type", None) == "relative_key":
                if self._prepared_qkv is not None:
                    dist_idx = self._build_rel_dist_idx(
                        int(hidden_states.shape[1]),
                        int(first_attn.left_max_position_embeddings),
                        int(first_attn.right_max_position_embeddings),
                        hidden_states.device,
                    )
                else:
                    dist_idx = self._get_rel_dist_idx(
                        int(hidden_states.shape[1]),
                        int(first_attn.left_max_position_embeddings),
                        int(first_attn.right_max_position_embeddings),
                        hidden_states.device,
                    )

        return (
            hidden_states,
            extended_attention_mask,
            conv_pad_mask,
            relative_position_embeddings,
            dist_idx,
        )

    def _run_fast_encoder_setup(
        self,
        wavs: torch.Tensor,
        wav_lens: torch.Tensor | None,
        all_valid: bool,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        input_features, attention_mask = self.fbank(wavs, wav_lens)
        frame_mask = attention_mask.bool()
        use_all_valid = bool(all_valid) and self._can_use_all_valid(int(wavs.shape[-1]))
        (
            hidden_states,
            extended_attention_mask,
            conv_pad_mask,
            relative_position_embeddings,
            dist_idx,
        ) = self._run_fast_encoder_setup_from_features(
            input_features,
            None if use_all_valid else frame_mask,
            all_valid=use_all_valid,
        )
        return (
            hidden_states,
            frame_mask,
            extended_attention_mask,
            conv_pad_mask,
            relative_position_embeddings,
            dist_idx,
        )

    def forward_fast(
        self,
        wavs: torch.Tensor,
        wav_lens: torch.Tensor | None = None,
        *,
        all_valid: bool = False,
    ) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
        """Lossless fast-eval forward returning all 25 hidden states and boolean ``frame_mask``."""
        (
            hidden_states,
            frame_mask,
            extended_attention_mask,
            conv_pad_mask,
            relative_position_embeddings,
            dist_idx,
        ) = self._run_fast_encoder_setup(wavs, wav_lens, all_valid=all_valid)

        all_hidden_states: list[torch.Tensor] = [hidden_states]
        enc = self.encoder.encoder
        for i, layer in enumerate(enc.layers):
            hidden_states = self._fast_encoder_layer(
                i,
                layer,
                hidden_states,
                extended_attention_mask,
                relative_position_embeddings,
                conv_pad_mask,
                dist_idx,
            )
            all_hidden_states.append(hidden_states)

        if int(hidden_states.shape[1]) != int(frame_mask.shape[1]):
            raise RuntimeError(
                f"Hidden state time dim {hidden_states.shape[1]} != attention_mask {frame_mask.shape[1]}"
            )
        return tuple(all_hidden_states), frame_mask

    def forward_streaming_kv_from_features(
        self,
        input_features: torch.Tensor,
        frame_mask: torch.Tensor | None,
        weights_k: torch.Tensor,
        weights_v: torch.Tensor,
        *,
        all_valid: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compile-friendly streaming KV accumulation from pre-computed fbank ``input_features``.

        Separates eager FP64 ``SeamlessM4TGpuFbank`` from the 24-layer Conformer encoder so
        ``torch.compile`` traces zero graph breaks across the entire encoder + pooling + head.
        """
        (
            hidden_states,
            extended_attention_mask,
            conv_pad_mask,
            relative_position_embeddings,
            dist_idx,
        ) = self._run_fast_encoder_setup_from_features(
            input_features,
            None if all_valid else frame_mask,
            all_valid=all_valid,
        )

        use_inplace = (not torch.is_grad_enabled()) and (not torch.compiler.is_compiling())
        with torch.autocast(device_type=hidden_states.device.type, enabled=False):
            wk = weights_k.float().softmax(dim=0)
            wv = weights_v.float().softmax(dim=0)
            h0_f = hidden_states.float()
            key = h0_f * wk[0]
            value = h0_f * wv[0]

        enc = self.encoder.encoder
        for i, layer in enumerate(enc.layers):
            hidden_states = self._fast_encoder_layer(
                i,
                layer,
                hidden_states,
                extended_attention_mask,
                relative_position_embeddings,
                conv_pad_mask,
                dist_idx,
            )
            with torch.autocast(device_type=key.device.type, enabled=False):
                h_f = hidden_states if hidden_states.dtype == torch.float32 else hidden_states.float()
                if use_inplace:
                    key.addcmul_(h_f, wk[i + 1])
                    value.addcmul_(h_f, wv[i + 1])
                else:
                    key = key + h_f * wk[i + 1]
                    value = value + h_f * wv[i + 1]

        return key, value

    def forward_streaming_kv(
        self,
        wavs: torch.Tensor,
        wav_lens: torch.Tensor | None,
        weights_k: torch.Tensor,
        weights_v: torch.Tensor,
        *,
        all_valid: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Detection-only streaming layer accumulation returning ``(key, value, frame_mask)``.

        Accumulates ``key`` and ``value`` on the fly inside the Conformer layer loop without
        retaining all 25 FP32 hidden-state tensors in VRAM.
        """
        if (
            int(weights_k.numel()) != self.num_hidden_states
            or int(weights_v.numel()) != self.num_hidden_states
        ):
            raise ValueError(
                f"Expected weights_k/weights_v of length {self.num_hidden_states}, "
                f"got {weights_k.numel()} and {weights_v.numel()}"
            )

        input_features, attention_mask = self.fbank(wavs, wav_lens)
        frame_mask = attention_mask.bool()
        use_all_valid = bool(all_valid) and self._can_use_all_valid(int(wavs.shape[-1]))
        key, value = self.forward_streaming_kv_from_features(
            input_features,
            None if use_all_valid else frame_mask,
            weights_k,
            weights_v,
            all_valid=use_all_valid,
        )

        if int(key.shape[1]) != int(frame_mask.shape[1]):
            raise RuntimeError(
                f"Hidden state time dim {key.shape[1]} != attention_mask {frame_mask.shape[1]}"
            )
        return key, value, frame_mask

    def _can_use_fast_encoder_forward(self) -> bool:
        """Return True iff the lossless fast Conformer path matches HF ``Wav2Vec2BertModel`` exactly."""
        if not self.fast_encoder:
            return False
        if getattr(self.encoder, "adapter", None) is not None:
            return False
        if self.encoder.training and float(getattr(self.encoder.config, "layerdrop", 0.0)) > 0.0:
            return False
        return True

    def _run_fast_all_hidden_states(
        self,
        input_features: torch.Tensor,
        frame_mask: torch.Tensor,
        *,
        use_checkpoint: bool,
    ) -> tuple[torch.Tensor, ...]:
        """Run all 24 Conformer layers via lossless fast path (Conv1d(k=1)->F.linear, fused QKV, rel-key gather)."""
        (
            hidden_states,
            extended_attention_mask,
            conv_pad_mask,
            relative_position_embeddings,
            dist_idx,
        ) = self._run_fast_encoder_setup_from_features(
            input_features,
            frame_mask,
            all_valid=False,
        )

        all_hidden_states: list[torch.Tensor] = [hidden_states]
        enc = self.encoder.encoder
        for i, layer in enumerate(enc.layers):
            if use_checkpoint:
                def _ckpt_fn(
                    h: torch.Tensor,
                    attn_mask: torch.Tensor | None,
                    rel_pos: torch.Tensor | None,
                    c_mask: torch.Tensor | None,
                    d_idx: torch.Tensor | None,
                    _idx: int = i,
                    _layer: nn.Module = layer,
                ) -> torch.Tensor:
                    return self._fast_encoder_layer(
                        _idx, _layer, h, attn_mask, rel_pos, c_mask, d_idx
                    )

                hidden_states = checkpoint(
                    _ckpt_fn,
                    hidden_states,
                    extended_attention_mask,
                    relative_position_embeddings,
                    conv_pad_mask,
                    dist_idx,
                    use_reentrant=False,
                )
            else:
                hidden_states = self._fast_encoder_layer(
                    i,
                    layer,
                    hidden_states,
                    extended_attention_mask,
                    relative_position_embeddings,
                    conv_pad_mask,
                    dist_idx,
                )
            all_hidden_states.append(hidden_states)
        return tuple(all_hidden_states)

    def forward(
        self,
        wavs: torch.Tensor,
        wav_lens: torch.Tensor | None = None,
    ) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
        """Extract 25 hidden states ``tuple([B, T, D], ...)`` and boolean ``frame_mask [B, T]``."""
        input_features, attention_mask = self.fbank(wavs, wav_lens)
        frame_mask = attention_mask.bool()
        proj_dtype = self.encoder.feature_projection.projection.weight.dtype
        if input_features.dtype != proj_dtype:
            input_features = input_features.to(dtype=proj_dtype)

        if self._can_use_fast_encoder_forward():
            if self.frozen_encoder:
                with torch.no_grad():
                    hidden_states = self._run_fast_all_hidden_states(
                        input_features,
                        frame_mask,
                        use_checkpoint=False,
                    )
            else:
                use_ckpt = (
                    self._grad_ckpt_enabled
                    and self.encoder.training
                    and torch.is_grad_enabled()
                )
                hidden_states = self._run_fast_all_hidden_states(
                    input_features,
                    frame_mask,
                    use_checkpoint=use_ckpt,
                )
        elif self.frozen_encoder:
            with torch.no_grad():
                outputs = self.encoder(
                    input_features=input_features,
                    attention_mask=attention_mask,
                    output_hidden_states=True,
                    return_dict=True,
                )
                hidden_states = outputs.hidden_states
        else:
            outputs = self.encoder(
                input_features=input_features,
                attention_mask=attention_mask,
                output_hidden_states=True,
                return_dict=True,
            )
            hidden_states = outputs.hidden_states

        if hidden_states is None or len(hidden_states) != self.num_hidden_states:
            got = 0 if hidden_states is None else len(hidden_states)
            raise RuntimeError(
                f"Expected {self.num_hidden_states} W2V-BERT hidden states, got {got}"
            )
        if int(hidden_states[-1].shape[1]) != int(frame_mask.shape[1]):
            raise RuntimeError(
                f"Hidden state time dim {hidden_states[-1].shape[1]} != attention_mask {frame_mask.shape[1]}"
            )
        return hidden_states, frame_mask
