"""NoAdapter MHFA with independent log-precision per head and feature.

Enhanced with four mathematically grounded improvements for variable-length
anti-spoofing and uncertainty-calibrated classification while preserving full
backward compatibility with upstream WeSpeaker speaker-recognition callers:

  1. **Frame masking (``frame_mask``)**: Padded frames contribute strictly zero
     precision (``masked_fill(~mask, -inf)`` with NaN-safe backward gating),
     guaranteeing variable-length padding invariance.
  2. **Batch-var-consistent BN / SyncBatchNorm variance propagation**: In
     training mode, ``bn_embed`` normalizes ``mean`` by the current (synced)
     batch variance rather than lagging ``running_var``. ``variance`` is
     propagated using the exact same denominator in both train and eval modes.
  3. **Pre-projection variance exposure (``var_bn``) & log-precision L2
     regularization (``logprec_l2``)**: Exposes ``var_bn`` so downstream linear
     heads (e.g. ``ProbitBCEHead``) can compute exact full-covariance projected
     variance ``((w @ W_fc)^2)^T var_bn`` without diagonal approximation error,
     and exposes masked ``mean(ell^2)`` to prevent variance collapse.
  4. **Streaming layer fusion & fast eval path (``forward_from_kv``)**: Avoids
     materializing ``[B, T, L, D]`` during layer fusion and provides a fast
     eval-only path skipping unused regularization statistics.

When called with the legacy signature ``model(x)`` (``return_output=False``),
``forward`` returns the original 3-tuple ``(value, embedding_variance, embedding)``.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


@dataclass
class GaussianDiagOutput:
    """Structured output of :class:`GaussianDiag` when ``return_output=True``."""

    embedding: torch.Tensor                  # [B, embed_dim]
    embedding_var: torch.Tensor | None       # [B, embed_dim], strictly > 0, fp32 (None if skipped in fast eval)
    value: torch.Tensor                      # [B, T, compression_dim]
    frame_logprec_mean: torch.Tensor | None  # [B, T], mean_{h,d}(ell), 0 on masked frames (None if skipped)
    logprec_l2: torch.Tensor | None          # scalar fp32 tensor: mean(ell^2) over valid frames (None if skipped)
    var_bn: torch.Tensor                     # [B, head_num * cmp_dim], pre-pooling_fc diagonal variance, fp32


def _batch_var_matching_bn(
    x: torch.Tensor,
    bn: nn.Module,
) -> torch.Tensor:
    """Compute the exact variance denominator used by ``BatchNorm1d`` or ``SyncBatchNorm``."""
    x_f = x.float()
    if not bn.training:
        running_var = getattr(bn, 'running_var', None)
        if running_var is not None:
            return running_var.float() + float(bn.eps)

    # Training mode: biased batch variance (unbiased=False, matching PyTorch BN).
    local_count = x_f.new_tensor(float(x_f.shape[0]))
    local_sum = x_f.sum(dim=0)
    local_sq_sum = x_f.square().sum(dim=0)

    is_sync_bn = isinstance(bn, nn.SyncBatchNorm)
    if is_sync_bn and dist.is_available() and dist.is_initialized():
        group = getattr(bn, 'process_group', None)
        world_size = (
            dist.get_world_size(group)
            if group is not None
            else dist.get_world_size()
        )
        if world_size > 1:
            stats = torch.cat([local_count.view(1), local_sum, local_sq_sum], dim=0)
            dist.all_reduce(stats, op=dist.ReduceOp.SUM, group=group)
            total_count = stats[0].clamp_min(1.0)
            feat_dim = x_f.shape[1]
            total_sum = stats[1:1 + feat_dim]
            total_sq_sum = stats[1 + feat_dim:]
            mean = total_sum / total_count
            var = (total_sq_sum / total_count - mean.square()).clamp_min(0.0)
            return var.detach() + float(bn.eps)

    mean = local_sum / local_count.clamp_min(1.0)
    var = (local_sq_sum / local_count.clamp_min(1.0) - mean.square()).clamp_min(0.0)
    return var.detach() + float(bn.eps)


class GaussianDiag(nn.Module):
    """Multi-head factorized attention with masked diagonal Gaussian posterior pooling."""

    def __init__(
        self,
        feat_dim=1024,
        layer_num=25,
        head_num=64,
        embed_dim=256,
        compression_dim=128,
        pooling_head_chunk_size=8,
        pooling_checkpoint=True,
        logprec_clamp=15.0,
    ):
        super().__init__()
        if pooling_head_chunk_size < 1:
            raise ValueError('pooling_head_chunk_size must be positive')
        self.feat_dim = int(feat_dim)
        self.layer_num = int(layer_num)
        self.head_num = int(head_num)
        self.embed_dim = int(embed_dim)
        self.cmp_dim = int(compression_dim)
        self.pooling_head_chunk_size = int(pooling_head_chunk_size)
        self.pooling_checkpoint = bool(pooling_checkpoint)
        self.logprec_clamp = float(logprec_clamp)

        self.weights_k = nn.Parameter(torch.ones(self.layer_num))
        self.weights_v = nn.Parameter(torch.ones(self.layer_num))
        self.cmp_linear_k = nn.Linear(self.feat_dim, self.cmp_dim)
        self.cmp_linear_v = nn.Linear(self.feat_dim, self.cmp_dim)
        self.norm_k = nn.LayerNorm(self.cmp_dim)
        self.norm_v = nn.LayerNorm(self.cmp_dim)
        self.att_head = nn.Linear(self.cmp_dim, self.head_num * self.cmp_dim)
        self.prior_mean = nn.Parameter(torch.zeros(1, self.head_num, self.cmp_dim))
        self.prior_logprec = nn.Parameter(torch.zeros(1, self.head_num, self.cmp_dim))
        self.bn_embed = nn.BatchNorm1d(self.head_num * self.cmp_dim)
        self.pooling_fc = nn.Linear(self.head_num * self.cmp_dim, self.embed_dim)

    def _project_and_pool_chunk(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
        frame_mask: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
        prior_mean: torch.Tensor,
        prior_logprec: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        with torch.autocast(device_type=key.device.type, enabled=False):
            bsz, seq_len, _ = key.shape
            mask_4d = frame_mask[:, :, None, None]  # [B, T, 1, 1]

            logits = F.linear(key.float(), weight.float(), bias.float())
            logits = logits.reshape(bsz, seq_len, -1, self.cmp_dim)
            logits = logits.clamp(-self.logprec_clamp, self.logprec_clamp)
            prior_lp = prior_logprec.float().clamp(-self.logprec_clamp, self.logprec_clamp)

            # Valid-frame log-precision statistics (0 on padded frames).
            logits_valid_zero = torch.where(mask_4d, logits, torch.zeros_like(logits))
            chunk_l2_sum = logits_valid_zero.square().sum()
            chunk_frame_lp_sum = logits_valid_zero.sum(dim=(2, 3))  # [B, T]

            # Exact masked log-sum-exp with NaN-safe backward:
            # Padded frames receive -inf in forward (zero contribution) while
            # torch.where gates exponentials so backward never sees exp(-inf).
            logits_masked = logits.masked_fill(~mask_4d, float('-inf'))
            prior_expanded = prior_lp.expand(bsz, -1, -1).unsqueeze(1)  # [B, 1, Hc, D]
            log_normalizer = torch.logsumexp(
                torch.cat([logits_masked, prior_expanded], dim=1), dim=1
            )  # [B, Hc, D]

            weights = torch.where(
                mask_4d,
                torch.exp(logits_valid_zero - log_normalizer.unsqueeze(1)),
                torch.zeros_like(logits),
            )
            mean = torch.einsum('bthd,btd->bhd', weights, value.float())
            mean = mean + torch.exp(prior_lp - log_normalizer) * prior_mean.float()
            variance = torch.exp(-log_normalizer)
            return mean, variance, chunk_frame_lp_sum, chunk_l2_sum

    def _project_and_pool_chunk_eval(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
        frame_mask: torch.Tensor | None,
        weight: torch.Tensor,
        bias: torch.Tensor,
        prior_mean: torch.Tensor,
        prior_logprec: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Eval-only chunk pooling skipping unused log-precision statistics and backward guards."""
        with torch.autocast(device_type=key.device.type, enabled=False):
            bsz, seq_len, _ = key.shape
            logits = F.linear(key.float(), weight.float(), bias.float())
            logits = logits.reshape(bsz, seq_len, -1, self.cmp_dim)
            logits = logits.clamp(-self.logprec_clamp, self.logprec_clamp)
            prior_lp = prior_logprec.float().clamp(-self.logprec_clamp, self.logprec_clamp)

            if frame_mask is not None:
                logits = logits.masked_fill(~frame_mask[:, :, None, None], float('-inf'))

            prior_expanded = prior_lp.expand(bsz, -1, -1).unsqueeze(1)
            log_normalizer = torch.logsumexp(
                torch.cat([logits, prior_expanded], dim=1), dim=1
            )
            weights = torch.exp(logits - log_normalizer.unsqueeze(1))
            mean = torch.einsum('bthd,btd->bhd', weights, value.float())
            mean = mean + torch.exp(prior_lp - log_normalizer) * prior_mean.float()
            variance = torch.exp(-log_normalizer)
            return mean, variance

    def _pool_from_key_eval(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
        frame_mask: torch.Tensor | None,
        chunk_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        key_f = key if key.dtype == torch.float32 else key.float()
        value_f = value if value.dtype == torch.float32 else value.float()
        means: list[torch.Tensor] = []
        variances: list[torch.Tensor] = []
        step = max(1, int(chunk_size))
        for start in range(0, self.head_num, step):
            stop = min(start + step, self.head_num)
            mean, variance = self._project_and_pool_chunk_eval(
                key_f,
                value_f,
                frame_mask,
                self.att_head.weight[start * self.cmp_dim:stop * self.cmp_dim],
                self.att_head.bias[start * self.cmp_dim:stop * self.cmp_dim],
                self.prior_mean[:, start:stop],
                self.prior_logprec[:, start:stop],
            )
            means.append(mean)
            variances.append(variance)
        return torch.cat(means, dim=1), torch.cat(variances, dim=1)

    def _pool_from_key_with_stats(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
        frame_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        means: list[torch.Tensor] = []
        variances: list[torch.Tensor] = []
        frame_lp_sum: torch.Tensor | None = None
        l2_sum: torch.Tensor | None = None

        for start in range(0, self.head_num, self.pooling_head_chunk_size):
            stop = min(start + self.pooling_head_chunk_size, self.head_num)
            inputs = (
                key,
                value,
                frame_mask,
                self.att_head.weight[start * self.cmp_dim:stop * self.cmp_dim],
                self.att_head.bias[start * self.cmp_dim:stop * self.cmp_dim],
                self.prior_mean[:, start:stop],
                self.prior_logprec[:, start:stop],
            )
            if self.pooling_checkpoint and self.training and torch.is_grad_enabled():
                mean, variance, chunk_lp_sum, chunk_l2 = checkpoint(
                    self._project_and_pool_chunk, *inputs, use_reentrant=False
                )
            else:
                mean, variance, chunk_lp_sum, chunk_l2 = self._project_and_pool_chunk(*inputs)
            means.append(mean)
            variances.append(variance)
            frame_lp_sum = chunk_lp_sum if frame_lp_sum is None else (frame_lp_sum + chunk_lp_sum)
            l2_sum = chunk_l2 if l2_sum is None else (l2_sum + chunk_l2)

        assert frame_lp_sum is not None and l2_sum is not None
        denom_hd = float(self.head_num * self.cmp_dim)
        frame_logprec_mean = frame_lp_sum / denom_hd
        valid_frames = frame_mask.float().sum().clamp_min(1.0)
        logprec_l2 = l2_sum / (valid_frames * denom_hd)
        return torch.cat(means, dim=1), torch.cat(variances, dim=1), frame_logprec_mean, logprec_l2

    def _pool_from_key(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
        frame_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Backward-compatible helper returning ``(mean, variance)``."""
        bsz, seq_len, _ = key.shape
        if frame_mask is None:
            mask = torch.ones((bsz, seq_len), dtype=torch.bool, device=key.device)
        else:
            mask = frame_mask.to(device=key.device, dtype=torch.bool)
        mean, variance, _, _ = self._pool_from_key_with_stats(key, value, mask)
        return mean, variance

    def forward(
        self,
        x: torch.Tensor | tuple[torch.Tensor, ...] | list[torch.Tensor],
        frame_mask: torch.Tensor | None = None,
        *,
        return_output: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | GaussianDiagOutput:
        if isinstance(x, (tuple, list)):
            if len(x) != self.layer_num:
                raise ValueError(
                    f'Unexpected number of frontend hidden states: got {len(x)}, expected {self.layer_num}'
                )
            wk = self.weights_k.softmax(dim=0)
            wv = self.weights_v.softmax(dim=0)
            key = sum(h * wk[i] for i, h in enumerate(x))
            value = sum(h * wv[i] for i, h in enumerate(x))
        else:
            if x.ndim != 4 or int(x.shape[2]) != self.layer_num:
                raise ValueError(
                    f'Expected [batch, time, {self.layer_num}, {self.feat_dim}], got {tuple(x.shape)}'
                )
            wk = self.weights_k.softmax(dim=0)[None, None, :, None]
            wv = self.weights_v.softmax(dim=0)[None, None, :, None]
            key = (x * wk).sum(dim=2)
            value = (x * wv).sum(dim=2)

        bsz, seq_len, _ = key.shape
        if frame_mask is None:
            mask = torch.ones((bsz, seq_len), dtype=torch.bool, device=key.device)
        else:
            mask = frame_mask.to(device=key.device, dtype=torch.bool)
            if mask.shape != (bsz, seq_len):
                raise ValueError(f'frame_mask shape {tuple(mask.shape)} != ({bsz}, {seq_len})')

        key = self.norm_k(self.cmp_linear_k(key))
        value = self.norm_v(self.cmp_linear_v(value))
        mean, variance, frame_logprec_mean, logprec_l2 = self._pool_from_key_with_stats(
            key, value, mask
        )

        mean_flat = mean.flatten(1)
        with torch.autocast(device_type=key.device.type, enabled=False):
            bn_denom = _batch_var_matching_bn(mean_flat, self.bn_embed)
            bn_mean = self.bn_embed(mean_flat.float())
            embedding = self.pooling_fc(bn_mean)
            gamma_sq = (
                self.bn_embed.weight.float().square()
                if self.bn_embed.affine and self.bn_embed.weight is not None
                else 1.0
            )
            var_bn = variance.flatten(1).float() * gamma_sq / bn_denom
            embedding_var = F.linear(var_bn, self.pooling_fc.weight.float().square()).clamp_min(1e-8)

        if self.training and hasattr(self, 'projection'):
            embedding = embedding + 0.0 * self.projection.weight.sum()

        if return_output:
            return GaussianDiagOutput(
                embedding=embedding,
                embedding_var=embedding_var,
                value=value,
                frame_logprec_mean=frame_logprec_mean,
                logprec_l2=logprec_l2,
                var_bn=var_bn,
            )
        return value, embedding_var, embedding

    def forward_from_kv(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
        frame_mask: torch.Tensor | None = None,
        *,
        compute_embedding_var: bool = True,
        eval_chunk_size: int = 16,
        all_valid: bool = False,
    ) -> GaussianDiagOutput:
        """Pool directly from pre-accumulated layer-weighted ``(key, value)`` tensors ``[B, T, feat_dim]``."""
        bsz, seq_len, _ = key.shape
        if all_valid or frame_mask is None:
            mask: torch.Tensor | None = None
        else:
            mask = (
                frame_mask
                if (frame_mask.device == key.device and frame_mask.dtype == torch.bool)
                else frame_mask.to(device=key.device, dtype=torch.bool)
            )
            if mask.shape != (bsz, seq_len):
                raise ValueError(f'frame_mask shape {tuple(mask.shape)} != ({bsz}, {seq_len})')

        key_proj = self.norm_k(self.cmp_linear_k(key))
        value_proj = self.norm_v(self.cmp_linear_v(value))

        if not self.training:
            pool_mask = None if all_valid else mask
            mean, variance = self._pool_from_key_eval(
                key_proj, value_proj, pool_mask, chunk_size=eval_chunk_size
            )
            frame_logprec_mean: torch.Tensor | None = None
            logprec_l2: torch.Tensor | None = None
        else:
            if mask is None:
                mask = torch.ones((bsz, seq_len), dtype=torch.bool, device=key.device)
            mean, variance, frame_logprec_mean, logprec_l2 = self._pool_from_key_with_stats(
                key_proj, value_proj, mask
            )

        mean_flat = mean.flatten(1)
        with torch.autocast(device_type=key.device.type, enabled=False):
            if not self.bn_embed.training and self.bn_embed.running_var is not None:
                bn_denom = self.bn_embed.running_var.float() + float(self.bn_embed.eps)
            else:
                bn_denom = _batch_var_matching_bn(mean_flat, self.bn_embed)
            bn_mean = self.bn_embed(mean_flat.float())
            embedding = self.pooling_fc(bn_mean)
            gamma_sq = (
                self.bn_embed.weight.float().square()
                if self.bn_embed.affine and self.bn_embed.weight is not None
                else 1.0
            )
            var_bn = variance.flatten(1).float() * gamma_sq / bn_denom
            embedding_var = (
                F.linear(var_bn, self.pooling_fc.weight.float().square()).clamp_min(1e-8)
                if compute_embedding_var
                else None
            )

        return GaussianDiagOutput(
            embedding=embedding,
            embedding_var=embedding_var,
            value=value_proj,
            frame_logprec_mean=frame_logprec_mean,
            logprec_l2=logprec_l2,
            var_bn=var_bn,
        )
