# DF-Arena Anti-Spoofing Adaptation (`u_ssl_antispoof`)

End-to-end audio anti-spoofing adaptation built directly on top of **`wespeaker.models.gaussian_diag.GaussianDiag`** (intact 24-layer `facebook/w2v-bert-2.0` + Masked Uncertainty-MHFA) and **`ProbitBCEHead`**, benchmarked on the canonical 14-corpus **DF-Arena-14** suite (`2,378,657` trials).

---

## 1. Summary of Changes vs. Upstream `wespeaker_u_ssl`

### A. Core Fixes in `wespeaker/models/gaussian_diag.py` (100% Backward-Compatible)
All existing speaker-recognition callers (`model(x)` returning `(value, embedding_var, embedding)` and `_pool_from_key(k, v)` returning `(mean, variance)`) remain unchanged. Four upgrades were added in-place:
1. **Variable-length frame masking (`frame_mask`)**: Padded frames are masked with `-inf` prior to `logsumexp` with `torch.where` NaN-safe backward gating so padding contributes strictly zero precision.
2. **Batch-var-consistent `BatchNorm1d` / `SyncBatchNorm` variance propagation (`_batch_var_matching_bn`)**: In training mode, `variance` is scaled by the exact (cross-rank synced) batch variance used by `bn_embed` instead of lagging `running_var`.
3. **Pre-projection variance (`var_bn`) & log-precision L2 regularization (`logprec_l2`)**: Exposes `var_bn [B, H*D]` so downstream linear classifiers can compute exact full-covariance projected variance without diagonal approximation error, and computes masked `mean(ell^2)` over valid frames to prevent variance collapse under Probit BCE.
4. **Streaming layer fusion & fast eval (`forward_from_kv`)**: Avoids materializing `[B, T, 25, 1024]` during layer fusion and skips unused training statistics in eval mode.

### B. Anti-Spoofing Adaptation in `antispoof/`
- **Exact Full-Covariance `ProbitBCEHead`** (`antispoof/src/u_ssl_antispoof/models/detection_heads.py`):
  - Merges classifier weight and pooling projection $w_{\text{eff}} = (w \odot m_{\text{drop}}) W_{\text{fc}}$ to compute exact logit variance $\sigma_z^2 = \sum_j w_{\text{eff}, j}^2 v_{\text{bn}, j}$ (eliminating the ~1.37× diagonal approximation error).
  - Applies MacKay Probit attenuation $z_{\text{eff}} = \mu_z / \sqrt{1 + \frac{\pi}{8}\sigma_z^2}$ in both training (`BCEWithLogits(z_eff, y) + 1e-3 * logprec_l2`) and inference.
- **Intact 24-Layer `W2V-BERT 2.0` + Pure-GPU `SeamlessM4TGpuFbank`** (`frontends/w2vbert.py`, `frontends/seamless_fbank.py`): zero layer pruning (`layerdrop=0.0`), lossless Conformer `Conv1d(k=1) -> F.linear`, and optional `torch.compile` fixed-bucket evaluation.
- **Stratified Without-Replacement Cycling & 20k-Step Stage 2** (`data/sampler.py`, `configs/det_s2_ft_20k.yaml`): Two-stage training (Stage 1 frozen backbone -> Stage 2 joint BF16 fine-tuning for 20k steps / 5.12M draws with RawBoost + MUSAN + RIR + splice augmentation, achieving 100% bonafide coverage and 72% unique sample coverage).

---

## 2. DF-Arena-14 Results (Official Protocol, EER % ↓)

Official ASVspoof 2021 scorers are used for `21LA` and `21DF`; the remaining 12 splits use pooled EER; `14-Avg` is the unweighted arithmetic mean across all 14 splits (`2,378,657` total trials).

| Model | 19LA | 21LA* | 21DF* | ITW | AS5-T1 | CodecFake | LibriSeVoc | FoR | DFADD | SONAR | ADD22-T1 | ADD22-T3 | ADD23-R1 | ADD23-R2 | **14-Avg** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DF-Arena-1B (1.15B) | 1.14 | 4.66 | **1.75** | **0.91** | 17.25 | 8.37 | 0.15 | 2.92 | **0.00** | 1.09 | 22.21 | 2.20 | 5.08 | 11.54 | 5.66 |
| **U-SSL `det_s2_20k` Ep4 (max)** | 0.48 | 3.89 | 3.46 | 1.57 | 12.36 | 0.18 | **0.00** | **0.09** | **0.00** | 0.06 | 10.03 | **0.98** | 3.22 | 5.42 | **2.98** |
| **U-SSL `det_s2_20k` Avg (max)** | 0.44 | 3.76 | 3.46 | 1.42 | 12.44 | 0.16 | **0.00** | **0.09** | **0.00** | 0.09 | 9.65 | 1.04 | 2.94 | 4.88 | **2.88** |
| **U-SSL `det_s2_20k` Avg (mean)** | **0.21** | **3.56** | 3.38 | 1.43 | **11.89** | **0.13** | **0.00** | **0.09** | **0.00** | **0.00** | **9.53** | 1.15 | **2.69** | **4.66** | **2.76** |

> `det_s2_20k` Ep4 official `21LA min t-DCF = 0.2758` (`Avg mean = 0.2717`). Relative to `DF-Arena-1B` (5.66%), `det_s2_20k` reduces 14-corpus mean EER by **47.3%–51.2%** with roughly half the backbone parameters (~600M W2V-BERT 2.0).

---

## 3. Quickstart & Environment Variables

Configure dataset and model roots before running training or evaluation:

```bash
export U_SSL_W2VBERT_DIR=/path/to/w2v-bert-2.0
export U_SSL_DATA_ROOT=/path/to/unispoof_data
export U_SSL_FLASH_DATA_ROOT=/path/to/unispoof_data   # optional fast NVMe mirror
export U_SSL_ASSETS_ROOT=/path/to/assets              # manifests & ASVspoof2021 keys
export U_SSL_AUG_ROOT=/path/to/musan_rir_lmdb
```

Run tests (from repo root):

```bash
PYTHONPATH=.:antispoof/src pytest tests/test_gaussian_diag.py antispoof/tests/
```

Launch Stage 1 & Stage 2 training:

```bash
PYTHONPATH=.:antispoof/src torchrun --nproc_per_node=8 antispoof/scripts/train.py \
  --config antispoof/configs/det_s1_frozen.yaml

PYTHONPATH=.:antispoof/src torchrun --nproc_per_node=8 antispoof/scripts/train.py \
  --config antispoof/configs/det_s2_ft_20k.yaml
```

Evaluate on DF-Arena-14:

```bash
PYTHONPATH=.:antispoof/src torchrun --nproc_per_node=8 antispoof/scripts/eval.py \
  --ckpt exp/det_s2_ft_20k/models/avg_model.pt \
  --suite antispoof/configs/suites/df_arena14_v1.toml \
  --out outputs/eval_det_s2_20k_avg_df14.json
```
