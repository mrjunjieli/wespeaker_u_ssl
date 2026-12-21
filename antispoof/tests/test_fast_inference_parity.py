"""Bit-exact and numerical parity tests for Phase 1 fast inference optimizations."""
from __future__ import annotations

import numpy as np
import pytest
import torch
from transformers import Wav2Vec2BertConfig

from u_ssl_antispoof.frontends.seamless_fbank import SeamlessM4TGpuFbank
from u_ssl_antispoof.models.antispoof_model import USSLAntiSpoofModel
from u_ssl_antispoof.models.detection_heads import ProbitBCEHead


def _tiny_w2vbert_config() -> Wav2Vec2BertConfig:
    return Wav2Vec2BertConfig(
        hidden_size=32,
        num_hidden_layers=3,
        num_attention_heads=4,
        intermediate_size=64,
        conv_depthwise_kernel_size=7,
        feature_projection_input_dim=160,
        position_embeddings_type="relative_key",
        left_max_position_embeddings=16,
        right_max_position_embeddings=4,
        layerdrop=0.0,
        apply_spec_augment=False,
        attention_dropout=0.0,
        hidden_dropout=0.0,
        conformer_conv_dropout=0.0,
    )


def _build_tiny_det_model(
    *,
    head_type: str = "probit_bce",
    frozen_frontend: bool = True,
    enable_region: bool = False,
    enable_source: bool = False,
) -> USSLAntiSpoofModel:
    torch.manual_seed(1234)
    model = USSLAntiSpoofModel(
        custom_w2vbert_config=_tiny_w2vbert_config(),
        frozen_frontend=frozen_frontend,
        head_num=8,
        embed_dim=16,
        compression_dim=8,
        pooling_head_chunk_size=4,
        pooling_checkpoint=False,
        detection_head_type=head_type,
        enable_region=enable_region,
        region_head_args={"hidden_dim": 16, "dilations": [1, 2]} if enable_region else None,
        enable_source=enable_source,
        num_source_classes=6,
        source_head_args={"subcenters": 2, "k_top": 2} if enable_source else None,
    )
    # Populate non-trivial BN running stats so eval BN scaling is exercised thoroughly.
    with torch.no_grad():
        model.pooling.bn_embed.running_mean.copy_(torch.randn_like(model.pooling.bn_embed.running_mean) * 0.2)
        model.pooling.bn_embed.running_var.copy_(torch.rand_like(model.pooling.bn_embed.running_var) + 0.5)
        model.pooling.weights_k.copy_(torch.randn_like(model.pooling.weights_k))
        model.pooling.weights_v.copy_(torch.randn_like(model.pooling.weights_v))
    return model.eval()


def test_seamless_fbank_int16_vs_float32_exact_zero_diff():
    """int16 direct Kaldi path must match float32 (int16 / 32768.0) with strict 0.0 max_diff."""
    fbank = SeamlessM4TGpuFbank().eval()
    rng = np.random.default_rng(2026)

    # 1. Exact-4s batch (including extreme int16 boundaries -32768 and 32767)
    pcm_4s = rng.integers(-32768, 32768, size=(3, 64000), dtype=np.int16)
    pcm_4s[0, 0] = -32768
    pcm_4s[0, 1] = 32767
    pcm_4s[0, 2] = 0
    wav_i16 = torch.from_numpy(pcm_4s)
    wav_f32 = torch.from_numpy(pcm_4s.astype(np.float32) * (1.0 / 32768.0))

    feat_i16, mask_i16 = fbank(wav_i16)
    feat_f32, mask_f32 = fbank(wav_f32)
    assert torch.equal(mask_i16, mask_f32)
    assert float((feat_i16 - feat_f32).abs().max().item()) == 0.0

    # 2. Variable-length padded batch covering min_samples, odd fbank frames, and 4s
    lengths = [560, 720, 16000, 32123, 64000]
    max_len = max(lengths)
    pcm_var = np.zeros((len(lengths), max_len), dtype=np.int16)
    for i, n in enumerate(lengths):
        pcm_var[i, :n] = rng.integers(-32768, 32768, size=(n,), dtype=np.int16)
    wav_lens = torch.tensor(lengths, dtype=torch.long)

    feat_v_i16, mask_v_i16 = fbank(torch.from_numpy(pcm_var), wav_lens)
    feat_v_f32, mask_v_f32 = fbank(
        torch.from_numpy(pcm_var.astype(np.float32) * (1.0 / 32768.0)), wav_lens
    )
    assert torch.equal(mask_v_i16, mask_v_f32)
    assert float((feat_v_i16 - feat_v_f32).abs().max().item()) == 0.0

    # 3. Ultrashort (< MIN_SAMPLES = 560) and 1D inputs
    pcm_short = rng.integers(-32768, 32768, size=(120,), dtype=np.int16)
    feat_s_i16, mask_s_i16 = fbank(torch.from_numpy(pcm_short))
    feat_s_f32, mask_s_f32 = fbank(torch.from_numpy(pcm_short.astype(np.float32) * (1.0 / 32768.0)))
    assert torch.equal(mask_s_i16, mask_s_f32)
    assert float((feat_s_i16 - feat_s_f32).abs().max().item()) == 0.0


def test_conformer_pointwise_linear_vs_conv1d_parity():
    """Fast Conformer conv module (F.linear + reduced transposes) matches HF Conv1d(k=1) exactly."""
    model = _build_tiny_det_model()
    fe = model.frontend
    conv_mod = fe.encoder.encoder.layers[0].conv_module

    torch.manual_seed(77)
    x = torch.randn(3, 199, 32)

    with torch.no_grad():
        # Unmasked (all_valid)
        ref_unmasked = conv_mod(x, attention_mask=None)
        fast_unmasked = fe._fast_conv_module(conv_mod, x, conv_pad_mask=None)
        max_diff_unmasked = float((fast_unmasked - ref_unmasked).abs().max().item())
        assert max_diff_unmasked == 0.0, f"unmasked conv max_diff={max_diff_unmasked:.3e}"

        # Masked variable-length
        attn_mask = torch.ones((3, 199), dtype=torch.long)
        attn_mask[1, 120:] = 0
        attn_mask[2, 45:] = 0
        ref_masked = conv_mod(x, attention_mask=attn_mask)
        fast_masked = fe._fast_conv_module(
            conv_mod, x, conv_pad_mask=~attn_mask.bool().unsqueeze(-1)
        )
        max_diff_masked = float((fast_masked - ref_masked).abs().max().item())
        assert max_diff_masked == 0.0, f"masked conv max_diff={max_diff_masked:.3e}"

        # Direct pointwise Conv1d(k=1) vs F.linear check on exact weight/input
        x_ln = conv_mod.layer_norm(x)
        pw1_ref = conv_mod.pointwise_conv1(x_ln.transpose(1, 2)).transpose(1, 2)
        pw1_fast = torch.nn.functional.linear(
            x_ln, conv_mod.pointwise_conv1.weight.squeeze(-1), conv_mod.pointwise_conv1.bias
        )
        assert float((pw1_fast - pw1_ref).abs().max().item()) == 0.0


def test_all_valid_fast_path_exact_zero_diff():
    """On exact-4s (T=199) batches, all_valid=True matches all_valid=False with strict 0.0 diff."""
    model = _build_tiny_det_model()
    rng = np.random.default_rng(999)
    wav_i16 = torch.from_numpy(rng.integers(-32768, 32768, size=(3, 64000), dtype=np.int16))
    wav_lens = torch.full((3,), 64000, dtype=torch.long)

    with torch.no_grad():
        hs_av, mask_av = model.frontend.forward_fast(wav_i16, wav_lens, all_valid=True)
        hs_mk, mask_mk = model.frontend.forward_fast(wav_i16, wav_lens, all_valid=False)
        assert torch.equal(mask_av, mask_mk)
        assert mask_av.shape == (3, 199) and bool(mask_av.all())
        for i, (a, b) in enumerate(zip(hs_av, hs_mk)):
            assert float((a - b).abs().max().item()) == 0.0, f"layer {i} differed with all_valid=True"

        logits_av = model.inference_detection_fast(wav_i16, wav_lens, all_valid=True)
        logits_mk = model.inference_detection_fast(wav_i16, wav_lens, all_valid=False)
        assert float((logits_av - logits_mk).abs().max().item()) == 0.0


def test_self_attention_and_streaming_kv_parity():
    """Fused QKV + rel_key gather and streaming KV match HF encoder + GaussianDiag weighted sum."""
    model = _build_tiny_det_model()
    fe = model.frontend
    rng = np.random.default_rng(314)
    lengths = [560, 16000, 64000]
    wav_f32 = torch.zeros((len(lengths), max(lengths)), dtype=torch.float32)
    for i, n in enumerate(lengths):
        wav_f32[i, :n] = torch.from_numpy(rng.uniform(-0.8, 0.8, size=(n,)).astype(np.float32))
    wav_lens = torch.tensor(lengths, dtype=torch.long)

    with torch.no_grad():
        # Compare self_attn directly
        x = torch.randn(3, 50, 32)
        attn_mask_1d = torch.ones((3, 50), dtype=torch.long)
        attn_mask_1d[0, 10:] = 0
        ext_mask = (1.0 - attn_mask_1d[:, None, None, :].float()) * torch.finfo(torch.float32).min
        layer0_attn = fe.encoder.encoder.layers[0].self_attn
        ref_attn_out, _ = layer0_attn(x, attention_mask=ext_mask.expand(3, 1, 50, 50))
        fast_attn_out = fe._fast_self_attention(0, layer0_attn, x, attention_mask=ext_mask)
        assert float((fast_attn_out - ref_attn_out).abs().max().item()) < 1e-5

        # Compare streaming KV against standard frontend.forward + weighted sum
        hs_ref, mask_ref = fe(wav_f32, wav_lens)
        wk = model.pooling.weights_k.softmax(dim=0)
        wv = model.pooling.weights_v.softmax(dim=0)
        key_ref = sum(h * wk[i] for i, h in enumerate(hs_ref))
        val_ref = sum(h * wv[i] for i, h in enumerate(hs_ref))

        key_fast, val_fast, mask_fast = fe.forward_streaming_kv(
            wav_f32, wav_lens, model.pooling.weights_k, model.pooling.weights_v, all_valid=False
        )
        assert torch.equal(mask_ref, mask_fast)
        assert float((key_fast - key_ref).abs().max().item()) < 1e-5
        assert float((val_fast - val_ref).abs().max().item()) < 1e-5

        # Compare GaussianDiag.forward_from_kv against GaussianDiag.forward
        pool_ref = model.pooling(hs_ref, mask_ref)
        pool_fast = model.pooling.forward_from_kv(
            key_fast, val_fast, mask_fast, compute_embedding_var=False, eval_chunk_size=16
        )
        assert pool_fast.embedding_var is None
        assert pool_fast.frame_logprec_mean is None
        assert pool_fast.logprec_l2 is None
        assert float((pool_fast.embedding - pool_ref.embedding).abs().max().item()) < 1e-5
        assert float((pool_fast.var_bn - pool_ref.var_bn).abs().max().item()) < 1e-5


@pytest.mark.parametrize("head_type", ["probit_bce", "oc_softmax", "linear", "mse_p2sgrad"])
def test_inference_detection_fast_vs_inference_parity(head_type: str):
    """End-to-end inference_detection_fast matches model.inference() < 1e-5 across heads & batch types."""
    model = _build_tiny_det_model(head_type=head_type)
    rng = np.random.default_rng(4242)

    # 1. Exact-4s batch (int16 & float32, all_valid=True)
    pcm_4s = rng.integers(-32768, 32768, size=(4, 64000), dtype=np.int16)
    wav_4s_i16 = torch.from_numpy(pcm_4s)
    wav_4s_f32 = torch.from_numpy(pcm_4s.astype(np.float32) * (1.0 / 32768.0))
    lens_4s = torch.full((4,), 64000, dtype=torch.long)

    ref_4s = model.inference(wav_4s_f32, lens_4s)["det_logits"]
    fast_4s_i16 = model.inference_detection_fast(wav_4s_i16, lens_4s, all_valid=True)
    fast_4s_f32 = model.inference_detection_fast(wav_4s_f32, lens_4s, all_valid=True)

    assert fast_4s_i16.shape == (4,) and fast_4s_i16.dtype == torch.float32
    assert float((fast_4s_i16 - fast_4s_f32).abs().max().item()) == 0.0
    assert float((fast_4s_i16 - ref_4s).abs().max().item()) < 1e-5

    # 2. Variable-length padded batch (all_valid=False)
    lengths = [560, 720, 16000, 32123, 64000]
    pcm_var = np.zeros((len(lengths), max(lengths)), dtype=np.int16)
    for i, n in enumerate(lengths):
        pcm_var[i, :n] = rng.integers(-32768, 32768, size=(n,), dtype=np.int16)
    wav_var_i16 = torch.from_numpy(pcm_var)
    wav_var_f32 = torch.from_numpy(pcm_var.astype(np.float32) * (1.0 / 32768.0))
    lens_var = torch.tensor(lengths, dtype=torch.long)

    ref_var = model.inference(wav_var_f32, lens_var)["det_logits"]
    fast_var = model.inference_detection_fast(wav_var_i16, lens_var, all_valid=False)
    assert fast_var.shape == (len(lengths),) and fast_var.dtype == torch.float32
    assert float((fast_var - ref_var).abs().max().item()) < 1e-5

    # 3. Odd fbank length (720 samples -> 3 fbank frames -> trailing masked stacked frame) with all_valid=True safety
    pcm_odd = rng.integers(-32768, 32768, size=(2, 720), dtype=np.int16)
    ref_odd = model.inference(torch.from_numpy(pcm_odd.astype(np.float32) / 32768.0))["det_logits"]
    fast_odd = model.inference_detection_fast(torch.from_numpy(pcm_odd), all_valid=True)
    assert float((fast_odd - ref_odd).abs().max().item()) < 1e-5


def test_triad_fallback_and_state_dict_and_cache_invalidation():
    """Verify Triad fallback, zero state_dict key drift, train() invalidation, and weight-edit safety."""
    # 1. Triad fallback produces exact parity with model.inference()["det_logits"]
    triad = _build_tiny_det_model(enable_region=True, enable_source=True)
    wav = torch.randn(2, 16000)
    ref_triad = triad.inference(wav)["det_logits"]
    fast_triad = triad.inference_detection_fast(wav, all_valid=True)
    assert float((fast_triad - ref_triad).abs().max().item()) == 0.0

    # 2. Zero state_dict key changes before and after fast eval caching
    model = _build_tiny_det_model(head_type="probit_bce", frozen_frontend=False)
    assert isinstance(model.detection_head, ProbitBCEHead)
    keys_before = list(model.state_dict().keys())

    wav_4s = torch.randn(2, 64000)
    logits_1 = model.inference_detection_fast(wav_4s, all_valid=True)
    assert len(model.frontend._qkv_cache) == model.frontend.num_layers
    assert len(model.frontend._dist_idx_cache) >= 1
    assert model.detection_head._cached_w_eff_sq is not None

    keys_after = list(model.state_dict().keys())
    assert keys_after == keys_before

    # 3. In-place weight mutation (e.g. load_state_dict without train()) auto-invalidates caches
    with torch.no_grad():
        model.detection_head.classifier.weight.mul_(1.7)
        model.frontend.encoder.encoder.layers[0].self_attn.linear_q.weight.mul_(0.8)
    logits_mut_fast = model.inference_detection_fast(wav_4s, all_valid=True)
    logits_mut_ref = model.inference(wav_4s)["det_logits"]
    assert not torch.allclose(logits_1, logits_mut_fast, atol=1e-4)
    assert float((logits_mut_fast - logits_mut_ref).abs().max().item()) < 1e-5

    # 4. train(True) explicitly clears all eval caches and training backward still works cleanly
    model.train(True)
    assert len(model.frontend._qkv_cache) == 0
    assert len(model.frontend._dist_idx_cache) == 0
    assert model.detection_head._cached_w_eff_sq is None

    wav_train = torch.randn(2, 16000)
    labels = torch.tensor([0, 1], dtype=torch.long)
    out = model(wav_train, labels=labels)
    out["det_out"]["loss"].backward()
    assert torch.isfinite(out["det_out"]["loss"])
    assert model.detection_head.classifier.weight.grad is not None
    assert torch.isfinite(model.detection_head.classifier.weight.grad).all()
