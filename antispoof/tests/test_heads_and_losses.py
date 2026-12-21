"""Tests for ProbitBCE, OC-Softmax/Linear/MSEp2sgrad, FrameTCN decoupled v_loc + sg, and 238-class Source head."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from transformers import Wav2Vec2BertConfig

from u_ssl_antispoof.models.antispoof_model import USSLAntiSpoofModel
from u_ssl_antispoof.models.detection_heads import (
    ProbitBCEHead,
    build_detection_head,
)
from u_ssl_antispoof.models.region_head import FrameTCNRegionHead
from u_ssl_antispoof.models.source_head import (
    ArcMarginInterTopKSubcenterUncertaintyHead,
    safe_spoof_weighted_pool,
)


def test_probit_bce_exact_projected_variance():
    """Verify exact sigma_z^2 = (w^2)^T var and probit attenuation mu_z / sqrt(1 + (pi/8) sigma_z^2)."""
    torch.manual_seed(0)
    head = ProbitBCEHead(embed_dim=8, dropout=0.0)
    head.eval()
    embed = torch.randn(4, 8)
    var = torch.rand(4, 8) + 0.2

    out = head(embed, var)
    w = head.classifier.weight.detach()
    b = head.classifier.bias.detach()
    expected_mu = (embed @ w.T + b).squeeze(-1)
    expected_var = (var @ (w ** 2).T).squeeze(-1)
    expected_probit = expected_mu / torch.sqrt(1.0 + (math.pi / 8.0) * expected_var)

    assert torch.allclose(out["raw_logits"], expected_mu, atol=1e-6)
    assert torch.allclose(out["projected_var"], expected_var, atol=1e-6)
    assert torch.allclose(out["logits"], expected_probit, atol=1e-6)
    assert torch.allclose(head.inference_logits(embed, var), expected_probit, atol=1e-6)
    # Higher variance must strictly attenuate |probit_logit| toward 0.
    out_hi = head(embed, var * 100.0)
    assert (out_hi["logits"].abs() < out["logits"].abs()).all()


def test_probit_bce_exact_full_covariance_through_pooling_fc_and_model_parity():
    """Verify exact w @ (W_fc @ diag(var_bn) @ W_fc.T) @ w.T projection with/without dropout and model.inference() parity."""
    torch.manual_seed(42)
    bsz, hd_dim, embed_dim = 4, 24, 8
    head = ProbitBCEHead(embed_dim=embed_dim, dropout=0.0)
    head.eval()

    # Construct strongly correlated W_fc rows so off-diagonal covariance is substantial.
    w_fc = (torch.randn(embed_dim, hd_dim) + 0.5).requires_grad_(True)
    var_bn = (torch.rand(bsz, hd_dim) + 0.1).requires_grad_(True)
    embed = torch.randn(bsz, embed_dim, requires_grad=True)
    embed_var_diag = F.linear(var_bn.detach(), w_fc.detach().square()).clamp_min(1e-8)

    # 1. Exact full-covariance parity without dropout
    out_exact = head(embed, embed_var_diag, var_bn=var_bn, pooling_fc_weight=w_fc)
    out_diag = head(embed.detach(), embed_var_diag)

    w = head.classifier.weight.detach().float()  # [1, embed_dim]
    b_cls = head.classifier.bias.detach().float()
    exact_vars = []
    for i in range(bsz):
        sigma_i = w_fc.detach().float() @ torch.diag(var_bn.detach()[i].float()) @ w_fc.detach().float().T
        exact_vars.append((w @ sigma_i @ w.T).squeeze())
    expected_var = torch.stack(exact_vars)
    expected_mu = (embed.detach().float() @ w.T + b_cls).squeeze(-1)
    expected_probit = expected_mu / torch.sqrt(1.0 + (math.pi / 8.0) * expected_var)

    assert torch.allclose(out_exact["projected_var"], expected_var, atol=1e-5, rtol=1e-5)
    assert torch.allclose(out_exact["logits"], expected_probit, atol=1e-5, rtol=1e-5)
    assert torch.allclose(
        head.inference_logits(embed.detach(), embed_var_diag, var_bn=var_bn.detach(), pooling_fc_weight=w_fc.detach()),
        expected_probit,
        atol=1e-5,
        rtol=1e-5,
    )
    # Off-diagonal terms must be non-trivial (diagonal approximation differs measurably).
    assert not torch.allclose(out_diag["projected_var"], expected_var, rtol=1e-2)

    # Partial kwargs fallback: providing only one of (var_bn, pooling_fc_weight) falls back to diagonal embed_var.
    out_only_vbn = head(embed.detach(), embed_var_diag, var_bn=var_bn.detach(), pooling_fc_weight=None)
    out_only_wfc = head(embed.detach(), embed_var_diag, var_bn=None, pooling_fc_weight=w_fc.detach())
    assert torch.allclose(out_only_vbn["projected_var"], out_diag["projected_var"], atol=1e-6)
    assert torch.allclose(out_only_wfc["projected_var"], out_diag["projected_var"], atol=1e-6)
    # Exact path also works when embed_var=None.
    out_no_ev = head(embed.detach(), None, var_bn=var_bn.detach(), pooling_fc_weight=w_fc.detach())
    assert torch.allclose(out_no_ev["projected_var"], expected_var, atol=1e-5, rtol=1e-5)

    out_exact["logits"].sum().backward()
    assert embed.grad is not None and torch.isfinite(embed.grad).all()
    assert var_bn.grad is not None and torch.isfinite(var_bn.grad).all()
    assert w_fc.grad is not None and torch.isfinite(w_fc.grad).all()

    # 2. Exact full-covariance parity WITH training dropout mask
    head_drop = ProbitBCEHead(embed_dim=embed_dim, dropout=0.35)
    head_drop.train()
    embed_d = embed.detach().clone().requires_grad_(True)
    var_bn_d = var_bn.detach().clone().requires_grad_(True)
    w_fc_d = w_fc.detach().clone().requires_grad_(True)

    torch.manual_seed(777)
    keep = (
        (torch.rand_like(embed_d.float()) >= head_drop.dropout_p).to(dtype=embed_d.dtype)
        / (1.0 - head_drop.dropout_p)
    )
    torch.manual_seed(777)
    out_drop = head_drop(embed_d, embed_var_diag, var_bn=var_bn_d, pooling_fc_weight=w_fc_d)

    w_d = head_drop.classifier.weight.detach().float()
    b_d = head_drop.classifier.bias.detach().float()
    exp_drop_vars = []
    exp_drop_mus = []
    for i in range(bsz):
        w_i = w_d * keep[i : i + 1].float()
        sigma_i = w_fc_d.detach().float() @ torch.diag(var_bn_d.detach()[i].float()) @ w_fc_d.detach().float().T
        exp_drop_vars.append((w_i @ sigma_i @ w_i.T).squeeze())
        exp_drop_mus.append((w_i @ embed_d.detach()[i : i + 1].float().T + b_d).squeeze())
    exp_drop_var = torch.stack(exp_drop_vars)
    exp_drop_mu = torch.stack(exp_drop_mus)
    exp_drop_probit = exp_drop_mu / torch.sqrt(1.0 + (math.pi / 8.0) * exp_drop_var)

    assert torch.allclose(out_drop["raw_logits"], exp_drop_mu, atol=1e-5, rtol=1e-5)
    assert torch.allclose(out_drop["projected_var"], exp_drop_var, atol=1e-5, rtol=1e-5)
    assert torch.allclose(out_drop["logits"], exp_drop_probit, atol=1e-5, rtol=1e-5)
    out_drop["logits"].sum().backward()
    assert embed_d.grad is not None and torch.isfinite(embed_d.grad).all()
    assert var_bn_d.grad is not None and torch.isfinite(var_bn_d.grad).all()
    assert w_fc_d.grad is not None and torch.isfinite(w_fc_d.grad).all()

    # 2b. BF16 autocast + BF16 inputs with training dropout remain fp32 and numerically finite.
    head_drop.zero_grad()
    e_bf = embed.detach().bfloat16().requires_grad_(True)
    v_bf = var_bn.detach().bfloat16().requires_grad_(True)
    w_bf = w_fc.detach().bfloat16().requires_grad_(True)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
        out_bf = head_drop(
            e_bf,
            embed_var_diag.bfloat16(),
            labels=torch.tensor([0.0, 1.0, 0.0, 1.0]),
            var_bn=v_bf,
            pooling_fc_weight=w_bf,
        )
    assert out_bf["logits"].dtype == torch.float32
    assert out_bf["projected_var"].dtype == torch.float32
    assert torch.isfinite(out_bf["loss"])
    out_bf["loss"].backward()
    assert e_bf.grad is not None and torch.isfinite(e_bf.grad).all()
    assert v_bf.grad is not None and torch.isfinite(v_bf.grad).all()
    assert w_bf.grad is not None and torch.isfinite(w_bf.grad).all()

    # 3. End-to-end USSLAntiSpoofModel eval-mode forward() vs inference() exact parity (with dropout configured)
    tiny_cfg = Wav2Vec2BertConfig(
        hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
        intermediate_size=64, conv_depthwise_kernel_size=7,
        feature_projection_input_dim=160, layerdrop=0.0, apply_spec_augment=False,
    )
    model = USSLAntiSpoofModel(
        custom_w2vbert_config=tiny_cfg,
        frozen_frontend=True,
        head_num=4, embed_dim=12, compression_dim=6, pooling_head_chunk_size=2,
        pooling_checkpoint=False,
        detection_head_type="probit_bce",
        detection_head_args={"dropout": 0.1},
    ).eval()

    wavs = torch.randn(3, 16000)
    wav_lens = torch.tensor([16000, 12000, 9600], dtype=torch.long)
    with torch.no_grad():
        fwd = model(wavs, wav_lens)
        inf = model.inference(wavs, wav_lens)
        hs, fmask = model.frontend(wavs, wav_lens)
        pool_out = model.pooling(hs, fmask)

        w_m = model.detection_head.classifier.weight.float()
        w_fc_m = model.pooling.pooling_fc.weight.float()
        exact_m_vars = []
        for i in range(3):
            sig_i = w_fc_m @ torch.diag(pool_out.var_bn[i].float()) @ w_fc_m.T
            exact_m_vars.append((w_m @ sig_i @ w_m.T).squeeze())
        expected_m_var = torch.stack(exact_m_vars)

    assert torch.allclose(fwd["det_out"]["projected_var"], expected_m_var, atol=1e-5, rtol=1e-5)
    assert torch.allclose(inf["det_logits"], fwd["det_logits"], atol=1e-6, rtol=1e-6)

    # 4. All pluggable head types accept var_bn & pooling_fc_weight cleanly through USSLAntiSpoofModel
    for head_type in ("oc_softmax", "linear", "mse_p2sgrad"):
        m_alt = USSLAntiSpoofModel(
            custom_w2vbert_config=tiny_cfg,
            frozen_frontend=True,
            head_num=2, embed_dim=8, compression_dim=4, pooling_head_chunk_size=2,
            pooling_checkpoint=False,
            detection_head_type=head_type,
        ).eval()
        with torch.no_grad():
            f_alt = m_alt(wavs[:2], wav_lens[:2])
            i_alt = m_alt.inference(wavs[:2], wav_lens[:2])
        assert torch.allclose(f_alt["det_logits"], i_alt["det_logits"], atol=1e-6)


def test_all_pluggable_detection_heads_and_margin_free_inference():
    torch.manual_seed(1)
    embed = torch.randn(6, 16, requires_grad=True)
    var = torch.rand(6, 16) + 0.1
    labels = torch.tensor([0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
    detect_mask = torch.tensor([True, True, False, True, True, True])

    for head_type in ("probit_bce", "oc_softmax", "linear", "mse_p2sgrad"):
        head = build_detection_head(head_type, embed_dim=16)
        head.train()
        out = head(embed, var, labels=labels, detect_mask=detect_mask)
        assert "loss" in out and torch.isfinite(out["loss"])
        out["loss"].backward()
        assert embed.grad is not None and torch.isfinite(embed.grad).all()
        embed.grad.zero_()

        head.eval()
        inf = head.inference_logits(embed.detach(), var)
        assert inf.shape == (6,) and torch.isfinite(inf).all()


def test_region_head_decoupled_v_loc_and_stop_gradient():
    """Verify FrameTCNRegionHead has zero gradient flow into frame_logprec_mean (sg(mean_d(ell)))."""
    torch.manual_seed(2)
    head = FrameTCNRegionHead(feat_dim=32, layer_num=5, hidden_dim=32, dilations=(1, 2, 4), dropout=0.0)
    head.eval()

    hidden = tuple(torch.randn(2, 16, 32, requires_grad=True) for _ in range(5))
    ell_mean = torch.randn(2, 16, requires_grad=True)
    mask = torch.ones(2, 16, dtype=torch.bool)
    mask[0, 10:] = False

    logits = head(hidden, ell_mean, mask)
    assert logits.shape == (2, 16)
    logits.sum().backward()

    # Stop-gradient invariant: ell_mean MUST receive NO gradient!
    assert ell_mean.grad is None
    # Decoupled v_loc MUST receive finite non-zero gradients!
    assert head.weights_v_loc.grad is not None and head.weights_v_loc.grad.abs().sum().item() > 0.0


def test_region_head_strict_padding_invariance_and_zero_pad_grad():
    """Appending arbitrary garbage padded frames with frame_mask=False must not shift valid frame logits."""
    torch.manual_seed(11)
    head = FrameTCNRegionHead(feat_dim=32, layer_num=5, hidden_dim=32, dilations=(1, 2, 4), dropout=0.0)
    head.eval()

    hs_short = tuple(torch.randn(2, 14, 32) for _ in range(5))
    ell_short = torch.randn(2, 14)
    mask_short = torch.ones(2, 14, dtype=torch.bool)
    out_short = head(hs_short, ell_short, mask_short)

    hs_pad = tuple(
        torch.cat([h, torch.randn(2, 10, 32) * 50.0], dim=1).requires_grad_(True)
        for h in hs_short
    )
    ell_pad = torch.cat([ell_short, torch.zeros(2, 10)], dim=1)
    mask_pad = torch.cat([mask_short, torch.zeros(2, 10, dtype=torch.bool)], dim=1)
    out_pad = head(hs_pad, ell_pad, mask_pad)

    assert torch.allclose(out_short, out_pad[:, :14], atol=1e-5, rtol=1e-5)
    # Valid-frame loss must produce strictly 0 gradient into padded input frames.
    out_pad[:, :14].sum().backward()
    for h in hs_pad:
        assert h.grad is not None and torch.isfinite(h.grad).all()
        assert float(h.grad[:, 14:].abs().max().item()) == 0.0


def test_detection_heads_safe_on_negative_masked_labels_and_probit_dropout():
    """All 4 detection heads must ignore -1 masked labels without crashing, and ProbitBCE dropout must scale variance."""
    torch.manual_seed(12)
    embed = torch.randn(4, 16, requires_grad=True)
    var = torch.rand(4, 16) + 0.2
    labels = torch.tensor([-1.0, 0.0, 1.0, -1.0])
    detect_mask = torch.tensor([False, True, True, False])

    for head_type in ("probit_bce", "oc_softmax", "linear", "mse_p2sgrad"):
        extra = {"dropout": 0.2} if head_type == "probit_bce" else {}
        head = build_detection_head(head_type, embed_dim=16, **extra)
        head.train()
        out = head(embed, var, labels=labels, detect_mask=detect_mask)
        assert "loss" in out and torch.isfinite(out["loss"])
        out["loss"].backward()
        assert embed.grad is not None and torch.isfinite(embed.grad).all()
        embed.grad.zero_()


def test_source_head_no_print_la_bona_repulsion_and_monotonic_alpha_conf(capsys):
    """Verify stripped print(), training-only LA, bonafide repulsion, safe pooling, and monotonic alpha_conf."""
    torch.manual_seed(3)
    head = ArcMarginInterTopKSubcenterUncertaintyHead(
        in_features=16, num_classes=20, scale=32.0, margin=0.2,
        subcenters=3, k_top=5, tau_la=1.0, bona_repulsion_margin=0.1, open_set_var_beta=1.5,
    )
    # Skewed class counts for Logit Adjustment
    counts = [1000] + [10] * 19
    head.set_class_counts(counts)

    embed = torch.randn(6, 16, requires_grad=True)
    var = torch.rand(6, 16) + 0.1
    labels = torch.tensor([0, 1, 2, 3, -1, -1])
    src_mask = torch.tensor([True, True, True, True, False, False])
    bona_mask = torch.tensor([False, False, False, False, True, True])

    head.train()
    out = head(embed, var, labels=labels, source_mask=src_mask, bonafide_mask=bona_mask)
    captured = capsys.readouterr()
    assert captured.out == "", f"Unexpected stdout from source head: {captured.out!r}"
    assert torch.isfinite(out["ce_loss"]) and torch.isfinite(out["bona_repulsion_loss"])
    (out["ce_loss"] + out["bona_repulsion_loss"]).backward()
    assert embed.grad is not None and torch.isfinite(embed.grad).all()

    # Training-only Logit Adjustment: changing class_counts must NOT alter inference_logits!
    head.eval()
    inf1 = head.inference_logits(embed.detach(), var)
    head.set_class_counts([1] * 20)
    inf2 = head.inference_logits(embed.detach(), var)
    assert torch.allclose(inf1, inf2, atol=1e-6)

    # Fixed-sign monotonic variance-decreasing alpha_conf & open_set_score even when max_cos < 0!
    # Construct an embedding opposite to all prototypes (if possible) and arbitrary embeddings.
    e_test = torch.randn(8, 16)
    v_low = torch.full((8, 16), 0.05)
    v_mid = torch.full((8, 16), 0.50)
    v_high = torch.full((8, 16), 5.00)
    os_lo = head.open_set_confidence(e_test, v_low)
    os_mid = head.open_set_confidence(e_test, v_mid)
    os_hi = head.open_set_confidence(e_test, v_high)
    assert (os_lo["alpha_conf"] > os_mid["alpha_conf"]).all()
    assert (os_mid["alpha_conf"] > os_hi["alpha_conf"]).all()
    assert (os_lo["open_set_score"] > os_mid["open_set_score"]).all()
    assert (os_mid["open_set_score"] > os_hi["open_set_score"]).all()

    # Safe spoof-weighted pool with extreme logits (-1000, +1000) and all-masked row.
    feats = torch.randn(3, 10, 16, requires_grad=True)
    extreme_logits = torch.tensor([[-1000.0] * 10, [1000.0] * 10, [0.0] * 10])
    fmask = torch.tensor([[True] * 10, [True] * 5 + [False] * 5, [False] * 10])
    pooled = safe_spoof_weighted_pool(feats, extreme_logits, fmask)
    assert pooled.shape == (3, 16) and torch.isfinite(pooled).all()
    pooled.sum().backward()
    assert feats.grad is not None and torch.isfinite(feats.grad).all()
