"""Tests for masked GaussianDiag invariance, batch-var BN consistency, and chunked checkpointing."""
from __future__ import annotations

import torch

from u_ssl_antispoof.models.gaussian_diag import GaussianDiag


def test_masked_padding_invariance_and_zero_pad_grad():
    """Appending arbitrary garbage padded frames with frame_mask=False must not change output or grad."""
    torch.manual_seed(42)
    pool = GaussianDiag(
        feat_dim=32, layer_num=5, head_num=8, embed_dim=16, compression_dim=16,
        pooling_head_chunk_size=4, pooling_checkpoint=False,
    )
    pool.eval()

    x_short = torch.randn(2, 12, 5, 32, requires_grad=True)
    mask_short = torch.ones(2, 12, dtype=torch.bool)
    out_short = pool(x_short, mask_short)

    # Pad with large garbage values (+50.0 / -50.0) in frames [12:20] with mask=False.
    garbage = torch.randn(2, 8, 5, 32) * 50.0
    x_padded = torch.cat([x_short.detach(), garbage], dim=1).requires_grad_(True)
    mask_padded = torch.zeros(2, 20, dtype=torch.bool)
    mask_padded[:, :12] = True
    out_padded = pool(x_padded, mask_padded)

    assert torch.allclose(out_short.embedding, out_padded.embedding, atol=1e-5, rtol=1e-5)
    assert torch.allclose(out_short.embedding_var, out_padded.embedding_var, atol=1e-5, rtol=1e-5)
    assert out_short.var_bn.shape == (2, 8 * 16) and out_short.var_bn.dtype == torch.float32
    assert (out_short.var_bn >= 0.0).all()
    assert torch.allclose(out_short.var_bn, out_padded.var_bn, atol=1e-5, rtol=1e-5)
    assert torch.allclose(out_short.logprec_l2, out_padded.logprec_l2, atol=1e-5, rtol=1e-5)
    assert torch.allclose(out_short.frame_logprec_mean, out_padded.frame_logprec_mean[:, :12], atol=1e-5)
    assert torch.all(out_padded.frame_logprec_mean[:, 12:] == 0.0)

    # Verify gradients wrt padded frames are strictly 0 and all grads are finite.
    loss = out_padded.embedding.sum() + out_padded.embedding_var.sum() + out_padded.logprec_l2
    loss.backward()
    assert x_padded.grad is not None
    assert torch.isfinite(x_padded.grad).all()
    assert float(x_padded.grad[:, 12:].abs().max().item()) == 0.0


def test_batch_var_bn_consistency_fixes_running_var_lag():
    """In training mode, embedding_var must use batch variance (not lagged running_var)."""
    torch.manual_seed(7)
    pool = GaussianDiag(
        feat_dim=32, layer_num=5, head_num=8, embed_dim=16, compression_dim=16,
        pooling_head_chunk_size=4, pooling_checkpoint=False,
    )
    pool.train()

    x = torch.randn(8, 15, 5, 32) * 0.1
    mask = torch.ones(8, 15, dtype=torch.bool)

    # First pass with default running_var = 1.0
    pool.bn_embed.running_var.fill_(1.0)
    out1 = pool(x, mask)

    # Second pass with running_var perturbed by 238.5x (should NOT affect training-mode embedding_var!)
    pool.bn_embed.running_var.fill_(238.5)
    out2 = pool(x, mask)

    assert torch.allclose(out1.embedding, out2.embedding, atol=1e-6)
    assert torch.allclose(out1.embedding_var, out2.embedding_var, atol=1e-6)
    assert (out1.embedding_var > 0.0).all()

    # In eval mode, running_var SHOULD scale embedding_var consistently with bn_embed.
    pool.eval()
    pool.bn_embed.running_var.fill_(1.0)
    ev1 = pool(x, mask)
    pool.bn_embed.running_var.fill_(4.0)
    ev2 = pool(x, mask)
    # Scaling running_var by 4x divides variance by ~4x.
    ratio = (ev1.embedding_var / ev2.embedding_var).mean().item()
    assert 3.9 < ratio < 4.1


def test_chunked_checkpoint_parity_and_all_masked_safety():
    """Chunked gradient checkpointing matches uncheckpointed forward/backward and handles edge masks."""
    torch.manual_seed(99)
    pool_a = GaussianDiag(
        feat_dim=24, layer_num=4, head_num=8, embed_dim=12, compression_dim=8,
        pooling_head_chunk_size=3, pooling_checkpoint=False,
    )
    pool_b = GaussianDiag(
        feat_dim=24, layer_num=4, head_num=8, embed_dim=12, compression_dim=8,
        pooling_head_chunk_size=3, pooling_checkpoint=True,
    )
    pool_b.load_state_dict(pool_a.state_dict())
    pool_a.train()
    pool_b.train()

    x_a = torch.randn(4, 10, 4, 24, requires_grad=True)
    x_b = x_a.detach().clone().requires_grad_(True)
    mask = torch.ones(4, 10, dtype=torch.bool)
    mask[0, 6:] = False
    mask[1, 1:] = False  # single valid frame edge case

    out_a = pool_a(x_a, mask)
    out_b = pool_b(x_b, mask)
    assert torch.allclose(out_a.embedding, out_b.embedding, atol=1e-5)
    assert torch.allclose(out_a.embedding_var, out_b.embedding_var, atol=1e-5)
    assert torch.allclose(out_a.logprec_l2, out_b.logprec_l2, atol=1e-5)

    (out_a.embedding.sum() + out_a.embedding_var.sum() + out_a.logprec_l2).backward()
    (out_b.embedding.sum() + out_b.embedding_var.sum() + out_b.logprec_l2).backward()
    assert torch.allclose(x_a.grad, x_b.grad, atol=1e-5)

    # Pathological all-masked row must still stay finite (falls back to Gaussian prior).
    mask_zero = torch.zeros(4, 10, dtype=torch.bool)
    mask_zero[2:, :5] = True
    out_z = pool_b(x_b.detach().requires_grad_(True), mask_zero)
    assert torch.isfinite(out_z.embedding).all()
    assert torch.isfinite(out_z.embedding_var).all()
    (out_z.embedding.sum() + out_z.embedding_var.sum()).backward()
