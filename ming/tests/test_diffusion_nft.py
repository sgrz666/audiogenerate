"""Unit tests for DiffusionNFT time-direction conversion, NVIDIA parity, gradients, and decay."""

from __future__ import annotations

import torch

from sft.rl.ema import EMAModuleWrapper
from sft.rl.losses.diffusion_nft import compute_diffusion_nft_loss, reconstruct_clean_ming
from sft.rl.policy import return_decay
from sft.rl.stat_tracking import PerPromptStatTracker


def test_ming_clean_reconstruction_exact_identity():
    torch.manual_seed(0)
    x0_noise = torch.randn(4, 2, 64)
    x1_clean = torch.randn(4, 2, 64)
    t_ming = torch.rand(4)
    t_exp = t_ming[:, None, None]
    x_t = (1.0 - t_exp) * x0_noise + t_exp * x1_clean
    v_ming = x1_clean - x0_noise
    recon = reconstruct_clean_ming(x_t, t_ming, v_ming)
    assert torch.allclose(recon, x1_clean, atol=1e-6)

    # Also verify exact equivalence to SD3 formula under t_SD = 1 - t_M, v_SD = -v_M.
    t_sd = 1.0 - t_ming
    v_sd = -v_ming
    recon_sd3 = x_t - t_sd[:, None, None] * v_sd
    assert torch.allclose(recon, recon_sd3, atol=1e-6)


def test_diffusion_nft_exact_parity_with_nvidia_sd3_under_time_flip():
    """Verify exact loss and gradient parity with upstream/DiffusionNFT/scripts/train_nft_sd3.py lines 910-970."""
    torch.manual_seed(42)
    B, T, D = 4, 6, 32
    x1_clean = torch.randn(B, T, D)
    noise = torch.randn(B, T, D)
    t_ming = torch.rand(B) * 0.8 + 0.1
    t_exp = t_ming[:, None, None]
    x_t = (1.0 - t_exp) * noise + t_exp * x1_clean

    v_cur_ming = torch.randn(B, T, D, requires_grad=True)
    v_old_ming = torch.randn(B, T, D)
    v_ref_ming = torch.randn(B, T, D)
    adv = torch.tensor([1.5, -2.0, 0.4, -0.9])
    mask = torch.ones(B, T, dtype=torch.bool)
    nft_beta, kl_beta, adv_clip_max = 0.5, 0.01, 5.0

    loss_ming, diag = compute_diffusion_nft_loss(
        v_cur_ming, v_old_ming, v_ref_ming, x_t, x1_clean, t_ming, mask, adv,
        nft_beta=nft_beta, kl_beta=kl_beta, adv_clip_max=adv_clip_max,
    )
    loss_ming.backward()

    # Run verbatim NVIDIA SD3 formulas with t_SD = 1 - t_M and v_SD = -v_M
    v_cur_sd = (-v_cur_ming.detach()).clone().requires_grad_(True)
    v_old_sd = -v_old_ming.detach()
    v_ref_sd = -v_ref_ming.detach()
    t_sd = (1.0 - t_ming)[:, None, None]
    adv_clip = torch.clamp(adv, -adv_clip_max, adv_clip_max)
    r = torch.clamp((adv_clip / adv_clip_max) / 2.0 + 0.5, 0.0, 1.0)
    pos_pred = nft_beta * v_cur_sd + (1.0 - nft_beta) * v_old_sd
    neg_pred = (1.0 + nft_beta) * v_old_sd - nft_beta * v_cur_sd
    x0_pos = x_t - t_sd * pos_pred
    with torch.no_grad():
        w_pos = torch.abs(x0_pos.double() - x1_clean.double()).mean(dim=(1, 2), keepdim=True).clamp(min=1e-5).float()
    pos_loss = ((x0_pos - x1_clean) ** 2 / w_pos).mean(dim=(1, 2))
    x0_neg = x_t - t_sd * neg_pred
    with torch.no_grad():
        w_neg = torch.abs(x0_neg.double() - x1_clean.double()).mean(dim=(1, 2), keepdim=True).clamp(min=1e-5).float()
    neg_loss = ((x0_neg - x1_clean) ** 2 / w_neg).mean(dim=(1, 2))
    ori_loss = r * pos_loss / nft_beta + (1.0 - r) * neg_loss / nft_beta
    policy_loss_sd = (ori_loss * adv_clip_max).mean()
    kl_sd = ((v_cur_sd - v_ref_sd) ** 2).mean(dim=(1, 2)).mean()
    total_sd = policy_loss_sd + kl_beta * kl_sd
    total_sd.backward()

    assert torch.allclose(loss_ming, total_sd, atol=1e-6)
    # Since v_SD = -v_M, dL/dv_M == -dL/dv_SD
    assert torch.allclose(v_cur_ming.grad, -v_cur_sd.grad, atol=1e-6)


def test_diffusion_nft_gradient_direction_and_padding_mask():
    # Utterance 0 has strong positive advantage (+5 -> r=1.0), Utterance 1 has strong negative (-5 -> r=0.0).
    x1 = torch.ones(2, 2, 8)
    noise = torch.zeros(2, 2, 8)
    t = torch.tensor([0.5, 0.5])
    x_t = 0.5 * noise + 0.5 * x1  # = 0.5, true v = x1 - noise = 1.0
    v_old = torch.full((2, 2, 8), 0.2)  # old pred below true v=1.0
    v_cur = v_old.clone().requires_grad_(True)
    v_ref = v_old.clone()
    mask = torch.tensor([[True, False], [True, True]], dtype=torch.bool)
    adv = torch.tensor([5.0, -5.0])

    loss, _ = compute_diffusion_nft_loss(
        v_cur, v_old, v_ref, x_t, x1, t, mask, adv, nft_beta=0.5, kl_beta=0.0, adv_clip_max=5.0
    )
    loss.backward()
    # Padding frame (0, 1) must have zero gradient
    assert (v_cur.grad[0, 1] == 0).all()
    # Positive sample (r=1): descending grad moves v_cur UP toward true v=1.0 (so grad < 0)
    assert (v_cur.grad[0, 0] < 0).all()
    # Negative sample (r=0): descending grad pushes v_cur DOWN away from true v=1.0 (so grad > 0)
    assert (v_cur.grad[1] > 0).all()


def test_return_decay_ema_and_stat_tracker():
    assert return_decay(0, 0) == 0.0 and return_decay(100, 0) == 0.0
    assert return_decay(0, 1) == 0.0 and abs(return_decay(100, 1) - 0.1) < 1e-9 and return_decay(1000, 1) == 0.5
    assert return_decay(74, 2) == 0.0 and abs(return_decay(85, 2) - 0.075) < 1e-9 and return_decay(500, 2) == 0.999

    p = torch.nn.Parameter(torch.zeros(4))
    ema = EMAModuleWrapper([p], decay=0.9)
    p.data.fill_(10.0)
    ema.step([p], 0)
    assert ema.ema_parameters[0].mean().item() > 0.0

    tracker = PerPromptStatTracker(global_std=True)
    adv = tracker.update(["a", "a", "b", "b"], [0.8, 0.82, 0.2, 1.0])
    assert abs(adv[2]) > abs(adv[0]) * 5
