"""DiffusionNFT flow-matching RL objective migrated from NVlabs/DiffusionNFT.

Upstream source:
- NVlabs/DiffusionNFT (commit cbb14f84b8312b620390dfcbe2fab69c1383b104, Apache-2.0):
  scripts/train_nft_sd3.py (lines 909-978).
  Copyright NVIDIA Corporation (Apache-2.0). Adapted for Ming 3.0 TTS continuous audio latents.

Time-direction & velocity conversion (Ming vs SD3):
- SD3:  x_t = (1 - t_SD) * x_0 + t_SD * noise,   v_SD = noise - x_0
        => x_0_pred = x_t - t_SD * v_SD
- Ming: x_t = (1 - t_M) * noise + t_M * x_1,     v_M  = x_1 - noise
        Substitute t_SD = 1 - t_M, v_SD = -v_M:
        => x_1_pred = x_t + (1 - t_M) * v_M
Exact identity: x_t + (1 - t_M) * (x_1 - noise) = (1 - t_M)*noise + t_M*x_1 + (1 - t_M)*x_1 - (1 - t_M)*noise = x_1.
"""

from __future__ import annotations

from typing import Sequence

import torch


def reconstruct_clean_ming(
    x_t: torch.Tensor,
    time_ming: torch.Tensor,
    velocity_ming: torch.Tensor,
) -> torch.Tensor:
    """Reconstruct clean target latent x_1 from Ming (x_t, t_M, v_M): x_1 = x_t + (1 - t_M) * v_M."""
    t_exp = time_ming.view(-1, *([1] * (x_t.ndim - 1))).to(dtype=velocity_ming.dtype, device=velocity_ming.device)
    return x_t.to(dtype=velocity_ming.dtype, device=velocity_ming.device) + (1.0 - t_exp) * velocity_ming


def compute_diffusion_nft_loss(
    cur_pred: torch.Tensor,
    old_pred: torch.Tensor,
    ref_pred: torch.Tensor,
    x_t: torch.Tensor,
    target_x1: torch.Tensor,
    time_ming: torch.Tensor,
    valid_mask: torch.Tensor,
    advantages: torch.Tensor,
    *,
    counts: Sequence[int] | None = None,
    nft_beta: float = 1.0,
    kl_beta: float = 0.0001,
    adv_clip_max: float = 5.0,
    adv_mode: str = "all",
    weight_eps: float = 1e-5,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute NVIDIA DiffusionNFT loss adapted to Ming's forward flow convention & variable-length masks.

    Notice `nft_beta` (implicit positive/negative policy mixing parameter, NVIDIA `config.beta`)
    and `kl_beta` (reference velocity MSE anchor coefficient, NVIDIA `config.train.beta`) are
    strictly separate parameters.
    """
    if nft_beta <= 0 or kl_beta < 0 or adv_clip_max <= 0:
        raise ValueError("Require nft_beta > 0, kl_beta >= 0, adv_clip_max > 0")
    if cur_pred.shape != old_pred.shape or cur_pred.shape != ref_pred.shape or cur_pred.shape != target_x1.shape:
        raise ValueError("Shape mismatch among cur_pred, old_pred, ref_pred, target_x1")

    device = cur_pred.device
    mask = valid_mask.to(dtype=torch.bool, device=device)
    if mask.shape != cur_pred.shape[:-1] or not mask.any():
        raise ValueError("valid_mask must match prediction prefix shape and contain valid frames")

    cur_v = cur_pred.float()
    old_v = old_pred.detach().float()
    ref_v = ref_pred.detach().float()
    xt_f = x_t.detach().float()
    x1_f = target_x1.detach().float()
    t_f = time_ming.detach().float()

    # Implicit positive and negative velocity predictions (NVIDIA train_nft_sd3.py lines 934-937).
    v_pos = nft_beta * cur_v + (1.0 - nft_beta) * old_v
    v_neg = (1.0 + nft_beta) * old_v - nft_beta * cur_v

    # Clean data reconstruction under Ming's convention: x1_hat = x_t + (1 - t_M) * v_M.
    x1_pos = reconstruct_clean_ming(xt_f, t_f, v_pos)
    x1_neg = reconstruct_clean_ming(xt_f, t_f, v_neg)

    # Advantage clipping and reward mapping r in [0, 1] (lines 910-929).
    adv = advantages.detach().to(device=device, dtype=torch.float32)
    adv_clip = torch.clamp(adv, -adv_clip_max, adv_clip_max)
    if adv_mode == "all":
        pass
    elif adv_mode == "positive_only":
        adv_clip = torch.clamp(adv_clip, 0.0, adv_clip_max)
    elif adv_mode == "negative_only":
        adv_clip = torch.clamp(adv_clip, -adv_clip_max, 0.0)
    elif adv_mode == "one_only":
        adv_clip = torch.where(adv_clip > 0, torch.ones_like(adv_clip), torch.zeros_like(adv_clip))
    elif adv_mode == "binary":
        adv_clip = torch.sign(adv_clip)
    else:
        raise ValueError(f"Unsupported adv_mode: {adv_mode!r}")

    r_utt = torch.clamp((adv_clip / adv_clip_max) / 2.0 + 0.5, 0.0, 1.0)

    if counts is None:
        if r_utt.ndim != 1 or r_utt.numel() != cur_v.shape[0]:
            raise ValueError(f"Expected {cur_v.shape[0]} utterance advantages, got {tuple(r_utt.shape)}")
        slices = [slice(i, i + 1) for i in range(cur_v.shape[0])]
    else:
        if r_utt.ndim != 1 or r_utt.numel() != len(counts):
            raise ValueError(f"Expected {len(counts)} utterance advantages, got {tuple(r_utt.shape)}")
        if sum(counts) != cur_v.shape[0]:
            raise ValueError(f"Sum of counts ({sum(counts)}) != cur_pred.shape[0] ({cur_v.shape[0]})")
        slices = []
        off = 0
        for c in counts:
            slices.append(slice(off, off + c))
            off += c

    pos_losses, neg_losses, ori_losses, kl_losses, old_dev_list = [], [], [], [], []
    for idx, sl in enumerate(slices):
        m = mask[sl]
        if not m.any():
            raise ValueError(f"Utterance {idx} has no valid frames")
        # Select valid frame vectors: shape (N_valid_frames, D)
        diff_pos = (x1_pos[sl] - x1_f[sl])[m]
        diff_neg = (x1_neg[sl] - x1_f[sl])[m]
        with torch.no_grad():
            # Adaptive weighting in float64 with floor 1e-5 (NVIDIA lines 941-954).
            w_pos = diff_pos.double().abs().mean().clamp_min(weight_eps).float()
            w_neg = diff_neg.double().abs().mean().clamp_min(weight_eps).float()
        pos_l = (diff_pos.square() / w_pos).mean()
        neg_l = (diff_neg.square() / w_neg).mean()
        r_i = r_utt[idx]
        ori_l = r_i * pos_l / nft_beta + (1.0 - r_i) * neg_l / nft_beta

        kl_i = (cur_v[sl] - ref_v[sl])[m].square().mean()
        old_dev_i = (cur_v[sl] - old_v[sl])[m].square().mean().detach()

        pos_losses.append(pos_l)
        neg_losses.append(neg_l)
        ori_losses.append(ori_l)
        kl_losses.append(kl_i)
        old_dev_list.append(old_dev_i)

    ori_policy_loss = torch.stack(ori_losses).mean()
    policy_loss = ori_policy_loss * adv_clip_max
    kl_div_loss = torch.stack(kl_losses).mean()
    total_loss = policy_loss + kl_beta * kl_div_loss

    return total_loss, {
        "loss": total_loss.detach(),
        "policy_loss": policy_loss.detach(),
        "unweighted_policy_loss": ori_policy_loss.detach(),
        "positive_loss": torch.stack(pos_losses).mean().detach(),
        "negative_loss": torch.stack(neg_losses).mean().detach(),
        "kl_div_loss": kl_div_loss.detach(),
        "old_deviate": torch.stack(old_dev_list).mean().detach(),
        "r_mean": r_utt.mean().detach(),
        "valid_frames": mask.sum().detach(),
    }
