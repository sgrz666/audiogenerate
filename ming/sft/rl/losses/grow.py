"""GROW flow-matching RL objective migrated from yanghaha0908/GROW.

Upstream source:
- yanghaha0908/GROW (commit 1527cdf0c1856b3edcd8bb8a36de82602ca4fd55, MIT):
  src/DiTAR/model/ditar/dit_ar_orw.py (_compute_orw_loss, lines 428-442).

Supports both:
- `reduction="frame_mean"`: exact official GROW reduction over all valid generated frames.
- `reduction="utterance_mean"`: per-utterance valid-frame mean, then equal average across
  utterances so longer utterances are not up-weighted relative to shorter ones.
"""

from __future__ import annotations

from typing import Sequence

import torch


def _expand_utterance_advantages(
    advantages: torch.Tensor,
    counts: Sequence[int] | None,
    num_patches: int,
    patch_size: int,
) -> torch.Tensor:
    """Broadcast utterance-level advantages (U,) to frame-level (N, P)."""
    adv = advantages.detach().float()
    if counts is not None:
        if adv.ndim != 1 or adv.numel() != len(counts):
            raise ValueError(f"Expected {len(counts)} utterance advantages, got shape {tuple(adv.shape)}")
        if sum(counts) != num_patches:
            raise ValueError(f"Sum of counts ({sum(counts)}) != num_patches ({num_patches})")
        repeat = torch.tensor(list(counts), dtype=torch.long, device=adv.device)
        return adv.repeat_interleave(repeat)[:, None].expand(num_patches, patch_size)
    if adv.ndim == 1 and adv.numel() == num_patches:
        return adv[:, None].expand(num_patches, patch_size)
    if adv.ndim == 2 and adv.shape == (num_patches, patch_size):
        return adv
    raise ValueError(f"Cannot align advantages shape {tuple(adv.shape)} with ({num_patches}, {patch_size})")


def compute_grow_loss(
    pred: torch.Tensor,
    ref_pred: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor,
    advantages: torch.Tensor,
    *,
    beta: float = 0.025,
    counts: Sequence[int] | None = None,
    reduction: str = "frame_mean",
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute GROW signed advantage-weighted FM loss + reference velocity anchor.

    Args:
        pred: Current policy predicted velocity, shape (N, P, D) or (B, T, D).
        ref_pred: Frozen reference policy predicted velocity, same shape as `pred`.
        target: Target velocity `x1 - x0`, same shape as `pred`.
        valid_mask: Boolean mask of valid generated frames, shape (N, P) or (B, T).
        advantages: Signed advantages (U,) with `counts`, or (B,) / (N, P).
        beta: Reference velocity MSE anchor weight (nonnegative).
        counts: Patch counts per utterance when utterances are packed along dim 0.
        reduction: `"frame_mean"` (official GROW) or `"utterance_mean"`.

    Returns:
        (total_loss, diagnostics dict with detached scalars).
    """
    if beta < 0:
        raise ValueError(f"beta must be nonnegative, got {beta}")
    if reduction not in {"frame_mean", "utterance_mean"}:
        raise ValueError(f"Unsupported reduction: {reduction!r}")
    if pred.shape != target.shape or pred.shape != ref_pred.shape:
        raise ValueError(f"Shape mismatch: pred={tuple(pred.shape)}, ref={tuple(ref_pred.shape)}, target={tuple(target.shape)}")

    mask = valid_mask.to(dtype=torch.bool, device=pred.device)
    if mask.shape != pred.shape[:-1]:
        raise ValueError(f"valid_mask shape {tuple(mask.shape)} != pred prefix {tuple(pred.shape[:-1])}")
    if not mask.any():
        raise ValueError("valid_mask contains no valid generated frames")

    pred_f = pred.float()
    ref_f = ref_pred.detach().float()
    target_f = target.detach().float()

    # Exact GROW line 431 & 436: channel-mean squared error per frame.
    frame_error = ((pred_f - target_f) ** 2).mean(dim=-1)
    ref_diff = ((pred_f - ref_f) ** 2).mean(dim=-1)

    adv_frame = _expand_utterance_advantages(
        advantages.to(device=pred.device), counts, pred.shape[0], pred.shape[1]
    )
    weighted_frame = adv_frame * frame_error

    if reduction == "frame_mean":
        weighted_loss = weighted_frame.masked_select(mask).mean()
        kl_loss = ref_diff.masked_select(mask).mean()
        pred_mse = frame_error.masked_select(mask).mean()
    else:
        if counts is None:
            # Treat dim 0 as utterances (B, T).
            utt_weighted, utt_kl, utt_mse = [], [], []
            for i in range(pred.shape[0]):
                m = mask[i]
                if not m.any():
                    raise ValueError(f"Utterance {i} has no valid frames")
                utt_weighted.append(weighted_frame[i].masked_select(m).mean())
                utt_kl.append(ref_diff[i].masked_select(m).mean())
                utt_mse.append(frame_error[i].masked_select(m).mean())
        else:
            utt_weighted, utt_kl, utt_mse = [], [], []
            offset = 0
            for idx, count in enumerate(counts):
                sl = slice(offset, offset + count)
                offset += count
                m = mask[sl]
                if not m.any():
                    raise ValueError(f"Utterance {idx} has no valid frames")
                utt_weighted.append(weighted_frame[sl].masked_select(m).mean())
                utt_kl.append(ref_diff[sl].masked_select(m).mean())
                utt_mse.append(frame_error[sl].masked_select(m).mean())
        weighted_loss = torch.stack(utt_weighted).mean()
        kl_loss = torch.stack(utt_kl).mean()
        pred_mse = torch.stack(utt_mse).mean()

    total_loss = weighted_loss + beta * kl_loss
    return total_loss, {
        "loss": total_loss.detach(),
        "weighted_loss": weighted_loss.detach(),
        "kl_loss": kl_loss.detach(),
        "pred_mse": pred_mse.detach(),
        "valid_frames": mask.sum().detach(),
    }
