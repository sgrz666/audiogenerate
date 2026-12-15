"""LoCA & Multi-Reward LoCA flow-matching RL objective (arXiv:2610.28035 Eq. 5-7 + V2 extension).

Supports both:
- V1 Original LoCA (binary/ternary `frame_labels` in {-1, 0, 1})
- V2 Multi-Reward LoCA (precomputed multi-dimensional `frame_advantages` + `frame_deltas`,
  or `local_inputs` + `local_credit_cfg`)

Preserves all 4 ablation toggles:
- `use_local_credit=False, use_thresholds=False` -> exact GROW
- `use_local_credit=True,  use_thresholds=False` -> GROW + Local Credit (V4)
- `use_local_credit=False, use_thresholds=True`  -> GROW + Two-sided Thresholds (V5)
- `use_local_credit=True,  use_thresholds=True`  -> Full LoCA / Multi-Reward LoCA (V3 / V6 / V7 / V8)

Strict invariant:
- Frame error `E_it`, frame advantage `a_it`, two-sided thresholds `(l_it, u_it)`, and valid
  mask ALL enter the differentiable frame-wise loss tensor BEFORE sequence reduction.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F

from sft.rl.local_credit import compute_local_advantages, compute_multireward_local_advantages
from sft.rl.losses.grow import _expand_utterance_advantages


def compute_loca_loss(
    pred: torch.Tensor,
    ref_pred: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor,
    sentence_advantages: torch.Tensor,
    *,
    frame_labels: torch.Tensor | None = None,
    frame_advantages: torch.Tensor | None = None,
    frame_deltas: torch.Tensor | None = None,
    local_inputs: Mapping[str, Mapping[str, torch.Tensor]] | None = None,
    local_credit_cfg: Mapping[str, Mapping[str, Any]] | None = None,
    delta_clip: float | None = None,
    counts: Sequence[int] | None = None,
    alpha: float = 0.2,
    m_plus: float = 0.1,
    m_minus: float = 0.1,
    rho: float = 0.5,
    beta: float = 0.025,
    use_local_credit: bool = True,
    use_thresholds: bool = True,
    reduction: str = "frame_mean",
    return_frame_tensors: bool = False,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Compute LoCA or Multi-Reward LoCA objective with optional frame-level diagnostic tensors."""
    if beta < 0 or m_plus < 0 or m_minus < 0 or not (0.0 < rho <= 1.0):
        raise ValueError("Invalid LoCA hyperparameters: require beta,m+,m- >= 0 and 0 < rho <= 1")
    if reduction not in {"frame_mean", "utterance_mean"}:
        raise ValueError(f"Unsupported reduction: {reduction!r}")
    if pred.shape != target.shape or pred.shape != ref_pred.shape:
        raise ValueError("Shape mismatch among pred, ref_pred, and target")

    mask = valid_mask.to(dtype=torch.bool, device=pred.device)
    if mask.shape != pred.shape[:-1] or not mask.any():
        raise ValueError("valid_mask must match pred prefix shape and have at least one valid frame")

    pred_f = pred.float()
    ref_f = ref_pred.detach().float()
    target_f = target.detach().float()

    # Frame-wise MSE error, detached reference MSE, and reference velocity anchor MSE (NO pre-reduction!)
    frame_error = ((pred_f - target_f) ** 2).mean(dim=-1)      # E_it
    ref_error = ((ref_f - target_f) ** 2).mean(dim=-1)         # E_ref_it (detached)
    ref_diff = ((pred_f - ref_f) ** 2).mean(dim=-1)            # D_it

    multireward_diag: dict[str, Any] | None = None
    if use_local_credit:
        if frame_advantages is not None:
            a_frame = frame_advantages.detach().to(device=pred.device, dtype=torch.float32)
            if a_frame.shape != mask.shape:
                raise ValueError(f"frame_advantages shape {tuple(a_frame.shape)} != mask shape {tuple(mask.shape)}")
            a_frame = torch.where(mask, a_frame, torch.zeros_like(a_frame))
            if frame_deltas is not None:
                delta_frame = frame_deltas.detach().to(device=pred.device, dtype=torch.float32)
            else:
                base_a = _expand_utterance_advantages(
                    sentence_advantages.to(device=pred.device), counts, pred.shape[0], pred.shape[1]
                )
                delta_frame = torch.where(mask, a_frame - base_a, torch.zeros_like(a_frame))
        elif local_inputs is not None:
            a_frame, delta_frame, _, multireward_diag = compute_multireward_local_advantages(
                sentence_advantages.to(device=pred.device),
                local_inputs,
                mask,
                dim_configs=local_credit_cfg,
                counts=counts,
                delta_clip=delta_clip,
            )
        else:
            if frame_labels is None:
                raise ValueError(
                    "frame_labels, frame_advantages, or local_inputs is required when use_local_credit=True"
                )
            a_frame, delta_frame = compute_local_advantages(
                sentence_advantages.to(device=pred.device),
                frame_labels.to(device=pred.device),
                mask,
                counts=counts,
                alpha=alpha,
            )
    else:
        a_frame = _expand_utterance_advantages(
            sentence_advantages.to(device=pred.device), counts, pred.shape[0], pred.shape[1]
        )
        a_frame = torch.where(mask, a_frame, torch.zeros_like(a_frame))
        delta_frame = torch.zeros_like(a_frame)

    if use_thresholds:
        # LoCA Eq. (6): b+_it = min(m+, rho * E_ref_it), l_it = E_ref_it - b+_it, u_it = E_ref_it + m-
        b_plus = torch.minimum(torch.full_like(ref_error, float(m_plus)), float(rho) * ref_error)
        lower = ref_error - b_plus
        upper = ref_error + float(m_minus)
        # LoCA Eq. (7): [a]+ [E - l]+ + [-a]+ [u - E]+  (exact gradient stop once saturated)
        pos_active = (a_frame > 0) & (frame_error > lower) & mask
        neg_active = (a_frame < 0) & (frame_error < upper) & mask
        pos_saturated = (a_frame > 0) & (frame_error <= lower) & mask
        neg_saturated = (a_frame < 0) & (frame_error >= upper) & mask
        rl_frame = (
            F.relu(a_frame) * F.relu(frame_error - lower)
            + F.relu(-a_frame) * F.relu(upper - frame_error)
        )
    else:
        pos_active = (a_frame > 0) & mask
        neg_active = (a_frame < 0) & mask
        pos_saturated = torch.zeros_like(mask)
        neg_saturated = torch.zeros_like(mask)
        rl_frame = a_frame * frame_error

    total_frame_loss = torch.where(mask, rl_frame + float(beta) * ref_diff, torch.zeros_like(rl_frame))

    if reduction == "frame_mean":
        rl_loss = rl_frame.masked_select(mask).mean()
        kl_loss = ref_diff.masked_select(mask).mean()
        pred_mse = frame_error.masked_select(mask).mean()
    else:
        slices = [slice(i, i + 1) for i in range(pred.shape[0])] if counts is None else []
        if counts is not None:
            off = 0
            for c in counts:
                slices.append(slice(off, off + c))
                off += c
        utt_rl, utt_kl, utt_mse = [], [], []
        for idx, sl in enumerate(slices):
            m = mask[sl]
            if not m.any():
                raise ValueError(f"Utterance {idx} has no valid frames")
            utt_rl.append(rl_frame[sl].masked_select(m).mean())
            utt_kl.append(ref_diff[sl].masked_select(m).mean())
            utt_mse.append(frame_error[sl].masked_select(m).mean())
        rl_loss = torch.stack(utt_rl).mean()
        kl_loss = torch.stack(utt_kl).mean()
        pred_mse = torch.stack(utt_mse).mean()

    total_loss = rl_loss + float(beta) * kl_loss
    denom = mask.float().sum().clamp_min(1.0)
    diagnostics: dict[str, Any] = {
        "loss": total_loss.detach(),
        "weighted_loss": rl_loss.detach(),
        "kl_loss": kl_loss.detach(),
        "pred_mse": pred_mse.detach(),
        "ref_mse": ref_error.masked_select(mask).mean().detach(),
        "pos_active_ratio": pos_active.float().sum().detach() / denom,
        "neg_active_ratio": neg_active.float().sum().detach() / denom,
        "pos_saturated_ratio": pos_saturated.float().sum().detach() / denom,
        "neg_saturated_ratio": neg_saturated.float().sum().detach() / denom,
        "delta_abs_mean": delta_frame.abs().masked_select(mask).mean().detach(),
        "valid_frames": mask.sum().detach(),
    }
    if multireward_diag is not None:
        diagnostics["multireward_credit"] = multireward_diag
    if return_frame_tensors:
        diagnostics["frame_tensors"] = {
            "a_frame": a_frame.detach(),
            "delta_frame": delta_frame.detach(),
            "frame_error": frame_error.detach(),
            "ref_error": ref_error.detach(),
            "rl_frame": rl_frame.detach(),
            "total_frame_loss": total_frame_loss.detach(),
            "pos_active": pos_active.detach(),
            "neg_active": neg_active.detach(),
        }
    return total_loss, diagnostics
