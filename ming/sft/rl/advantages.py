"""Group-relative advantage computation (V1 GROW/JoyAI + V2 Robust Quality & Content Guard).

Upstream / Provenance:
- yanghaha0908/GROW (commit 1527cdf0c1856b3edcd8bb8a36de82602ca4fd55, MIT):
  src/DiTAR/model/ditar/dit_ar_orw.py (`_grpo_normalize`, `grow_official`).
- sgrz666/audio-gen (commit 8cf3ae58): `legacy_floor`.
- JoyAI-Voice 2.0 (arXiv:2610.08834, Section 3.2 Eq. 4): `joyai_global_batch`.
- Project V2 Extension (`robust_quality`):
  - Independent per-reward normalization with per-reward calibrated `std_floors`.
  - Valid-mask-aware normalization (missing/unreliable scores never coerced to 0).
  - Zero-variance rewards produce strictly zero advantage.
  - Configurable fixed vs reliability-adjusted weight modes (explicit ablation).
  - Independent bounded `content_guard` penalties applied outside z-normalization,
    with optional severe-candidate advantage cap.
  - Configurable advantage clipping and full nominal/actual weight & contribution telemetry.
"""

from __future__ import annotations

import math
from typing import Mapping, Sequence

import numpy as np
import torch


DEFAULT_QUALITY_STD_FLOORS: dict[str, float] = {
    "cer": 0.05,
    "content": 0.05,
    "speaker": 0.02,
    "prosody": 0.04,
    "naturalness": 0.03,
    "speaking_rate": 0.04,
    "number": 0.05,
}


def calibrate_std_floors(
    pilot_reward_groups: Mapping[str, Sequence[Sequence[float]]],
    *,
    repeat_noise_stds: Mapping[str, float] | None = None,
    quantile: float = 0.25,
    min_floor: float = 0.005,
) -> dict[str, float]:
    """Calibrate per-reward std_floors from pilot group spreads and repeat-eval noise."""
    floors: dict[str, float] = {}
    noise = dict(repeat_noise_stds or {})
    for key, groups in pilot_reward_groups.items():
        stds = []
        for g in groups:
            arr = np.asarray([x for x in g if x is not None and math.isfinite(float(x))], dtype=np.float64)
            if arr.size >= 2:
                s = float(arr.std(ddof=1))
                if s > 0:
                    stds.append(s)
        base = float(np.quantile(stds, quantile)) if stds else DEFAULT_QUALITY_STD_FLOORS.get(key, 0.03)
        rep = float(noise.get(key, 0.0)) * 2.0
        floors[key] = round(max(min_floor, base, rep), 5)
    return floors


def grpo_normalize(
    scores: Sequence[float] | torch.Tensor,
    *,
    group_size: int | None = None,
    eps: float = 1e-8,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Official GROW `_grpo_normalize` (sample std with Bessel correction + eps)."""
    w = torch.as_tensor(scores, dtype=torch.float32, device=device)
    if not torch.isfinite(w).all():
        raise ValueError("Nonfinite reward score detected")
    if w.ndim == 1:
        g = w.numel() if group_size is None else int(group_size)
        if g < 2 or w.numel() % g != 0:
            raise ValueError(f"Expected score count divisible by group_size >= 2, got {w.numel()} and {g}")
        w = w.view(-1, g)
    elif w.ndim != 2 or w.shape[1] < 2:
        raise ValueError(f"Expected 1-D or 2-D scores with group size >= 2, got shape {tuple(w.shape)}")
    mean = w.mean(dim=1, keepdim=True)
    std = w.std(dim=1, keepdim=True)  # unbiased=True (sample std), matches GROW line 247
    return (w - mean) / (std + eps), std


def _normalize_component(
    values: torch.Tensor,
    *,
    std_mode: str,
    eps: float,
    std_floor: float | None,
    valid_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, bool, float]:
    """Normalize one reward component tensor of shape (B, G) with optional valid mask."""
    b, g = values.shape
    if valid_mask is None:
        if not torch.isfinite(values).all():
            raise ValueError("Nonfinite reward score detected")
        vmask = torch.ones((b, g), dtype=torch.bool, device=values.device)
    else:
        vmask = valid_mask.to(dtype=torch.bool, device=values.device).view(b, g)
        if vmask.any() and not torch.isfinite(values[vmask]).all():
            raise ValueError("Nonfinite reward score detected on valid entries")
        # Replace invalid entries with 0 ONLY after masking; they never enter mean/std/advantage.
        values = torch.where(vmask, values, torch.zeros_like(values))

    valid_ratio = float(vmask.float().mean().item())

    if std_mode == "grow_official":
        mean = values.mean(dim=1, keepdim=True)
        std = values.std(dim=1, keepdim=True, unbiased=True)
        has_signal = bool((std > 0).any().item())
        norm = (values - mean) / (std + eps)
        return norm, std, has_signal, valid_ratio

    if std_mode == "legacy_floor":
        mean = values.mean(dim=1, keepdim=True)
        std = values.std(dim=1, keepdim=True, unbiased=False)
        has_signal = bool((std > 0).any().item())
        floor = 0.0 if std_floor is None else float(std_floor)
        denom = torch.clamp(std, min=max(floor, eps))
        norm = (values - mean) / denom
        return norm, std, has_signal, valid_ratio

    if std_mode == "joyai_global_batch":
        mean = values.mean(dim=1, keepdim=True)
        batch_std = values.reshape(-1).std(unbiased=False)
        has_signal = bool(((values - mean).abs().max() > 0).item() and (batch_std > 0).item())
        denom = batch_std + eps
        norm = (values - mean) / denom
        return norm, torch.full_like(mean, float(batch_std.item())), has_signal, valid_ratio

    if std_mode == "robust_quality":
        floor = 0.0 if std_floor is None else max(0.0, float(std_floor))
        norm = torch.zeros((b, g), dtype=torch.float32, device=values.device)
        std_out = torch.zeros((b, 1), dtype=torch.float32, device=values.device)
        any_signal = False
        for i in range(b):
            m = vmask[i]
            cnt = int(m.sum().item())
            if cnt < 2:
                # Fewer than 2 valid candidates -> cannot form reliable within-group contrast.
                continue
            v = values[i, m]
            mu = v.mean()
            s = v.std(unbiased=True)
            std_out[i, 0] = s
            if float(s.item()) <= 1e-12:
                # Zero-variance reward explicitly outputs zero advantage.
                continue
            denom = max(float(s.item()), floor, eps)
            norm[i, m] = (v - mu) / denom
            any_signal = True
        return norm, std_out, any_signal, valid_ratio

    raise ValueError(f"Unsupported std_mode: {std_mode!r}")


def compute_group_advantages(
    reward_components: Mapping[str, Sequence[float | None] | torch.Tensor],
    weights: Mapping[str, float],
    *,
    group_size: int | None = None,
    rm_method: str = "grpo",
    alpha: float = 0.1,
    std_mode: str = "grow_official",
    std_floors: Mapping[str, float] | None = None,
    valid_masks: Mapping[str, Sequence[bool] | torch.Tensor] | None = None,
    weight_mode: str = "fixed",
    content_guard_penalties: Sequence[float] | torch.Tensor | None = None,
    content_guard_severe: Sequence[bool] | torch.Tensor | None = None,
    severe_advantage_cap: float | None = 0.0,
    adv_clip_max: float | None = None,
    cer_values: Sequence[float] | None = None,
    eps: float = 1e-8,
    device: torch.device | str = "cpu",
) -> dict:
    """Compute signed multi-reward advantages across B prompt groups of size G.

    Supports both V1 exact GROW/JoyAI modes and V2 `robust_quality` mode with:
    - per-reward independent normalization and calibrated `std_floors`,
    - valid masks (missing/unreliable entries never coerced to zero score),
    - optional reliability-adjusted actual weights (`weight_mode='reliability_adaptive'`),
    - independent bounded content guard penalties applied outside z-normalization,
    - configurable advantage clipping and complete diagnostic telemetry.
    """
    if weight_mode not in {"fixed", "reliability_adaptive"}:
        raise ValueError(f"Unsupported weight_mode: {weight_mode!r}")
    nominal = {k: float(v) for k, v in weights.items() if float(v) != 0.0}
    if not nominal:
        raise ValueError("At least one reward weight must be nonzero")
    for k, v in nominal.items():
        if not math.isfinite(v) or v < 0:
            raise ValueError(f"Reward weight for {k!r} must be finite and nonnegative, got {v}")
        if k not in reward_components:
            raise KeyError(f"Missing reward component {k!r} required by weights")

    def _to_tensor_and_mask(seq: Sequence[float | None] | torch.Tensor, explicit_mask=None):
        if torch.is_tensor(seq):
            t = seq.to(dtype=torch.float32, device=device)
            inferred = torch.isfinite(t)
        else:
            vals = []
            inf_m = []
            for item in seq:
                if item is None:
                    vals.append(0.0)
                    inf_m.append(False)
                else:
                    fv = float(item)
                    if not math.isfinite(fv):
                        if explicit_mask is None and std_mode != "robust_quality":
                            raise ValueError("Nonfinite reward score detected")
                        vals.append(0.0)
                        inf_m.append(False)
                    else:
                        vals.append(fv)
                        inf_m.append(True)
            t = torch.tensor(vals, dtype=torch.float32, device=device)
            inferred = torch.tensor(inf_m, dtype=torch.bool, device=device)
        if explicit_mask is not None:
            em = torch.as_tensor(explicit_mask, dtype=torch.bool, device=device).reshape(t.shape)
            inferred = inferred & em
        return t, inferred

    first_key = next(iter(nominal))
    first_t, _ = _to_tensor_and_mask(reward_components[first_key])
    if first_t.ndim == 1:
        g = first_t.numel() if group_size is None else int(group_size)
        if g < 2 or first_t.numel() % g != 0:
            raise ValueError(f"Expected reward length divisible by group_size >= 2, got {first_t.numel()} and {g}")
        b = first_t.numel() // g
    elif first_t.ndim == 2 and first_t.shape[1] >= 2:
        b, g = first_t.shape
    else:
        raise ValueError(f"Expected 1-D or 2-D reward tensor with G >= 2, got {tuple(first_t.shape)}")

    floors = {**DEFAULT_QUALITY_STD_FLOORS, **dict(std_floors or {})} if std_mode == "robust_quality" else dict(std_floors or {})
    vm_map = dict(valid_masks or {})

    per_reward_raw: dict[str, torch.Tensor] = {}
    per_reward_norm: dict[str, torch.Tensor] = {}
    per_reward_std: dict[str, torch.Tensor] = {}
    per_reward_signal: dict[str, bool] = {}
    per_reward_valid_ratio: dict[str, float] = {}

    for key in nominal:
        raw_t, inferred_m = _to_tensor_and_mask(reward_components[key], vm_map.get(key))
        raw = raw_t.view(b, g)
        vm = inferred_m.view(b, g) if (std_mode == "robust_quality" or key in vm_map) else None
        norm, std, has_signal, v_ratio = _normalize_component(
            raw, std_mode=std_mode, eps=eps, std_floor=floors.get(key), valid_mask=vm,
        )
        per_reward_raw[key] = raw
        per_reward_norm[key] = norm
        per_reward_std[key] = std
        per_reward_signal[key] = has_signal
        per_reward_valid_ratio[key] = v_ratio

    # Compute actual weights (fixed vs reliability_adaptive)
    if weight_mode == "fixed":
        actual_weights = dict(nominal)
    else:
        # Scale nominal weight by valid_ratio * (1 if has_signal else 0), preserve total nominal mass when any active
        eff = {
            k: nominal[k] * per_reward_valid_ratio[k] * (1.0 if per_reward_signal[k] else 0.0)
            for k in nominal
        }
        eff_sum = sum(eff.values())
        nom_sum = sum(nominal.values())
        if eff_sum > 0.0:
            actual_weights = {k: eff[k] * (nom_sum / eff_sum) for k in nominal}
        else:
            actual_weights = {k: 0.0 for k in nominal}

    cer_all_zero = False
    if cer_values is not None:
        cer_t = torch.as_tensor(cer_values, dtype=torch.float32, device=device)
        if not torch.isfinite(cer_t).all():
            raise ValueError("Nonfinite CER value detected")
        cer_all_zero = bool((cer_t == 0).all().item())
    elif "cer" in per_reward_raw:
        cer_all_zero = bool((per_reward_raw["cer"] == 1.0).all().item())

    content_key = "cer" if "cer" in per_reward_signal else ("content" if "content" in per_reward_signal else None)
    content_has_signal = bool(per_reward_signal.get(content_key, False)) and not cer_all_zero if content_key else False

    per_reward_contrib: dict[str, list[list[float]]] = {}
    if rm_method == "grpo":
        advantages = torch.zeros((b, g), dtype=torch.float32, device=device)
        for key, weight in actual_weights.items():
            c = weight * per_reward_norm[key]
            advantages = advantages + c
            per_reward_contrib[key] = c.detach().cpu().tolist()
    elif rm_method == "exp":
        combined = torch.zeros((b, g), dtype=torch.float32, device=device)
        for key, weight in actual_weights.items():
            c = weight * per_reward_norm[key]
            combined = combined + c
            per_reward_contrib[key] = c.detach().cpu().tolist()
        advantages = torch.exp(alpha * combined)
    elif rm_method == "exp_softmax":
        advantages = torch.zeros((b, g), dtype=torch.float32, device=device)
        weight_sum = sum(actual_weights.values()) + eps
        for key, weight in actual_weights.items():
            s = torch.softmax(alpha * per_reward_raw[key], dim=1) * g
            c = (weight / weight_sum) * s
            advantages = advantages + c
            per_reward_contrib[key] = c.detach().cpu().tolist()
    else:
        raise ValueError(f"Unsupported rm_method: {rm_method!r}")

    # Apply independent bounded content_guard penalties outside reward z-normalization.
    guard_applied = False
    guard_has_signal = False
    if content_guard_penalties is not None:
        gp = torch.as_tensor(content_guard_penalties, dtype=torch.float32, device=device).view(b, g)
        if not torch.isfinite(gp).all():
            raise ValueError("Nonfinite content_guard penalty detected")
        if bool((gp < 0).any().item()):
            guard_applied = True
            # Center per group ONLY if every member has identical penalty? No: keep negative shift on
            # broken candidates and preserve contrast when some candidates are clean & some broken.
            if bool((gp.std(dim=1, unbiased=False) > 0).any().item()):
                guard_has_signal = True
            advantages = advantages + gp
            if content_guard_severe is not None and severe_advantage_cap is not None:
                sev_m = torch.as_tensor(content_guard_severe, dtype=torch.bool, device=device).view(b, g)
                advantages = torch.where(
                    sev_m,
                    torch.clamp(advantages, max=float(severe_advantage_cap)),
                    advantages,
                )

    if adv_clip_max is not None:
        clip_v = abs(float(adv_clip_max))
        if clip_v <= 0:
            raise ValueError(f"adv_clip_max must be positive, got {adv_clip_max}")
        advantages = torch.clamp(advantages, min=-clip_v, max=clip_v)

    any_signal = any(per_reward_signal.values()) or guard_has_signal
    r_std = torch.stack([per_reward_std[k] for k in nominal], dim=0).mean(dim=0)
    skip_update = (rm_method == "grpo") and (not any_signal)
    if skip_update:
        advantages = torch.zeros_like(advantages)

    return {
        "advantages": advantages,
        "flat_advantages": advantages.reshape(-1),
        "r_std": r_std,
        "per_reward_raw": {k: v.detach().cpu().tolist() for k, v in per_reward_raw.items()},
        "per_reward_norm": {k: v.detach().cpu().tolist() for k, v in per_reward_norm.items()},
        "per_reward_std": {k: float(v.mean().item()) for k, v in per_reward_std.items()},
        "per_reward_valid_ratio": per_reward_valid_ratio,
        "per_reward_adv_contribution": per_reward_contrib,
        "per_reward_has_signal": per_reward_signal,
        "nominal_weights": nominal,
        "actual_weights": actual_weights,
        "active_weights": actual_weights,
        "weight_mode": weight_mode,
        "content_guard_applied": guard_applied,
        "cer_all_zero": cer_all_zero,
        "content_has_signal": content_has_signal,
        "global_has_signal": bool(any_signal),
        "skip_update": skip_update,
        "std_mode": std_mode,
        "rm_method": rm_method,
    }
