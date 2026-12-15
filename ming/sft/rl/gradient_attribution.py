"""Stage-4 Gradient Attribution Debug Mode for Multi-Reward LoCA.

Proves empirically that frame-level local credit corrections genuinely modify:
1. Per-frame velocity gradients `dL/dv_pred` (concentrated in localized defect/contrast frames),
2. Parameter gradients `dL/dtheta` across trainable modules (DiT LoRA / AR LoRA / heads),
3. Per-region loss contributions under identical rollout, model weights, noise, and time.

Explicit scientific caveat recorded in every report:
Because DiT/AR parameters are shared across all acoustic frames, a parameter gradient
update driven by localized frame defects affects the shared weights globally rather than
mutating only isolated frames in isolation.
"""

from __future__ import annotations

from typing import Any, Callable, Mapping, Sequence

import torch

from sft.rl.local_credit import compute_multireward_local_advantages
from sft.rl.losses.loca import compute_loca_loss


ATTRIBUTION_MODES: tuple[str, ...] = (
    "no_local_credit",
    "full_multireward_loca",
    "speaker_only",
    "pause_only",
    "naturalness_only",
    "speaking_rate_only",
    "content_only",
)


def _filter_dim_configs(
    base_cfg: Mapping[str, Mapping[str, Any]],
    mode: str,
) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for k, v in base_cfg.items():
        item = dict(v)
        if mode == "no_local_credit":
            item["enabled"] = False
        elif mode == "full_multireward_loca":
            item["enabled"] = bool(v.get("enabled", True))
        elif mode.endswith("_only"):
            target_dim = mode[:-5]
            item["enabled"] = (k == target_dim) and bool(v.get("enabled", True))
        else:
            raise ValueError(f"Unknown gradient attribution mode: {mode!r}")
        out[k] = item
    return out


def _classify_param_component(name: str) -> str:
    low = name.lower()
    if "pronunciation_adapter." in low:
        return "mpa"
    if "dit" in low or "diffusion" in low or "flow" in low or "velocity" in low:
        return "dit"
    if "model.layers" in low or "llm" in low or "transformer" in low or "ar_" in low:
        return "ar"
    if "head" in low or "proj_out" in low or "final_layer" in low:
        return "head"
    return "other"


def _flatten_param_grads(named_params: Sequence[tuple[str, torch.nn.Parameter]]) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    all_vecs: list[torch.Tensor] = []
    by_comp: dict[str, list[torch.Tensor]] = {"dit": [], "ar": [], "head": [], "other": [], "mpa": []}
    for name, p in named_params:
        if not p.requires_grad:
            continue
        g = torch.zeros_like(p, dtype=torch.float32) if p.grad is None else p.grad.detach().float()
        flat = g.reshape(-1)
        all_vecs.append(flat)
        by_comp[_classify_param_component(name)].append(flat)
    total = torch.cat(all_vecs) if all_vecs else torch.zeros(1)
    comp_vecs = {k: (torch.cat(v) if v else torch.zeros(0, device=total.device)) for k, v in by_comp.items()}
    return total, comp_vecs


def run_gradient_attribution(
    forward_fn: Callable[[], dict[str, torch.Tensor]],
    named_trainable_params: Sequence[tuple[str, torch.nn.Parameter]],
    sentence_advantages: torch.Tensor,
    local_inputs: Mapping[str, Mapping[str, torch.Tensor]],
    local_credit_cfg: Mapping[str, Mapping[str, Any]],
    *,
    counts: Sequence[int] | None = None,
    m_plus: float = 0.1,
    m_minus: float = 0.1,
    rho: float = 0.5,
    beta: float = 0.025,
    use_thresholds: bool = True,
    reduction: str = "frame_mean",
    delta_clip: float | None = None,
    modes: Sequence[str] = (
        "no_local_credit",
        "full_multireward_loca",
        "speaker_only",
        "pause_only",
        "naturalness_only",
        "speaking_rate_only",
    ),
    return_frame_maps: bool = False,
    events: Sequence[dict] = (),
    event_weight: float = 0.,
    severe: Sequence[bool] | None = None,
) -> dict[str, Any]:
    """Compare per-frame `dL/dv_pred` and parameter gradients across local credit modes.

    `forward_fn()` MUST reuse identical rollout, model weights, noise, and time on every call
    and return a dict with keys: `prediction` (requires_grad), `ref_prediction`, `target_velocity`,
    and `valid_mask`. Model weights are never modified; gradients are zeroed before and after.
    """
    params = [(n, p) for n, p in named_trainable_params if p.requires_grad]
    mode_list = list(modes)
    if "no_local_credit" not in mode_list:
        mode_list = ["no_local_credit"] + mode_list

    raw_runs: dict[str, dict[str, Any]] = {}
    for mode in mode_list:
        for _, p in params:
            p.grad = None
        fwd = forward_fn()
        pred = fwd["prediction"]
        pred.retain_grad()
        ref_pred = fwd["ref_prediction"]
        target_v = fwd["target_velocity"]
        valid_mask = fwd["valid_mask"].to(dtype=torch.bool, device=pred.device)

        use_lc = mode != "no_local_credit"
        mode_cfg = _filter_dim_configs(local_credit_cfg, mode)
        if use_lc:
            a_frame, delta_frame, _, credit_diag = compute_multireward_local_advantages(
                sentence_advantages.to(device=pred.device),
                local_inputs,
                valid_mask,
                dim_configs=mode_cfg,
                counts=counts,
                delta_clip=delta_clip,
            )
        else:
            a_frame = None
            delta_frame = torch.zeros(valid_mask.shape, dtype=torch.float32, device=pred.device)
            credit_diag = None

        if use_lc and severe is not None:
            flags=torch.as_tensor(severe,device=pred.device)
            if counts is not None:
                flags=torch.repeat_interleave(flags,torch.as_tensor(counts,device=pred.device))
            a_frame=torch.where(flags[:,None],a_frame.clamp_max(0.),a_frame)

        loss, ldiag = compute_loca_loss(
            pred,
            ref_pred,
            target_v,
            valid_mask,
            sentence_advantages.to(device=pred.device),
            frame_advantages=a_frame,
            frame_deltas=delta_frame if use_lc else None,
            counts=counts,
            m_plus=m_plus,
            m_minus=m_minus,
            rho=rho,
            beta=beta,
            use_local_credit=use_lc,
            use_thresholds=use_thresholds,
            reduction=reduction,
            return_frame_tensors=True,
        )
        effective = [ev for ev in events if mode_cfg.get(ev["dimension"], {}).get("enabled")]
        event_value = 0.
        if effective and event_weight:
            from sft.rl.losses.events import event_loss
            extra,_ = event_loss(pred,ref_pred,target_v,valid_mask,
                                 counts if counts is not None else [1]*len(pred),
                                 effective,dict(m_plus=m_plus,m_minus=m_minus,rho=rho))
            loss=loss+event_weight*extra
            event_value=float(extra.detach())
        loss.backward()

        v_grad = (
            torch.zeros_like(pred, dtype=torch.float32)
            if pred.grad is None
            else pred.grad.detach().float().cpu()
        )
        total_g, comp_g = _flatten_param_grads(params)
        raw_runs[mode] = {
            "event_loss": event_value,
            "loss": float(loss.detach().item()),
            "weighted_loss": float(ldiag["weighted_loss"].item()),
            "kl_loss": float(ldiag["kl_loss"].item()),
            "pos_active_ratio": float(ldiag["pos_active_ratio"].item()),
            "neg_active_ratio": float(ldiag["neg_active_ratio"].item()),
            "delta_abs_mean": float(ldiag["delta_abs_mean"].item()),
            "v_grad": v_grad,
            "delta_frame": delta_frame.detach().cpu(),
            "a_frame": ldiag["frame_tensors"]["a_frame"].detach().cpu(),
            "rl_frame": ldiag["frame_tensors"]["rl_frame"].detach().cpu(),
            "valid_mask": valid_mask.detach().cpu(),
            "param_grad": total_g.detach().cpu(),
            "comp_grad": {k: v.detach().cpu() for k, v in comp_g.items()},
            "credit_diag": credit_diag,
        }

    # Clean up parameter grads after inspection
    for _, p in params:
        p.grad = None

    base = raw_runs["no_local_credit"]
    base_v = base["v_grad"]
    base_p = base["param_grad"]
    base_p_norm = float(base_p.norm().item())
    valid_m = base["valid_mask"]

    comparisons: dict[str, Any] = {}
    frame_maps: dict[str, dict[str, list]] = {}

    for mode in mode_list:
        cur = raw_runs[mode]
        dv = cur["v_grad"] - base_v  # [N, P, D]
        frame_dv_l2 = dv.norm(dim=-1)  # [N, P]
        base_v_l2 = base_v.norm(dim=-1)

        delta_abs = cur["delta_frame"].abs()
        nonzero_delta = valid_m & (delta_abs > 1e-7)
        zero_delta = valid_m & (~nonzero_delta)

        defect_dv_mean = float(frame_dv_l2[nonzero_delta].mean().item()) if nonzero_delta.any() else 0.0
        clean_dv_mean = float(frame_dv_l2[zero_delta].mean().item()) if zero_delta.any() else 0.0
        valid_dv_mean = float(frame_dv_l2[valid_m].mean().item()) if valid_m.any() else 0.0
        valid_dv_max = float(frame_dv_l2[valid_m].max().item()) if valid_m.any() else 0.0

        # Pearson correlation between |delta_it| and ||dL/dv_pred(mode) - dL/dv_pred(base)||_2 across valid frames
        corr = None
        if valid_m.sum().item() >= 3:
            x = delta_abs[valid_m].float()
            y = frame_dv_l2[valid_m].float()
            if float(x.std().item()) > 1e-9 and float(y.std().item()) > 1e-9:
                x0 = x - x.mean()
                y0 = y - y.mean()
                corr = float((x0 * y0).sum().item() / (x0.norm().item() * y0.norm().item() + 1e-12))

        dp = cur["param_grad"] - base_p
        dp_norm = float(dp.norm().item())
        cur_p_norm = float(cur["param_grad"].norm().item())
        cos_sim = (
            float(torch.dot(cur["param_grad"], base_p).item() / (cur_p_norm * base_p_norm + 1e-12))
            if (cur_p_norm > 0 and base_p_norm > 0)
            else None
        )
        comp_diff: dict[str, dict[str, float]] = {}
        for comp_name, cg in cur["comp_grad"].items():
            if cg.numel() == 0:
                continue
            bg = base["comp_grad"][comp_name]
            d_comp = float((cg - bg).norm().item())
            comp_diff[comp_name] = {
                "grad_norm": float(cg.norm().item()),
                "diff_l2": d_comp,
                "rel_diff": float(d_comp / max(float(bg.norm().item()), 1e-12)),
            }

        # Per-region loss contribution (localized nonzero-delta frames vs zero-delta frames)
        rl_f = cur["rl_frame"]
        region_loss_nonzero = float(rl_f[nonzero_delta].mean().item()) if nonzero_delta.any() else 0.0
        region_loss_zero = float(rl_f[zero_delta].mean().item()) if zero_delta.any() else 0.0

        comparisons[mode] = {
            "event_loss": cur["event_loss"],
            "loss": cur["loss"],
            "loss_diff_vs_base": cur["loss"] - base["loss"],
            "weighted_loss": cur["weighted_loss"],
            "kl_loss": cur["kl_loss"],
            "pos_active_ratio": cur["pos_active_ratio"],
            "neg_active_ratio": cur["neg_active_ratio"],
            "delta_abs_mean": cur["delta_abs_mean"],
            "nonzero_delta_frames": int(nonzero_delta.sum().item()),
            "valid_frames": int(valid_m.sum().item()),
            "dL_dv_diff_mean_l2": valid_dv_mean,
            "dL_dv_diff_max_l2": valid_dv_max,
            "dL_dv_diff_on_nonzero_delta_frames": defect_dv_mean,
            "dL_dv_diff_on_zero_delta_frames": clean_dv_mean,
            "dL_dv_base_mean_l2": float(base_v_l2[valid_m].mean().item()) if valid_m.any() else 0.0,
            "delta_vs_dL_dv_corr": corr,
            "param_grad_norm": cur_p_norm,
            "param_grad_diff_l2": dp_norm,
            "param_grad_rel_diff": float(dp_norm / max(base_p_norm, 1e-12)),
            "param_grad_cosine_vs_base": cos_sim,
            "component_grad_diff": comp_diff,
            "region_rl_loss_nonzero_delta": region_loss_nonzero,
            "region_rl_loss_zero_delta": region_loss_zero,
            "affects_v_grad": bool(valid_dv_max > 1e-9),
            "affects_param_grad": bool(dp_norm > 1e-9),
        }
        if return_frame_maps:
            frame_maps[mode] = {
                "a_frame": cur["a_frame"].tolist(),
                "delta_frame": cur["delta_frame"].tolist(),
                "dL_dv_diff_l2": frame_dv_l2.tolist(),
                "valid_mask": valid_m.tolist(),
            }

    out: dict[str, Any] = {
        "modes": comparisons,
        "shared_parameter_caveat": (
            "Acoustic frames share DiT/AR parameters; localized frame gradients concentrate "
            "dL/dv_pred shifts onto defect/contrast frames, while the resulting parameter update "
            "modifies shared weights globally rather than only isolated frames."
        ),
    }
    if return_frame_maps:
        out["frame_maps"] = frame_maps
    return out
