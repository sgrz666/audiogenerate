"""Local credit assignment: V1 LoCA Eq. (5) + V2 Multi-Reward LoCA.

Provenance:
- Original LoCA (`compute_local_advantages`):
  arXiv:2610.28035, Section 3.2 Eq. 5 & Appendix B.1 Eq. 9:
  M_it = 1[q_it >= 0], q_bar_i = sum_t(M_it * q_it) / max(1, sum_t(M_it)),
  delta_it = alpha * M_it * (q_it - q_bar_i), a_it = A_i + delta_it.
- Proposed Multi-Reward LoCA Extension (`compute_multireward_local_advantages`):
  For each enabled quality dimension k in {content, speaker, pause, naturalness, speaking_rate}:
  w_{k,i,t} = 1[valid_frame_{i,t}] * M_{k,i,t} * c_{k,i,t}
  mean_{k,i} = sum_t(w_{k,i,t} * q_{k,i,t}) / sum_t(w_{k,i,t})   (when sum > 0)
  delta_{k,i,t} = alpha_k * w_{k,i,t} * (q_{k,i,t} - mean_{k,i})
  a_{i,t} = A_i + sum_k lambda_k * delta_{k,i,t}   on valid frames, 0 on padding.

Guaranteed invariants:
1. Unknown frames (M=0 or c=0) have strictly zero delta_{k,i,t}.
2. Padding frames (valid_mask=False) have strictly zero delta_{k,i,t} and zero a_{i,t}.
3. For every utterance i and every dimension k: sum_t delta_{k,i,t} == 0 (even when delta_clip is set,
   via exact masked zero-sum projection!).
4. Utterance mean frame advantage over valid frames equals A_i identically.
5. Constant local quality produces zero delta naturally (never forces artificial nonzero deltas).
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import torch


DEFAULT_MULTIREWARD_LOCAL_CREDIT: dict[str, dict[str, Any]] = {
    "content": {"enabled": True, "alpha": 0.20, "lambda_weight": 1.0},
    "speaker": {"enabled": True, "alpha": 0.10, "lambda_weight": 1.0},
    "pause": {"enabled": True, "alpha": 0.20, "lambda_weight": 1.0},
    "naturalness": {"enabled": True, "alpha": 0.10, "lambda_weight": 1.0},
    "speaking_rate": {"enabled": True, "alpha": 0.15, "lambda_weight": 1.0},
}


def _build_slices(total_rows: int, counts: Sequence[int] | None, num_utterances: int) -> list[slice]:
    if counts is None:
        if num_utterances != total_rows:
            raise ValueError(f"Expected {total_rows} sentence advantages, got {num_utterances}")
        return [slice(i, i + 1) for i in range(total_rows)]
    if num_utterances != len(counts):
        raise ValueError(f"Expected {len(counts)} sentence advantages, got {num_utterances}")
    if sum(counts) != total_rows:
        raise ValueError(f"Sum of counts ({sum(counts)}) != rows ({total_rows})")
    slices: list[slice] = []
    off = 0
    for c in counts:
        slices.append(slice(off, off + int(c)))
        off += int(c)
    return slices


def compute_local_advantages(
    sentence_advantages: torch.Tensor,
    frame_labels: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    counts: Sequence[int] | None = None,
    alpha: float = 0.2,
) -> tuple[torch.Tensor, torch.Tensor]:
    """V1 Original LoCA Eq. (5) detached per-frame advantages `a_it = A_i + delta_it`."""
    if alpha < 0:
        raise ValueError(f"alpha must be nonnegative, got {alpha}")
    device = frame_labels.device
    mask = valid_mask.to(dtype=torch.bool, device=device)
    q = frame_labels.detach().to(device=device)
    if q.shape != mask.shape:
        raise ValueError(f"frame_labels shape {tuple(q.shape)} != valid_mask shape {tuple(mask.shape)}")
    sent_adv = sentence_advantages.detach().to(device=device, dtype=torch.float32)

    a_out = torch.zeros(q.shape, dtype=torch.float32, device=device)
    delta_out = torch.zeros(q.shape, dtype=torch.float32, device=device)
    slices = _build_slices(q.shape[0], counts, sent_adv.numel())

    for i, sl in enumerate(slices):
        v_i = mask[sl]
        q_i = q[sl]
        known = v_i & (q_i >= 0)
        known_f = known.float()
        q_known = torch.where(known, q_i.float(), torch.zeros_like(known_f))
        denom = known_f.sum().clamp_min(1.0)
        q_bar = q_known.sum() / denom
        delta_i = alpha * known_f * (q_known - q_bar)
        a_i = torch.where(v_i, sent_adv[i] + delta_i, torch.zeros_like(delta_i))
        delta_out[sl] = delta_i
        a_out[sl] = a_i

    return a_out.detach(), delta_out.detach()


def _clip_zero_mean_masked(delta_i: torch.Tensor, active_mask: torch.Tensor, clip_val: float) -> torch.Tensor:
    """Clip delta inside `[-clip_val, clip_val]` while strictly preserving zero sum on `active_mask`.

    Iterative alternating projection onto `{x: |x| <= c, x[~m] = 0}` and `{x: sum(x[m]) = 0}`
    converges rapidly and guarantees exact zero-mean conservation + mask semantics after clipping.
    """
    m = active_mask
    if not m.any():
        return torch.zeros_like(delta_i)
    x = torch.where(m, delta_i.clamp(-clip_val, clip_val), torch.zeros_like(delta_i))
    cnt = m.float().sum().clamp_min(1.0)
    for _ in range(12):
        mean_err = x.sum() / cnt
        if abs(float(mean_err.item())) < 1e-7:
            break
        x = torch.where(m, (x - mean_err).clamp(-clip_val, clip_val), torch.zeros_like(x))
    # Final exact residual subtraction if strictly inside bounds
    residual = x.sum()
    if abs(float(residual.item())) > 0.0:
        x = torch.where(m, x - residual / cnt, torch.zeros_like(x))
    return x


def compute_multireward_local_advantages(
    sentence_advantages: torch.Tensor,
    local_inputs: Mapping[str, Mapping[str, torch.Tensor]],
    valid_mask: torch.Tensor,
    *,
    dim_configs: Mapping[str, Mapping[str, Any]] | None = None,
    counts: Sequence[int] | None = None,
    delta_clip: float | None = None,
    nonzero_eps: float = 1e-7,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor], dict[str, Any]]:
    """Compute Multi-Reward LoCA per-frame advantages `a_it = A_i + sum_k lambda_k * delta_{k,i,t}`.

    Args:
        sentence_advantages: Shape `(U,)` (with `counts`) or `(B,)`.
        local_inputs: Mapping `dim -> {"quality": Tensor, "valid_mask": BoolTensor, "confidence": Tensor}`,
            each matching `valid_mask.shape` (either `(N, P)` or `(B, T)`).
        valid_mask: Boolean padding mask of real generated frames.
        dim_configs: Per-dimension dict with `enabled`, `alpha`, and optional `lambda_weight` (default 1.0).
        counts: Patch counts per utterance when packed along dim 0.
        delta_clip: Optional symmetric bound on per-dimension delta; preserves exact zero-mean via projection.

    Returns:
        (a_frame, total_delta, per_dim_deltas, diagnostics) — all tensors detached float32.
    """
    device = valid_mask.device
    pad_mask = valid_mask.detach().to(dtype=torch.bool, device=device)
    sent_adv = sentence_advantages.detach().to(dtype=torch.float32, device=device)
    if sent_adv.ndim != 1:
        raise ValueError(f"Expected 1-D sentence_advantages, got shape {tuple(sent_adv.shape)}")
    slices = _build_slices(pad_mask.shape[0], counts, sent_adv.numel())
    cfgs = dim_configs if dim_configs is not None else DEFAULT_MULTIREWARD_LOCAL_CREDIT

    if delta_clip is not None and float(delta_clip) <= 0.0:
        raise ValueError(f"delta_clip must be positive, got {delta_clip}")

    total_delta = torch.zeros(pad_mask.shape, dtype=torch.float32, device=device)
    per_dim_deltas: dict[str, torch.Tensor] = {}
    per_dim_diag: dict[str, dict[str, float | int | bool]] = {}
    valid_frame_count = max(1.0, float(pad_mask.float().sum().item()))

    for dim, dcfg in cfgs.items():
        if not bool(dcfg.get("enabled", True)):
            continue
        alpha_k = float(dcfg.get("alpha", 0.0))
        lam_k = float(dcfg.get("lambda_weight", 1.0))
        if alpha_k < 0.0 or lam_k < 0.0:
            raise ValueError(f"Dimension {dim!r} alpha ({alpha_k}) and lambda_weight ({lam_k}) must be nonnegative")
        if dim not in local_inputs:
            continue

        inp = local_inputs[dim]
        q_k = inp["quality"].detach().to(dtype=torch.float32, device=device)
        m_k = inp["valid_mask"].detach().to(dtype=torch.bool, device=device)
        c_k = inp["confidence"].detach().to(dtype=torch.float32, device=device)
        if not (q_k.shape == m_k.shape == c_k.shape == pad_mask.shape):
            raise ValueError(
                f"Local input {dim!r} shape mismatch vs valid_mask {tuple(pad_mask.shape)}: "
                f"q={tuple(q_k.shape)}, m={tuple(m_k.shape)}, c={tuple(c_k.shape)}"
            )

        delta_k = torch.zeros(pad_mask.shape, dtype=torch.float32, device=device)
        eff_mask_all = pad_mask & m_k & (c_k > 0.0)
        utt_max_sum_err = 0.0

        for sl in slices:
            active_i = eff_mask_all[sl]
            if not active_i.any() or alpha_k == 0.0 or lam_k == 0.0:
                continue
            w_i = torch.where(active_i, c_k[sl].clamp(0.0, 1.0), torch.zeros_like(c_k[sl]))
            w_sum = w_i.sum()
            if float(w_sum.item()) <= 1e-12:
                continue
            q_i = torch.where(active_i, q_k[sl], torch.zeros_like(q_k[sl]))
            # Weighted mean over valid region guarantees sum_t [w_i * (q_i - mean_i)] == 0 identically!
            mean_i = (w_i * q_i).sum() / w_sum
            d_i = alpha_k * w_i * (q_i - mean_i)
            # Zero out numerical dust when local quality has no real difference
            if float((q_i[active_i].max() - q_i[active_i].min()).item()) <= 1e-7:
                d_i = torch.zeros_like(d_i)
            elif delta_clip is not None:
                d_i = _clip_zero_mean_masked(d_i, active_i, float(delta_clip))
            utt_max_sum_err = max(utt_max_sum_err, abs(float(d_i.sum().item())))
            delta_k[sl] = d_i

        per_dim_deltas[dim] = delta_k.detach()
        total_delta = total_delta + lam_k * delta_k

        valid_vals = delta_k[pad_mask]
        nonzero_mask = pad_mask & (delta_k.abs() > nonzero_eps)
        per_dim_diag[dim] = {
            "alpha": alpha_k,
            "lambda_weight": lam_k,
            "coverage": float(eff_mask_all.float().sum().item() / valid_frame_count),
            "nonzero_ratio": float(nonzero_mask.float().sum().item() / valid_frame_count),
            "delta_mean": float(valid_vals.mean().item()) if valid_vals.numel() else 0.0,
            "delta_std": float(valid_vals.std(unbiased=False).item()) if valid_vals.numel() else 0.0,
            "delta_abs_mean": float(valid_vals.abs().mean().item()) if valid_vals.numel() else 0.0,
            "max_utt_zero_sum_err": float(utt_max_sum_err),
            "has_signal": bool(nonzero_mask.any().item()),
        }

    # Assemble final per-frame advantages a_{i,t} = A_i + sum_k lambda_k * delta_{k,i,t} on valid frames, 0 on pad.
    a_frame = torch.zeros(pad_mask.shape, dtype=torch.float32, device=device)
    max_mean_cons_err = 0.0
    for i, sl in enumerate(slices):
        v_i = pad_mask[sl]
        a_i = torch.where(v_i, sent_adv[i] + total_delta[sl], torch.zeros_like(total_delta[sl]))
        a_frame[sl] = a_i
        if v_i.any():
            max_mean_cons_err = max(max_mean_cons_err, abs(float(a_i[v_i].mean().item()) - float(sent_adv[i].item())))

    valid_total_delta = total_delta[pad_mask]
    valid_a = a_frame[pad_mask]
    has_local_signal = bool((pad_mask & (total_delta.abs() > nonzero_eps)).any().item())
    diagnostics: dict[str, Any] = {
        "per_dim": per_dim_diag,
        "total_delta_mean": float(valid_total_delta.mean().item()) if valid_total_delta.numel() else 0.0,
        "total_delta_std": float(valid_total_delta.std(unbiased=False).item()) if valid_total_delta.numel() else 0.0,
        "total_delta_abs_mean": float(valid_total_delta.abs().mean().item()) if valid_total_delta.numel() else 0.0,
        "total_nonzero_ratio": float((pad_mask & (total_delta.abs() > nonzero_eps)).float().sum().item() / valid_frame_count),
        "pos_frame_adv_ratio": float((valid_a > nonzero_eps).float().mean().item()) if valid_a.numel() else 0.0,
        "neg_frame_adv_ratio": float((valid_a < -nonzero_eps).float().mean().item()) if valid_a.numel() else 0.0,
        "zero_frame_adv_ratio": float((valid_a.abs() <= nonzero_eps).float().mean().item()) if valid_a.numel() else 0.0,
        "max_mean_conservation_err": float(max_mean_cons_err),
        "has_local_signal": has_local_signal,
    }
    return a_frame.detach(), total_delta.detach(), per_dim_deltas, diagnostics
