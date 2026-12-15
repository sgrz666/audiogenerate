"""Continuous-flow objectives for the Ming exam study."""

from math import isfinite
from statistics import fmean, pstdev

import torch


class RewardWeights:
    defaults = {"content": 0.40, "sim": 0.20, "speed": 0.20, "pause": 0.15, "naturalness": 0.05}
    std_floor = {"content": 0.04, "sim": 0.012, "speed": 0.04, "pause": 0.08, "naturalness": 0.025}

    def __init__(self, values=None):
        values = self.defaults if values is None else values
        if values.keys() != self.defaults.keys() or any(not isfinite(v) or v < 0 for v in values.values()):
            raise ValueError("Expected five finite, nonnegative reward weights")
        total = sum(values.values())
        if total <= 0:
            raise ValueError("At least one reward weight must be positive")
        self.values = {key: value / total for key, value in values.items()}

    def composite(self, score):
        return sum(self.values[name] * score[name] for name in self.values) - float(score["severe"])


def advantages(group, weights):
    """Normalize reward components within each prompt; rank severe clips below others."""
    if len(group) < 2:
        raise ValueError("Group-relative rewards need at least two samples")
    total = [0.0] * len(group)
    deviations = {}
    for key, weight in weights.values.items():
        values = [score[key] for score in group]
        if any(not isfinite(v) or not 0 <= v <= 1 for v in values):
            raise ValueError(f"Invalid reward component {key}")
        center, deviation = fmean(values), pstdev(values)
        deviations[key] = deviation
        scale = max(deviation, weights.std_floor[key])
        for index, value in enumerate(values):
            total[index] += weight * (value - center) / scale
    span = max(total) - min(total) + 1.0
    gated = [value - span * float(score["severe"]) for value, score in zip(total, group)]
    center = fmean(gated)
    centered = [value - center for value in gated]
    scale = max(1.0, max(map(abs, centered)) / 3.0)
    return [value / scale for value in centered], deviations


def coefficients(advantage, labels, alpha):
    """Apply LoCA's within-utterance centered correction only where labels exist."""
    known = labels >= 0
    known_labels = torch.where(known, labels.float(), 0.0)
    center = known_labels.sum() / known.sum().clamp_min(1)
    return advantage + alpha * torch.where(known, known_labels - center, 0.0)


def per_patch_mean(values):
    return values.flatten(start_dim=1).mean(dim=1)


def velocity_loss(method, current, target, reference, credit, beta, *, old=None, time=None,
                  positive_margin=0.1, negative_margin=0.1, positive_fraction=0.5, nft_beta=0.5):
    current, target, reference = current.float(), target.detach().float(), reference.detach().float()
    credit = credit.detach()
    error = per_patch_mean((current - target).square())
    anchor = (current - reference).square().mean()
    if method == "grow":
        reward_loss = (credit * error).mean()
    elif method == "loca":
        ref_error = per_patch_mean((reference - target).square())
        lower = ref_error - (positive_fraction * ref_error).clamp(max=positive_margin)
        upper = ref_error + negative_margin
        fit = credit.clamp_min(0) * (error - lower).clamp_min(0)
        repel = (-credit).clamp_min(0) * (upper - error).clamp_min(0)
        reward_loss = (fit + repel).mean()
    elif method == "nft":
        if old is None or time is None:
            raise ValueError("DiffusionNFT requires frozen behavior velocities and flow times")
        old = old.detach().float()
        supported = 0.5 + 0.5 * credit.clamp(-1.0, 1.0)
        delta = nft_beta * (current - old)
        # Ming's native time runs from noise at t=0 to clean speech at t=1.
        remaining = (1.0 - time.detach().float()).reshape((-1,) + (1,) * (current.ndim - 1))
        positive = remaining * (old + delta - target)
        negative = remaining * (old - delta - target)
        scale_pos = positive.detach().abs().mean().clamp_min(1e-3)
        scale_neg = negative.detach().abs().mean().clamp_min(1e-3)
        reward_loss = (supported * per_patch_mean(positive.square()) / scale_pos
                       + (1.0 - supported) * per_patch_mean(negative.square()) / scale_neg).mean() / nft_beta
    else:
        raise ValueError(f"Unknown flow objective {method}")
    loss = reward_loss + beta * anchor
    return loss, {"reward_loss": reward_loss.detach(), "anchor": anchor.detach(), "mse": error.detach().mean()}
