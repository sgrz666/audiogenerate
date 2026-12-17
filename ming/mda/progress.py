"""Optional AR control on the frozen decoder state. No change to text or KV cache."""

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


class Progress(nn.Module):
    def __init__(self, dim=896):
        super().__init__()
        self.state = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 96))
        self.clock = nn.Sequential(nn.Linear(6, 96), nn.SiLU(), nn.Linear(96, 96))
        self.delta = nn.Linear(96, dim, bias=False)
        self.stop = nn.Linear(96, 1)
        for p in (self.delta.weight, self.stop.weight, self.stop.bias):
            nn.init.zeros_(p)

    def forward(self, z, step, total, chars):
        # z [patches,1,dim]. 'step' counts the patch about to be sampled.
        with torch.autocast(z.device.type, enabled=False):
            x = z[:, 0].float()
            p = (step / total).clamp(max=1.3)
            left = total - step
            clock = torch.stack(
                [
                    p,
                    (1 - p),
                    (left / 8).tanh(),
                    (left / 2).tanh(),
                    (total / chars / 5).clamp(max=3),
                    total.log() / 5,
                ],
                -1,
            )
            h = F.silu(self.state(x) + self.clock(clock))
            d = self.delta(h)
            rms = x.square().mean(-1, keepdim=True).sqrt()
            return (d * rms)[:, None], self.stop(h).flatten()


@dataclass
class ARControl:
    model: Progress
    total: int
    chars: int
    strength: float = 1.0
    max_ratio: float = 0.08

    def __post_init__(self):
        if (
            self.total < 5
            or self.chars < 1
            or not all(
                math.isfinite(v)
                for v in (self.total, self.chars, self.strength, self.max_ratio)
            )
            or not 0 <= self.strength <= 4
            or not 0 <= self.max_ratio <= 0.2
        ):
            raise ValueError("Invalid AR control")

    def __call__(self, z, step):
        if not self.strength:
            return z, 0.0
        t = z.new_tensor([step + 1], dtype=torch.float32)
        d, b = self.model(
            z, t, torch.full_like(t, self.total), torch.full_like(t, self.chars)
        )
        d = d * self.strength
        scale = self.max_ratio * z.float().norm() / d.norm().clamp_min(1e-9)
        # Never hard-force a length. Bias only uncertain stop decisions.
        bias = (b[0] * self.strength).clamp(-2.0, 2.0)
        return (z.float() + d * scale.clamp(max=1)).to(z.dtype), bias
