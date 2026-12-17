"""Ming character duration residual, inspired by CtrlSpeech b2ec052."""

import math

import torch
from torch import nn


def slots(tokenizer, layout):
    text = layout["text"]
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    if list(enc["input_ids"]) != list(layout["ids"]):
        raise ValueError("Inconsistent tokenization")
    out = []
    for i, c in enumerate(text):
        if not c.isalnum():
            continue
        hits = [
            (k + layout["start"], i - a)
            for k, (a, b) in enumerate(enc["offset_mapping"])
            if a <= i < b
        ]
        if not hits or hits[0][1] >= 16:
            raise ValueError("Unmapped character")
        # Split-byte tokens carry the same character condition.
        out.append(hits)
    return out


def limit_residual(x, delta, ratio):
    """Bound the pooled per-token update relative to the original embedding."""
    if ratio is None:
        return delta
    if not math.isfinite(ratio) or not 0 <= ratio <= 1:
        raise ValueError("max_ratio must be in [0,1] or None")
    norm = delta.float().norm(dim=-1, keepdim=True)
    budget = x.float().norm(dim=-1, keepdim=True) * ratio
    return (delta.float() * (budget / norm.clamp_min(1e-12)).clamp(max=1)).to(x.dtype)


class MDA(nn.Module):
    def __init__(self, dim=896, group="B1", table=None, *, max_ratio=None):
        super().__init__()
        self.max_ratio = max_ratio
        if group not in ("B1", "B2", "C"):
            raise ValueError(group)
        self.table = nn.Embedding(192, 1024)
        if table is not None:
            with torch.no_grad():
                self.table.weight.copy_(table)
        self.table.requires_grad_(group == "B2")
        self.norm = nn.LayerNorm(1024, elementwise_affine=False)
        self.position = nn.Embedding(16, 128)
        self.down = nn.Linear(1024, 128)
        self.up = nn.Linear(128, dim)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x, tokenizer, layout, durations):
        mapping = slots(tokenizer, layout)
        if (
            len(mapping) != len(durations)
            or not mapping
            or not all(math.isfinite(v) and 0 < v <= 1910 for v in durations)
        ):
            raise ValueError(
                "Expected one duration in (0,1910] ms per spoken character"
            )
        triples = [
            (k, p, max(1, round(v / 10)))
            for hits, v in zip(mapping, durations)
            for k, p in hits
        ]
        k, p, t = torch.tensor(triples, device=x.device).T
        features = self.down(self.norm(self.table(t)))
        # Multiplicative interaction preserves order under within-token pooling.
        h = nn.functional.gelu(features * (1 + self.position(p)))
        delta = self.up(h).to(x.dtype)
        counts = torch.bincount(k, minlength=len(x))[k, None]
        pooled = delta / counts.to(x.dtype).sqrt()
        if self.max_ratio is None:
            return x.index_add(0, k, pooled)
        update = torch.zeros_like(x).index_add(0, k, pooled)
        return x + limit_residual(x, update, self.max_ratio)
