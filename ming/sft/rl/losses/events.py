"""Sparse event regression. Preserve signed group scores without utterance centering."""

from collections import Counter
from math import isfinite

import torch
from torch.nn import functional as F


def split_credit(inputs, traces, dimensions, group_size, severe=None):
    """Route a sparse channel exclusively to the event objective.

    Explicit pronunciation targets always compete. Other event types need a defect
    in at least one valid candidate.
    A correct alternative is part of the same comparison. No cross-prompt pooling.
    """
    dense = {key: value for key, value in inputs.items() if key not in dimensions}
    events = []
    for start in range(0, len(traces), group_size):
        batch = traces[start : start + group_size]
        if len(batch) != group_size:
            raise ValueError("Incomplete sparse comparison group")

        def key(u):
            return u["dimension"], u["start"], u["end"]

        selected = {
            key(u)
            for trace in batch
            for u in trace
            if u["dimension"] in dimensions
            and (u["dimension"] == "phoneme" or u["defect"])
            and u["support"] >= 2
        }
        for i, trace in enumerate(batch, start):
            for u in trace:
                if key(u) not in selected or u["support"] < 2:
                    continue
                z = u["z"] * u["confidence"] * dimensions[u["dimension"]]
                if not isfinite(z):
                    raise ValueError("Nonfinite event credit")
                if severe is not None and severe[i]:
                    z = min(z, 0.0)
                if abs(z) > 1e-7:
                    events.append(dict(u, candidate=i, credit=z))
    return dense, events


def event_loss(pred, ref, target, valid, counts, events, cfg):
    """Mean over events after each event's own valid-frame mean. Anchor lives in base LoCA."""
    if not events:
        return pred.reshape(-1)[:0].sum(), dict(events=0, event_frames=0, active_events=0, dimensions={})
    if valid.dtype != torch.bool or valid.shape != pred.shape[:-1] or sum(counts) != len(pred):
        raise ValueError("Event packing mismatch")
    error = (pred.float() - target.detach().float()).square().mean(-1)
    frozen = (ref.detach().float() - target.detach().float()).square().mean(-1)
    low = frozen - torch.minimum(frozen * cfg["rho"], torch.full_like(frozen, cfg["m_plus"]))
    high = frozen + cfg["m_minus"]
    fit = F.relu(error - low).flatten()
    repel = F.relu(high - error).flatten()
    offsets = [0]
    for n in counts:
        offsets.append(offsets[-1] + int(n) * valid.shape[1])
    values = []
    cover = torch.zeros_like(valid).flatten()
    for event in events:
        i = event["candidate"]
        a, b = event["first"], event["last"]
        if not 0 <= i < len(counts) or not 0 <= a < b <= offsets[i + 1] - offsets[i]:
            raise ValueError("Event outside its utterance")
        region = slice(offsets[i] + a, offsets[i] + b)
        mask = valid.flatten()[region]
        if not mask.any():
            continue
        cover[region] |= mask
        coeff = event["credit"]
        # The negative branch uses (upper - error), so its derivative retains the sign.
        branch = fit if coeff > 0 else repel
        magnitude = coeff if coeff > 0 else -coeff
        values.append(magnitude * branch[region][mask].mean())
    if not values:
        raise ValueError("No valid event frames")
    losses = torch.stack(values)
    return losses.mean(), dict(
        events=len(values),
        event_frames=int(cover.sum()),
        active_events=int((losses.detach() > 0).sum()),
        dimensions=dict(Counter(e["dimension"] for e in events)),
    )
