import math


def budget(plan, reference):
    if not math.isfinite(reference) or reference <= 0:
        raise ValueError("Invalid reference rate")
    total = sum(r["chars"] for r in plan) / reference
    weights = [r["chars"] / r["relative_speed"] for r in plan]
    scale = total / sum(weights)
    return [
        dict(r, target_seconds=w * scale, target_rate=r["chars"] / (w * scale))
        for r, w in zip(plan, weights)
    ]


def action(deviation, cfg):
    if abs(deviation) <= cfg["keep"] + 1e-9:
        return "keep"
    return "stretch" if abs(deviation) <= cfg["stretch"] + 1e-9 else "retry"
