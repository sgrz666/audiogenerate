"""Compare language positions across candidates, then reuse V2's masked centering."""

from collections import defaultdict
from dataclasses import asdict, dataclass
from itertools import groupby
from math import ceil, exp, floor, isfinite
from statistics import fmean, pstdev

import torch


@dataclass(frozen=True)
class Unit:
    dimension: str
    # Half-open normalized target indices. For pauses, start=end is a boundary.
    start: int
    end: int
    first: int
    last: int
    quality: float
    confidence: float
    defect: bool = False

    @property
    def key(self):
        return self.dimension, self.start, self.end


def aligned(score, threshold):
    """No interpolation across unrecognized, reordered or low-confidence tokens."""
    times = score["character_timestamps"]
    result = {}
    prev = -1
    for edit in score["edits"]:
        i, j = edit["reference_index"], edit["hypothesis_index"]
        if i is None or j is None or not 0 <= j < len(times) or not times[j]:
            continue
        t = times[j]
        a, b, c = t["start_s"], t["end_s"], t["confidence"]
        if not (0 <= a < b <= score["duration_s"] + 0.001 and threshold <= c <= 1):
            continue
        if a < prev - 1e-4:
            return {}
        prev = b
        result[i] = (a, b, c, j, edit["operation"])
    return result


def insertion_slots(score):
    """One insertion run per normalized reference boundary, even for repetitions."""
    slots = defaultdict(list)
    cursor = 0
    for e in score["edits"]:
        if e["operation"] == "insert":
            slots[cursor].append(e["hypothesis_index"])
        elif e["reference_index"] is not None:
            cursor = e["reference_index"] + 1
    return slots


def edit_evidence(score, spans, threshold, boundaries, emit):
    from sft.rl.local_alignment import deletion_boundary_span
    from sft.rl.rewards import TimeSpan

    n = len(score["reference_normalized"])
    if not spans:
        return

    def neighbors(a, b):
        # Interior omissions need both anchors. No interpolation across unknown neighbors.
        if (a and a - 1 not in spans) or (b < n and b not in spans):
            return None
        left = TimeSpan(*spans[a - 1][:3]) if a else None
        right = TimeSpan(*spans[b][:3]) if b < n else None
        return deletion_boundary_span(left, right)

    for op, edits in groupby(score["edits"], key=lambda e: e["operation"]):
        if op != "delete":
            continue
        ids = [e["reference_index"] for e in edits]
        location = neighbors(ids[0], ids[-1] + 1)
        if location is not None:
            for i in ids:
                emit(
                    "content",
                    i,
                    i + 1,
                    location.start_s,
                    location.end_s,
                    location.confidence * 0.5,
                    0.0,
                    True,
                )

    inserts = insertion_slots(score)
    times = score["character_timestamps"]
    for pos in sorted(boundaries):
        if pos not in inserts:
            if (pos and spans.get(pos - 1, (None,) * 5)[4] != "match") or (
                pos < n and spans.get(pos, (None,) * 5)[4] != "match"
            ):
                continue
            anchor = neighbors(pos, pos)
            if anchor is not None:
                emit("content", pos, pos, anchor.start_s, anchor.end_s, anchor.confidence * 0.5, 1.0)
            continue
        indices = inserts[pos]
        if any(j is None or not 0 <= j < len(times) or not times[j] for j in indices):
            continue
        region = [times[j] for j in indices]
        if any(
            not (
                threshold <= t["confidence"] <= 1 and 0 <= t["start_s"] < t["end_s"] <= score["duration_s"]
            )
            for t in region
        ):
            continue
        if any(left["end_s"] > right["start_s"] for left, right in zip(region, region[1:])):
            continue
        a, b = region[0]["start_s"], region[-1]["end_s"]
        if (pos and (pos - 1 not in spans or spans[pos - 1][1] > a)) or (
            pos < n and (pos not in spans or spans[pos][0] < b)
        ):
            continue
        emit("content", pos, pos, a, b, min(t["confidence"] for t in region), 0.0, True)


def units_for(score, frames, fields, threshold, phrase=4, insertion_boundaries=()):
    if not score["stopped"] or score["duration_s"] <= 0 or not frames:
        return []
    spans = aligned(score, threshold)
    result = []
    scale = frames / score["duration_s"]

    def emit(dim, i, j, a, b, conf, q=None, defect=False):
        lo, hi = max(0, floor(a * scale)), min(frames, ceil(b * scale))
        if hi <= lo:
            return
        if q is None:
            if dim not in fields:
                return
            quality, mask, confidence = (v[lo:hi] for v in fields[dim])
            w = confidence * mask
            if not w.sum() > 0:
                return
            q = float((w * quality).sum() / w.sum())
            conf *= float(w.mean())
            defect = q < 0.5
        if isfinite(q) and 0 < conf <= 1:
            result.append(Unit(dim, i, j, lo, hi, q, conf, defect))

    edit_evidence(score, spans, threshold, insertion_boundaries, emit)
    pauses = {x["after_char"]: x for x in score.get("pause_observations", [])}
    for i, (a, b, c, h, op) in spans.items():
        emit("content", i, i + 1, a, b, c, float(op == "match"), op != "match")
        if i + 1 in spans and spans[i + 1][3] == h + 1:
            right = spans[i + 1]
            pair_conf = min(c, right[2])
            boundary = pauses.get(i + 1)
            if boundary is not None:
                if boundary["status"] != "unmeasured" and boundary["duration_s"] is not None:
                    gap = boundary["gap_s"] or (b, right[0])
                    emit(
                        "pause",
                        i + 1,
                        i + 1,
                        gap[0] - 0.08,
                        gap[1] + 0.08,
                        pair_conf,
                        boundary["score"],
                        boundary["status"] != "good",
                    )
            else:
                # Unmarked boundaries only penalize VAD-confirmed excessive gaps.
                gaps = [
                    (s, e)
                    for s, e in score.get("unexpected_pause_intervals_s", [])
                    if (a + b) / 2 <= (s + e) / 2 <= (right[0] + right[1]) / 2
                ]
                s, e = max(gaps, key=lambda x: x[1] - x[0], default=(b, right[0]))
                emit(
                    "pause",
                    i + 1,
                    i + 1,
                    s - 0.08,
                    e + 0.08,
                    pair_conf,
                    exp(-max(0, e - s - 0.24) / 0.15) if gaps else 1.0,
                    bool(gaps),
                )
        # Speaker: V2 already measures 2–3s windows. Pool over aligned phrases,
        # never infer isolated phoneme-level speaker scores from a global vector.
        phrases = score.get("phrase_spans")
        if (phrases is None and i % phrase == 0) or (phrases is not None and i in phrases):
            j = phrases[i] if phrases is not None else min(i + phrase, len(score["reference_normalized"]))
            if j - i < 2 or any(
                k not in spans or spans[k][3] != h + k - i or spans[k][4] != "match" for k in range(i, j)
            ):
                continue
            conf = min(spans[k][2] for k in range(i, j))
            for dim in ("speaker", "speaking_rate", "naturalness"):
                emit(dim, i, j, a, spans[j - 1][1], conf)
    for p in score.get("pronunciation_units", []):
        emit("phoneme", p["start"], p["end"], p["a"], p["b"], p["confidence"], p["margin"], p["margin"] < 0)
    return result


def compare_units(batch, group_size, floors):
    if group_size < 2 or len(batch) % group_size:
        raise ValueError("Incomplete prompt group")
    groups = defaultdict(list)
    for i, units in enumerate(batch):
        seen = set()
        for u in units:
            if u.key in seen:
                raise ValueError("Duplicate position in one candidate")
            seen.add(u.key)
            if isfinite(u.quality) and 0 < u.confidence <= 1:
                groups[i // group_size, u.key].append((i, u))
    relative = [[] for _ in batch]
    for (_, (dim, _, _)), items in groups.items():
        if len(items) < 2:
            continue
        values = [u.quality for _, u in items]
        mean = fmean(values)
        eps = float(floors.get(dim, 0.05))
        if not isfinite(eps) or eps <= 0:
            raise ValueError("Expected a positive local std floor")
        scale = max(pstdev(values), eps)
        for i, u in items:
            relative[i].append((u, (u.quality - mean) / scale, len(items)))
    return relative


def apply_group_credit(bundle, scores, lengths, group_size, options, threshold, *, before=None):
    if not len(scores) == len(lengths) == len(bundle.counts):
        raise ValueError("Inconsistent number of candidates")
    for start in range(0, len(scores), group_size):
        if (
            len(
                {
                    (s["reference_normalized"], s.get("reference_wav"))
                    for s in scores[start : start + group_size]
                }
            )
            != 1
        ):
            raise ValueError("Cross-prompt comparison")
    shape = (next(iter(bundle.per_dim.values())).quality.shape if bundle.per_dim
             else (sum(bundle.counts),bundle.diagnostics["patch_size"]))
    width = shape[1]
    units, offsets = [], [0]
    for idx, (sc, n, count) in enumerate(zip(scores, lengths, bundle.counts)):
        if idx % group_size == 0:
            boundaries = set().union(
                *(insertion_slots(x) for x in scores[idx : idx + group_size] if x["stopped"])
            )
            # Once all candidates stop repeating, the old slot is still a real comparison.
            if before is not None:
                if len(before) != len(scores):
                    raise ValueError("Missing original candidate")
                boundaries.update(
                    u["start"]
                    for group in before[idx : idx + group_size]
                    for u in group
                    if u["dimension"] == "content" and u["start"] == u["end"]
                )
        if not (count - 1) * width < n <= count * width:
            raise ValueError("Frame count disagrees with packed replay")
        start = offsets[-1]
        fields = {
            k: tuple(x.flatten()[start : start + n] for x in (v.quality, v.valid_mask, v.confidence))
            for k, v in bundle.per_dim.items()
        }
        units.append(units_for(sc, n, fields, threshold, options.get("phrase_size", 4), boundaries))
        offsets.append(start + count * width)
    relative = compare_units(units, group_size, options.get("floors", {}))
    defects = torch.zeros(shape, dtype=torch.bool)
    traces = [[] for _ in units]
    dims = list(bundle.per_dim)
    if any("pronunciation_units" in s for s in scores) and options.get("local_pronunciation"):
        dims.append("phoneme")
    inputs = {}
    for dim in dims:
        sums = torch.zeros(shape)
        weights = torch.zeros_like(sums)
        for i, items in enumerate(relative):
            for u, z, support in items:
                if u.dimension != dim:
                    continue
                sl = slice(offsets[i] + u.first, offsets[i] + u.last)
                sums.view(-1)[sl] += u.confidence * z
                weights.view(-1)[sl] += u.confidence
                if u.defect:
                    defects.view(-1)[sl] = True
                traces[i].append(dict(asdict(u), z=z, support=support))
        raw = bundle.per_dim.get(dim)
        mask = weights > 0
        if raw is not None and dim in {"speaker", "naturalness", "speaking_rate"}:
            mask &= raw.valid_mask
        # Signed z-scores are credit inputs, not V2 [0,1] quality tensors.
        inputs[dim] = dict(
            quality=torch.where(mask, sums / weights.clamp_min(1e-12), 0.0),
            valid_mask=mask,
            confidence=weights.clamp_max(1) * mask,
        )
    return inputs, traces, defects


def paired_improvement(before, after):
    """Compare raw quality, never group z-scores, on identical candidate/unit keys."""
    if len(before) != len(after):
        raise ValueError("Missing regenerated candidates")
    out = defaultdict(list)
    for old, new in zip(before, after):
        lookup = {(x["dimension"], x["start"], x["end"]): x for x in new}
        for x in old:
            key = x["dimension"], x["start"], x["end"]
            current = lookup.get(key)
            out[key[0]].append((current["quality"]-x["quality"] if current else None, x["defect"],
                                current.get("defect") if current else None))
    summary = {}
    for dim, pairs in out.items():
        vals = [v for v, _, _ in pairs if v is not None]
        errors = [v for v, bad, _ in pairs if bad and v is not None]
        bad=[not now for _,old,now in pairs if old and now is not None]
        good=[now for _,old,now in pairs if not old and now is not None]
        summary[dim] = dict(
            repaired=sum(bad), degraded=sum(good), paired_normal=len(good),
            repair_rate=fmean(bad) if bad else None,
            degradation_rate=fmean(good) if good else None,
            total=len(pairs),
            paired=len(vals),
            missing=len(pairs) - len(vals),
            mean_change=fmean(vals) if vals else None,
            defects=sum(b for _, b, _ in pairs),
            paired_defects=len(errors),
            improved_defects=sum(v > 1e-6 for v in errors),
            defect_change=fmean(errors) if errors else None,
        )
    return summary


def gradient_diagnostics(
    loss, pred, ref, target, mask, advantages, counts, frame_adv, delta, defects, cfg, reduction
):
    from sft.rl.losses.loca import compute_loca_loss

    # Reuse identical forward tensors. Only switch off credit, including at hinge saturation.
    baseline, _ = compute_loca_loss(
        pred,
        ref,
        target,
        mask,
        advantages,
        counts=counts,
        reduction=reduction,
        use_local_credit=False,
        **{key: cfg[key] for key in ("m_plus", "m_minus", "rho", "beta", "use_thresholds")},
    )
    (g,) = torch.autograd.grad(loss, pred, retain_graph=True)
    (g0,) = torch.autograd.grad(baseline, pred, retain_graph=True)
    norm = g.float().norm(dim=-1)
    diff = (g.float() - g0.float()).norm(dim=-1)
    base = torch.repeat_interleave(advantages, torch.as_tensor(counts, device=pred.device))[:, None]
    error = defects & mask
    return dict(
        local_activation_rate=float((delta[mask].abs() > 1e-7).float().mean()),
        advantage_sign_flip_rate=float(((base * frame_adv)[mask] < 0).float().mean()),
        local_gradient_difference=float(diff[mask].mean()),
        error_region_gradient_ratio=float(norm[error].sum() / norm[mask].sum())
        if error.any() and norm[mask].sum() > 0
        else None,
        error_frames=int(error.sum()),
        gradient_difference_by_frame=diff.detach().cpu().tolist(),
    )
