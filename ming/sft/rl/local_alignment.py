"""LoCA Appendix B local error alignment: ASR/edit timestamps -> AudioVAE frames -> Ming patches.

Reference:
- LoCA: Local Credit Assignment for Reinforcement Learning of Autoregressive Flow-Matching TTS
  (arXiv:2610.28035, Section 3.2 & Appendix B).
- Deletion 80ms boundary heuristic and anomalous-silence 0.3s grace adapted from server
  exam_rl/reward.py (sha256 e625607b625afcb51432e452682aa94ed47b77ccb5fed3d9df43c79a3315bf39).

NEVER fabricates timestamps by evenly splitting total audio duration across characters.
"""

from __future__ import annotations

from itertools import groupby
from math import ceil, floor, isfinite
from typing import Any, Sequence

import numpy as np
import torch

from sft.rl.rewards import Edit, TimeSpan


def _is_reliable(span: TimeSpan | dict | None, threshold: float) -> bool:
    if span is None:
        return False
    s = span.start_s if isinstance(span, TimeSpan) else span.get("start_s")
    e = span.end_s if isinstance(span, TimeSpan) else span.get("end_s")
    c = span.confidence if isinstance(span, TimeSpan) else span.get("confidence", 0.0)
    return (
        s is not None and e is not None and c is not None
        and 0.0 <= s < e and isfinite(s) and isfinite(e)
        and threshold <= c <= 1.0
    )


def _as_span(span: TimeSpan | dict | None) -> TimeSpan | None:
    if span is None:
        return None
    if isinstance(span, TimeSpan):
        return span
    return TimeSpan(float(span["start_s"]), float(span["end_s"]), float(span.get("confidence", 1.0)))


def _as_edit(edit: Edit | dict) -> Edit:
    if isinstance(edit, Edit):
        return edit
    return Edit(edit["operation"], edit.get("reference_index"), edit.get("hypothesis_index"))


def deletion_boundary_span(left: TimeSpan | None, right: TimeSpan | None) -> TimeSpan | None:
    """Locate an omitted token using LoCA Appendix B's gap-first / 80ms boundary heuristic."""
    if left is not None and right is not None:
        if left.end_s < right.start_s:
            return TimeSpan(left.end_s, right.start_s, min(left.confidence, right.confidence))
        mid = 0.5 * (left.end_s + right.start_s)
        s = max(left.start_s, mid - 0.04)
        e = min(right.end_s, mid + 0.04)
        return TimeSpan(s, e, min(left.confidence, right.confidence)) if s < e else None
    if right is not None:
        e = min(right.end_s, right.start_s + 0.08)
        return TimeSpan(right.start_s, e, right.confidence) if right.start_s < e else None
    if left is not None:
        s = max(left.start_s, left.end_s - 0.08)
        return TimeSpan(s, left.end_s, left.confidence) if s < left.end_s else None
    return None


def project_span_to_frames(
    start_s: float,
    end_s: float,
    *,
    duration_s: float,
    valid_frames: int,
    inside_only: bool = False,
) -> tuple[int, int]:
    """Map [start_s, end_s] onto generated latent frame range [first, last) per LoCA Appendix B."""
    if duration_s <= 0.0 or valid_frames <= 0 or end_s <= start_s:
        return 0, 0
    scale = valid_frames / duration_s
    a = max(0.0, start_s) * scale
    b = min(duration_s, end_s) * scale
    if inside_only:
        # Anomalous silence: only frames FULLY inside the grace-trimmed silence interval.
        first = ceil(a - 1e-8)
        last = floor(b + 1e-8)
    else:
        # LoCA Appendix B: [floor(s*L/D), ceil(e*L/D)), clipped to [0, L].
        first = floor(a + 1e-8)
        last = ceil(b - 1e-8)
    first = max(0, min(valid_frames, first))
    last = max(0, min(valid_frames, last))
    return (first, last) if first < last else (0, 0)


def align_errors_to_frames(
    edits: Sequence[Edit | dict],
    character_timestamps: Sequence[TimeSpan | dict | None],
    *,
    duration_s: float,
    valid_frames: int,
    patch_size: int = 1,
    timing_confidence: float = 0.35,
    anomalous_silence: Sequence[tuple[float, float]] = (),
    use_asr: bool = True,
    reference_phonemes: Sequence[str] | None = None,
    hypothesis_phonemes: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Construct LoCA frame labels q in {-1, 0, 1} of exact length `valid_frames` and patch map.

    Label priority (LoCA Appendix B):
    1. Start all frames as -1 (unknown).
    2. Reliable ASR spans set frames to 1 (unflagged); tail beyond final reliable timestamp stays -1.
    3. Substitutions, insertions, and deletion boundaries overwrite their spans with 0 (error).
       Equal-length substitution chunks with exact nonempty matching pronunciation sequences
       are neutralized to -1 (unknown) without clearing overlapping insertions/deletions.
    4. Energy-confirmed anomalous silence (after 0.3s grace) marks fully-contained frames as 0,
       overriding ASR labels including phonetic-neutral regions.
    """
    L = int(valid_frames)
    P = int(patch_size)
    if L <= 0 or P <= 0:
        raise ValueError(f"valid_frames ({L}) and patch_size ({P}) must be positive")

    parsed_edits = [_as_edit(e) for e in edits]
    reliable = [
        _as_span(t) if _is_reliable(t, timing_confidence) else None
        for t in character_timestamps
    ]

    q = np.full(L, -1, dtype=np.int64)
    error_hard = np.zeros(L, dtype=bool)
    neutral_spans: list[tuple[int, int]] = []
    span_records: list[dict[str, Any]] = []
    last_reliable_end = 0.0

    if use_asr and any(s is not None for s in reliable) and duration_s > 0.0:
        last_reliable_end = max(s.end_s for s in reliable if s is not None)
        # First pass: mark all reliable spoken spans as 1 (unflagged).
        for span in reliable:
            if span is not None:
                f0, f1 = project_span_to_frames(
                    span.start_s, span.end_s, duration_s=duration_s, valid_frames=L, inside_only=False
                )
                if f0 < f1:
                    q[f0:f1] = 1

        # Second pass: apply edit errors (substitutions, insertions, deletions).
        spoken_cursor = 0
        for op, group_iter in groupby(parsed_edits, key=lambda e: e.operation):
            group = list(group_iter)
            if op == "delete":
                left = reliable[spoken_cursor - 1] if spoken_cursor > 0 else None
                right = reliable[spoken_cursor] if spoken_cursor < len(reliable) else None
                span = deletion_boundary_span(left, right)
                if span is not None:
                    f0, f1 = project_span_to_frames(
                        span.start_s, span.end_s, duration_s=duration_s, valid_frames=L, inside_only=False
                    )
                    if f0 < f1:
                        q[f0:f1] = 0
                        error_hard[f0:f1] = True
                        span_records.append({
                            "op": "delete", "start_s": span.start_s, "end_s": span.end_s,
                            "frames": [f0, f1], "confidence": span.confidence,
                        })
                continue

            if op == "substitute":
                # Check equal-length exact phonetic match neutralization (LoCA Appendix B).
                phonetic_neutral = False
                if reference_phonemes is not None and hypothesis_phonemes is not None:
                    ref_ph = [
                        reference_phonemes[e.reference_index]
                        for e in group
                        if e.reference_index is not None and e.reference_index < len(reference_phonemes)
                    ]
                    hyp_ph = [
                        hypothesis_phonemes[e.hypothesis_index]
                        for e in group
                        if e.hypothesis_index is not None and e.hypothesis_index < len(hypothesis_phonemes)
                    ]
                    if len(ref_ph) == len(group) == len(hyp_ph) and all(ref_ph) and ref_ph == hyp_ph:
                        phonetic_neutral = True

                for e in group:
                    assert e.hypothesis_index is not None
                    spoken_cursor = e.hypothesis_index + 1
                    span = reliable[e.hypothesis_index] if e.hypothesis_index < len(reliable) else None
                    if span is not None:
                        f0, f1 = project_span_to_frames(
                            span.start_s, span.end_s, duration_s=duration_s, valid_frames=L, inside_only=False
                        )
                        if f0 < f1:
                            if phonetic_neutral:
                                neutral_spans.append((f0, f1))
                                span_records.append({
                                    "op": "substitute_phonetic_neutral", "start_s": span.start_s,
                                    "end_s": span.end_s, "frames": [f0, f1], "confidence": span.confidence,
                                })
                            else:
                                q[f0:f1] = 0
                                error_hard[f0:f1] = True
                                span_records.append({
                                    "op": "substitute", "start_s": span.start_s, "end_s": span.end_s,
                                    "frames": [f0, f1], "confidence": span.confidence,
                                })
                continue

            for e in group:
                assert e.hypothesis_index is not None
                spoken_cursor = e.hypothesis_index + 1
                span = reliable[e.hypothesis_index] if e.hypothesis_index < len(reliable) else None
                if op == "insert" and span is not None:
                    f0, f1 = project_span_to_frames(
                        span.start_s, span.end_s, duration_s=duration_s, valid_frames=L, inside_only=False
                    )
                    if f0 < f1:
                        q[f0:f1] = 0
                        error_hard[f0:f1] = True
                        span_records.append({
                            "op": "insert", "start_s": span.start_s, "end_s": span.end_s,
                            "frames": [f0, f1], "confidence": span.confidence,
                        })

        # Apply phonetic neutralization without clearing hard insertion/deletion/substitution errors.
        for f0, f1 in neutral_spans:
            region_mask = ~error_hard[f0:f1]
            q[f0:f1][region_mask] = -1

        # Strictly enforce: frames beyond final reliable timestamp remain unknown (-1).
        _, tail_start = project_span_to_frames(
            0.0, last_reliable_end, duration_s=duration_s, valid_frames=L, inside_only=False
        )
        if tail_start < L:
            q[tail_start:] = -1

    # Final pass: energy-confirmed anomalous silence overrides ASR labels (including phonetic-neutral).
    for s, e in anomalous_silence:
        f0, f1 = project_span_to_frames(
            s, e, duration_s=duration_s, valid_frames=L, inside_only=True
        )
        if f0 < f1:
            q[f0:f1] = 0
            span_records.append({
                "op": "anomalous_silence", "start_s": float(s), "end_s": float(e),
                "frames": [f0, f1], "confidence": 1.0,
            })

    n_patches = ceil(L / P)
    padded = np.full(n_patches * P, -1, dtype=np.int64)
    padded[:L] = q
    patch_labels = torch.from_numpy(padded.reshape(n_patches, P))

    return {
        "frame_labels": q.tolist(),
        "patch_labels": patch_labels,
        "valid_frames": L,
        "patch_count": n_patches,
        "last_reliable_end_s": float(last_reliable_end),
        "known_ratio": float((q >= 0).mean()),
        "error_ratio": float((q == 0).mean()),
        "unflagged_ratio": float((q == 1).mean()),
        "unknown_ratio": float((q == -1).mean()),
        "spans": span_records,
    }
