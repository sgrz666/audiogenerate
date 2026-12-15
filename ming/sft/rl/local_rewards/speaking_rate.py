"""Priority-2 local speaking-rate reward extractor over multi-syllable aligned windows.

Design rules:
- Uses contiguous multi-syllable / phrase windows (default 4 chars, hop 2, min 3 chars)
  rather than noisy single-character rate.
- Strictly relies on high-confidence matched character alignments; alignment failures,
  deletions, insertions, and repetition spans are EXCLUDED (valid_mask=False) and handed
  to the `content` module so speaking-rate rewards cannot be gamed by omissions or loops.
- Measures active speaking duration (excluding internal pauses > max_intra_gap_s),
  target reference duration from the HSK CPM band, local deviation, and rush/elongation.
- Fuses overlapping phrase windows onto Ming AudioVAE latent frames via smooth overlap-add.
"""

from __future__ import annotations

from math import exp
from typing import Any

import numpy as np
import torch

from sft.rl.local_rewards.base import (
    LocalEvent,
    LocalRewardResult,
    overlap_add_windows_to_frames,
    time_to_frame_range,
)
from sft.rl.rewards import Edit, find_repetition_spans


class SpeakingRateLocalRewardExtractor:
    """Produces `LocalRewardResult(dimension='speaking_rate')` aligned to AudioVAE frames."""

    def __init__(
        self,
        *,
        window_chars: int = 4,
        hop_chars: int = 2,
        min_window_chars: int = 3,
        timing_confidence: float = 0.35,
        max_intra_gap_s: float = 0.30,
        default_target_cpm: float = 225.0,
    ):
        self.window_chars = max(2, int(window_chars))
        self.hop_chars = max(1, int(hop_chars))
        self.min_window_chars = max(2, int(min_window_chars))
        self.timing_confidence = float(timing_confidence)
        self.max_intra_gap_s = float(max_intra_gap_s)
        self.default_target_cpm = float(default_target_cpm)

    def extract(
        self,
        score_dict: dict[str, Any],
        *,
        valid_frames: int,
    ) -> LocalRewardResult:
        L = int(valid_frames)
        duration_s = float(score_dict.get("duration_s", 0.0))
        if L <= 0 or duration_s <= 0.0:
            return LocalRewardResult(
                dimension="speaking_rate",
                quality=torch.zeros(max(1, L), dtype=torch.float32)[:L],
                valid_mask=torch.zeros(max(1, L), dtype=torch.bool)[:L],
                confidence=torch.zeros(max(1, L), dtype=torch.float32)[:L],
                events=[],
                diagnostics={"valid_windows": 0, "excluded_error_chars": 0},
            )

        raw_edits = score_dict.get("edits") or []
        edits = [
            e if isinstance(e, Edit) else Edit(e["operation"], e.get("reference_index"), e.get("hypothesis_index"))
            for e in raw_edits
        ]
        timings = score_dict.get("character_timestamps") or []
        hyp_norm = str(score_dict.get("normalized_transcript") or "")

        # Identify hypothesis indices belonging to repetitions so they are strictly excluded.
        rep_indices: set[int] = set()
        for cs, ce in find_repetition_spans(hyp_norm, edits):
            rep_indices.update(range(cs, ce))

        # Split edit sequence into contiguous runs of cleanly matched, reliably timed characters.
        # Any deletion, insertion, substitution, repetition, or low-confidence span breaks the run!
        runs: list[list[dict[str, float]]] = []
        current_run: list[dict[str, float]] = []
        excluded_chars = 0

        for e in edits:
            if e.operation != "match" or e.hypothesis_index is None:
                excluded_chars += 1
                if current_run:
                    runs.append(current_run)
                    current_run = []
                continue
            hi = int(e.hypothesis_index)
            if hi in rep_indices or hi >= len(timings):
                excluded_chars += 1
                if current_run:
                    runs.append(current_run)
                    current_run = []
                continue
            sp = timings[hi]
            if not isinstance(sp, dict):
                if sp is None:
                    excluded_chars += 1
                    if current_run:
                        runs.append(current_run)
                        current_run = []
                    continue
                sp = {"start_s": sp.start_s, "end_s": sp.end_s, "confidence": sp.confidence}
            s, en, c = float(sp["start_s"]), float(sp["end_s"]), float(sp.get("confidence", 0.0))
            if not (0.0 <= s < en and c >= self.timing_confidence):
                excluded_chars += 1
                if current_run:
                    runs.append(current_run)
                    current_run = []
                continue
            # Break run if there is a real pause gap between adjacent matched chars
            if current_run and (s - current_run[-1]["end_s"]) > self.max_intra_gap_s:
                runs.append(current_run)
                current_run = []
            current_run.append({"start_s": s, "end_s": en, "confidence": c})
        if current_run:
            runs.append(current_run)

        band = score_dict.get("target_cpm_band")
        tgt_cpm = float(score_dict.get("target_cpm") or self.default_target_cpm)
        if band and len(band) in (2,3):
            cpm_min, cpm_max = float(band[0]), float(band[-1])
        else:
            cpm_min, cpm_max = tgt_cpm * 0.82, tgt_cpm * 1.18

        windows: list[tuple[float, float, float, float]] = []
        events: list[LocalEvent] = []
        win_cpms: list[float] = []

        for run in runs:
            n = len(run)
            if n < self.min_window_chars:
                continue
            wsize = min(self.window_chars, n)
            starts = list(range(0, n - wsize + 1, self.hop_chars))
            if starts[-1] != n - wsize:
                starts.append(n - wsize)
            for idx in starts:
                chunk = run[idx:idx + wsize]
                w_start = chunk[0]["start_s"]
                w_end = chunk[-1]["end_s"]
                # Active speaking duration = sum of character durations + small normal transitions
                active_dur = sum(max(1e-3, ch["end_s"] - ch["start_s"]) for ch in chunk)
                if active_dur <= 0.06:
                    continue
                local_cpm = float(wsize * 60.0 / active_dur)
                if score_dict.get("rate_centers"):
                    elapsed = (w_end+chunk[-1]["start_s"]-w_start-chunk[0]["end_s"])*.5
                    if elapsed <= .06 or wsize<2:
                        continue
                    local_cpm = 60.*(wsize-1)/elapsed
                target_dur = float(wsize * 60.0 / tgt_cpm)
                win_cpms.append(local_cpm)

                if cpm_min <= local_cpm <= cpm_max:
                    rel = abs(np.log(local_cpm / tgt_cpm))
                    qual = float(0.85 + 0.15 * exp(-0.5 * (rel / 0.14) ** 2))
                    state = "normal"
                else:
                    edge = cpm_min if local_cpm < cpm_min else cpm_max
                    rel_out = abs(np.log(local_cpm / edge))
                    qual = float(0.85 * exp(-0.5 * (rel_out / 0.24) ** 2))
                    state = "too_slow" if local_cpm < cpm_min else "too_fast"

                mean_conf = float(np.mean([ch["confidence"] for ch in chunk]))
                # Higher confidence with more syllables in window
                size_factor = min(1.0, wsize / float(self.window_chars))
                conf = float(np.clip(mean_conf * (0.75 + 0.25 * size_factor), 0.0, 0.95))
                windows.append((w_start, w_end, qual, conf))

                if state != "normal":
                    f0, f1 = time_to_frame_range(w_start, w_end, duration_s=duration_s, valid_frames=L)
                    events.append(LocalEvent(
                        dimension="speaking_rate",
                        event_type=state,
                        start_s=w_start,
                        end_s=w_end,
                        frame_start=f0,
                        frame_end=f1,
                        severity=float(np.clip(1.0 - qual, 0.0, 1.0)),
                        confidence=conf,
                        metadata={
                            "local_cpm": round(local_cpm, 2),
                            "target_cpm_band": [round(cpm_min, 1), round(cpm_max, 1)],
                            "active_duration_s": round(active_dur, 4),
                            "target_duration_s": round(target_dur, 4),
                            "chars": wsize,
                        },
                    ))

        quality, valid_mask, confidence = overlap_add_windows_to_frames(
            windows, duration_s=duration_s, valid_frames=L, use_triangular_taper=True
        )
        return LocalRewardResult(
            dimension="speaking_rate",
            quality=quality,
            valid_mask=valid_mask,
            confidence=confidence,
            events=events,
            diagnostics={
                "valid_windows": len(windows),
                "excluded_error_chars": excluded_chars,
                "mean_local_cpm": float(np.mean(win_cpms)) if win_cpms else None,
                "std_local_cpm": float(np.std(win_cpms)) if len(win_cpms) >= 2 else 0.0,
                "coverage": float(valid_mask.float().mean().item()) if L else 0.0,
            },
        )
