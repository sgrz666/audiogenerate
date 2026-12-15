"""Priority-1 local pause/prosody reward extractor aligned to Ming AudioVAE latent frames.

Combines punctuation/semantic/exam pause targets, SenseVoice CTC timestamps, and Silero VAD
silence intervals to locate and score:
- `pause_too_long`: actual silence frames exceeding target `max_s`
- `pause_too_short`: actual silence / boundary neighborhood frames below target `min_s`
- `unexpected_pause`: actual silence frames where no pause should occur
- `missing_pause`: expected pause boundary + immediate real neighbor acoustic frames
  (NEVER fabricates non-existent silence latents!)
- `good_pause`: compliant pause gap + neighbor transition frames receive high local quality
- `boundary_truncation`: abnormal head/tail truncation or excessive leading/trailing silence
"""

from __future__ import annotations

from math import exp
from typing import Any

import numpy as np
import torch

from sft.rl.local_rewards.base import LocalEvent, LocalRewardResult, time_to_frame_range


class PauseLocalRewardExtractor:
    """Produces `LocalRewardResult(dimension='pause')` mapped onto real AudioVAE latent frames."""

    def __init__(
        self,
        *,
        boundary_margin_s: float = 0.08,
        good_pause_neighbor_s: float = 0.08,
        unexpected_s: float = 0.24,
        min_confidence: float = 0.35,
    ):
        self.boundary_margin_s = float(boundary_margin_s)
        self.good_pause_neighbor_s = float(good_pause_neighbor_s)
        self.unexpected_s = float(unexpected_s)
        self.min_confidence = float(min_confidence)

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
                dimension="pause",
                quality=torch.zeros(max(1, L), dtype=torch.float32)[:L],
                valid_mask=torch.zeros(max(1, L), dtype=torch.bool)[:L],
                confidence=torch.zeros(max(1, L), dtype=torch.float32)[:L],
                events=[],
                diagnostics={"measured_boundaries": 0, "unexpected_pauses": 0},
            )

        q_sum = np.zeros(L, dtype=np.float64)
        c_sum = np.zeros(L, dtype=np.float64)
        w_sum = np.zeros(L, dtype=np.float64)
        events: list[LocalEvent] = []

        def _mark_span(s: float, e: float, qual: float, conf: float, inside_only: bool = False) -> tuple[int, int]:
            f0, f1 = time_to_frame_range(s, e, duration_s=duration_s, valid_frames=L, inside_only=inside_only)
            if f0 < f1 and conf > 0.0:
                w = float(np.clip(conf, 0.0, 1.0))
                q_sum[f0:f1] += w * float(np.clip(qual, 0.0, 1.0))
                c_sum[f0:f1] += w
                w_sum[f0:f1] += 1.0
            return f0, f1

        # 1. Baseline fluent active speech frames (non-gap interior speech with reliable alignment)
        # Only mark speech frames around reliable timestamps so non-pause fluent transitions
        # provide contrast against pause errors while unmeasured/silent regions stay unknown.
        speech_regions = score_dict.get("speech_regions_s") or []
        timings = score_dict.get("character_timestamps") or []
        reliable_ts = [
            t for t in timings
            if isinstance(t, dict) and float(t.get("confidence", 0.0)) >= self.min_confidence
            and float(t.get("end_s", 0.0)) > float(t.get("start_s", 0.0))
        ]
        if reliable_ts:
            for t in reliable_ts:
                _mark_span(float(t["start_s"]), float(t["end_s"]), 0.90, 0.50 * float(t["confidence"]))

        # 2. Expected pause targets (good / too_long / too_short / missing)
        pause_obs = score_dict.get("pause_observations") or []
        measured_count = 0
        for row in pause_obs:
            status = row.get("status", "unmeasured")
            obs_dur = row.get("duration_s")
            if obs_dur is None or status == "unmeasured":
                continue
            measured_count += 1
            min_s = float(row["min_s"])
            max_s = float(row["max_s"])
            gap = row.get("gap_s")
            boundary_s = row.get("boundary_s")
            conf = max(self.min_confidence, float(row.get("confidence", 0.75)))
            score = float(row.get("score", 0.0))

            if status == "good":
                if gap is not None:
                    s = max(0.0, float(gap[0]) - self.good_pause_neighbor_s)
                    e = min(duration_s, float(gap[1]) + self.good_pause_neighbor_s)
                elif boundary_s is not None:
                    s = max(0.0, float(boundary_s) - self.good_pause_neighbor_s)
                    e = min(duration_s, float(boundary_s) + self.good_pause_neighbor_s)
                else:
                    continue
                f0, f1 = _mark_span(s, e, max(0.85, score), min(0.95, conf + 0.1))
                events.append(LocalEvent(
                    dimension="pause", event_type="good_pause", start_s=s, end_s=e,
                    frame_start=f0, frame_end=f1, severity=0.0, confidence=conf,
                    metadata={"actual_s": float(obs_dur), "target_range_s": [min_s, max_s], "source": row.get("source")},
                ))

            elif status == "too_long" and gap is not None:
                s, e = float(gap[0]), float(gap[1])
                excess = max(0.0, float(obs_dur) - max_s)
                qual = float(exp(-excess / 0.15))
                # Strongly localize actual silence frames of the over-long pause
                f0, f1 = _mark_span(s, e, qual, min(0.98, max(conf, 0.85)))
                events.append(LocalEvent(
                    dimension="pause", event_type="pause_too_long", start_s=s, end_s=e,
                    frame_start=f0, frame_end=f1, severity=min(1.0, excess / 0.6), confidence=min(0.98, max(conf, 0.85)),
                    metadata={"actual_s": float(obs_dur), "target_range_s": [min_s, max_s], "excess_s": excess},
                ))

            elif status == "too_short":
                if gap is not None:
                    s = max(0.0, float(gap[0]) - 0.5 * self.boundary_margin_s)
                    e = min(duration_s, float(gap[1]) + 0.5 * self.boundary_margin_s)
                elif boundary_s is not None:
                    s = max(0.0, float(boundary_s) - self.boundary_margin_s)
                    e = min(duration_s, float(boundary_s) + self.boundary_margin_s)
                else:
                    continue
                deficit = max(0.0, min_s - float(obs_dur))
                qual = float(exp(-deficit / 0.15))
                f0, f1 = _mark_span(s, e, qual, conf)
                events.append(LocalEvent(
                    dimension="pause", event_type="pause_too_short", start_s=s, end_s=e,
                    frame_start=f0, frame_end=f1, severity=min(1.0, deficit / max(min_s, 0.1)), confidence=conf,
                    metadata={"actual_s": float(obs_dur), "target_range_s": [min_s, max_s], "deficit_s": deficit},
                ))

            elif status == "missing" and boundary_s is not None:
                # Locate expected boundary and adjacent REAL acoustic frames — NEVER fabricate latents.
                s = max(0.0, float(boundary_s) - self.boundary_margin_s)
                e = min(duration_s, float(boundary_s) + self.boundary_margin_s)
                qual = float(exp(-min_s / 0.15)) * 0.5
                f0, f1 = _mark_span(s, e, qual, conf)
                events.append(LocalEvent(
                    dimension="pause", event_type="missing_pause", start_s=s, end_s=e,
                    frame_start=f0, frame_end=f1, severity=min(1.0, min_s / 0.25), confidence=conf,
                    metadata={"actual_s": float(obs_dur), "target_range_s": [min_s, max_s], "boundary_s": float(boundary_s)},
                ))

        # 3. Unexpected pauses (silence where none should occur -> actual silence frames)
        unexpected = score_dict.get("unexpected_pause_intervals_s") or []
        for s, e in unexpected:
            dur = float(e) - float(s)
            excess = max(0.0, dur - self.unexpected_s)
            qual = float(exp(-(excess + 0.15) / 0.25)) * 0.4
            f0, f1 = _mark_span(float(s), float(e), qual, 0.92)
            events.append(LocalEvent(
                dimension="pause", event_type="unexpected_pause", start_s=float(s), end_s=float(e),
                frame_start=f0, frame_end=f1, severity=min(1.0, dur / 0.8), confidence=0.92,
                metadata={"actual_s": dur, "threshold_s": self.unexpected_s},
            ))

        # 4. Head/tail abnormal truncation or excessive silence
        flags = set(score_dict.get("severe_flags") or [])
        leading_s = float(score_dict.get("leading_silence_s", 0.0))
        trailing_s = float(score_dict.get("trailing_silence_s", 0.0))
        if "truncated_head" in flags and speech_regions:
            s0 = float(speech_regions[0][0])
            f0, f1 = _mark_span(s0, min(duration_s, s0 + 0.16), 0.15, 0.80)
            events.append(LocalEvent(
                dimension="pause", event_type="truncated_head", start_s=s0, end_s=min(duration_s, s0 + 0.16),
                frame_start=f0, frame_end=f1, severity=0.85, confidence=0.80,
            ))
        if "truncated_tail" in flags and speech_regions:
            e0 = float(speech_regions[-1][1])
            f0, f1 = _mark_span(max(0.0, e0 - 0.16), e0, 0.15, 0.80)
            events.append(LocalEvent(
                dimension="pause", event_type="truncated_tail", start_s=max(0.0, e0 - 0.16), end_s=e0,
                frame_start=f0, frame_end=f1, severity=0.85, confidence=0.80,
            ))
        if trailing_s >= 1.20:
            s_t = max(0.0, duration_s - trailing_s + 0.30)
            f0, f1 = _mark_span(s_t, duration_s, 0.10, 0.90, inside_only=True)
            events.append(LocalEvent(
                dimension="pause", event_type="excess_trailing_silence", start_s=s_t, end_s=duration_s,
                frame_start=f0, frame_end=f1, severity=min(1.0, trailing_s / 2.0), confidence=0.90,
                metadata={"trailing_s": trailing_s},
            ))
        if leading_s >= 1.00:
            e_l = max(0.0, leading_s - 0.25)
            f0, f1 = _mark_span(0.0, e_l, 0.20, 0.85, inside_only=True)
            events.append(LocalEvent(
                dimension="pause", event_type="excess_leading_silence", start_s=0.0, end_s=e_l,
                frame_start=f0, frame_end=f1, severity=min(1.0, leading_s / 1.5), confidence=0.85,
                metadata={"leading_s": leading_s},
            ))

        valid = c_sum > 1e-9
        quality = np.zeros(L, dtype=np.float32)
        confidence = np.zeros(L, dtype=np.float32)
        if valid.any():
            quality[valid] = np.clip(q_sum[valid] / c_sum[valid], 0.0, 1.0).astype(np.float32)
            confidence[valid] = np.clip(c_sum[valid] / np.maximum(w_sum[valid], 1.0), 0.0, 1.0).astype(np.float32)

        return LocalRewardResult(
            dimension="pause",
            quality=torch.from_numpy(quality),
            valid_mask=torch.from_numpy(valid),
            confidence=torch.from_numpy(confidence),
            events=events,
            diagnostics={
                "measured_boundaries": measured_count,
                "unexpected_pauses": len(unexpected),
                "event_count": len(events),
                "coverage": float(valid.mean()) if L else 0.0,
            },
        )
