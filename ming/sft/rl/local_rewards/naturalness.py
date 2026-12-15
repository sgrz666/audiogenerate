"""Priority-4 local naturalness reward extractor via localized acoustic anomaly detection.

Strict anti-fabrication rule:
- Utterance-level `Distill-MOS` is NEVER broadcast to frames as a fake local naturalness signal.
  Distill-MOS remains strictly global-only until a windowed quality model is independently
  validated for window stability and human listening correlation.
- Local naturalness maps ONLY reliably localizable acoustic defects onto Ming AudioVAE frames:
  1. Clipping & impulse pops (`clipping`)
  2. Unexpected silence (`unexpected_silence`)
  3. Abnormal repetition (`repetition`)
  4. Intra-speech volume discontinuities (`volume_jump`)
  5. Abnormal syllable elongation (`syllable_elongation`)
  6. Tone- and context-aware prosodic/F0 glitches (`pitch_glitch`)
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from sft.rl.local_rewards.base import LocalEvent, LocalRewardResult, time_to_frame_range
from sft.rl.rewards import Edit, detect_acoustic_defects


class NaturalnessLocalRewardExtractor:
    """Produces `LocalRewardResult(dimension='naturalness')` from localized acoustic defects."""

    def __init__(
        self,
        *,
        clean_confidence: float = 0.70,
        timing_confidence: float = 0.35,
    ):
        self.clean_confidence = float(clean_confidence)
        self.timing_confidence = float(timing_confidence)

    def extract(
        self,
        score_dict: dict[str, Any],
        *,
        valid_frames: int,
        samples_16k: np.ndarray | None = None,
    ) -> LocalRewardResult:
        L = int(valid_frames)
        duration_s = float(score_dict.get("duration_s", 0.0))
        if L <= 0 or duration_s <= 0.0:
            return LocalRewardResult(
                dimension="naturalness",
                quality=torch.zeros(max(1, L), dtype=torch.float32)[:L],
                valid_mask=torch.zeros(max(1, L), dtype=torch.bool)[:L],
                confidence=torch.zeros(max(1, L), dtype=torch.float32)[:L],
                events=[],
                diagnostics={"defect_count": 0, "uses_broadcast_mos": False},
            )

        speech_regions = score_dict.get("speech_regions_s") or score_dict.get("energy_regions_s") or []
        raw_defects = score_dict.get("acoustic_defects")
        if raw_defects is None and samples_16k is not None:
            raw_edits = score_dict.get("edits") or []
            edits = [
                e if isinstance(e, Edit) else Edit(e["operation"], e.get("reference_index"), e.get("hypothesis_index"))
                for e in raw_edits
            ]
            raw_defects = detect_acoustic_defects(
                samples_16k,
                speech_regions,
                edits,
                score_dict.get("character_timestamps") or [],
                score_dict.get("anomalous_silence") or [],
                timing_confidence=self.timing_confidence,
                hyp_norm=str(score_dict.get("normalized_transcript") or ""),
            )["events"]
        raw_defects = list(raw_defects or [])

        quality = np.zeros(L, dtype=np.float32)
        valid = np.zeros(L, dtype=bool)
        confidence = np.zeros(L, dtype=np.float32)

        # Mark active speech frames as clean baseline (1.0) so localized defects stand out cleanly.
        # Non-speech regions without confirmed defects remain unknown (valid_mask=False).
        for rs, re in speech_regions:
            f0, f1 = time_to_frame_range(float(rs), float(re), duration_s=duration_s, valid_frames=L)
            if f0 < f1:
                valid[f0:f1] = True
                quality[f0:f1] = 1.0
                confidence[f0:f1] = self.clean_confidence

        events: list[LocalEvent] = []
        for ev in raw_defects:
            ev_type = str(ev.get("type", "acoustic_defect"))
            s = float(ev["start_s"])
            e = float(ev["end_s"])
            sev = float(np.clip(ev.get("severity", 0.7), 0.0, 1.0))
            conf = float(np.clip(ev.get("confidence", 0.8), 0.0, 1.0))
            inside = ev_type == "unexpected_silence"
            f0, f1 = time_to_frame_range(s, e, duration_s=duration_s, valid_frames=L, inside_only=inside)
            if f0 < f1:
                ev_qual = float(np.clip(1.0 - 0.90 * sev, 0.0, 1.0))
                valid[f0:f1] = True
                # Keep minimum (worst defect) quality on overlapping anomaly frames
                quality[f0:f1] = np.where(quality[f0:f1] > 0, np.minimum(quality[f0:f1], ev_qual), ev_qual)
                confidence[f0:f1] = np.maximum(confidence[f0:f1], conf)
                meta = {k: v for k, v in ev.items() if k not in {"type", "start_s", "end_s", "severity", "confidence"}}
                events.append(LocalEvent(
                    dimension="naturalness",
                    event_type=ev_type,
                    start_s=s,
                    end_s=e,
                    frame_start=f0,
                    frame_end=f1,
                    severity=sev,
                    confidence=conf,
                    metadata=meta,
                ))

        return LocalRewardResult(
            dimension="naturalness",
            quality=torch.from_numpy(quality),
            valid_mask=torch.from_numpy(valid),
            confidence=torch.from_numpy(confidence),
            events=events,
            diagnostics={
                "defect_count": len(events),
                "defect_types": sorted({ev.event_type for ev in events}),
                "uses_broadcast_mos": False,
                "coverage": float(valid.mean()) if L else 0.0,
            },
        )
