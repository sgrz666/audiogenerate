"""Priority-3 local speaker consistency reward via sliding-window ERes2Net overlap-add.

Design rules:
- Uses ERes2Net-base (same training speaker model, never CAM++).
- Sliding window length default 2.4s (configurable in [2.0, 3.0]s), hop 0.5s.
- Each window MUST contain enough active speech (`min_active_s`, default 1.2s) verified by
  VAD/energy regions; short fragments, pure silence, or unreliable embeddings are marked
  unknown (`valid_mask=False`), NEVER treated as single-phoneme speaker evidence.
- Window scores are mapped onto Ming AudioVAE latent frames via smooth weighted overlap-add.
- Exposes `measure_window_stability` to calibrate window lengths on real audio.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch

from sft.rl.local_rewards.base import (
    LocalEvent,
    LocalRewardResult,
    overlap_add_windows_to_frames,
    time_to_frame_range,
)
from sft.rl.rewards import SAMPLE_RATE, SpeakerVerifier


def _overlap_duration(a_s: float, a_e: float, regions: Sequence[tuple[float, float]]) -> float:
    total = 0.0
    for rs, re in regions:
        s = max(a_s, float(rs))
        e = min(a_e, float(re))
        if e > s:
            total += e - s
    return total


def measure_window_stability(
    samples_16k: np.ndarray,
    reference_wav: str | Path,
    speaker_verifier: SpeakerVerifier,
    speech_regions: Sequence[tuple[float, float]],
    *,
    candidate_windows_s: Sequence[float] = (2.0, 2.4, 3.0),
    hop_s: float = 0.5,
    min_active_ratio: float = 0.50,
) -> dict[str, dict[str, float | int | None]]:
    """Measure sliding-window ERes2Net score stability across candidate window lengths."""
    duration = len(samples_16k) / SAMPLE_RATE
    report: dict[str, dict[str, float | int | None]] = {}
    for win_s in candidate_windows_s:
        sims: list[float] = []
        min_act = float(win_s) * min_active_ratio
        st = 0.0
        while st + win_s <= duration + 1e-6:
            en = min(duration, st + win_s)
            if _overlap_duration(st, en, speech_regions) >= min_act:
                i0, i1 = int(st * SAMPLE_RATE), int(en * SAMPLE_RATE)
                val = speaker_verifier.cosine(samples_16k[i0:i1], reference_wav)
                if val is not None:
                    sims.append(float(val))
            st += hop_s
        report[f"{win_s:.1f}s"] = {
            "windows": len(sims),
            "mean_sim": float(np.mean(sims)) if sims else None,
            "std_sim": float(np.std(sims)) if len(sims) >= 2 else None,
            "min_sim": float(np.min(sims)) if sims else None,
        }
    return report


class SpeakerLocalRewardExtractor:
    """Sliding-window ERes2Net local speaker reward mapped to AudioVAE latent frames."""

    def __init__(
        self,
        speaker_verifier: SpeakerVerifier | None = None,
        *,
        window_s: float = 2.4,
        hop_s: float = 0.5,
        min_active_s: float = 1.2,
        drift_drop_threshold: float = 0.08,
        embed_fn: Callable[[np.ndarray, str | Path], float | None] | None = None,
    ):
        if window_s <= 0.0 or hop_s <= 0.0:
            raise ValueError("window_s and hop_s must be positive")
        self.speaker_verifier = speaker_verifier
        self.embed_fn = embed_fn
        self.window_s = float(window_s)
        self.hop_s = float(hop_s)
        self.min_active_s = float(min_active_s)
        self.drift_drop_threshold = float(drift_drop_threshold)

    def _cosine(self, seg_16k: np.ndarray, reference_wav: str | Path) -> float | None:
        if self.embed_fn is not None:
            return self.embed_fn(seg_16k, reference_wav)
        if self.speaker_verifier is None:
            return None
        return self.speaker_verifier.cosine(seg_16k, reference_wav)

    def extract(
        self,
        samples_16k: np.ndarray | None,
        reference_wav: str | Path,
        score_dict: dict[str, Any],
        *,
        valid_frames: int,
    ) -> LocalRewardResult:
        L = int(valid_frames)
        duration_s = float(score_dict.get("duration_s", 0.0))
        if samples_16k is None or L <= 0 or duration_s <= 0.0:
            return LocalRewardResult(
                dimension="speaker",
                quality=torch.zeros(max(1, L), dtype=torch.float32)[:L],
                valid_mask=torch.zeros(max(1, L), dtype=torch.bool)[:L],
                confidence=torch.zeros(max(1, L), dtype=torch.float32)[:L],
                events=[],
                diagnostics={"valid_windows": 0, "reason": "no_audio"},
            )

        speech_regions = score_dict.get("speech_regions_s") or score_dict.get("energy_regions_s") or []
        if duration_s < self.window_s:
            # Utterance shorter than one window: cannot distinguish local speaker drift -> stay unknown.
            return LocalRewardResult(
                dimension="speaker",
                quality=torch.zeros(L, dtype=torch.float32),
                valid_mask=torch.zeros(L, dtype=torch.bool),
                confidence=torch.zeros(L, dtype=torch.float32),
                events=[],
                diagnostics={
                    "valid_windows": 0,
                    "reason": "utterance_shorter_than_window",
                    "duration_s": duration_s,
                    "window_s": self.window_s,
                },
            )

        starts: list[float] = []
        st = 0.0
        while st + self.window_s <= duration_s + 1e-6:
            starts.append(st)
            st += self.hop_s
        # Include tail-aligned final window if uncovered tail >= 0.25s
        last_start = max(0.0, duration_s - self.window_s)
        if starts and (last_start - starts[-1]) >= 0.25:
            starts.append(last_start)

        windows: list[tuple[float, float, float, float]] = []
        raw_sims: list[tuple[float, float, float, float]] = []
        skipped_low_active = 0

        for w_s in starts:
            w_e = min(duration_s, w_s + self.window_s)
            active_s = _overlap_duration(w_s, w_e, speech_regions)
            if active_s < self.min_active_s:
                skipped_low_active += 1
                continue
            i0 = int(round(w_s * SAMPLE_RATE))
            i1 = min(len(samples_16k), int(round(w_e * SAMPLE_RATE)))
            if i1 - i0 < int(self.min_active_s * SAMPLE_RATE):
                skipped_low_active += 1
                continue
            sim = self._cosine(samples_16k[i0:i1], reference_wav)
            if sim is None or not np.isfinite(sim):
                continue
            sim_clamped = float(np.clip(sim, 0.0, 1.0))
            active_ratio = float(np.clip(active_s / max(w_e - w_s, 1e-6), 0.0, 1.0))
            # Confidence scales gently with active speech fraction, capped below 0.85 because
            # 2-3s windows provide coarse-grained (not phoneme-level) speaker localization.
            conf = float(np.clip(0.35 + 0.50 * active_ratio, 0.0, 0.85))
            windows.append((w_s, w_e, sim_clamped, conf))
            raw_sims.append((w_s, w_e, sim_clamped, conf))

        quality, valid_mask, confidence = overlap_add_windows_to_frames(
            windows, duration_s=duration_s, valid_frames=L, use_triangular_taper=True
        )

        # Mask out pure silence frames even inside overlapping windows so speaker credit focuses on voiced frames
        if speech_regions and valid_mask.any():
            speech_mask = torch.zeros(L, dtype=torch.bool)
            for rs, re in speech_regions:
                f0, f1 = time_to_frame_range(float(rs), float(re), duration_s=duration_s, valid_frames=L)
                if f0 < f1:
                    speech_mask[f0:f1] = True
            valid_mask = valid_mask & speech_mask
            quality = torch.where(valid_mask, quality, torch.zeros_like(quality))
            confidence = torch.where(valid_mask, confidence, torch.zeros_like(confidence))

        events: list[LocalEvent] = []
        if len(raw_sims) >= 2:
            sim_arr = [x[2] for x in raw_sims]
            ref_anchor = float(np.percentile(sim_arr, 75))
            if score_dict.get("speaker_calibrated") is not None:
                ref_anchor = max(ref_anchor, float(score_dict["speaker_calibrated"]))
            for w_s, w_e, sim_v, conf in raw_sims:
                drop = ref_anchor - sim_v
                if drop >= self.drift_drop_threshold:
                    f0, f1 = time_to_frame_range(w_s, w_e, duration_s=duration_s, valid_frames=L)
                    events.append(LocalEvent(
                        dimension="speaker",
                        event_type="speaker_drift",
                        start_s=w_s,
                        end_s=w_e,
                        frame_start=f0,
                        frame_end=f1,
                        severity=float(np.clip(drop / 0.25, 0.0, 1.0)),
                        confidence=conf,
                        metadata={"window_sim": round(sim_v, 4), "utterance_anchor_sim": round(ref_anchor, 4)},
                    ))

        sim_vals = [x[2] for x in raw_sims]
        return LocalRewardResult(
            dimension="speaker",
            quality=quality,
            valid_mask=valid_mask,
            confidence=confidence,
            events=events,
            diagnostics={
                "valid_windows": len(raw_sims),
                "skipped_low_active_windows": skipped_low_active,
                "window_s": self.window_s,
                "hop_s": self.hop_s,
                "mean_window_sim": float(np.mean(sim_vals)) if sim_vals else None,
                "std_window_sim": float(np.std(sim_vals)) if len(sim_vals) >= 2 else 0.0,
                "min_window_sim": float(np.min(sim_vals)) if sim_vals else None,
                "coverage": float(valid_mask.float().mean().item()) if L else 0.0,
            },
        )
