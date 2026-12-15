"""Dynamic reward weighting scheduler (V1 static/JoyAI/HSK + V2 quality_first/reliability_dynamic).

Distinction between paper-disclosed facts and project-specific design:
- `static`: fixed reward weights from config.
- `quality_first` (PROJECT_SPECIFIC V2): fixed quality-first weight preset
  (cer=0.05, speaker=0.35, prosody=0.25, naturalness=0.20, speaking_rate=0.15;
   overridable by config `reward` block; initial experimental config, not final optimum).
- `joyai_paper`: follows JoyAI-Voice 2.0 (arXiv:2610.08834, Section 3.2 Eq. 4):
  disclosed ratio lambda_asr : lambda_ss = 5 : 1 -> 1 : 5 (switch_step & normalization PROJECT_SPECIFIC).
- `hsk_curriculum` (PROJECT_SPECIFIC V1): 3-stage Mandarin HSK curriculum.
- `reliability_dynamic` (PROJECT_SPECIFIC V2, for V8 ablation): modulates nominal weights
  using observed online reward reliability (valid_ratio & recent nonzero-variance signal rate),
  bounded by `min_weight_ratio` so no dimension silently collapses.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Mapping


QUALITY_FIRST_DEFAULT_WEIGHTS: dict[str, float] = {
    "cer": 0.05,
    "speaker": 0.35,
    "prosody": 0.25,
    "naturalness": 0.20,
    "speaking_rate": 0.15,
}


@dataclass(frozen=True)
class ScheduleDecision:
    step: int
    scheduler: str
    stage: str
    weights: dict[str, float]
    provenance: str
    nominal_weights: dict[str, float] | None = None


def _normalize(weights: Mapping[str, float]) -> dict[str, float]:
    clean = {k: float(v) for k, v in weights.items() if float(v) > 0.0}
    total = sum(clean.values())
    if total <= 0:
        raise ValueError("Reward weights must have positive sum")
    return {k: v / total for k, v in clean.items()}


class RewardScheduler:
    """Computes step-dependent reward weights and logs provenance/stage metadata."""

    VALID_MODES = {"static", "quality_first", "joyai_paper", "hsk_curriculum", "reliability_dynamic"}

    def __init__(
        self,
        mode: str = "static",
        base_weights: Mapping[str, float] | None = None,
        *,
        total_steps: int | None = None,
        joyai_switch_step: int = 200,
        joyai_normalize: bool = True,
        hsk_stage_steps: tuple[int, int] | None = None,
        reliability_window: int = 8,
        min_weight_ratio: float = 0.25,
    ):
        if mode not in self.VALID_MODES:
            raise ValueError(f"Unsupported reward_scheduler: {mode!r}")
        self.mode = mode
        if base_weights is not None:
            self.base_weights = {k: float(v) for k, v in base_weights.items()}
        elif mode in {"quality_first", "reliability_dynamic"}:
            self.base_weights = dict(QUALITY_FIRST_DEFAULT_WEIGHTS)
        else:
            self.base_weights = {"cer": 0.7, "speaker": 0.3}
        self.total_steps = total_steps
        self.joyai_switch_step = int(joyai_switch_step)
        self.joyai_normalize = bool(joyai_normalize)
        self.reliability_window = max(1, int(reliability_window))
        self.min_weight_ratio = float(min_weight_ratio)
        self._history: dict[str, deque[float]] = {}

        if hsk_stage_steps is not None:
            self.hsk_stage1_end, self.hsk_stage2_end = int(hsk_stage_steps[0]), int(hsk_stage_steps[1])
        elif total_steps is not None and total_steps >= 3:
            self.hsk_stage1_end = max(1, total_steps // 3)
            self.hsk_stage2_end = max(self.hsk_stage1_end + 1, (2 * total_steps) // 3)
        else:
            self.hsk_stage1_end, self.hsk_stage2_end = 10, 20

    def observe_step(
        self,
        valid_ratios: Mapping[str, float],
        has_signal: Mapping[str, bool],
    ) -> None:
        """Record online reward validity & signal presence for `reliability_dynamic` scheduling."""
        for k, v in valid_ratios.items():
            q = self._history.setdefault(k, deque(maxlen=self.reliability_window))
            sig = 1.0 if has_signal.get(k, False) else 0.25
            q.append(max(0.0, min(1.0, float(v))) * sig)

    def get_weights(self, step: int) -> ScheduleDecision:
        """Return active reward weights for 1-based training `step`."""
        if self.mode == "static":
            active = {k: float(v) for k, v in self.base_weights.items() if float(v) > 0.0}
            return ScheduleDecision(
                step=step,
                scheduler="static",
                stage="static",
                weights=active,
                nominal_weights=dict(active),
                provenance="REUSED/CONFIG",
            )

        if self.mode == "quality_first":
            active = {k: float(v) for k, v in self.base_weights.items() if float(v) > 0.0}
            if not active:
                active = dict(QUALITY_FIRST_DEFAULT_WEIGHTS)
            return ScheduleDecision(
                step=step,
                scheduler="quality_first",
                stage="quality_first_static",
                weights=active,
                nominal_weights=dict(active),
                provenance="PROJECT_SPECIFIC(V2 quality_first initial weights)",
            )

        if self.mode == "reliability_dynamic":
            nominal = {k: float(v) for k, v in self.base_weights.items() if float(v) > 0.0}
            if not nominal:
                nominal = dict(QUALITY_FIRST_DEFAULT_WEIGHTS)
            adjusted: dict[str, float] = {}
            for k, w in nominal.items():
                hist = self._history.get(k)
                if not hist:
                    factor = 1.0
                else:
                    mean_rel = sum(hist) / len(hist)
                    factor = self.min_weight_ratio + (1.0 - self.min_weight_ratio) * mean_rel
                adjusted[k] = w * factor
            weights = _normalize(adjusted)
            return ScheduleDecision(
                step=step,
                scheduler="reliability_dynamic",
                stage="reliability_adaptive_v2",
                weights=weights,
                nominal_weights=dict(nominal),
                provenance="PROJECT_SPECIFIC(V2 reliability-weighted dynamic reward scheduler)",
            )

        if self.mode == "joyai_paper":
            if step <= self.joyai_switch_step:
                raw = {"cer": 5.0, "speaker": 1.0}
                stage = "joyai_early_5to1"
            else:
                raw = {"cer": 1.0, "speaker": 5.0}
                stage = "joyai_late_1to5"
            weights = _normalize(raw) if self.joyai_normalize else raw
            return ScheduleDecision(
                step=step,
                scheduler="joyai_paper",
                stage=stage,
                weights=weights,
                nominal_weights=dict(weights),
                provenance="ADAPTED_FROM_JOYAI_PAPER(ratio=5:1->1:5; switch_step & normalization=PROJECT_SPECIFIC)",
            )

        # PROJECT_SPECIFIC: HSK 3-stage exam curriculum.
        has_mos = self.base_weights.get("naturalness", 0.0) > 0.0
        if step <= self.hsk_stage1_end:
            raw = {"cer": 0.70, "number": 0.20, "speaker": 0.10}
            stage = "hsk_stage1_content"
        elif step <= self.hsk_stage2_end:
            raw = {"cer": 0.35, "speaker": 0.45, "naturalness": 0.20} if has_mos else {"cer": 0.40, "speaker": 0.60}
            stage = "hsk_stage2_speaker_naturalness"
        else:
            raw = {
                "cer": 0.35,
                "number": 0.10,
                "speaker": 0.20,
                "speaking_rate": 0.15,
                "prosody": 0.15,
                "naturalness": 0.05 if has_mos else 0.0,
            }
            stage = "hsk_stage3_exam_specialization"
        norm = _normalize(raw)
        return ScheduleDecision(
            step=step,
            scheduler="hsk_curriculum",
            stage=stage,
            weights=norm,
            nominal_weights=dict(norm),
            provenance="PROJECT_SPECIFIC(3-stage HSK exam curriculum)",
        )
