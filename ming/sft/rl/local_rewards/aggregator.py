"""Multi-dimensional local reward aggregator packing all active dimensions to Ming patches."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from sft.rl.local_rewards.base import LocalEvent, LocalRewardResult
from sft.rl.local_rewards.content import ContentLocalRewardExtractor
from sft.rl.local_rewards.naturalness import NaturalnessLocalRewardExtractor
from sft.rl.local_rewards.pause import PauseLocalRewardExtractor
from sft.rl.local_rewards.speaker import SpeakerLocalRewardExtractor
from sft.rl.local_rewards.speaking_rate import SpeakingRateLocalRewardExtractor
from sft.rl.rewards import SpeakerVerifier, mono_16k


DEFAULT_LOCAL_DIMENSIONS: tuple[str, ...] = (
    "content",
    "speaker",
    "pause",
    "naturalness",
    "speaking_rate",
)


@dataclass
class MultiLocalRewardBundle:
    """Packed multi-dimensional local reward tensors aligned to Ming replay patches `(N, P)`."""

    per_dim: dict[str, LocalRewardResult]
    counts: list[int]
    per_utterance_events: list[list[LocalEvent]] = field(default_factory=list)
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def to(self, device: torch.device | str) -> "MultiLocalRewardBundle":
        moved = {
            k: LocalRewardResult(
                dimension=v.dimension,
                quality=v.quality.to(device=device),
                valid_mask=v.valid_mask.to(device=device),
                confidence=v.confidence.to(device=device),
                events=v.events,
                diagnostics=v.diagnostics,
            )
            for k, v in self.per_dim.items()
        }
        return MultiLocalRewardBundle(
            per_dim=moved,
            counts=list(self.counts),
            per_utterance_events=self.per_utterance_events,
            diagnostics=dict(self.diagnostics),
        )

    def as_credit_inputs(self) -> dict[str, dict[str, torch.Tensor]]:
        return {
            k: {
                "quality": v.quality,
                "valid_mask": v.valid_mask,
                "confidence": v.confidence,
            }
            for k, v in self.per_dim.items()
        }


class MultiLocalRewardEngine:
    """Orchestrates all 5 local reward extractors and packs outputs to Ming AudioVAE patches."""

    def __init__(
        self,
        *,
        speaker_verifier: SpeakerVerifier | None = None,
        local_credit_cfg: Mapping[str, Mapping[str, Any]] | None = None,
        timing_confidence: float = 0.35,
        default_target_cpm: float = 225.0,
        speaker_window_s: float = 2.4,
        speaker_hop_s: float = 0.5,
        speaker_min_active_s: float = 1.2,
    ):
        cfg = dict(local_credit_cfg or {})
        self.enabled_dims = [
            d for d in DEFAULT_LOCAL_DIMENSIONS
            if bool(cfg.get(d, {}).get("enabled", True))
        ]
        self.content = ContentLocalRewardExtractor(timing_confidence=timing_confidence)
        self.pause = PauseLocalRewardExtractor(min_confidence=timing_confidence)
        self.speaking_rate = SpeakingRateLocalRewardExtractor(
            timing_confidence=timing_confidence, default_target_cpm=default_target_cpm
        )
        self.speaker = SpeakerLocalRewardExtractor(
            speaker_verifier=speaker_verifier,
            window_s=speaker_window_s,
            hop_s=speaker_hop_s,
            min_active_s=speaker_min_active_s,
        )
        self.naturalness = NaturalnessLocalRewardExtractor(timing_confidence=timing_confidence)

    def extract_utterance(
        self,
        score_dict: dict[str, Any],
        *,
        valid_frames: int,
        patch_size: int = 1,
        waveform: np.ndarray | None = None,
        sample_rate: int = 44100,
        samples_16k: np.ndarray | None = None,
        reference_wav: str | Path | None = None,
        text: str = "",
        stopped: bool = True,
        dims: Sequence[str] | None = None,
    ) -> dict[str, LocalRewardResult]:
        active_dims = list(dims) if dims is not None else list(self.enabled_dims)
        if samples_16k is None and waveform is not None:
            try:
                samples_16k = mono_16k(waveform, sample_rate)
            except ValueError:
                samples_16k = None

        use_asr = bool(stopped and float(score_dict.get("speech_span_s", 0.0)) > 0.0)
        out: dict[str, LocalRewardResult] = {}

        if "content" in active_dims:
            res = self.content.extract(
                score_dict, valid_frames=valid_frames, use_asr=use_asr, samples_16k=samples_16k, text=text
            )
            out["content"] = res.to_patches(patch_size)
        if "pause" in active_dims:
            res = self.pause.extract(score_dict, valid_frames=valid_frames)
            out["pause"] = res.to_patches(patch_size)
        if "speaking_rate" in active_dims:
            res = self.speaking_rate.extract(score_dict, valid_frames=valid_frames)
            out["speaking_rate"] = res.to_patches(patch_size)
        if "speaker" in active_dims:
            res = self.speaker.extract(
                samples_16k, reference_wav or "", score_dict, valid_frames=valid_frames
            )
            out["speaker"] = res.to_patches(patch_size)
        if "naturalness" in active_dims:
            res = self.naturalness.extract(score_dict, valid_frames=valid_frames, samples_16k=samples_16k)
            out["naturalness"] = res.to_patches(patch_size)

        return out

    def extract_batch(
        self,
        rollouts: Sequence[Any],
        scores: Sequence[dict[str, Any]],
        valid_frames_list: Sequence[int],
        *,
        patch_size: int = 1,
        dims: Sequence[str] | None = None,
    ) -> MultiLocalRewardBundle:
        active_dims = list(dims) if dims is not None else list(self.enabled_dims)
        if not active_dims:
            # A pronunciation-only ablation has no dense extractors.
            counts=[(int(n)+patch_size-1)//patch_size for n in valid_frames_list]
            return MultiLocalRewardBundle(per_dim={},counts=counts,
                diagnostics={"patch_size":patch_size})
        chunks: dict[str, list[LocalRewardResult]] = {d: [] for d in active_dims}
        counts: list[int] = []
        per_utt_events: list[list[LocalEvent]] = []

        for r, sc, vf in zip(rollouts, scores, valid_frames_list):
            utt_res = self.extract_utterance(
                sc,
                valid_frames=int(vf),
                patch_size=patch_size,
                waveform=getattr(r, "waveform", None),
                sample_rate=int(getattr(r, "sample_rate", 44100)),
                reference_wav=getattr(r, "prompt_wav", None) or sc.get("reference_wav"),
                text=str(getattr(r, "text", "")),
                stopped=bool(getattr(r, "stopped", sc.get("stopped", True))),
                dims=active_dims,
            )
            evs: list[LocalEvent] = []
            first_dim = next(iter(utt_res.values()))
            counts.append(int(first_dim.quality.shape[0]))
            for d in active_dims:
                chunks[d].append(utt_res[d])
                evs.extend(utt_res[d].events)
            per_utt_events.append(evs)

        packed: dict[str, LocalRewardResult] = {}
        diag_summary: dict[str, Any] = {}
        for d in active_dims:
            items = chunks[d]
            q = torch.cat([x.quality for x in items], dim=0)
            m = torch.cat([x.valid_mask for x in items], dim=0)
            c = torch.cat([x.confidence for x in items], dim=0)
            all_evs = [ev for x in items for ev in x.events]
            packed[d] = LocalRewardResult(
                dimension=d,
                quality=q,
                valid_mask=m,
                confidence=c,
                events=all_evs,
                diagnostics={
                    "coverage": float(m.float().mean().item()) if m.numel() else 0.0,
                    "mean_confidence": float(c[m].mean().item()) if m.any() else 0.0,
                    "event_count": len(all_evs),
                },
            )
            diag_summary[d] = dict(packed[d].diagnostics)

        return MultiLocalRewardBundle(
            per_dim=packed,
            counts=counts,
            per_utterance_events=per_utt_events,
            diagnostics=diag_summary,
        )
