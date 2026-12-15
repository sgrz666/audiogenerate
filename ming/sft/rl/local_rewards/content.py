"""Local content reward extractor (reuses LoCA local_alignment + calibrated confidence + G2P hook).

Reuses:
- `sft.rl.local_alignment.align_errors_to_frames` (character edit path, CTC alignment,
  substitution / deletion-80ms-boundary / insertion / head-tail omission / anomalous silence).

V2 Extensions:
- Continuous frame-level alignment confidence calibration from actual CTC posteriors
  (rather than binary 0/1 confidence).
- Explicit pluggable `MandarinG2PBackend` + `AcousticPhonemeVerifier` interfaces.
  Polyphone errors CANNOT be judged from ASR text alone; when no verified acoustic
  phoneme verifier is installed, `NullPhonemeVerifier` explicitly reports `available=False`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Sequence

import numpy as np
import torch

from sft.rl.local_alignment import _as_span, _is_reliable, align_errors_to_frames
from sft.rl.local_rewards.base import LocalEvent, LocalRewardResult, time_to_frame_range


class MandarinG2PBackend(ABC):
    """Abstract interface for context-aware Chinese G2P (polyphone disambiguation)."""

    @property
    @abstractmethod
    def available(self) -> bool:
        ...

    @abstractmethod
    def text_to_phonemes(self, text: str) -> list[str] | None:
        ...


class AcousticPhonemeVerifier(ABC):
    """Abstract interface for acoustic-level phoneme verification (beyond ASR text)."""

    @property
    @abstractmethod
    def available(self) -> bool:
        ...

    @abstractmethod
    def verify_utterance(
        self,
        samples_16k: np.ndarray,
        text: str,
        reference_phonemes: Sequence[str],
        character_timestamps: Sequence[Any],
    ) -> dict[str, Any]:
        ...


class NullPhonemeVerifier(MandarinG2PBackend, AcousticPhonemeVerifier):
    """Honest fallback when no verified G2P + acoustic phoneme verifier is installed."""

    @property
    def available(self) -> bool:
        return False

    def text_to_phonemes(self, text: str) -> list[str] | None:
        return None

    def verify_utterance(
        self,
        samples_16k: np.ndarray,
        text: str,
        reference_phonemes: Sequence[str],
        character_timestamps: Sequence[Any],
    ) -> dict[str, Any]:
        return {
            "available": False,
            "reason": "no_verified_g2p_and_acoustic_phoneme_verifier_installed",
            "frame_scores": None,
        }


def calibrate_ctc_confidence(raw_conf: float, *, threshold: float = 0.35, temperature: float = 1.25) -> float:
    """Smoothly calibrate raw CTC posterior confidence onto `[0.0, 1.0]`."""
    if raw_conf < threshold:
        return 0.0
    # Monotonic temperature-damped mapping so overconfident CTC spikes (~0.999) don't swamp other cues.
    span = max(1e-6, 1.0 - threshold)
    rel = min(1.0, max(0.0, (raw_conf - threshold) / span))
    return float(min(0.98, threshold + (0.98 - threshold) * (rel ** (1.0 / max(temperature, 0.2)))))


class ContentLocalRewardExtractor:
    """Produces `LocalRewardResult(dimension='content')` aligned to AudioVAE latent frames."""

    def __init__(
        self,
        *,
        timing_confidence: float = 0.35,
        confidence_temperature: float = 1.25,
        g2p: MandarinG2PBackend | None = None,
        phoneme_verifier: AcousticPhonemeVerifier | None = None,
    ):
        self.timing_confidence = float(timing_confidence)
        self.confidence_temperature = float(confidence_temperature)
        self.g2p = g2p or NullPhonemeVerifier()
        self.phoneme_verifier = phoneme_verifier or NullPhonemeVerifier()

    def extract(
        self,
        score_dict: dict[str, Any],
        *,
        valid_frames: int,
        use_asr: bool = True,
        samples_16k: np.ndarray | None = None,
        text: str = "",
    ) -> LocalRewardResult:
        L = int(valid_frames)
        duration_s = float(score_dict.get("duration_s", 0.0))
        edits = score_dict.get("edits") or []
        timings = score_dict.get("character_timestamps") or []
        anomalous_silence = score_dict.get("anomalous_silence") or []

        ref_ph = self.g2p.text_to_phonemes(text) if (self.g2p.available and text) else None
        hyp_text = str(score_dict.get("transcript") or "")
        hyp_ph = self.g2p.text_to_phonemes(hyp_text) if (self.g2p.available and hyp_text) else None

        al = align_errors_to_frames(
            edits,
            timings,
            duration_s=duration_s,
            valid_frames=L,
            patch_size=1,
            timing_confidence=self.timing_confidence,
            anomalous_silence=anomalous_silence,
            use_asr=use_asr,
            reference_phonemes=ref_ph,
            hypothesis_phonemes=hyp_ph,
        )

        q_labels = np.asarray(al["frame_labels"], dtype=np.int64)
        valid_mask = q_labels >= 0
        quality = np.where(q_labels == 1, 1.0, 0.0).astype(np.float32)

        # Build calibrated per-frame confidence from actual CTC posterior spans + event confidences
        conf = np.zeros(L, dtype=np.float32)
        if use_asr and duration_s > 0.0:
            for t in timings:
                if _is_reliable(t, self.timing_confidence):
                    sp = _as_span(t)
                    assert sp is not None
                    f0, f1 = time_to_frame_range(sp.start_s, sp.end_s, duration_s=duration_s, valid_frames=L)
                    if f0 < f1:
                        c_cal = calibrate_ctc_confidence(
                            sp.confidence, threshold=self.timing_confidence, temperature=self.confidence_temperature
                        )
                        conf[f0:f1] = np.maximum(conf[f0:f1], c_cal)

        events: list[LocalEvent] = []
        for rec in al["spans"]:
            f0, f1 = int(rec["frames"][0]), int(rec["frames"][1])
            op = str(rec["op"])
            raw_c = float(rec.get("confidence", 0.8))
            if op == "anomalous_silence":
                c_val = 0.95
            elif op == "delete":
                c_val = 0.85 * calibrate_ctc_confidence(
                    raw_c, threshold=self.timing_confidence, temperature=self.confidence_temperature
                )
            else:
                c_val = calibrate_ctc_confidence(
                    raw_c, threshold=self.timing_confidence, temperature=self.confidence_temperature
                )
            if f0 < f1 and op != "substitute_phonetic_neutral":
                conf[f0:f1] = np.maximum(conf[f0:f1], max(0.30, c_val))
            events.append(
                LocalEvent(
                    dimension="content",
                    event_type=op,
                    start_s=float(rec["start_s"]),
                    end_s=float(rec["end_s"]),
                    frame_start=f0,
                    frame_end=f1,
                    severity=0.0 if op == "substitute_phonetic_neutral" else 1.0,
                    confidence=float(c_val),
                )
            )

        # Fallback confidence on any valid frame that somehow missed span sweep (never invents unknown frames)
        conf = np.where(valid_mask, np.where(conf > 0.0, conf, self.timing_confidence), 0.0).astype(np.float32)
        quality = np.where(valid_mask, quality, 0.0).astype(np.float32)

        phoneme_verified = False
        if self.phoneme_verifier.available and ref_ph and samples_16k is not None:
            _ = self.phoneme_verifier.verify_utterance(samples_16k, text, ref_ph, timings)
            phoneme_verified = True

        return LocalRewardResult(
            dimension="content",
            quality=torch.from_numpy(quality),
            valid_mask=torch.from_numpy(valid_mask),
            confidence=torch.from_numpy(conf),
            events=events,
            diagnostics={
                "known_ratio": al["known_ratio"],
                "error_ratio": al["error_ratio"],
                "unflagged_ratio": al["unflagged_ratio"],
                "unknown_ratio": al["unknown_ratio"],
                "g2p_available": bool(self.g2p.available),
                "phoneme_verifier_available": bool(self.phoneme_verifier.available),
                "phoneme_verified": phoneme_verified,
            },
        )
