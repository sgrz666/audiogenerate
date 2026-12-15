"""Unified interface and AudioVAE latent-frame mapping utilities for local rewards.

Every local reward extractor returns a `LocalRewardResult` aligned strictly to Ming
AudioVAE's real latent frame grid (valid_frames = L, duration_s = D, ~80ms / 12.5 Hz).
Uniform text-splitting or fabricated random timestamps are strictly prohibited.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import ceil, floor, isfinite
from typing import Any, Sequence

import numpy as np
import torch


@dataclass(frozen=True)
class LocalEvent:
    """Localized acoustic/prosodic/content event mapped to both time and latent frames."""

    dimension: str
    event_type: str
    start_s: float
    end_s: float
    frame_start: int
    frame_end: int
    severity: float
    confidence: float
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "dimension": self.dimension,
            "event_type": self.event_type,
            "start_s": float(self.start_s),
            "end_s": float(self.end_s),
            "frame_start": int(self.frame_start),
            "frame_end": int(self.frame_end),
            "severity": float(self.severity),
            "confidence": float(self.confidence),
            "metadata": dict(self.metadata),
        }


@dataclass
class LocalRewardResult:
    """Unified output contract for all local reward dimensions.

    Shapes:
    - Single utterance: `[T]` (where `T == valid_frames`)
    - Packed/batched: `[B, T]` or `[N_patches, P]`

    Invariants:
    - `quality`, `valid_mask`, and `confidence` share identical shape.
    - Where `valid_mask` is False (unknown or padded), `confidence == 0.0` and `quality == 0.0`.
    - `quality` and `confidence` are finite floats in `[0.0, 1.0]`.
    """

    dimension: str
    quality: torch.Tensor
    valid_mask: torch.Tensor
    confidence: torch.Tensor
    events: list[LocalEvent] = field(default_factory=list)
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.quality = self.quality.to(dtype=torch.float32)
        self.valid_mask = self.valid_mask.to(dtype=torch.bool)
        self.confidence = self.confidence.to(dtype=torch.float32)
        if not (self.quality.shape == self.valid_mask.shape == self.confidence.shape):
            raise ValueError(
                f"{self.dimension}: shape mismatch quality={tuple(self.quality.shape)}, "
                f"valid_mask={tuple(self.valid_mask.shape)}, confidence={tuple(self.confidence.shape)}"
            )
        if not (torch.isfinite(self.quality).all() and torch.isfinite(self.confidence).all()):
            raise ValueError(f"{self.dimension}: nonfinite values in LocalRewardResult")
        # Enforce clean masking invariants
        self.quality = torch.where(self.valid_mask, self.quality.clamp(0.0, 1.0), torch.zeros_like(self.quality))
        self.confidence = torch.where(
            self.valid_mask, self.confidence.clamp(0.0, 1.0), torch.zeros_like(self.confidence)
        )
        # Zero confidence implies unknown frame
        eff_valid = self.valid_mask & (self.confidence > 0.0)
        if not torch.equal(eff_valid, self.valid_mask):
            self.valid_mask = eff_valid
            self.quality = torch.where(self.valid_mask, self.quality, torch.zeros_like(self.quality))

    @property
    def coverage(self) -> float:
        return float(self.valid_mask.float().mean().item()) if self.valid_mask.numel() else 0.0

    @property
    def mean_confidence(self) -> float:
        if not self.valid_mask.any():
            return 0.0
        return float(self.confidence[self.valid_mask].mean().item())

    def to_patches(self, patch_size: int) -> "LocalRewardResult":
        """Pack 1-D frame-level `[L]` result into `[N_patches, patch_size]` with padded frames invalid."""
        if self.quality.ndim != 1:
            raise ValueError(f"to_patches expects 1-D tensor, got shape {tuple(self.quality.shape)}")
        L = int(self.quality.shape[0])
        P = int(patch_size)
        if P <= 0:
            raise ValueError(f"patch_size must be positive, got {P}")
        n_patches = ceil(L / P)
        total = n_patches * P
        q = torch.zeros(total, dtype=torch.float32, device=self.quality.device)
        m = torch.zeros(total, dtype=torch.bool, device=self.valid_mask.device)
        c = torch.zeros(total, dtype=torch.float32, device=self.confidence.device)
        q[:L] = self.quality
        m[:L] = self.valid_mask
        c[:L] = self.confidence
        return LocalRewardResult(
            dimension=self.dimension,
            quality=q.view(n_patches, P),
            valid_mask=m.view(n_patches, P),
            confidence=c.view(n_patches, P),
            events=list(self.events),
            diagnostics={**self.diagnostics, "valid_frames": L, "patch_count": n_patches, "patch_size": P},
        )


def time_to_frame_range(
    start_s: float,
    end_s: float,
    *,
    duration_s: float,
    valid_frames: int,
    inside_only: bool = False,
) -> tuple[int, int]:
    """Map `[start_s, end_s]` to Ming AudioVAE latent frame indices `[first, last)`."""
    if (
        duration_s <= 0.0
        or valid_frames <= 0
        or not (isfinite(start_s) and isfinite(end_s))
        or end_s <= start_s
    ):
        return 0, 0
    scale = valid_frames / duration_s
    a = max(0.0, float(start_s)) * scale
    b = min(float(duration_s), float(end_s)) * scale
    if inside_only:
        first = ceil(a - 1e-8)
        last = floor(b + 1e-8)
    else:
        first = floor(a + 1e-8)
        last = ceil(b - 1e-8)
    first = max(0, min(valid_frames, first))
    last = max(0, min(valid_frames, last))
    return (first, last) if first < last else (0, 0)


def overlap_add_windows_to_frames(
    windows: Sequence[tuple[float, float, float, float]],
    *,
    duration_s: float,
    valid_frames: int,
    use_triangular_taper: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fuse overlapping `(start_s, end_s, quality, confidence)` windows onto `[valid_frames]`.

    Uses smooth triangular window weights multiplied by each window's confidence so frame
    estimates never jump abruptly at window boundaries and never fabricate scores outside
    measured windows.
    """
    L = int(valid_frames)
    q_num = np.zeros(L, dtype=np.float64)
    c_num = np.zeros(L, dtype=np.float64)
    w_den = np.zeros(L, dtype=np.float64)
    frame_centers = ((np.arange(L, dtype=np.float64) + 0.5) * (duration_s / max(L, 1))) if duration_s > 0 else np.zeros(L)

    for start_s, end_s, qual, conf in windows:
        if conf <= 0.0 or end_s <= start_s or not (isfinite(qual) and isfinite(conf)):
            continue
        f0, f1 = time_to_frame_range(start_s, end_s, duration_s=duration_s, valid_frames=L, inside_only=False)
        if f0 >= f1:
            continue
        centers = frame_centers[f0:f1]
        if use_triangular_taper and (end_s - start_s) > 1e-6:
            mid = 0.5 * (start_s + end_s)
            half = 0.5 * (end_s - start_s)
            rel = np.clip(1.0 - np.abs(centers - mid) / max(half, 1e-6), 0.15, 1.0)
        else:
            rel = np.ones(f1 - f0, dtype=np.float64)
        w = rel * float(conf)
        q_num[f0:f1] += w * float(np.clip(qual, 0.0, 1.0))
        c_num[f0:f1] += rel * float(np.clip(conf, 0.0, 1.0))
        w_den[f0:f1] += rel

    valid = w_den > 1e-9
    q_out = np.zeros(L, dtype=np.float32)
    c_out = np.zeros(L, dtype=np.float32)
    if valid.any():
        # Quality weighted by (taper * confidence)
        q_weight_den = np.where(c_num > 1e-9, c_num, 1.0)
        q_out[valid] = np.clip(q_num[valid] / q_weight_den[valid], 0.0, 1.0).astype(np.float32)
        c_out[valid] = np.clip(c_num[valid] / w_den[valid], 0.0, 1.0).astype(np.float32)

    return (
        torch.from_numpy(q_out),
        torch.from_numpy(valid),
        torch.from_numpy(c_out),
    )
