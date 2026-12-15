"""Multi-dimensional frame-level local reward engine for Multi-Reward LoCA (V2)."""

from sft.rl.local_rewards.aggregator import (
    DEFAULT_LOCAL_DIMENSIONS,
    MultiLocalRewardBundle,
    MultiLocalRewardEngine,
)
from sft.rl.local_rewards.base import (
    LocalEvent,
    LocalRewardResult,
    overlap_add_windows_to_frames,
    time_to_frame_range,
)
from sft.rl.local_rewards.content import (
    AcousticPhonemeVerifier,
    ContentLocalRewardExtractor,
    MandarinG2PBackend,
    NullPhonemeVerifier,
)
from sft.rl.local_rewards.naturalness import NaturalnessLocalRewardExtractor
from sft.rl.local_rewards.pause import PauseLocalRewardExtractor
from sft.rl.local_rewards.speaker import SpeakerLocalRewardExtractor, measure_window_stability
from sft.rl.local_rewards.speaking_rate import SpeakingRateLocalRewardExtractor

__all__ = [
    "DEFAULT_LOCAL_DIMENSIONS",
    "LocalEvent",
    "LocalRewardResult",
    "MultiLocalRewardBundle",
    "MultiLocalRewardEngine",
    "MandarinG2PBackend",
    "AcousticPhonemeVerifier",
    "NullPhonemeVerifier",
    "ContentLocalRewardExtractor",
    "PauseLocalRewardExtractor",
    "SpeakingRateLocalRewardExtractor",
    "SpeakerLocalRewardExtractor",
    "NaturalnessLocalRewardExtractor",
    "measure_window_stability",
    "time_to_frame_range",
    "overlap_add_windows_to_frames",
]
