"""Per-prompt reward statistics tracker migrated from NVlabs/DiffusionNFT.

Upstream source:
- NVlabs/DiffusionNFT (cbb14f84b8312b620390dfcbe2fab69c1383b104, Apache-2.0):
  flow_grpo/stat_tracking.py (PerPromptStatTracker).
"""

from __future__ import annotations

import numpy as np


class PerPromptStatTracker:
    def __init__(self, global_std: bool = False):
        self.global_std = bool(global_std)
        self.stats: dict = {}
        self.history_prompts: set = set()

    def update(self, prompts, rewards):
        prompts = np.array(prompts)
        rewards = np.array(rewards, dtype=np.float64)
        unique = np.unique(prompts)
        advantages = np.zeros_like(rewards, dtype=np.float64)
        for prompt in unique:
            prompt_rewards = rewards[prompts == prompt]
            if prompt not in self.stats:
                self.stats[prompt] = []
            self.stats[prompt].extend(prompt_rewards)
            self.history_prompts.add(hash(prompt))
        for prompt in unique:
            self.stats[prompt] = np.stack(self.stats[prompt])
            prompt_rewards = rewards[prompts == prompt]
            mean = np.mean(self.stats[prompt], axis=0, keepdims=True)
            if self.global_std:
                std = np.std(rewards, axis=0, keepdims=True) + 1e-4
            else:
                std = np.std(self.stats[prompt], axis=0, keepdims=True) + 1e-4
            advantages[prompts == prompt] = (prompt_rewards - mean) / std
        return advantages

    def get_stats(self) -> tuple[float, int]:
        avg_group = sum(len(v) for v in self.stats.values()) / len(self.stats) if self.stats else 0.0
        return avg_group, len(self.history_prompts)

    def clear(self) -> None:
        self.stats = {}
