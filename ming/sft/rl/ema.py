"""Evaluation EMA module wrapper migrated from NVlabs/DiffusionNFT.

Upstream source:
- NVlabs/DiffusionNFT (cbb14f84b8312b620390dfcbe2fab69c1383b104, Apache-2.0):
  flow_grpo/ema.py (EMAModuleWrapper).
"""

from __future__ import annotations

from collections.abc import Iterable

import torch


class EMAModuleWrapper:
    def __init__(
        self,
        parameters: Iterable[torch.nn.Parameter],
        decay: float = 0.9999,
        update_step_interval: int = 1,
        device: torch.device | None = None,
    ):
        parameters = list(parameters)
        self.ema_parameters = [p.clone().detach().to(device) for p in parameters]
        self.temp_stored_parameters = None
        self.decay = float(decay)
        self.update_step_interval = int(update_step_interval)
        self.device = device

    def get_current_decay(self, optimization_step: int) -> float:
        return min((1 + optimization_step) / (10 + optimization_step), self.decay)

    @torch.no_grad()
    def step(self, parameters: Iterable[torch.nn.Parameter], optimization_step: int) -> None:
        parameters = list(parameters)
        one_minus_decay = 1.0 - self.get_current_decay(optimization_step)
        if (optimization_step + 1) % self.update_step_interval == 0:
            for ema_p, p in zip(self.ema_parameters, parameters, strict=True):
                if p.requires_grad:
                    if ema_p.device == p.device:
                        ema_p.add_(one_minus_decay * (p - ema_p))
                    else:
                        p_copy = p.detach().to(ema_p.device)
                        p_copy.sub_(ema_p).mul_(one_minus_decay)
                        ema_p.add_(p_copy)
                        del p_copy

    @torch.no_grad()
    def sync_with_model(self, parameters: Iterable[torch.nn.Parameter]) -> None:
        for ema_p, p in zip(self.ema_parameters, list(parameters), strict=True):
            ema_p.data.copy_(p.detach().to(ema_p.device).data)

    def copy_ema_to(self, parameters: Iterable[torch.nn.Parameter], store_temp: bool = True) -> None:
        parameters = list(parameters)
        if store_temp:
            self.temp_stored_parameters = [p.detach().cpu() for p in parameters]
        for ema_p, p in zip(self.ema_parameters, parameters, strict=True):
            p.data.copy_(ema_p.to(p.device).data)

    def copy_temp_to(self, parameters: Iterable[torch.nn.Parameter]) -> None:
        if self.temp_stored_parameters is None:
            raise RuntimeError("No temporary parameters stored")
        for temp_p, p in zip(self.temp_stored_parameters, list(parameters), strict=True):
            p.data.copy_(temp_p.to(p.device))
        self.temp_stored_parameters = None

    def state_dict(self) -> dict:
        return {
            "decay": self.decay,
            "update_step_interval": self.update_step_interval,
            "ema_parameters": [p.detach().cpu() for p in self.ema_parameters],
        }

    def load_state_dict(self, state_dict: dict) -> None:
        self.decay = float(state_dict.get("decay", self.decay))
        self.update_step_interval = int(state_dict.get("update_step_interval", self.update_step_interval))
        self.ema_parameters = [p.to(self.device) for p in state_dict["ema_parameters"]]
