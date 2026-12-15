"""On-policy reward-weighted flow regression for the HSK Ming 0.5B adapter.

Rollouts use Ming's native continuous, temperature-zero decoder. An advantage
weights each complete utterance's conditional flow-matching loss. This is a
reward-weighted regression surrogate and does not estimate token log likelihoods.
"""
import copy
from dataclasses import dataclass
import math
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class FlowReplay:
    condition: torch.Tensor
    history: torch.Tensor
    target: torch.Tensor


class MingPolicy:
    max_patches = 256
    patch_batch = 32

    def __init__(self, root: Path, role: str, device: str):
        self.root = Path(root).resolve()
        self.role = role
        self.device = torch.device(device)
        sys.path.insert(0, str(self.root / "app"))
        import ming_segment as app

        self.app = app
        if role not in app.REFERENCES:
            raise ValueError(f"Unknown project voice {role!r}")
        model_dir = self.root / "models" / "Ming-3.0-tts-0.5b"
        if not (model_dir / "model.safetensors").is_file():
            raise FileNotFoundError(model_dir)
        torch.set_num_threads(min(torch.get_num_threads(), 4))
        self.tts = app.MingTTS(str(model_dir), device=str(self.device),
                               text_normalization=False, prompt_seed=17)
        self.net = self.tts.model
        app.apply_adapter(self.net, role)
        self.net.eval().requires_grad_(False)
        self.flow_model = self.net.flowloss.cfm.model
        self.head = self.flow_model.final_layer.linear.float().requires_grad_(True)
        self.reference_head = copy.deepcopy(self.head).eval().requires_grad_(False)
        self.optimizer = torch.optim.AdamW(self.head.parameters(), lr=1e-5, weight_decay=0)
        self.updates = 0

        sample_id, self.transcript = app.REFERENCES[role]
        self.reference_wav = str(self.root / "audit/experimental_adaptation_native/audio"
                                 / f"{sample_id}.wav")
        # Cache the reference posterior independently of the subsequent rollout seeds.
        # CPU kaldi/ONNX expects fp32 input even when the speech model uses bf16.
        extractor = self.tts.spkemb_extractor
        def extract_speaker(samples):
            with torch.autocast("cpu", enabled=False):
                return extractor(samples.float())
        with patch.object(app.torchaudio, "load", app.read_audio), \
             patch.object(self.tts, "spkemb_extractor", extract_speaker), \
             torch.inference_mode(), self._amp():
            self.tts.prepare_prompt(self.reference_wav, True)

    def _amp(self):
        return torch.autocast(device_type=self.device.type, dtype=torch.bfloat16)

    def rollout(self, text, seed):
        if not text.strip():
            raise ValueError("Empty rollout text")
        patches, conditions, histories = [], [], []
        terminated = False
        sample_patch = self.net.flowloss.sample
        sample_utterance = self.net.sample

        def capture_patch(z, latent_history, *args, **kwargs):
            # The AR decoder mutates its sliding history buffer after each yield.
            histories.append(latent_history.detach().clone())
            conditions.append(z.detach())
            value = sample_patch(z, latent_history, *args, **kwargs)
            patches.append(value.detach())
            return value

        def capture_stop(*args, **kwargs):
            nonlocal terminated
            for latent, done in sample_utterance(*args, **kwargs):
                terminated = bool(done)
                yield latent, done

        implementation = sys.modules[type(self.net).__module__]
        with patch.object(self.net.flowloss, "sample", capture_patch), \
             patch.object(self.net, "sample", capture_stop), \
             patch.object(implementation, "MAX_CACHE_LEN", 768), \
             torch.inference_mode(), self._amp():
            torch.manual_seed(int(seed))
            audio = self.tts.synthesize(
                task="TTS", text=text, language_id="Chinese",
                prompt_wav_path=self.reference_wav, prompt_text=self.transcript,
                use_spk_emb=True, cfg=2.0, sigma=0.25, temperature=0.0,
                raw_text=True, trim_silence=False, max_decode_steps=self.max_patches,
            )
        if not terminated or not patches:
            raise RuntimeError(f"Rollout reached its decode budget without a stop ({len(patches)} patches)")
        waveform = audio.detach().float().cpu().numpy().ravel()
        if not waveform.size or not np.isfinite(waveform).all():
            raise RuntimeError("Empty or nonfinite rollout audio")
        replay = FlowReplay(*(torch.cat(values, dim=0).detach().cpu()
                              for values in (conditions, histories, patches)))
        return waveform, self.tts.sample_rate, replay

    def _features(self, replay, start, stop, generator):
        target = replay.target[start:stop].to(self.device).float()
        condition = replay.condition[start:stop].to(self.device)
        history = replay.history[start:stop].to(self.device)
        noise = torch.randn(target.shape, generator=generator, device=self.device)
        time = torch.rand(len(target), generator=generator, device=self.device)
        t = time[:, None, None]
        mixed = (1.0 - t) * noise + t * target
        # Same interpolation direction, conditional input, and supervision as
        # fm/CFM.py: data at t=1, noise at t=0, target velocity data - noise.
        captured = []
        def capture(module, args):
            captured.append(args[0][:, -target.size(1):, :].detach().float())
        handle = self.head.register_forward_pre_hook(capture)
        try:
            with torch.no_grad(), self._amp():
                self.flow_model(x=mixed.to(condition.dtype), t=time.to(condition.dtype),
                                c=condition, latent_history=history)
        finally:
            handle.remove()
        if len(captured) != 1:
            raise RuntimeError("Expected exactly one invocation of the DiT output projection")
        return captured[0], target - noise

    def update(self, replays, advantages, lr, beta, seed):
        weights = [float(value) for value in advantages]
        if not replays or len(replays) != len(weights):
            raise ValueError("Expected one advantage per rollout")
        if not all(math.isfinite(v) for v in [*weights, lr, beta]) or lr <= 0 or beta < 0:
            raise ValueError("Invalid advantage, learning rate, or anchor coefficient")
        if not any(weights):
            return dict(loss=0.0, flow_loss=0.0, anchor_loss=0.0, grad_norm=0.0,
                        max_abs_update=0.0, parameter_delta_l2=0.0, updated=False)
        self.optimizer.param_groups[0]["lr"] = lr
        self.optimizer.zero_grad(set_to_none=True)
        generator = torch.Generator(device=self.device).manual_seed(int(seed))
        flow_total = torch.zeros((), device=self.device)
        anchor_total = torch.zeros((), device=self.device)
        for replay, weight in zip(replays, weights):
            count = len(replay.target)
            if count == 0 or count != len(replay.condition) or count != len(replay.history):
                raise ValueError("Inconsistent replay patch counts")
            for start in range(0, count, self.patch_batch):
                stop = min(start + self.patch_batch, count)
                features, velocity = self._features(replay, start, stop, generator)
                prediction = self.head(features)
                with torch.no_grad():
                    anchor = self.reference_head(features)
                flow = F.mse_loss(prediction, velocity)
                drift = F.mse_loss(prediction, anchor)
                # Equal weight per utterance; the final partial batch retains
                # its true count and longer speech has no extra influence.
                scale = (stop - start) / (count * len(replays))
                loss = scale * (weight * flow + beta * drift)
                loss.backward()
                flow_total += scale * weight * flow.detach()
                anchor_total += scale * drift.detach()
        norm = torch.nn.utils.clip_grad_norm_(self.head.parameters(), 1.0, error_if_nonfinite=True)
        before = [p.detach().clone() for p in self.head.parameters()]
        self.optimizer.step()
        self.updates += 1
        deltas = [p.detach() - old for p, old in zip(self.head.parameters(), before)]
        return dict(loss=(flow_total + beta * anchor_total).item(), flow_loss=flow_total.item(),
                    anchor_loss=anchor_total.item(), grad_norm=norm.item(),
                    max_abs_update=max(d.abs().max().item() for d in deltas),
                    parameter_delta_l2=sum(d.square().sum() for d in deltas).sqrt().item(),
                    updated=True)

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        record = dict(format="ming-flow-rwr-v1", role=self.role, head=self.head.state_dict(),
                      optimizer=self.optimizer.state_dict(), updates=self.updates)
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", delete=False) as tmp:
            temporary = Path(tmp.name)
        try:
            torch.save(record, temporary)
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)

    def load(self, path):
        state = torch.load(path, map_location=self.device, weights_only=True)
        if state.get("format") != "ming-flow-rwr-v1" or state.get("role") != self.role:
            raise ValueError("Checkpoint format or voice mismatch")
        self.head.load_state_dict(state["head"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.updates = int(state["updates"])

