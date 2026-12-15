"""Native Ming 0.5B rollouts and teacher-forced acoustic replay."""

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
import inspect
import math
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj")
DOMAIN_HEADS = ("linear_proj_audio.", "flowloss.", "stop_head.", "spk_head.")


class GenerationError(RuntimeError):
    """The native sampler did not produce usable audio."""


@dataclass(frozen=True)
class Replay:
    role: str
    prefix_length: int
    embeddings: torch.Tensor
    position_ids: torch.Tensor
    target: torch.Tensor
    history: torch.Tensor
    valid: torch.Tensor
    behavior_condition: torch.Tensor | None = None


@dataclass(frozen=True)
class Rollout:
    audio: np.ndarray
    sample_rate: int
    stopped: bool
    replay: Replay

    @property
    def patch_count(self) -> int:
        return len(self.replay.target)


@dataclass(frozen=True)
class FlowBatch:
    replay: Replay
    time: torch.Tensor
    noisy: torch.Tensor
    target_velocity: torch.Tensor


class LoRAProjection(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float, generator: torch.Generator):
        super().__init__()
        self.base = base
        self.enabled = True
        self.scale = alpha / rank
        a = torch.empty((rank, base.in_features), dtype=torch.float32)
        nn.init.kaiming_uniform_(a, a=math.sqrt(5), generator=generator)
        self.lora_A = nn.Parameter(a.to(base.weight.device))
        self.lora_B = nn.Parameter(torch.zeros(
            (base.out_features, rank), dtype=torch.float32, device=base.weight.device,
        ))

    def forward(self, inputs):
        output = self.base(inputs)
        if not self.enabled:
            return output
        # Keep small LoRA updates representable with a BF16 frozen backbone.
        with torch.autocast(inputs.device.type, enabled=False):
            delta = F.linear(F.linear(inputs.float(), self.lora_A), self.lora_B)
        return output + (delta * self.scale).to(output.dtype)


def _load_native(base_path, ming_source, device):
    source = Path(ming_source).resolve()
    if not (source / "ming_tts.py").is_file():
        raise FileNotFoundError(source / "ming_tts.py")
    base = Path(base_path).resolve()
    if not (base / "model.safetensors").is_file():
        raise FileNotFoundError(base / "model.safetensors")
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    import ming_tts

    if Path(ming_tts.__file__).resolve().parent != source:
        raise RuntimeError(f"An incompatible Ming source is already imported: {ming_tts.__file__}")
    tts = ming_tts.MingTTS(str(base), device=str(device), text_normalization=False, prompt_seed=17)
    return tts, ming_tts.tts_tasks.build_task_generation_kwargs, ming_tts.torchaudio


def _read_audio(path, **kwargs):
    import soundfile

    samples, sample_rate = soundfile.read(path, dtype="float32", always_2d=True)
    return torch.from_numpy(samples.T.copy()), sample_rate


def _cpu_tensor(value):
    # Backward needs ordinary tensors even if a caller gathered rollouts in inference mode.
    with torch.inference_mode(False):
        return value.detach().to("cpu", copy=True)


class Policy:
    """The current RL LoRA is shared across the role-specific frozen starting points."""

    def __init__(
        self, base_path, ming_source, adapters=None, references=None, device="cuda:0",
        rank=8, nfe=10, *, alpha=16, patch_batch=16, max_patches=1024, init_seed=17,
    ):
        if min(rank, nfe, patch_batch, max_patches) < 1 or not math.isfinite(alpha) or alpha <= 0:
            raise ValueError("LoRA rank, alpha, NFE, patch batch and patch budget must be positive")
        self.device = torch.device(device)
        self.nfe = nfe
        self.patch_batch = patch_batch
        self.max_patches = max_patches
        self.adapters = {role: Path(path).resolve() for role, path in (adapters or {}).items()}
        self.references = dict(references or {})
        self.tts, self._build_request, self._torchaudio = _load_native(base_path, ming_source, self.device)
        self.net = self.tts.model.eval().requires_grad_(False)
        if self.net.model_type != "dense" or self.net.history_patch_size < self.net.patch_size:
            raise ValueError("Expected the dense Ming 0.5B architecture")
        self.dtype = next(self.net.parameters()).dtype
        self._backbone = self.net.model.model
        self._implementation = sys.modules[type(self.net).__module__]
        self._can_skip_logits = "logits_to_keep" in inspect.signature(self.net.model.forward).parameters
        self._lora = {}
        generator = torch.Generator().manual_seed(init_seed)
        for index, layer in enumerate(self._backbone.layers):
            for name in PROJECTIONS:
                base = getattr(layer.self_attn, name)
                module = LoRAProjection(base, rank, alpha, generator).eval()
                setattr(layer.self_attn, name, module)
                self._lora[f"model.model.layers.{index}.self_attn.{name}"] = module
        self._trainable = {
            f"{key}.{name}": getattr(module, name)
            for key, module in self._lora.items() for name in ("lora_A", "lora_B")
        }
        self._frozen_targets = {
            key: value for key, value in self.net.named_parameters() if key.startswith(DOMAIN_HEADS)
        }
        self._base_projections = {}
        for key, module in self._lora.items():
            self._frozen_targets[key] = module.base.weight
            if self.adapters:
                self._base_projections[key] = _cpu_tensor(module.base.weight)
        self._domain_states = {}
        self._active_adapter = None

    def parameters(self):
        return iter(self._trainable.values())

    def state_dict(self):
        return {key: _cpu_tensor(value) for key, value in self._trainable.items()}

    @torch.no_grad()
    def load_state_dict(self, state):
        if state.keys() != self._trainable.keys() or any(
            state[key].shape != param.shape for key, param in self._trainable.items()
        ):
            raise ValueError("RL LoRA checkpoint parameters do not match this model")
        for key, param in self._trainable.items():
            param.copy_(state[key])

    def _domain_weights(self, path):
        payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        parameters = payload["trainable"]
        lora = payload["config"]["lora"]
        rank = lora["r"]
        scale = lora["lora_alpha"] / rank
        resolved = {}
        consumed = set()
        for key, value in parameters.items():
            if ".lora_A." in key:
                stem = key.split(".lora_A.", 1)[0].replace("model.base_model.model.", "model.", 1)
                b_key = key.replace(".lora_A.", ".lora_B.", 1)
                base = self._base_projections.get(stem)
                b = parameters.get(b_key)
                if base is None or b is None or value.shape != (rank, base.shape[1]) or b.shape != (base.shape[0], rank):
                    raise ValueError(f"Incompatible SFT projection in {path}: {key}")
                resolved[stem] = base.float().addmm(b.float(), value.float(), alpha=scale).to(base.dtype)
                consumed.update((key, b_key))
            elif key.startswith(DOMAIN_HEADS):
                target = self._frozen_targets.get(key)
                if target is None or value.shape != target.shape:
                    raise ValueError(f"Incompatible SFT head in {path}: {key}")
                resolved[key] = value.to(dtype=target.dtype)
                consumed.add(key)
        if not resolved or consumed != parameters.keys():
            raise ValueError(f"Unknown or empty SFT parameter scope in {path}")
        return resolved

    @torch.no_grad()
    def _activate_role(self, role):
        if not self.adapters:
            return
        if role not in self.adapters:
            raise ValueError(f"No domain SFT checkpoint for role {role!r}")
        path = self.adapters[role]
        if path == self._active_adapter:
            return
        if path not in self._domain_states:
            state = self._domain_weights(path)
            if self._domain_states and state.keys() != next(iter(self._domain_states.values())).keys():
                raise ValueError("All domain SFT checkpoints must use the same parameter scope")
            self._domain_states[path] = state
        for name, value in self._domain_states[path].items():
            self._frozen_targets[name].copy_(value)
        self._active_adapter = path

    @contextmanager
    def _reference_only(self):
        for module in self._lora.values():
            module.enabled = False
        try:
            yield
        finally:
            for module in self._lora.values():
                module.enabled = True

    def _amp(self):
        return torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.dtype == torch.bfloat16)

    @contextmanager
    def _seed(self, seed):
        devices = [self.device] if self.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            torch.default_generator.manual_seed(int(seed))
            if devices:
                with torch.cuda.device(self.device):
                    torch.cuda.manual_seed(int(seed))
            yield

    def _reference(self, case):
        wav, text = case.get("reference_wav"), case.get("reference_text")
        if bool(wav) != bool(text):
            raise ValueError("reference_wav and reference_text must be supplied together")
        if wav:
            return str(wav), text
        key = case.get("reference_id") or case["role"]
        if key in self.references:
            wav, text = self.references[key]
            return str(wav), text
        if self.references or case.get("reference_id"):
            raise ValueError(f"Missing reference audio for {key!r}")
        return None, None

    def _prompt(self, case):
        wav, transcript = self._reference(case)
        request = self._build_request(
            "TTS", text=case["text"], language_id=case.get("language_id", "Chinese"),
            instruction=case.get("instruction"), prompt_wav_path=wav, prompt_text=transcript,
            use_spk_emb=bool(wav),
        )
        latent, embeddings = None, None
        if wav:
            extractor = self.tts.spkemb_extractor

            def speaker(samples):
                with torch.autocast("cpu", enabled=False):
                    return extractor(samples.float())

            with patch.object(self._torchaudio, "load", _read_audio), patch.object(
                self.tts, "spkemb_extractor", speaker,
            ):
                latent, embeddings = self.tts.prepare_prompt(wav, True)
            embeddings = [value.clone() for value in embeddings]
        return dict(
            prompt=request["prompt"], text=request["text"], spk_emb=embeddings,
            instruction=request["instruction"], prompt_latent=latent if transcript else None,
            prompt_text=transcript, use_zero_spk_emb=request["use_zero_spk_emb"],
        )

    def rollout(self, case, seed) -> Rollout:
        role = case["role"]
        self._activate_role(role)
        embeddings, positions, histories, conditions, patches = [], [], [], [], []
        sample_patch = self.net.flowloss.sample
        stopped = False

        def capture_inputs(module, args, kwargs):
            embeddings.append(kwargs["inputs_embeds"].detach())
            positions.append(kwargs["position_ids"].detach())
            if self._can_skip_logits:
                kwargs["logits_to_keep"] = torch.empty(0, dtype=torch.long, device=self.device)
            return args, kwargs

        def capture_patch(condition, history, *args, **kwargs):
            conditions.append(condition.detach())
            # The native loop mutates the history buffer after each yield.
            histories.append(history.detach().clone())
            return sample_patch(condition, history, *args, **kwargs, steps=self.nfe)

        cache_limit = self.net.model.config.max_position_embeddings
        with torch.inference_mode(), self._amp(), self._seed(seed), patch.object(
            self.net.flowloss, "sample", capture_patch,
        ), patch.object(self._implementation, "MAX_CACHE_LEN", cache_limit):
            with self.net.model.register_forward_pre_hook(capture_inputs, with_kwargs=True):
                for latent, done in self.net.sample(
                    **self._prompt(case), max_decode_steps=self.max_patches,
                    cfg=2.0, sigma=0.25, temperature=0.0,
                ):
                    patches.append(latent)
                    stopped = bool(done)
            if not patches:
                raise GenerationError("The Ming prompt exhausted the decode budget before the first patch")
            target = torch.cat(patches, dim=0)
            waveform, _, _ = self.net.audio.decode(
                target.flatten(0, 1).unsqueeze(0), past_key_values=None, use_cache=False, last_chunk=True,
            )
        audio = waveform.detach().float().cpu().numpy().reshape(-1).copy()
        if not audio.size or not np.isfinite(audio).all():
            raise GenerationError("Ming produced empty or nonfinite audio")
        if not (len(patches) == len(conditions) == len(embeddings) == len(positions)):
            raise RuntimeError("Ming rollout did not record one causal condition per acoustic patch")
        replay = Replay(
            role=role, prefix_length=embeddings[0].size(1),
            embeddings=_cpu_tensor(torch.cat(embeddings, dim=1)),
            position_ids=_cpu_tensor(torch.cat(positions, dim=1).long()),
            target=_cpu_tensor(target), history=_cpu_tensor(torch.cat(histories, dim=0)),
            valid=_cpu_tensor(torch.ones(target.shape[:2], dtype=torch.bool)),
            behavior_condition=_cpu_tensor(torch.cat(conditions, dim=0)),
        )
        return Rollout(audio, self.tts.sample_rate, stopped, replay)

    @torch.inference_mode(False)
    def _prepare(self, replay, seed):
        generator = torch.Generator(device="cpu").manual_seed(int(seed))
        target = replay.target.float()
        noise = torch.randn(target.shape, generator=generator)
        time = torch.rand(target.size(0), generator=generator)
        noisy = torch.lerp(noise, target, time[:, None, None])
        return FlowBatch(replay, time.to(self.device), noisy, target - noise)

    def prepare(self, rollout, seed) -> FlowBatch:
        return self._prepare(rollout.replay, seed)

    def _hidden(self, replay, grad):
        embeddings = replay.embeddings.to(self.device)
        positions = replay.position_ids.to(self.device)
        mask = torch.ones_like(positions)

        def forward(value):
            with self._amp():
                return self._backbone(
                    inputs_embeds=value, attention_mask=mask, position_ids=positions,
                    use_cache=False, return_dict=True,
                ).last_hidden_state

        if grad:
            return checkpoint(forward, embeddings, use_reentrant=False, preserve_rng_state=False)
        return forward(embeddings)

    @staticmethod
    def _conditions(hidden, replay):
        # The prompt's last position predicts patch 0. Each patch input then
        # predicts the next patch, at the same positions used by the KV cache.
        start = replay.prefix_length - 1
        return hidden[0, start:start + len(replay.target), None, :]

    def _predict(self, batch, condition, grad):
        model = self.net.flowloss.cfm.model
        patch_size = self.net.patch_size
        size = self.patch_batch
        if len(condition) != len(batch.replay.target):
            raise RuntimeError("Replay conditions and target patches have different lengths")

        def forward(noisy, time, cond, history, valid):
            with self._amp():
                result = model(x=noisy, t=time, c=cond, latent_history=history, mask=valid)
                return result[:, -patch_size:, :].float()

        chunks = []
        for start in range(0, len(condition), size):
            end = start + size
            args = (
                batch.noisy[start:end].to(device=self.device, dtype=condition.dtype),
                batch.time[start:end].to(device=self.device, dtype=condition.dtype),
                condition[start:end],
                batch.replay.history[start:end].to(device=self.device, dtype=condition.dtype),
                batch.replay.valid[start:end].to(self.device),
            )
            # Retain the compact interpolation inputs for each chunk. The
            # frozen DiT is recomputed chunk by chunk during backward.
            if grad:
                chunks.append(checkpoint(forward, *args, use_reentrant=False, preserve_rng_state=False))
            else:
                chunks.append(forward(*args))
        return torch.cat(chunks), batch.target_velocity.to(self.device)

    def velocities(self, prepared, variant="train"):
        """Return matched prediction and target velocities for every latent patch.

        Backpropagate the train result before switching role or loading a different
        LoRA state, since activation checkpointing recomputes the forward pass.
        """
        if variant not in {"train", "reference", "old"}:
            raise ValueError(f"Unknown velocity variant {variant!r}")
        replay = prepared.replay
        self._activate_role(replay.role)
        grad = variant == "train" and torch.is_grad_enabled()
        scope = self._reference_only() if variant == "reference" else nullcontext()
        with torch.set_grad_enabled(grad), scope:
            if variant == "old":
                if replay.behavior_condition is None:
                    raise ValueError("Old velocity requires a native rollout")
                condition = replay.behavior_condition.to(self.device)
            else:
                condition = self._conditions(self._hidden(replay, grad), replay)
            return self._predict(prepared, condition, grad)

    @torch.no_grad()
    def replay_condition_error(self, rollout):
        """Measure cached vs. full-sequence BF16 conditions under the same LoRA state."""
        replay = rollout.replay
        self._activate_role(replay.role)
        observed = replay.behavior_condition.to(device=self.device, dtype=torch.float32)
        reconstructed = self._conditions(self._hidden(replay, grad=False), replay).float()
        error = reconstructed - observed
        return {
            "max_abs": error.abs().max().item(),
            "mean_abs": error.abs().mean().item(),
            "relative_rms": (error.square().mean() / observed.square().mean().clamp_min(1e-12)).sqrt().item(),
        }

    def supervised(self, case, wave, sr, seed):
        """Released waveform CFM and balanced stop supervision with frozen heads."""
        role = case["role"]
        self._activate_role(role)
        waveform = torch.as_tensor(wave, dtype=torch.float32).squeeze()
        if waveform.ndim != 1 or not waveform.numel() or not torch.isfinite(waveform).all():
            raise ValueError("Expected a nonempty finite mono waveform")
        if sr != self.tts.sample_rate:
            waveform = self._torchaudio.functional.resample(waveform, sr, self.tts.sample_rate)
        patch_size = self.net.patch_size
        history_size = self.net.history_patch_size
        with torch.inference_mode(), self._amp(), self._seed(seed):
            kwargs = self._prompt(case)
            _, prefix = self.net.prepare_input_embed(**kwargs)
            waveform = waveform.to(device=self.device, dtype=self.dtype)
            latent, lengths = self.net.audio.encode_latent(
                waveform[None], torch.tensor([waveform.numel()], device=self.device),
            )
            length = int(lengths[0])
            values = F.pad(latent[0, :length], (0, 0, 0, (-length) % patch_size))
            target = values.reshape(-1, patch_size, self.net.latent_dim)
            if len(target) < 5:
                raise ValueError("Waveform has too few acoustic patches for SFT stop supervision")
            valid = torch.arange(len(values), device=self.device).lt(length).reshape(-1, patch_size)
            projected = self.net.linear_proj_audio(target)[:, 0]
            embeddings = torch.cat([prefix, projected[None]], dim=1)
            initial = values.new_zeros(history_size, self.net.latent_dim)
            if kwargs["prompt_latent"] is not None:
                ref = kwargs["prompt_latent"][0, -history_size:]
                initial[-len(ref):] = ref
            history = torch.cat([initial, values[:-patch_size]], dim=0)
            history = history.unfold(0, history_size, patch_size).transpose(1, 2)
        replay = Replay(
            role, prefix.size(1), _cpu_tensor(embeddings),
            torch.arange(embeddings.size(1))[None], _cpu_tensor(target), _cpu_tensor(history),
            _cpu_tensor(valid),
        )
        prepared = self._prepare(replay, seed)
        grad = torch.is_grad_enabled()
        hidden = self._hidden(replay, grad)
        prediction, velocity = self._predict(prepared, self._conditions(hidden, replay), grad)
        valid = replay.valid.to(self.device)
        flow = F.mse_loss(prediction[valid], velocity[valid])

        with self._amp():
            logits = self.net.stop_head(hidden[0, replay.prefix_length - 1:]).float()
        neg = logits[:len(target) - 3]
        zero = torch.zeros(len(neg), device=self.device, dtype=torch.long)
        one = torch.ones(1, device=self.device, dtype=torch.long)
        stop = (F.cross_entropy(neg, zero) + F.cross_entropy(logits[-1:], one)) / 2
        return flow, stop
