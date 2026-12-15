"""Native Ming 0.5B online rollout engine for RL training and paired evaluation.

Reuses official Ming prompt alignment (`MingTTS._pad_prompt_waveform` geometry),
`network.sample(...)`, `network.audio.decode(...)`, and `tts_tasks.build_task_generation_kwargs`.
Captures sliding `latent_history` (cloned) and causal AR `condition` per step without
altering the native ODE sampling trajectory or RNG draw order.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
import sys
import time
from typing import Any
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch
import torchaudio

from frontend.audio_processing import concat_chunks_with_pauses
from frontend.text_processing import split_text
from spkemb_extractor import SpkembExtractor
import tts_tasks


class RolloutError(RuntimeError):
    """Raised when native Ming rollout produces empty or nonfinite output."""


@dataclass
class CachedPrompt:
    wav_path: str
    aligned_waveform: torch.Tensor
    prompt_latent: torch.Tensor
    speaker_embedding: torch.Tensor
    sample_rate: int
    align_samples: int
    prompt_frames: int
    prompt_steps: int


@dataclass
class RolloutSample:
    sample_id: str
    text: str
    language: str
    prompt_wav: str | None
    prompt_text: str | None
    reference_id: str | None
    seed: int
    policy_version: int
    waveform: np.ndarray
    sample_rate: int
    gen_latent: torch.Tensor
    prompt_latent: torch.Tensor | None
    aligned_prompt_waveform: torch.Tensor | None
    speaker: torch.Tensor | None
    behavior_condition: torch.Tensor
    behavior_history: torch.Tensor
    stopped: bool
    stop_position: int | None
    valid_frames: int
    patch_count: int
    failure_reason: str | None
    elapsed_s: float
    pronunciation: list | None = None


@dataclass
class SegmentedSynthesisResult:
    sample_id: str
    text: str
    fragments: list[str]
    waveform: np.ndarray
    sample_rate: int
    pauses_s: list[float]
    segments: list[RolloutSample]
    stopped: bool
    failure_reason: str | None
    elapsed_s: float
    max_length: int
    raw_text: bool
    pause_mode: str


def _load_mono_waveform(path: str, target_sr: int) -> tuple[torch.Tensor, torch.Tensor]:
    samples, rate = sf.read(path, dtype="float32", always_2d=True)
    wav = torch.from_numpy(samples.mean(axis=1).copy())
    if wav.numel() == 0 or not torch.isfinite(wav).all():
        raise ValueError(f"Empty or nonfinite prompt audio: {path}")
    wav_16k = torchaudio.functional.resample(wav, rate, 16000) if rate != 16000 else wav
    wav_sr = torchaudio.functional.resample(wav, rate, target_sr) if rate != target_sr else wav
    return wav_sr, wav_16k


def pad_prompt_front(waveform_1d: torch.Tensor, align: int) -> torch.Tensor:
    rem = waveform_1d.numel() % align
    if rem == 0:
        return waveform_1d
    pad = align - rem
    out = torch.zeros(waveform_1d.numel() + pad, dtype=waveform_1d.dtype)
    out[-waveform_1d.numel():] = waveform_1d
    return out


class PromptCache:
    """Caches encoded reference latents and speaker embeddings so VAE posterior is sampled once."""

    def __init__(self, network: torch.nn.Module, model_dir: str, *, prompt_seed: int = 17):
        self.network = network
        self.model_dir = Path(model_dir)
        self.prompt_seed = int(prompt_seed)
        self.sample_rate = int(network.config.audio_tokenizer_config.sample_rate)
        encoder = network.audio.encoder
        self.frame_samples = int(encoder.hop_size * max(1, encoder.patch_size))
        self.align_samples = int(self.frame_samples * network.patch_size)
        campplus = self.model_dir / "campplus.onnx"
        if not campplus.is_file():
            raise FileNotFoundError(f"Missing campplus.onnx for native Ming prompt conditioning: {campplus}")
        self.extractor = SpkembExtractor(str(campplus))
        self._cache: dict[str, CachedPrompt] = {}

    @contextmanager
    def _fork_seed(self, seed: int, device: torch.device):
        devices = [device] if device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(int(seed))
            if device.type == "cuda":
                with torch.cuda.device(device):
                    torch.cuda.manual_seed(int(seed))
            yield

    def get(self, prompt_wav_path: str) -> CachedPrompt:
        key = str(Path(prompt_wav_path).resolve())
        if key in self._cache:
            return self._cache[key]
        wav_sr, wav_16k = _load_mono_waveform(key, self.sample_rate)
        aligned = pad_prompt_front(wav_sr, self.align_samples)
        with torch.autocast("cpu", enabled=False):
            spk = self.extractor(wav_16k[None].float()).reshape(192).float().cpu().clone()
        device = next(self.network.parameters()).device
        with torch.inference_mode(), self._fork_seed(self.prompt_seed, device):
            prompt_latent = self.network.encode_prompt_latent(aligned[None])[0].float().cpu().clone()
        prompt_frames = int(prompt_latent.size(0))
        if prompt_frames % self.network.patch_size != 0:
            raise RuntimeError(
                f"Encoded aligned prompt frames ({prompt_frames}) not divisible by patch_size ({self.network.patch_size})"
            )
        entry = CachedPrompt(
            wav_path=key,
            aligned_waveform=aligned.float().cpu().clone(),
            prompt_latent=prompt_latent,
            speaker_embedding=spk,
            sample_rate=self.sample_rate,
            align_samples=self.align_samples,
            prompt_frames=prompt_frames,
            prompt_steps=prompt_frames // self.network.patch_size,
        )
        self._cache[key] = entry
        return entry


@contextmanager
def _seeded_context(seed: int, device: torch.device):
    devices = [device] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(int(seed))
        if device.type == "cuda":
            with torch.cuda.device(device):
                torch.cuda.manual_seed(int(seed))
        yield


def rollout_utterance(
    network: torch.nn.Module,
    prompt_cache: PromptCache,
    case: dict[str, Any],
    seed: int,
    *,
    policy_version: int = 0,
    cfg: float = 2.0,
    sigma: float = 0.25,
    temperature: float = 0.0,
    flow_steps: int | None = None,
    max_decode_steps: int = 256,
) -> RolloutSample:
    """Run one native Ming 0.5B rollout and capture latent, history, condition, stop, and audio."""
    t0 = time.perf_counter()
    device = next(network.parameters()).device
    was_training = network.training
    network.eval()

    text = str(case["text"])
    language = str(case.get("language") or case.get("language_id") or "Chinese")
    prompt_wav = case.get("prompt_wav") or case.get("reference_wav")
    prompt_text = case.get("prompt_text") or case.get("reference_text")
    sample_id = str(case.get("id") or case.get("sample_id") or case.get("_id") or "sample")
    reference_id = case.get("reference_id")

    if bool(prompt_wav) != bool(prompt_text):
        raise ValueError("prompt_wav and prompt_text must be provided together")

    cached = prompt_cache.get(str(prompt_wav)) if prompt_wav else None
    request = tts_tasks.build_task_generation_kwargs(
        "TTS",
        text=text,
        language_id=language,
        instruction=case.get("instruction"),
        prompt_wav_path=str(prompt_wav) if prompt_wav else None,
        prompt_text=prompt_text,
        use_spk_emb=cached is not None,
        cfg=cfg,
        sigma=sigma,
        temperature=temperature,
    )

    steps_nfe = 10 if flow_steps is None else int(flow_steps)
    conditions: list[torch.Tensor] = []
    histories: list[torch.Tensor] = []
    patches: list[torch.Tensor] = []
    stopped = False

    orig_sample = network.flowloss.sample
    impl_mod = sys.modules[type(network).__module__]
    max_pos = int(getattr(network.model.config, "max_position_embeddings", 2048))
    cache_limit = max(int(getattr(impl_mod, "MAX_CACHE_LEN", 512)), min(max_pos, 4096))

    def capture_patch(z, latent_history, *args, **kwargs):
        conditions.append(z.detach().float().cpu().clone())
        histories.append(latent_history.detach().float().cpu().clone())
        kwargs["steps"] = steps_nfe
        return orig_sample(z, latent_history, *args, **kwargs)

    ar_cfg = network.model.config
    prev_use_cache = getattr(ar_cfg, "use_cache", False)
    ar_cfg.use_cache = True
    try:
        with torch.inference_mode(), torch.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
        ), _seeded_context(seed, device), patch.object(
            network.flowloss, "sample", capture_patch
        ), patch.object(impl_mod, "MAX_CACHE_LEN", cache_limit):
            spk_arg = [cached.speaker_embedding[None].clone()] if cached is not None else None
            prompt_lat_arg = cached.prompt_latent[None].to(device=device) if cached is not None else None
            for sampled_patch, done in network.sample(
                prompt=request["prompt"],
                text=request["text"],
                spk_emb=spk_arg,
                instruction=request["instruction"],
                prompt_latent=prompt_lat_arg,
                pronunciation=case.get("pronunciation"),
                prompt_text=prompt_text,
                max_decode_steps=int(max_decode_steps),
                cfg=float(request["cfg"]),
                sigma=float(request["sigma"]),
                temperature=float(request["temperature"]),
                use_zero_spk_emb=bool(request["use_zero_spk_emb"]),
            ):
                patches.append(sampled_patch.detach().clone())
                if done:
                    stopped = True

            if not patches:
                raise RolloutError(f"{sample_id}: rollout produced zero patches")
            gen_tokens = torch.cat(patches, dim=1)
            decoded = network.audio.decode(
                gen_tokens, past_key_values=None, use_cache=False, last_chunk=True
            )[0]
    finally:
        ar_cfg.use_cache = prev_use_cache
        if was_training:
            network.train()

    waveform = decoded.detach().float().cpu().numpy().reshape(-1).copy()
    if waveform.size == 0 or not np.isfinite(waveform).all():
        raise RolloutError(f"{sample_id}: decoded waveform is empty or nonfinite")

    gen_latent = gen_tokens[0].detach().float().cpu().clone()
    patch_count = len(patches)
    valid_frames = int(gen_latent.size(0))
    failure_reason = None if stopped else "decode_cap"
    stop_position = patch_count - 1 if stopped else None

    if len(conditions) != patch_count or len(histories) != patch_count:
        raise RuntimeError(
            f"Capture length mismatch: patches={patch_count}, conds={len(conditions)}, hists={len(histories)}"
        )

    return RolloutSample(
        sample_id=sample_id,
        text=text,
        language=language,
        prompt_wav=str(prompt_wav) if prompt_wav else None,
        prompt_text=prompt_text,
        reference_id=reference_id,
        seed=int(seed),
        policy_version=int(policy_version),
        waveform=waveform,
        sample_rate=prompt_cache.sample_rate,
        gen_latent=gen_latent,
        prompt_latent=cached.prompt_latent.clone() if cached is not None else None,
        aligned_prompt_waveform=cached.aligned_waveform.clone() if cached is not None else None,
        speaker=cached.speaker_embedding.clone() if cached is not None else None,
        behavior_condition=torch.cat(conditions, dim=0),
        behavior_history=torch.cat(histories, dim=0),
        stopped=stopped,
        stop_position=stop_position,
        valid_frames=valid_frames,
        patch_count=patch_count,
        failure_reason=failure_reason,
        elapsed_s=time.perf_counter() - t0,
        pronunciation=case.get("pronunciation"),
    )


def synthesize_segmented_utterance(
    network: torch.nn.Module,
    prompt_cache: PromptCache,
    case: dict[str, Any],
    seed: int,
    *,
    policy_version: int = 0,
    cfg: float = 2.0,
    sigma: float = 0.25,
    temperature: float = 0.0,
    flow_steps: int | None = None,
    max_decode_steps: int = 256,
    max_length: int = 24,
    raw_text: bool = False,
    pause_mode: str = "hsk",
    exam_type: str | None = None,
    trim_edges: bool = True,
) -> SegmentedSynthesisResult:
    """Synthesize long text by sentence/clause splitting with clean prompt resets.

    Each fragment is synthesized independently from the same clean cached
    ``prompt_latent`` (resetting ``latent_history`` and KV cache) and stitched
    with HSK punctuation pauses to avoid long-utterance acoustic drift.
    """
    if pause_mode not in {"hsk", "none"}:
        raise ValueError(f"Unsupported pause_mode: {pause_mode!r}")

    t0 = time.perf_counter()
    text = str(case["text"])
    sample_id = str(case.get("id") or case.get("sample_id") or case.get("_id") or "sample")
    fragments = [text] if raw_text else split_text(text, max_length=max_length)
    if case.get("pronunciation") and (not raw_text or fragments != [text]):
        raise ValueError("Explicit pronunciation requires unchanged raw_text=True")

    segments: list[RolloutSample] = []
    chunks: list[torch.Tensor] = []
    for idx, fragment in enumerate(fragments):
        seg_case = dict(case, id=f"{sample_id}_seg{idx:02d}", text=fragment)
        seg = rollout_utterance(
            network,
            prompt_cache,
            seg_case,
            int(seed) + idx,
            policy_version=policy_version,
            cfg=cfg,
            sigma=sigma,
            temperature=temperature,
            flow_steps=flow_steps,
            max_decode_steps=max_decode_steps,
        )
        segments.append(seg)
        chunks.append(torch.from_numpy(seg.waveform).float())

    if len(chunks) > 1 and pause_mode == "hsk":
        stitched, applied_pauses = concat_chunks_with_pauses(
            chunks,
            fragments,
            prompt_cache.sample_rate,
            exam_type=exam_type,
            trim_edges=trim_edges,
            return_pauses=True,
        )
    elif len(chunks) > 1:
        stitched = torch.cat(chunks, dim=-1)
        applied_pauses = [0.0] * (len(chunks) - 1)
    else:
        stitched = chunks[0]
        applied_pauses = []

    waveform = stitched.detach().float().cpu().numpy().reshape(-1).copy()
    stopped = all(s.stopped for s in segments)
    reasons = [f"seg{i}:{s.failure_reason}" for i, s in enumerate(segments) if s.failure_reason]
    return SegmentedSynthesisResult(
        sample_id=sample_id,
        text=text,
        fragments=fragments,
        waveform=waveform,
        sample_rate=prompt_cache.sample_rate,
        pauses_s=applied_pauses,
        segments=segments,
        stopped=stopped,
        failure_reason=";".join(reasons) if reasons else None,
        elapsed_s=time.perf_counter() - t0,
        max_length=int(max_length),
        raw_text=bool(raw_text),
        pause_mode=pause_mode,
    )
