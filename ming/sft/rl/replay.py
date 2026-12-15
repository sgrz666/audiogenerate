"""Differentiable acoustic replay routes (`latent_replay` and `waveform_reencode`)."""

from __future__ import annotations

import math
from typing import Any, Sequence

import torch

from sft.model import DenseSFT
from sft.rl.rollout import RolloutSample


def build_replay_rows(
    rollouts: Sequence[RolloutSample],
    dense_sft: DenseSFT,
    *,
    replay_mode: str = "latent_replay",
) -> list[dict[str, Any]]:
    """Construct `DenseSFT` replay rows shared by current, reference, and old policies."""
    if replay_mode not in {"latent_replay", "waveform_reencode"}:
        raise ValueError(f"Unsupported replay_mode: {replay_mode!r}")

    net = dense_sft.network
    patch_size = int(net.patch_size)
    device = dense_sft.device
    encoder = net.audio.encoder
    frame_samples = int(encoder.hop_size * max(1, encoder.patch_size))

    rows: list[dict[str, Any]] = []
    for idx, r in enumerate(rollouts):
        if replay_mode == "latent_replay":
            target_latent = r.gen_latent.to(device=device, dtype=torch.float32).clone()
            prompt_latent = (
                r.prompt_latent.to(device=device, dtype=torch.float32).clone()
                if r.prompt_latent is not None
                else None
            )
        else:
            gen_wav = torch.from_numpy(r.waveform).to(dtype=torch.float32)
            if r.aligned_prompt_waveform is not None:
                prompt_wav = r.aligned_prompt_waveform.to(dtype=torch.float32)
                if prompt_wav.numel() % (frame_samples * patch_size) != 0:
                    raise ValueError("Aligned prompt waveform is not aligned to AudioVAE patch boundary")
                prompt_frames = prompt_wav.numel() // frame_samples
                combined = torch.cat([prompt_wav, gen_wav], dim=0)
                audio_dtype = next(net.audio.parameters()).dtype
                combined_latent = dense_sft.encode(combined.to(dtype=audio_dtype)).float()
                if combined_latent.size(0) <= prompt_frames:
                    raise ValueError(
                        f"{r.sample_id}: re-encoded length ({combined_latent.size(0)}) <= prompt_frames ({prompt_frames})"
                    )
                prompt_latent = combined_latent[:prompt_frames].clone()
                target_latent = combined_latent[prompt_frames:].clone()
            else:
                prompt_latent = None
                audio_dtype = next(net.audio.parameters()).dtype
                target_latent = dense_sft.encode(gen_wav.to(dtype=audio_dtype)).float().clone()

        valid_frames = int(target_latent.size(0))
        target_steps = math.ceil(valid_frames / patch_size)
        ref_steps = 0 if prompt_latent is None else math.ceil(prompt_latent.size(0) / patch_size)

        row: dict[str, Any] = {
            "_id": f"{r.sample_id}#seed{r.seed}#{idx}",
            "text": r.text,
            "language": r.language,
            "pronunciation": getattr(r,"pronunciation",None),
            "speaker_condition": "reference" if r.speaker is not None else "none",
            "_latent": target_latent,
            "_steps": target_steps,
            "_reference_steps": ref_steps,
            "_valid_frames": valid_frames,
        }
        if r.prompt_text is not None and prompt_latent is not None:
            row["prompt_text"] = r.prompt_text
            row["_prompt_latent"] = prompt_latent
        if r.speaker is not None:
            row["_speaker"] = r.speaker.to(device=device, dtype=torch.float32).clone()
        rows.append(row)
    return rows


def sample_shared_flow_inputs(
    rows: Sequence[dict[str, Any]],
    *,
    patch_size: int,
    latent_dim: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    seed: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample one shared `(noise, time)` pair for current, reference, and old replay."""
    total_patches = sum(int(r["_steps"]) for r in rows)
    if seed is not None:
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        noise = torch.randn((total_patches, patch_size, latent_dim), generator=gen, dtype=dtype).to(device)
        time = torch.rand((total_patches,), generator=gen, dtype=dtype).to(device)
    else:
        noise = torch.randn((total_patches, patch_size, latent_dim), device=device, dtype=dtype)
        time = torch.rand((total_patches,), device=device, dtype=dtype)
    return noise, time


def replay_forward_models(
    current: DenseSFT,
    reference: DenseSFT,
    rows: Sequence[dict[str, Any]],
    *,
    old: DenseSFT | None = None,
    noise: torch.Tensor | None = None,
    time: torch.Tensor | None = None,
    seed: int | None = None,
    use_bf16: bool = True,
) -> dict[str, Any]:
    """Run current (with grad), reference (no grad), and optional old (no grad) on shared inputs."""
    net = current.network
    device = current.device
    if noise is None or time is None:
        noise, time = sample_shared_flow_inputs(
            rows,
            patch_size=int(net.patch_size),
            latent_dim=int(net.latent_dim),
            device=device,
            dtype=torch.float32,
            seed=seed,
        )

    amp_enabled = bool(use_bf16 and device.type == "cuda")
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
        cur_out = current(rows, replay=True, noise=noise, time=time)
        with torch.no_grad():
            ref_out = reference(rows, replay=True, noise=noise, time=time)
            old_out = old(rows, replay=True, noise=noise, time=time) if old is not None else None

    return {
        "current": cur_out,
        "reference": ref_out,
        "old": old_out,
        "noise": noise,
        "time": time,
        "counts": cur_out["counts"],
        "valid_mask": cur_out["valid_mask"],
    }


@torch.no_grad()
def verify_rollout_replay_consistency(
    rollout: RolloutSample,
    dense_sft: DenseSFT,
    *,
    use_bf16: bool = True,
) -> dict[str, float]:
    """Compare rollout-captured conditions/history/patches against DenseSFT teacher-forced replay."""
    rows = build_replay_rows([rollout], dense_sft, replay_mode="latent_replay")
    device = dense_sft.device
    amp_enabled = bool(use_bf16 and device.type == "cuda")
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
        flow, _, starts, counts, _ = dense_sft.forward_acoustic_conditions(rows, require_stop_length=False)

    cond_replay = flow["cond"].detach().float().cpu()
    cond_rollout = rollout.behavior_condition.float().cpu()
    cond_diff = cond_replay - cond_rollout

    hist_replay = flow["latent_history"].detach().float().cpu()
    hist_rollout = rollout.behavior_history.float().cpu()
    hist_diff = hist_replay - hist_rollout

    target_replay = flow["target"].detach().float().cpu()
    target_rollout = rollout.gen_latent.float().cpu().reshape(target_replay.shape)
    first_patch_diff = (target_replay[0] - target_rollout[0]).abs().max().item()
    last_patch_diff = (target_replay[-1] - target_rollout[-1]).abs().max().item()

    rel_rms = (
        cond_diff.square().mean() / cond_rollout.square().mean().clamp_min(1e-12)
    ).sqrt().item()
    return {
        "prefix_start": int(starts[0]),
        "patch_count": int(counts[0]),
        "cond_max_abs": float(cond_diff.abs().max().item()),
        "cond_mean_abs": float(cond_diff.abs().mean().item()),
        "cond_rel_rms": float(rel_rms),
        "history_max_abs": float(hist_diff.abs().max().item()),
        "first_patch_max_abs": float(first_patch_diff),
        "last_patch_max_abs": float(last_patch_diff),
    }
