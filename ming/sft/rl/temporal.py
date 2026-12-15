"""Auxiliary real-recording supervision. The duration head is discarded at export."""

import math
import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from sft.losses import stop_statistics, global_means


def temporal_objective(network, hidden, starts, counts, boundaries, weights):
    # At start-1 the causal AR has only seen the prompt and text, never the target.
    prefix = torch.stack([hidden[i, s - 1] for i, s in enumerate(starts)])
    duration = network.duration_head(prefix.float()).flatten()
    truth = duration.new_tensor(counts).log()
    dur = F.smooth_l1_loss(duration, truth)
    sequence = pad_sequence(
        [hidden[i, s - 1 : s + n] for i, (s, n) in enumerate(zip(starts, counts))], batch_first=True
    )
    labels = torch.full(sequence.shape[:2], -100, device=hidden.device, dtype=torch.long)
    boundary_losses = []
    for i, n in enumerate(counts):
        labels[i, : n - 3] = 0
        labels[i, n] = 1
        if boundaries[i] is not None:
            targets = boundaries[i]
            if len(targets) != n:
                raise ValueError("Boundary mask length must equal real recording patch count")
            y = duration.new_tensor(targets)
            known = y >= 0
            if known.any():
                logits = network.boundary_head(sequence[i, :n].float()).flatten()
                boundary_losses.append(F.binary_cross_entropy_with_logits(logits[known], y[known]))
    p, pc, neg, nc = stop_statistics(network.stop_head(sequence), labels)
    pos, negative = global_means([p, neg], [pc, nc])
    stop = (pos + negative) / 2
    boundary = torch.stack(boundary_losses).mean() if boundary_losses else dur.new_zeros(())
    total = weights["duration"] * dur + weights["stop"] * stop + weights["boundary"] * boundary
    return total, dict(
        duration_loss=dur.detach(),
        stop_loss=stop.detach(),
        boundary_loss=boundary.detach(),
        boundary_recordings=len(boundary_losses),
        duration_mae_patches=(duration.detach().exp() - truth.exp()).abs().mean(),
        auxiliary_loss=total.detach(),
    )


def recording_auxiliary(dense, cases, replay_rows, group_size, weights):
    from sft.data import load_audio
    from sft.rl.rewards import mono_16k, energy_regions

    rows, boundaries = [], []
    rate = dense.network.audio.config.sample_rate
    patch = dense.network.patch_size
    for i, case in enumerate(cases):
        if case.get("split") != "train" or not case.get("audio"):
            raise ValueError("Auxiliary supervision requires train-split human audio")
        wave = load_audio(case["audio"], rate)
        latent = dense.encode(wave).float()
        n = math.ceil(len(latent) / patch)
        rows.append(dict(replay_rows[i * group_size], _latent=latent, _steps=n, _valid_frames=len(latent)))
        # Acoustic speech/silence transitions only. No assumed word boundaries.
        speech = energy_regions(mono_16k(wave, rate))
        mask = None
        if speech and weights["boundary"]:
            mask = [0.0] * n
            for start, end in speech:
                for t in (start, end):
                    mask[min(n - 1, int(t * n * rate / len(wave)))] = 1.0
        boundaries.append(mask)
    _, hidden, starts, counts, _ = dense.forward_acoustic_conditions(rows)
    return temporal_objective(dense.network, hidden, starts, counts, boundaries, weights)
