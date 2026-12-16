import numpy as np
import torch


def audible_padding(samples, sr):
    """Count residual quiet frames without deleting low-energy consonants."""
    frame = round(0.01 * sr)
    n = len(samples) // frame
    if not n:
        return 0
    levels = np.mean(abs(samples[: n * frame].reshape(n, frame)), axis=1)
    active = np.flatnonzero(levels >= 0.003)
    return int(active[0]) * frame if len(active) else 0


def join(waves, plan, sr):
    from frontend.audio_processing import trim_edge_silence, _apply_edge_fade

    pieces = []
    last = 0
    boundaries = []
    length = 0
    for i, wave in enumerate(waves):
        chunk, head, tail = trim_edge_silence(torch.from_numpy(wave)[None], sr)
        faded = _apply_edge_fade(chunk, round(0.005 * sr))[0].numpy()
        head = max(head, audible_padding(faded, sr))
        tail = max(tail, audible_padding(faded[::-1], sr))
        if i:
            target = plan[i - 1]["pause_after_ms"]
            gap = max(0, round(target * sr / 1000) - last - head)
            pieces.append(np.zeros(gap, np.float32))
            boundaries.append(
                dict(
                    target_ms=target,
                    start=length - last,
                    end=length + gap + head,
                    inserted_ms=1000 * gap / sr,
                )
            )
            length += gap
        pieces.append(faded)
        length += chunk.shape[-1]
        last = tail
    pieces.append(
        np.zeros(
            max(0, round(plan[-1]["pause_after_ms"] * sr / 1000) - last), np.float32
        )
    )
    y = np.concatenate(pieces)
    measure_pauses(y, boundaries, sr)
    return y, boundaries


def measure_pauses(y, boundaries, sr):
    for boundary in boundaries:
        mid = (boundary["start"] + boundary["end"]) // 2
        frame = round(sr * 0.01)
        a = b = mid
        while a >= frame and np.mean(abs(y[a - frame : a])) < 0.003:
            a -= frame
        while b + frame <= len(y) and np.mean(abs(y[b : b + frame])) < 0.003:
            b += frame
        boundary["measured_ms"] = round((b - a) * 1000 / sr)
