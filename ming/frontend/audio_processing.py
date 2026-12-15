"""Waveform postprocessing shared by the dense and Tiny inference APIs."""

import unicodedata

import torch

# Trailing-silence trim, matching the reference implementation's defaults.
SILENCE_FRAME_SECONDS = 0.1
SILENCE_THRESHOLD = 1e-3
SILENCE_TAIL_SECONDS = 0.3

# HSK punctuation pause targets (seconds), centered inside the compliant bands
# defined in `sft/rl/rewards.py` (`PUNCTUATION_PAUSES`).
HSK_PAUSE_SECONDS = {
    "、": 0.18,
    ",": 0.28,
    "，": 0.28,
    ":": 0.32,
    "：": 0.32,
    ";": 0.36,
    "；": 0.36,
    "。": 0.45,
    ".": 0.45,
    "?": 0.45,
    "？": 0.45,
    "!": 0.45,
    "！": 0.45,
    "…": 0.38,
}
DEFAULT_SEGMENT_PAUSE_SECONDS = 0.30
_TRAILING_CLOSERS = "”’\"'」』》〉）】)] \t\r\n"


def trim_trailing_silence(
    speech,
    sample_rate,
    threshold=SILENCE_THRESHOLD,
    tail_seconds=SILENCE_TAIL_SECONDS,
):
    """Cut the trailing silence, keeping a fixed tail.

    The model keeps emitting near-silent frames after the utterance ends, and
    how many it emits varies per fragment. This is the non-streaming
    equivalent of the reference implementation's silence holder: scan 0.1 s
    frames backwards for the last one above ``threshold`` and keep
    ``tail_seconds`` beyond it.
    """
    if speech.numel() == 0:
        return speech

    frame = int(sample_rate * SILENCE_FRAME_SECONDS)
    tail = int(sample_rate * tail_seconds)
    if frame <= 0 or speech.shape[-1] < frame:
        return speech[..., :tail]

    # Drop the sub-frame remainder, as the reference does before unfolding.
    num_frames = (speech.shape[-1] - frame) // frame + 1
    speech = speech[..., :num_frames * frame]

    scores = speech.unfold(-1, frame, frame).abs().mean(dim=-1)
    scores = scores.mean(dim=list(range(scores.dim() - 1)))

    index = int(scores.shape[0]) - 1
    while index >= 0 and scores[index] <= threshold:
        index -= 1
    if index < 0:
        # Silent throughout; emit the fixed tail rather than nothing.
        return speech[..., :tail]
    return speech[..., :index * frame + frame + tail]


def pause_seconds_for_fragment(
    fragment,
    *,
    pause_map=None,
    default_pause=DEFAULT_SEGMENT_PAUSE_SECONDS,
    exam_type=None,
):
    """Return the HSK target pause duration after ``fragment``."""
    table = HSK_PAUSE_SECONDS if pause_map is None else pause_map
    stripped = str(fragment).rstrip(_TRAILING_CLOSERS)
    pause = float(default_pause)
    if stripped:
        ch = stripped[-1]
        if ch in table:
            pause = float(table[ch])
        else:
            norm = unicodedata.normalize("NFKC", ch)
            if norm in table:
                pause = float(table[norm])
    if exam_type in {"dialogue", "listening_question"}:
        pause *= 1.10
    return max(0.0, pause)


def trim_edge_silence(
    speech,
    sample_rate,
    *,
    threshold=SILENCE_THRESHOLD,
    frame_seconds=0.02,
    head_pad_seconds=0.03,
    tail_pad_seconds=0.04,
    trim_head=True,
    trim_tail=True,
):
    """Trim excessive leading/trailing silence while keeping safe acoustic pads.

    Returns ``(trimmed_waveform, actual_head_pad_samples, actual_tail_pad_samples)``
    so callers can insert only the remaining silence needed to hit a target pause.
    """
    total = int(speech.shape[-1])
    if total == 0:
        return speech, 0, 0

    frame = max(1, int(round(sample_rate * frame_seconds)))
    if total < frame:
        return speech, 0, 0

    usable = (total // frame) * frame
    scores = speech[..., :usable].unfold(-1, frame, frame).abs().mean(dim=-1)
    if scores.dim() > 1:
        scores = scores.mean(dim=list(range(scores.dim() - 1)))

    active = torch.nonzero(scores > threshold, as_tuple=False).reshape(-1)
    if active.numel() == 0:
        fallback = min(total, max(1, int(round(sample_rate * tail_pad_seconds))))
        return speech[..., :fallback], 0, fallback

    first_active = int(active[0].item()) * frame
    last_active_end = min(total, (int(active[-1].item()) + 1) * frame)

    if trim_head:
        head_pad = max(0, int(round(sample_rate * head_pad_seconds)))
        start = max(0, first_active - head_pad)
    else:
        start = 0

    if trim_tail:
        tail_pad = max(0, int(round(sample_rate * tail_pad_seconds)))
        end = min(total, last_active_end + tail_pad)
    else:
        end = total

    if end <= start:
        return speech[..., :min(total, frame)], 0, 0

    actual_head = max(0, first_active - start)
    actual_tail = max(0, end - last_active_end)
    return speech[..., start:end], actual_head, actual_tail


def _apply_edge_fade(speech, fade_samples):
    """Apply a short linear fade-in/out to prevent clicks at stitch boundaries."""
    length = int(speech.shape[-1])
    n = min(int(fade_samples), length // 2)
    if n <= 1:
        return speech
    out = speech.clone()
    ramp = torch.linspace(0.0, 1.0, n, device=out.device, dtype=out.dtype)
    out[..., :n] = out[..., :n] * ramp
    out[..., -n:] = out[..., -n:] * ramp.flip(0)
    return out


def concat_chunks_with_pauses(
    chunks,
    fragments,
    sample_rate,
    *,
    pause_map=None,
    default_pause=DEFAULT_SEGMENT_PAUSE_SECONDS,
    exam_type=None,
    fade_seconds=0.005,
    threshold=SILENCE_THRESHOLD,
    head_pad_seconds=0.03,
    tail_pad_seconds=0.04,
    final_tail_seconds=0.15,
    trim_edges=True,
    return_pauses=False,
):
    """Stitch per-sentence waveforms with punctuation-aware HSK pauses."""
    if not chunks:
        raise ValueError("chunks must be non-empty")
    if len(chunks) != len(fragments):
        raise ValueError(
            f"chunks ({len(chunks)}) and fragments ({len(fragments)}) must match"
        )

    fade_samples = max(0, int(round(sample_rate * fade_seconds)))
    last_index = len(chunks) - 1
    prepared = []
    for idx, chunk in enumerate(chunks):
        if trim_edges:
            trimmed, head_pad, tail_pad = trim_edge_silence(
                chunk,
                sample_rate,
                threshold=threshold,
                head_pad_seconds=head_pad_seconds,
                tail_pad_seconds=final_tail_seconds if idx == last_index else tail_pad_seconds,
                trim_head=idx > 0,
                trim_tail=True,
            )
        else:
            trimmed, head_pad, tail_pad = chunk, 0, 0
        if len(chunks) > 1:
            trimmed = _apply_edge_fade(trimmed, fade_samples)
        prepared.append((trimmed, head_pad, tail_pad))

    if len(prepared) == 1:
        waveform = prepared[0][0]
        return (waveform, []) if return_pauses else waveform

    pieces = []
    applied_pauses = []
    for idx, (trimmed, _, tail_pad) in enumerate(prepared):
        pieces.append(trimmed)
        if idx == last_index:
            break
        next_head_pad = prepared[idx + 1][1]
        target_s = pause_seconds_for_fragment(
            fragments[idx],
            pause_map=pause_map,
            default_pause=default_pause,
            exam_type=exam_type,
        )
        target_samples = int(round(sample_rate * target_s))
        gap_samples = max(0, target_samples - tail_pad - next_head_pad)
        if gap_samples > 0:
            silence_shape = (*trimmed.shape[:-1], gap_samples)
            pieces.append(
                torch.zeros(silence_shape, device=trimmed.device, dtype=trimmed.dtype)
            )
        applied_pauses.append((tail_pad + gap_samples + next_head_pad) / float(sample_rate))

    waveform = torch.cat(pieces, dim=-1)
    return (waveform, applied_pauses) if return_pauses else waveform
