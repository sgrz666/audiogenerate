import numpy as np

from ..planner.schema import spoken
from ..reference.rate_analyzer import rate
from .prosody_metrics import acoustics, emphasis


def cer(text, hyp):
    a, b = spoken(text).lower(), spoken(hyp).lower()
    row = list(range(len(b) + 1))
    for i, c in enumerate(a, 1):
        new = [i]
        for j, d in enumerate(b, 1):
            new.append(min(row[j] + 1, new[-1] + 1, row[j - 1] + int(c != d)))
        row = new
    return row[-1] / max(1, len(a))


def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10))


def inspect_audio(analyzer, x, row, profile, cfg):
    from ..reference.speaker_encoder import independent

    if len(x) < 6400 or not np.isfinite(x).all() or not np.any(x):
        raise ValueError("Invalid waveform")
    text = spoken(row["normalized_text"])
    hyp = analyzer.recognize(x)
    if not spoken(hyp):
        raise ValueError("No recognizable speech")
    stamps = analyzer.align(x, text)
    stats = rate(x, stamps, cfg["vad_gap_ms"])
    similarity = cosine(independent(analyzer.eres, x), np.asarray(profile["eres"]))
    return dict(
        **stats,
        **acoustics(x),
        recognized=hyp,
        cer=cer(text, hyp),
        length_delta=len(spoken(hyp)) - len(text),
        clipped_fraction=float(np.mean(abs(x) >= 0.999)),
        similarity=similarity,
        stamps=stamps,
        peak=float(abs(x).max()),
        deviation=stats["rate"] / row["target_rate"] - 1,
        emphasis={w: emphasis(x, stamps, text, spoken(w)) for w in row["emphasis"]},
    )
