import numpy as np


def regions(x, gap_ms=120):
    """Energy VAD at 10 ms resolution. Keep brief intra-syllable closures."""
    frames = x[: len(x) // 160 * 160].reshape(-1, 160)
    if not len(frames):
        raise ValueError("Empty audio")
    rms = np.sqrt(np.mean(frames**2, axis=1))
    active = np.flatnonzero(rms > max(0.0003, np.percentile(rms, 95) * 0.04))
    if not len(active):
        raise ValueError("No speech")
    parts = np.split(active, np.flatnonzero((np.diff(active) - 1) * 10 >= gap_ms) + 1)
    return [[int(p[0] * 10), int((p[-1] + 1) * 10)] for p in parts]


def rate(x, stamps, gap_ms):
    spans = regions(x, gap_ms)
    # Ignore isolated leading/trailing transients outside the aligned utterance.
    spans = [(a, b) for a, b in spans if a < stamps[-1][1] and b > stamps[0][0]]
    if not spans:
        raise ValueError("Alignment outside speech")
    seconds = sum(b - a for a, b in spans) / 1000
    pauses = [b[0] - a[1] for a, b in zip(spans, spans[1:])]
    return dict(
        active_seconds=seconds,
        rate=len(stamps) / seconds,
        overall_rate=len(stamps) * 16000 / len(x),
        spans=spans,
        pauses_ms=pauses,
    )
