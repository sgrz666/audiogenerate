import numpy as np


def acoustics(x):
    import pyloudnorm as pyln

    loudness = pyln.Meter(16000).integrated_loudness(x)
    if not np.isfinite(loudness):
        raise ValueError("Invalid loudness")
    return dict(lufs=float(loudness), f0=pitch(x))


def pitch(x):
    if len(x) < 640:
        return None
    frames = np.lib.stride_tricks.sliding_window_view(x, 640)[::320]
    frames = frames[np.mean(frames**2, axis=1) > 1e-5]
    if not len(frames):
        return None
    spectrum = np.fft.rfft(
        (frames - frames.mean(axis=1, keepdims=True)) * np.hanning(640), n=1280
    )
    ac = np.fft.irfft(abs(spectrum) ** 2)
    lag = np.argmax(ac[:, 40:240], axis=1) + 40
    good = ac[np.arange(len(ac)), lag] > 0.35 * ac[:, 0]
    return float(np.median(16000 / lag[good])) if good.any() else None


def emphasis(x, stamps, text, word):
    idx = text.find(word)
    if idx < 0:
        return None

    def features(i):
        a, b = stamps[i]
        clip = x[a * 16 : b * 16]
        return (b - a, float(10 * np.log10(np.mean(clip**2) + 1e-10)), pitch(clip))

    stop = idx + len(word)
    target = [features(i) for i in range(idx, stop)]
    nearby = [
        features(i)
        for i in range(max(0, idx - 2), min(len(text), stop + 2))
        if not idx <= i < stop
    ]

    def avg(arr, j):
        vals = [v[j] for v in arr if v[j] is not None]
        return float(np.mean(vals)) if vals else None

    result = {}
    for j, k in enumerate(("duration_ms", "energy_db", "f0_hz")):
        a, b = avg(target, j), avg(nearby, j)
        result[k] = a - b if a is not None and b is not None else None
    return result
