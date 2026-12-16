import subprocess
import numpy as np


def stretch(x, sr, spans, tempo):
    """Process speech islands separately to avoid shifting phones across pauses."""
    ranges = [(round(a * sr / 1000), round(b * sr / 1000)) for a, b in spans]
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-f",
        "f32le",
        "-ar",
        str(sr),
        "-ac",
        "1",
        "-i",
        "pipe:0",
        "-af",
        f"rubberband=tempo={tempo}:pitch=1",
        "-f",
        "f32le",
        "pipe:1",
    ]
    parts = []
    end = 0
    for a, b in ranges:
        if b - a < sr * 0.35:
            continue
        result = subprocess.run(
            cmd,
            input=x[a:b].astype("<f4").tobytes(),
            capture_output=True,
            check=True,
            timeout=60,
        )
        y = np.frombuffer(result.stdout, "<f4")
        if not len(y):
            raise ValueError("Empty stretch output")
        parts.extend([x[end:a], y])
        end = b
    return np.concatenate([*parts, x[end:]])
