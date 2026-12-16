"""Independent timestamp sanity check with known splices, plus human audit sheet."""

import csv
from pathlib import Path
from statistics import mean

import numpy as np
import soundfile as sf

from ..planner.schema import spoken
from ..reference.alignment import Analyzer
from ..utils import audio, read, save
from .generate import CASES


def trim(x):
    frames = x[: len(x) // 160 * 160].reshape(-1, 160)
    active = np.flatnonzero(np.mean(abs(frames), axis=1) > 0.003)
    return x[active[0] * 160 : (active[-1] + 1) * 160]


def main():
    a = Analyzer()
    root = Path("runs/pilot")
    audit = root / "alignment"
    audit.mkdir(exist_ok=True)
    results = []
    for ref in read("refs/refs.json"):
        voice = ref["voice_id"]
        for i in range(5):
            left, right = [
                trim(audio(root / voice / f"42-{j}-B.wav")) for j in (i, i + 1)
            ]
            text = spoken(CASES[i][0] + CASES[i + 1][0])
            n = len(spoken(CASES[i][0]))
            gap = 200 + 100 * i
            y = np.r_[
                np.zeros(2400), left, np.zeros(16 * gap), right, np.zeros(2400)
            ].astype(np.float32)
            name = f"{voice}-{i}.wav"
            sf.write(audit / name, y, 16000, subtype="FLOAT")
            stamps = a.align(y, text)
            for side, actual, pred in [
                ("end", 150 + len(left) / 16, stamps[n - 1][1]),
                ("start", 150 + len(left) / 16 + gap, stamps[n][0]),
            ]:
                results.append(
                    dict(
                        file=name,
                        text=text,
                        boundary=n,
                        side=side,
                        expected_ms=actual,
                        fa_ms=pred,
                        error_ms=abs(pred - actual),
                    )
                )
    save(
        audit / "results.json",
        dict(pairs=results, mae_ms=mean(r["error_ms"] for r in results)),
    )
    with (audit / "review.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["音频", "文本", "字序号", "起止", "人工时间毫秒"])
        for r in results:
            w.writerow(
                [
                    r["file"],
                    r["text"],
                    r["boundary"] + int(r["side"] == "start"),
                    r["side"],
                    "",
                ]
            )


if __name__ == "__main__":
    main()
