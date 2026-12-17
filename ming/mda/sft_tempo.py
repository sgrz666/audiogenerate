"""Apply one pitch-preserving tempo adjustment to each raw slow-label take."""

import json
import math
import subprocess
import time
from pathlib import Path


def tempo(source, ref):
    if (
        not source
        or not ref
        or not all(v > 0 and math.isfinite(v) for v in [*source, *ref])
    ):
        raise ValueError("Invalid character durations")
    return (sum(source) / len(source)) / (sum(ref) / len(ref))


if __name__ == "__main__":
    rows = {r["id"]: r for r in json.loads(Path("rows.json").read_text())}
    for _ in range(360):
        processed = 0
        for p in sorted(Path("results").glob("*/slow.metrics.json")):
            f = p.parent
            dst = f / "matched.wav"
            if dst.exists():
                processed += 1
                continue
            src = json.loads(p.read_text())
            m = json.loads((f / "source.json").read_text())
            ref = rows[m["reference"]]
            if not src.get("ms"):
                print("alignment failed", f, flush=True)
                processed += 1
                continue
            factor = tempo(src["ms"], ref["ms"])
            cmd = [
                "ffmpeg",
                "-nostdin",
                "-n",
                "-loglevel",
                "error",
                "-i",
                str(f / "slow.wav"),
                "-af",
                f"rubberband=tempo={factor:.10f}:pitch=1",
                "-c:a",
                "pcm_f32le",
                str(dst),
            ]
            subprocess.run(cmd, check=True)
            (f / "matched.plan.json").write_text(
                json.dumps(
                    dict(
                        tempo=factor, ref_ms=ref["ms"], source_ms=src["ms"], command=cmd
                    )
                )
            )
            print(f, factor, flush=True)
            processed += 1
        if processed == 18:
            break
        time.sleep(2)
