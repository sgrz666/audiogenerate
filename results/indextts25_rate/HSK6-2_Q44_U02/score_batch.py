from pathlib import Path
import os
import time
import sys

import runpy
from prosody_pipeline.reference.rate_analyzer import regions
from prosody_pipeline.utils import audio, save

root = Path.cwd()


def details(f):
    x = audio(f)
    spans = regions(x, 120)
    active = sum(b - a for a, b in spans) / 1000
    return {
        "active_seconds": active,
        "active_cps": 385 / active,
        "pause_seconds": sum(b[0] - a[1] for a, b in zip(spans, spans[1:])) / 1000,
    }


for tag in sys.argv[1:]:
    directory = root / tag
    deadline = time.monotonic() + 480
    while not (directory / "index.json").is_file():
        if time.monotonic() > deadline:
            raise TimeoutError(tag)
        time.sleep(2)
    os.chdir(directory)
    for f in ("input.txt", "gt.wav", "ref.wav"):
        if not Path(f).exists():
            os.link(root / f, f)
    runpy.run_path(str(root / "score_index.py"))
    print(tag, details("index.wav"), flush=True)
    save("timing.json", details("index.wav"))
    os.chdir(root)
save(
    "control_timing.json",
    dict(gt=details("gt.wav"), base=details(Path(os.environ["IX"]) / "index.wav")),
)
