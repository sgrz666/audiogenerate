"""Verify packaged audio and checkpoint integrity independently of the training machine."""

import hashlib
import json
import sys
from pathlib import Path
import soundfile as sf
import numpy as np

root = Path(sys.argv[1])


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check(d, entry):
    path = d / entry["file"]
    assert digest(path) == entry["sha"], path
    x, s = sf.read(path)
    assert (
        x.ndim == 1
        and np.isfinite(x).all()
        and abs(len(x) / s - entry["seconds"]) < 0.001
    ), path
    if "listen" in entry:
        check(d, entry["listen"])


summary = read(root / "summary.json")
assert len(summary["rows"]) == 51
for mode, models in summary["models"].items():
    for kind, info in models.items():
        assert digest(root / mode / kind / "best.pt") == info["sha256"]
        result = read(root / mode / kind / "result.json")
        assert result["off"] == result["initial"]
        assert result["best"] < result["base"]
records = chunks = 0
for p in root.glob("*/listen/HSK*/metrics.json"):
    ms = read(p)
    d = p.parent
    for k, v in ms.items():
        check(d, v)
        if k in ("gt", "ref"):
            continue
        records += 1
        for seg in v["raw"]:
            check(d, seg)
            chunks += 1
        assert all(
            metric in v
            for metric in (
                "asr",
                "cer",
                "speaker_gt",
                "speaker_b",
                "pauses",
                "lf_change",
            )
        )
assert (records, chunks) == (51, 28), (records, chunks)
print("Verified", records, "final outputs,", chunks, "raw chunks and 6 adapters.")
