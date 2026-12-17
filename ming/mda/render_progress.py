"""Reuse the archived baseline, speaker audio and reference-derived plan byte for byte."""

import json
import random
import shutil
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from mda.progress import ARControl, Progress
from ming_tts import MingTTS
from safetensors.torch import load_file

split, mode = sys.argv[1:]
strength, cap = {
    "stop": (1.0, 0.0),
    "p1": (1.0, 0.08),
    "p3": (3.0, 0.15),
    "short": (3.0, 0.15),
}[mode]
rows = {r["id"]: r for r in json.loads(Path("rows.json").read_text())}
tts = MingTTS("base", text_normalization=False)
model = Progress().cuda().eval()
model.load_state_dict(load_file("progress.safetensors"))
for src in sorted(Path("../guard/results").iterdir()):
    if rows[src.name]["split"] != split:
        continue
    f = Path("results") / src.name
    f.mkdir(parents=True, exist_ok=True)
    for n in (
        "source.json",
        "gt.wav",
        "ref.wav",
        "A.metrics.json",
        "A.wav",
        "B1_0.15.plan.json",
    ):
        if not (f / n).exists():
            shutil.copyfile(src / n, f / n)
    meta = json.loads((f / "source.json").read_text())
    base = json.loads((f / "A.metrics.json").read_text())
    ms = json.loads((f / "B1_0.15.plan.json").read_text())["ms"]
    lead_tail = max(0, round(base["seconds"] * 1000) - sum(base["ms"]))
    total = max(5, round((sum(ms) + lead_tail) / 80))
    if mode == "short":
        total = max(5, round(total * 0.7))
    ar = ARControl(model, total, len(ms), strength, cap)
    path = f / (mode + ".wav")
    if path.exists():
        continue
    trace = []

    def control(z, step):
        out, b = ar(z, step)
        trace.append([float((out - z).float().norm() / z.float().norm()), float(b)])
        return out, b

    random.seed(1217)
    np.random.seed(1217)
    torch.manual_seed(1217)
    y = tts.synthesize(
        task="TTS",
        text=meta["text"],
        prompt_wav_path=str(f / "ref.wav"),
        use_spk_emb=True,
        cfg=2.0,
        sigma=0.25,
        temperature=0.0,
        raw_text=True,
        max_decode_steps=180,
        trim_silence=False,
        pause_mode="none",
        ar_control=control,
    )
    (f / (mode + ".plan.json")).write_text(
        json.dumps(dict(ms=ms, steps=total, strength=strength, limit=cap, trace=trace))
    )
    sf.write(path, y.flatten().float().cpu().numpy(), tts.sample_rate, subtype="FLOAT")
    print(path, len(trace), total, flush=True)
