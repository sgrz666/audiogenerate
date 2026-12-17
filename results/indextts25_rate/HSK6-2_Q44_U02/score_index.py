from pathlib import Path
import os
import sys
import hashlib
import difflib
import numpy as np
import soundfile as sf
import pyloudnorm as pyln
from scipy.signal import resample_poly
from funasr import AutoModel

sys.path.insert(0, os.environ["NEW"])
from audit import evaluate
from measure import (
    parts,
    spoken,
    mono,
    save,
    read,
    regions,
    emb,
    cosine,
    center,
    er,
    cer,
)

info = read("index.json")
text = Path("input.txt").read_text().strip()
assert spoken(text) == spoken("".join(parts))
assert spoken(text) == spoken("".join(info["parts"]))
fa = AutoModel(
    model=str(Path(os.environ["FA_ZH"]).resolve()),
    device="cpu",
    disable_update=True,
    disable_pbar=True,
    ncpu=2,
)


def wav(name):
    x, s = sf.read(name, dtype="float32")
    assert s == 22050 and np.isfinite(x).all()
    return resample_poly(x, 2, 1).astype("float32")


native = []
at = []
offset = 0
for n, t in enumerate(info["parts"], 1):
    f = f"index_{n:02d}.wav"
    y = wav(f)
    z = mono(y, 44100)
    stamps = fa.generate(input=(z, spoken(t)), data_type=("sound", "text"))[0][
        "timestamp"
    ]
    print(n, len(stamps), len(spoken(t)), flush=True)
    assert len(stamps) == len(spoken(t))
    at.extend([(a / 1000 + offset, b / 1000 + offset) for a, b in stamps])
    offset += len(y) / 44100 + info["options"]["interval_silence"] / 1000
    native.append(dict(file=f, **evaluate(y, t)))
x = wav("index.wav")
spans = regions(mono(x, 44100), 80)
gaps = [(a[1] / 1000, b[0] / 1000) for a, b in zip(spans, spans[1:])]
bounds = [0.0]
for k in np.cumsum([len(spoken(s)) for s in parts])[:-1]:
    left, right = at[k - 1][1], at[k][0]
    mid = (left + right) / 2
    nearby = [
        (a + b) / 2
        for a, b in gaps
        if a <= right + 0.09 and b >= left - 0.09 and abs((a + b) / 2 - mid) < 0.28
    ]
    bounds.append(min(nearby, key=lambda a: abs(a - mid)) if nearby else mid)
bounds.append(len(x) / 44100)
assert all(b > a for a, b in zip(bounds, bounds[1:]))
clips = [x[round(a * 44100) : round(b * 44100)] for a, b in zip(bounds, bounds[1:])]
rows = [evaluate(c, t) for c, t in zip(clips, parts)]
v = np.mean([emb(c) for c in clips], axis=0)
heard = "".join(r["asr"] for r in rows)


def mismatches(a, b):
    a, b = spoken(a), spoken(b)
    return [
        (i, a[i:j], b[k:end])
        for op, i, j, k, end in difflib.SequenceMatcher(
            None, a, b, autojunk=False
        ).get_opcodes()
        if op != "equal"
    ]


raw, s = sf.read("index.wav", dtype="float32")
meter = pyln.Meter(s)
gain = min(0.95 / max(abs(raw)), 10 ** ((-21 - meter.integrated_loudness(raw)) / 20))
sf.write("index_listen.wav", raw * gain, s, subtype="PCM_16")
listen, _ = sf.read("index_listen.wav")
speech = regions(mono(raw, s), 120)
stats = dict(
    chars=len(spoken(text)),
    seconds=len(raw) / s,
    overall_cps=len(spoken(text)) * s / len(raw),
    sim_gt=cosine(v, center),
    sim_ref=cosine(v, er),
    cer=cer(text, heard),
    differences=mismatches(text, heard),
    native_cer=cer(text, "".join(r["asr"] for r in native)),
    median_tail=float(np.median([r["lf_tail"] for r in rows])),
    median_rise=float(np.median([r["lf_delta"] for r in rows])),
    peak=float(abs(raw).max()),
    full_scale=int(np.count_nonzero(abs(raw) >= 32767 / 32768)),
    lufs=float(meter.integrated_loudness(raw)),
    listen_lufs=float(meter.integrated_loudness(listen)),
    listen_peak=float(abs(listen).max()),
    pauses_ms=[b[0] - a[1] for a, b in zip(speech, speech[1:])],
)
print(stats, flush=True)
save(
    "evaluation.json",
    dict(
        summary=stats,
        positions=bounds,
        native=native,
        aligned=rows,
        sha256={
            w: hashlib.sha256(Path(w).read_bytes()).hexdigest()
            for w in ("gt.wav", "ref.wav", "index.wav")
        },
    ),
)
