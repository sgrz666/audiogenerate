from pathlib import Path
import os
from funasr import AutoModel
import numpy as np
import soundfile as sf
from prosody_pipeline.reference.rate_analyzer import regions
from prosody_pipeline.planner.schema import spoken
from prosody_pipeline.utils import mono, read, save

fa = AutoModel(
    model=os.environ["FA_ZH"],
    device="cpu",
    disable_update=True,
    disable_pbar=True,
    ncpu=2,
)
base = Path("active")
info = read(base / "index.json")
g = read("rates.json")["group"]
x, s = sf.read(base / "index.wav", dtype="int16")
r = regions(mono(x.astype("float32") / 32768, s), 120)
target = (
    len(spoken("".join(info["parts"]))) * (g["duration"] - g["active"]) / g["chars"]
)
need = round((target - len(x) / s + sum(b - a for a, b in r) / 1000) * s)
edges = []
choices = []
pos = 0
interval = round(s * 0.2)
for idx, t in enumerate(info["parts"]):
    n = sf.info(base / f"index_{idx + 1:02d}.wav").frames
    edges.append((pos, pos + n))
    v = mono(x[pos : pos + n].astype("float32") / 32768, s)
    ts = fa.generate(input=(v, spoken(t)), data_type=("sound", "text"))[0]["timestamp"]
    assert len(ts) == len(spoken(t))
    spans = regions(v, 100)
    gaps = [(a[1], b[0]) for a, b in zip(spans, spans[1:])]
    for j, punct in enumerate(t):
        if punct not in ".,，。?!？！":
            continue
        k = len(spoken(t[:j]))
        if k == len(ts):
            if idx + 1 < len(info["parts"]):
                choices.append((idx, pos + n, punct))
            continue
        q = (ts[k - 1][1] + ts[k][0]) / 2
        found = [(a, b) for a, b in gaps if a - 100 <= q <= b + 100]
        if not found:
            continue
        a, b = min(found, key=lambda gap: abs(sum(gap) / 2 - q))
        mid = pos + round((a + b) * s / 2000)
        if choices and mid - choices[-1][1] < s * 0.3:
            continue
        choices.append((idx, mid, punct))
    pos += n + interval
assert edges[-1][1] == len(x)
w = np.array([1.3 if p == "." else 1 for _, _, p in choices])
sizes = np.rint(need * w / w.sum()).astype(int)
print(len(choices), target, need / s, max(sizes) / s)
assert min(sizes) > 0 and max(sizes) < s * 0.65
out = Path("pause")
out.mkdir()
waves = []
log = []
for i, (a, b) in enumerate(edges):
    parts = []
    prev = a
    for (ix, j, p), length in zip(choices, sizes):
        if i != ix:
            continue
        segment = x[prev:j].copy()
        if j < b:
            nfade = round(s * 0.005)
            segment[-nfade:] = np.rint(segment[-nfade:] * np.linspace(1, 0, nfade))
            x[j : j + nfade] = np.rint(x[j : j + nfade] * np.linspace(0, 1, nfade))
        parts.extend([segment, np.zeros(length, dtype="int16")])
        prev = j
        log.append([i + 1, j / s, p, length / s])
    parts.append(x[prev:b])
    seg = np.concatenate(parts)
    sf.write(out / f"index_{i + 1:02d}.wav", seg, s)
    if i:
        waves.append(np.zeros(interval, dtype="int16"))
    waves.append(seg)
    info["durations"][i] = len(seg) / s
final = np.concatenate(waves)
sf.write(out / "index.wav", final, s)
info.update(
    seconds=len(final) / s,
    added_pauses=log,
    source="active",
    target_non_speech_seconds=target,
)
save(out / "index.json", info)
