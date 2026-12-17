"""Score the generated artifacts in the evaluation environment."""

from pathlib import Path
import os
import sys
import hashlib
import time
import numpy as np
import soundfile as sf
import pyloudnorm as pyln
from scipy.signal import resample_poly
from common import J, save, read

os.chdir(os.environ["NEW"])
from measure import asr, emb, cer, spoken, cosine, mono, regions, spec, center  # noqa: E402
from audit import signal  # noqa: E402

mode = sys.argv[1]
anchor = (
    Path(os.environ["S"])
    / "audit/experimental_adaptation_native/audio/HSK5-3_Q13_U02.wav"
)


def wave(f):
    x, sr = sf.read(f, dtype="float32")
    assert x.ndim == 1 and len(x) and np.isfinite(x).all()
    return (
        x
        if sr == 44100
        else resample_poly(x, 44100 // np.gcd(sr, 44100), sr // np.gcd(sr, 44100))
    )


def clip(f):
    y, s = sf.read(f, dtype="float32")
    return dict(
        file=f.name,
        seconds=len(y) / s,
        full_scale=int(sum(abs(y) >= 32767 / 32768)),
        peak=float(abs(y).max()),
        sha=hashlib.sha256(f.read_bytes()).hexdigest(),
    )


def listen(f):
    y, s = sf.read(f, dtype="float32")
    meter = pyln.Meter(s)
    y = y * min(0.95 / max(abs(y)), 10 ** ((-21 - meter.integrated_loudness(y)) / 20))
    dest = f.with_name(f.stem + "_listen.wav")
    sf.write(dest, y, s, subtype="PCM_16")
    return dict(**clip(dest), lufs=float(meter.integrated_loudness(sf.read(dest)[0])))


b = emb(wave(anchor))


def analyze(x, target):
    z = mono(x, 44100)
    transcript = asr(z)
    v = emb(x)
    sp = regions(z)
    f = spec(x)
    return dict(
        text=target,
        asr=transcript,
        cer=cer(target, transcript),
        delta_chars=len(spoken(transcript)) - len(spoken(target)),
        speaker_gt=cosine(v, g),
        speaker_ref=cosine(v, r),
        speaker_b=cosine(v, b),
        cps=len(spoken(target)) * 44100 / len(x),
        pauses=[q[0] - p[1] for p, q in zip(sp, sp[1:])],
        lf_tail=float(f[-1, 0]),
        lf_change=float(f[-1, 0] - f[0, 0]),
        lufs=signal(x)["lufs"],
    )


def check(d, name, meta):
    audio = d / (name + ".wav")
    x = wave(audio)
    parts = meta["parts"]
    raw = []
    if len(parts) > 1:
        for j, t in enumerate(parts):
            p = d / f"{name}_{j:02d}.wav"
            raw.append(dict(**clip(p), **analyze(wave(p), t)))
    target = case["gt"]["text"]
    if len(parts) > 1:
        offsets = np.cumsum([0] + [item["seconds"] + 0.2 for item in raw[:-1]])
        cuts = [round((t - 0.1) * 44100) if t else 0 for t in offsets] + [len(x)]
        slices = [x[a:c] for a, c in zip(cuts, cuts[1:])]
        transcript = "".join(asr(mono(y, 44100)) for y in slices)
        v = np.mean([emb(y) for y in slices], axis=0)
        spans = regions(mono(x, 44100))
        m = dict(
            text=target,
            asr=transcript,
            cer=cer(target, transcript),
            delta_chars=len(spoken(transcript)) - len(spoken(target)),
            speaker_gt=cosine(v, g),
            speaker_ref=cosine(v, r),
            speaker_b=cosine(v, b),
            cps=len(spoken(target)) * 44100 / len(x),
            pauses=[q[0] - p[1] for p, q in zip(spans, spans[1:])],
            lf_tail=float(np.median([item["lf_tail"] for item in raw])),
            lf_change=float(np.median([item["lf_change"] for item in raw])),
            lufs=signal(x)["lufs"],
        )
    else:
        m = analyze(x, target)
    m.update(clip(audio), raw=raw, listen=listen(audio))
    return m


dest = J / mode / "listen"
deadline = time.time() + 1200
while True:
    for d in sorted(dest.glob("HSK*")):
        case = read(d / "case.json")
        info = d / "metrics.json"
        scores = read(info) if info.exists() else {}
        keys = [
            k
            for k in ["base", "gpt", "cfm", "both"]
            if (d / (k + ".json")).exists() and k not in scores
        ]
        if not keys:
            continue
        gt = wave(d / "gt.wav")
        ref = wave(d / "ref.wav")
        g = center if case["gt"]["level"] == 6 else emb(gt)
        r = emb(ref)
        if not scores:
            scores["gt"] = dict(
                **clip(d / "gt.wav"),
                listen=listen(d / "gt.wav"),
                speaker_b=cosine(g, b),
                speaker_ref=cosine(g, r),
                cps=len(spoken(case["gt"]["text"])) * 44100 / len(gt),
            )
            scores["ref"] = dict(
                **clip(d / "ref.wav"),
                listen=listen(d / "ref.wav"),
                speaker_b=cosine(r, b),
            )
        for name in keys:
            m = check(d, name, read(d / (name + ".json")))
            scores[name] = m
            save(info, scores)
            print(
                d.name,
                name,
                m["cer"],
                m["speaker_gt"],
                m["speaker_b"],
                m["cps"],
                flush=True,
            )
    count = sum(len(read(f)) - 2 for f in dest.glob("*/metrics.json"))
    if count >= int(sys.argv[2]) or time.time() > deadline:
        break
    time.sleep(3)
