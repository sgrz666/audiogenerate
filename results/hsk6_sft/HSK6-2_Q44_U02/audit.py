"""Score raw clips, the actual stitched output and level-matched copies."""

import hashlib
import os
import time
from pathlib import Path
import numpy as np
import soundfile as sf
import pyloudnorm as pyln
from measure import (
    asr,
    mono,
    spoken,
    spec,
    emb,
    center,
    er,
    cosine,
    cer,
    regions,
    parts,
    save,
    read,
)


def signal(x):
    assert x.ndim == 1 and len(x) and np.isfinite(x).all()
    return dict(
        seconds=len(x) / 44100,
        peak=float(np.max(abs(x))),
        clipped=int(np.count_nonzero(abs(x) >= 1)),
        lufs=float(pyln.Meter(44100).integrated_loudness(x)),
    )


def evaluate(x, target):
    transcript = asr(mono(x, 44100))
    v = emb(x)
    spans = regions(mono(x, 44100))
    gaps = [b[0] - a[1] for a, b in zip(spans, spans[1:])]
    f = spec(x)
    return dict(
        **signal(x),
        target=target,
        asr=transcript,
        cer=cer(target, transcript),
        delta_chars=len(spoken(transcript)) - len(spoken(target)),
        cps=len(spoken(target)) * 44100 / len(x),
        gt_cos=cosine(v, center),
        ref_cos=cosine(v, er),
        pauses_ms=gaps,
        lf_tail=float(f[-1, 0]),
        lf_delta=float(f[-1, 0] - f[0, 0]),
    )


def load(path):
    x, sr = sf.read(path, dtype="float32")
    assert sr == 44100
    return x


def wait_for(path):
    timeout = time.monotonic() + 360
    while not path.is_file():
        if time.monotonic() > timeout:
            raise TimeoutError(path)
        time.sleep(2)


if __name__ == "__main__":
    trial = Path("../hsk6_q44_sft")
    preliminary = {}
    for path in sorted(trial.glob("cfg*_??.wav")):
        n = int(path.stem.split("_")[-1])
        preliminary[path.name] = evaluate(load(path), parts[n - 1])
    save("trial_audit.json", preliminary)
    results = {}
    positions = {"gt": read(Path(os.environ["OUT"]) / "positions.json")["gt"]}
    for tag in ("cfg2.0", "cfg0.5", "freeform0.5"):
        wait_for(Path(tag + ".json"))
        path = Path(tag + ".wav")
        x = load(path)
        raw = x.tobytes()
        pos = []
        clips = []
        for i, target in enumerate(parts, 1):
            f = Path(f"{tag}_{i:02d}.wav")
            y = load(f)
            j = len(y) // 2
            index = raw.find(y[j : j + 3000].tobytes())
            assert index >= 0 and index % 4 == 0
            lead = next(
                k for k in range(0, len(y), 882) if np.mean(abs(y[k : k + 882])) > 0.001
            )
            pos.append(max(0, round((index // 4 - j + lead) / 44100 - 0.08, 3)))
            clips.append(dict(file=f.name, **evaluate(y, target)))
        assert sorted(set(pos)) == pos
        positions[tag] = pos
        cuts = [0] + [round(t * 44100) for t in pos[1:]] + [len(x)]
        heard = [asr(mono(x[a:b], 44100)) for a, b in zip(cuts, cuts[1:])]
        speech = regions(mono(x, 44100))
        gaps = [b[0] - a[1] for a, b in zip(speech, speech[1:])]
        full_text = "".join(parts)
        results[tag] = dict(
            **signal(x),
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            clips=clips,
            final_asr=heard,
            final_cer=cer(full_text, "".join(heard)),
            max_gap_ms=max(gaps, default=0),
            pauses_ms=gaps,
        )
        save("audit.json", results)
        save("positions.json", positions)
        print(tag, results[tag]["final_cer"], flush=True)
    for tag in ("gt", "ref", *results):
        f = Path(tag + "_listen.wav")
        wait_for(f)
        z = load(f)
        assert len(z) == sf.info(tag + ".wav").frames
        results.setdefault(tag, {})["listening_copy"] = signal(z)
    save("audit.json", results)
