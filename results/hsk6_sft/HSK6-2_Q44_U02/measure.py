from check import asr
from prosody_pipeline.utils import read, save, mono
from prosody_pipeline.quality.audio_validator import cer, cosine
from prosody_pipeline.planner.schema import spoken
from prosody_pipeline.reference.speaker_encoder import independent
from prosody_pipeline.reference.rate_analyzer import regions
from pathlib import Path
import numpy as np
import soundfile as sf
import os
import onnxruntime as ort
import hashlib
from scipy.signal import welch
import pyloudnorm as pyln

opt = ort.SessionOptions()
opt.intra_op_num_threads = 2
session = ort.InferenceSession(
    str(next(Path(os.environ["EVAL"]).glob("*/eres2net_base.onnx"))),
    opt,
    providers=["CPUExecutionProvider"],
)


def emb(x):
    e = independent(session, mono(x, 44100))
    return e / np.linalg.norm(e)


def band(x):
    f, p = welch(x, 44100, nperseg=11025, noverlap=0)

    def db(a, b):
        return 10 * np.log10(1e-14 + p[(f >= a) & (f < b)].sum())

    return [db(a, b) - db(80, 4000) for a, b in [(0, 35), (35, 80), (9000, 16000)]]


def spec(x):
    spans = regions(mono(x, 44100))
    thirds = np.array_split(
        x[round(spans[0][0] * 44.1) : round(spans[-1][1] * 44.1)], 3
    )
    return np.array([band(t) for t in thirds])


def wav(name):
    x, s = sf.read(name + ".wav", dtype="float32")
    assert s == 44100 and x.ndim == 1 and np.isfinite(x).all()
    return x


gt = wav("gt")
ref = wav("ref")
er = emb(ref)
bounds = [
    0,
    8.04,
    17.24,
    25.8,
    35.72,
    45.42,
    55.25,
    62.145,
    70.9,
    80.12,
    88.78,
    len(gt) / 44100,
]
chunks = [gt[round(a * 44100) : round(b * 44100)] for a, b in zip(bounds, bounds[1:])]
eg = np.array([emb(x) for x in chunks])
center = eg.mean(axis=0)
parts = read(Path(os.environ["OUT"]) / "cfg0.5.json")["parts"]
text = "".join(parts)
if __name__ == "__main__":
    results = {}

    for tag in ["gt", "ref", "cfg2.0", "cfg0.5", "freeform0.5"]:
        import time

        deadline = time.monotonic() + 420
        while tag not in ("gt", "ref") and not Path(tag + ".json").is_file():
            if time.monotonic() > deadline:
                raise TimeoutError(tag)
            time.sleep(2)
        x = wav(tag)
        if tag in ("gt", "ref"):
            clips = chunks if tag == "gt" else [ref]
        else:
            assert read(tag + ".json")["parts"] == parts
            clips = [wav(f"{tag}_{i:02d}") for i in range(1, 12)]
        source = Path("ref.txt").read_text().strip() if tag == "ref" else text
        heard = [asr(mono(c, 44100)) for c in clips]
        zs = np.stack([spec(c) for c in clips])
        vectors = np.array([emb(c) for c in clips])
        stats = dict(
            seconds=len(x) / 44100,
            peak=float(abs(x).max()),
            clipped=int(sum(abs(x) >= 1)),
            lufs=float(pyln.Meter(44100).integrated_loudness(x)),
            chars=len(spoken(source)),
            overall_cps=len(spoken(source)) * 44100 / len(x),
            cer=cer(source, "".join(heard)),
            sim_gt=cosine(vectors.mean(axis=0), center),
            sim_ref=cosine(vectors.mean(axis=0), er),
            mean_seg_gt=float(np.mean([cosine(v, center) for v in vectors])),
            lf_rise=int(sum(zs[:, 2, 0] > zs[:, 0, 0])),
            median_rise=float(np.median(zs[:, 2, 0] - zs[:, 0, 0])),
            median_rel_db=np.median(zs, axis=0).tolist(),
            sha256=hashlib.sha256(Path(tag + ".wav").read_bytes()).hexdigest(),
        )
        print(tag, stats, flush=True)
        stats.update(
            asr=heard,
            bands=zs.tolist(),
            segment_cosine=[cosine(v, center) for v in vectors],
        )
        results[tag] = stats
        gain = min(0.95 / max(abs(x)), 10 ** ((-21 - stats["lufs"]) / 20))
        sf.write(tag + "_listen.wav", x * gain, 44100, subtype="PCM_16")
        save("metrics.json", results)
