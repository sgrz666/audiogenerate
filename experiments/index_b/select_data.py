"""Build the female-voice pool without using test questions for selection."""

from pathlib import Path
import json
import os
import random
from check import asr
from prosody_pipeline.quality.audio_validator import cer, cosine
from prosody_pipeline.utils import mono
from prosody_pipeline.planner.schema import spoken
from prosody_pipeline.reference.speaker_encoder import independent
import onnxruntime as ort
import soundfile as sf

data = Path(os.environ["DATA"])
opts = ort.SessionOptions()
opts.intra_op_num_threads = 2
session = ort.InferenceSession(
    str(next(Path(os.environ["EVAL"]).glob("*/eres2net_base.onnx"))),
    opts,
    providers=["CPUExecutionProvider"],
)


def emb(x):
    return independent(session, mono(x, 44100))


anchor = (
    Path(os.environ["S"])
    / "audit/experimental_adaptation_native/audio/HSK5-3_Q13_U02.wav"
)


def vector(p):
    x, s = sf.read(p, dtype="float32")
    assert x.ndim == 1 and s == 44100
    return emb(x), x


b, _ = vector(anchor)
rows = []
seen = set()
for f in sorted(data.glob("*/metadata/samples.jsonl")):
    for line in f.read_text().splitlines():
        r = json.loads(line)
        if r["speaker_label"] != "女播音" or r["repeat_index"] != 1:
            continue
        if r["exam_key"] == "HSK6-2" or (
            r["exam_key"] == "HSK5-3" and r["question_no"] == 13
        ):
            continue
        if (
            r["text_review_status"] != "automatic_unproofread"
            or not 2 <= r["duration_s"] <= 24
        ):
            continue
        if not 2 <= len(spoken(r["text"])) / r["duration_s"] <= 6.8:
            continue
        if r["audio_sha256"] in seen:
            continue
        seen.add(r["audio_sha256"])
        rows.append(
            dict(
                id=r["sample_id"],
                audio=str(f.parent.parent / r["audio_path"]),
                level=r["level"],
                exam=r["exam_key"],
                group=r["exam_key"] + "_" + str(r["question_no"]),
                text=r["text"],
                seconds=r["duration_s"],
                status=r["speaker_assignment_status"],
                sha=r["audio_sha256"],
            )
        )
random.Random(42).shuffle(rows)
with open("screen.jsonl", "x") as out:
    for i, r in enumerate(rows):
        v, x = vector(r["audio"])
        sim = cosine(b, v)
        r["similarity"] = sim
        if sim >= 0.56:
            r["hyp"] = asr(mono(x, 44100))
            r["cer"] = cer(r["text"], r["hyp"])
        print(json.dumps(r, ensure_ascii=False), file=out, flush=True)
        if i % 50 == 0:
            print(i, len(rows), flush=True)
