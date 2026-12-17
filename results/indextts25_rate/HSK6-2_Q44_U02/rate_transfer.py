"""Estimate the native IndexTTS length multiplier from held-out group recordings."""

import argparse
import json
from pathlib import Path
import soundfile as sf
from prosody_pipeline.reference.rate_analyzer import regions
from prosody_pipeline.utils import audio
from prosody_pipeline.planner.schema import spoken


def measure(wav, text):
    x = audio(wav)
    seconds = sum(b - a for a, b in regions(x, 120)) / 1000
    if seconds <= 0 or not spoken(text):
        raise ValueError(f"Invalid reference: {wav}")
    return dict(chars=len(spoken(text)), duration=sf.info(wav).duration, active=seconds)


def estimate(dataset, baseline, target, reference):
    meta = {
        r["sample_id"]: r
        for r in map(
            json.loads,
            (dataset / "metadata/samples.jsonl")
            .read_text(encoding="utf8")
            .splitlines(),
        )
    }
    gt = meta[target]
    group_keys = ("level", "exam_key", "speaker_key", "part", "role")
    pool = {}
    for uid, r in meta.items():
        if (
            any(r[k] != gt[k] for k in group_keys)
            or r["speaker_assignment_status"] != "automatic"
        ):
            continue
        if (
            r["question_no"] == gt["question_no"]
            or r["duration_s"] < 30
            or r.get("repeat_index") != 1
        ):
            continue
        if r["audio_sha256"] == gt["audio_sha256"] or spoken(r["text"]) == spoken(
            gt["text"]
        ):
            continue
        pool[uid] = measure(dataset / r["audio_path"], r["text"])
    if reference not in pool:
        raise ValueError("No matching independent long reference")
    group = {
        k: sum(r[k] for r in pool.values()) for k in ("chars", "duration", "active")
    }
    short = measure(
        baseline / "ref.wav", (baseline / "ref.txt").read_text(encoding="utf8")
    )
    base = measure(
        baseline / "index.wav", (baseline / "input.txt").read_text(encoding="utf8")
    )
    factors = {}
    for name, r, k in [
        ("active", group, "active"),
        ("short", short, "duration"),
        ("science", pool[reference], "duration"),
        ("group", group, "duration"),
    ]:
        target_cps = r["chars"] / r[k]
        ratio = (base["chars"] / base[k]) / target_cps
        factors[name] = dict(target=target_cps, ratio=ratio, factor=round(ratio, 2))
    return dict(sources=pool, group=group, short=short, base=base, factors=factors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("--target", default="HSK6-2_Q44_U02")
    parser.add_argument("--reference", default="HSK6-2_Q37_U02")
    args = parser.parse_args()
    print(
        json.dumps(
            estimate(args.dataset, args.baseline, args.target, args.reference), indent=2
        )
    )
