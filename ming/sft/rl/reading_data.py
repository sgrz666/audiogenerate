"""Prepare review material, never auto-approve an inferred pronunciation."""

import hashlib
import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path
import re

from sft.rl.rewards import ASR_DIR_NAME, SenseVoiceCTC, minimum_edits, mono_16k, normalize_text
from sft.rl.group_credit import aligned
from sft.rl.pronunciation import excerpt


def polybench(folder):
    """Preserve a separate index for each occurrence, including ALLinONE."""
    for name, col in (("Main", 4), ("DictWords", 3), ("ALLinONE", 1)):
        with (Path(folder) / (name + ".txt")).open(encoding="utf-8-sig") as f:
            rows = csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
            next(rows)
            for i, cols in enumerate(rows, 2):
                if len(cols) <= col:
                    continue
                raw = cols[col]
                tags = []
                parts = []
                last = 0
                for m in re.finditer(r"\{([^{}]+)\}", raw):
                    parts.append(raw[last : m.start()])
                    last = m.end()
                    text = normalize_text("".join(parts))
                    if text:
                        tags.append(dict(start=len(text) - 1, end=len(text), text=text[-1], target=m[1]))
                parts.append(raw[last:])
                text = "".join(parts)
                if tags and not any(c in text for c in "{}"):
                    yield dict(
                        id=f"{name}-{i}",
                        subset=name,
                        split="test",
                        text=text,
                        annotations=tags,
                        source="PolyBench",
                    )


def audit_splits(rows):
    """Reject cross-partition reuse even when IDs differ."""
    seen = {}
    for row in rows:
        split = row["split"]
        for key in ("sense", "template", "speaker", "exam_key", "text"):
            value = row[key]
            if not value:
                raise ValueError(f"Missing {key}")
            if key == "text":
                value = normalize_text(value)
            if seen.setdefault((key, value), split) != split:
                raise ValueError(f"Cross-split {key} overlap: {value}")


# Alternatives are unordered for blind review. No target or observed labels supplied.
CANDIDATES = {
    "单": ["dan1", "shan4"],
    "区": ["ou1", "qu1"],
    "乐": ["le4", "yue4"],
    "查": ["cha2", "zha1"],
    "行": ["hang2", "xing2"],
    "藏": ["cang2", "zang4"],
}


def make_review(runs, root, output):
    import soundfile as sf

    output.mkdir(parents=True, exist_ok=False)
    assets = root / "model/evaluation-model/CER" / ASR_DIR_NAME
    asr = SenseVoiceCTC(assets / "model.int8.onnx", assets / "tokens.txt")
    seen = set()
    with (output / "pending.jsonl").open("x", encoding="utf8") as stream:
        for manifest in sorted(runs.glob("*/eval_after.jsonl")):
            for line in manifest.read_text(encoding="utf8").splitlines():
                row = json.loads(line)
                if not row["sample_id"].startswith(("hard-phone-", "hard-name-")) or not row["stopped"]:
                    continue
                audio = manifest.parent / row["wav"]
                x, sr = sf.read(audio, dtype="float32")
                samples = mono_16k(x, sr)
                hyp, times = asr.transcribe(samples)
                text = normalize_text(row["text"])
                score = dict(
                    duration_s=len(samples) / 16000,
                    character_timestamps=[asdict(t) if t else None for t in times],
                    edits=[asdict(e) for e in minimum_edits(text, normalize_text(hyp))],
                )
                spans = aligned(score, 0.35)
                for i in spans:
                    if text[i] not in CANDIDATES:
                        continue
                    a, b = excerpt(spans, i, i + 1, score["duration_s"])
                    clip = samples[int(a * 16000) : int(b * 16000)]
                    sha = hashlib.sha256(clip.tobytes()).hexdigest()
                    if sha in seen or len(clip) < 640:
                        continue
                    seen.add(sha)
                    name = f"{sha[:16]}.wav"
                    sf.write(output / name, clip, 16000, subtype="FLOAT")
                    context = name.replace(".wav", "_context.wav")
                    sf.write(
                        output / context,
                        samples[max(0, int((a - 0.65) * 16000)) : int((b + 0.65) * 16000)],
                        16000,
                        subtype="PCM_16",
                    )
                    data = dict(
                        clip=name,
                        split="calibration",
                        source="hsk_synthesis",
                        text=row["text"],
                        index=i,
                        character=text[i],
                        start_s=a,
                        end_s=b,
                        context=context,
                        run=manifest.parent.name,
                        candidates=CANDIDATES[text[i]],
                        actual=None,
                        reviewer=None,
                    )
                    print(json.dumps(data, ensure_ascii=False), file=stream)
    print(f"{len(seen)} distinct clips pending human review")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--polybench", type=Path)
    parser.add_argument("--runs", type=Path)
    parser.add_argument("--root", type=Path)
    args = parser.parse_args()
    if args.polybench:
        with args.output.open("x", encoding="utf8") as out:
            for row in polybench(args.polybench):
                print(json.dumps(row, ensure_ascii=False), file=out)
    elif args.runs and args.root:
        make_review(args.runs, args.root, args.output)
    else:
        parser.error("Provide --polybench or both --root and --runs")
