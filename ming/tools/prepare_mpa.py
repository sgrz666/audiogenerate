"""Build weak, unreviewed monophone controls for a training-only adapter pilot."""

import json
import os
import sys
from pathlib import Path
from collections import Counter
from transformers import AutoTokenizer
from pronunciation_adapter import align_controls
from sft.rl.rewards import normalize_text


def build():
    assets = Path(os.environ["JOB"]) / "assets_v4"
    sys.path.insert(0, str(assets))
    from g2pw.api import G2PWConverter

    converter = G2PWConverter(
        model_dir=str(assets / "G2PWModel"),
        model_source=str(assets / "bert"),
        num_workers=1,
        style="pinyin",
        enable_non_tradional_chinese=True,
    )
    mono = {ch for ch, _ in converter.monophonic_chars}
    tok = AutoTokenizer.from_pretrained(os.environ["BASE"])
    data = Path(os.environ["DATA"])
    out = Path("calibration")
    rejected = Counter()
    rows = []
    seen = set()
    for row in map(json.loads, (data / "manifest.jsonl").read_text().splitlines()):
        s = row["text"].strip()
        norm = normalize_text(s)
        if row["split"] != "train" or row["cluster"] != "1" or not 6 <= len(norm) <= 18 or norm in seen:
            continue
        if not all("\u4e00" <= ch <= "\u9fff" for ch in norm):
            continue
        seen.add(norm)
        rows.append((row, s, norm))
        if len(rows) == 72:
            break
    draft = converter([x[2] for x in rows])
    records = []
    for (row, text, norm), labels in zip(rows, draft, strict=True):
        controls = []
        ids = tok.encode(text, add_special_tokens=False)
        for i, (char, label) in enumerate(zip(norm, labels, strict=True)):
            if (
                not label
                or converter._convert_s2t(char) not in mono
                or char in "一不"
                or (label.endswith("3") and i + 1 < len(labels) and (labels[i + 1] or "").endswith("3"))
            ):
                rejected["uncertain_or_polyphone"] += 1
                continue
            item = dict(start=i, end=i + 1, text=char, pinyin=label, source="g2pw_mono", confidence=0.85)
            try:
                align_controls(text, tok, ids, 0, [item])
            except ValueError as e:
                rejected[str(e).split(" at ")[0]] += 1
                continue
            controls.append(item)
        if controls:
            records.append(
                dict(
                    id=row["sample_id"],
                    language="Chinese",
                    text=text,
                    audio=str(data / "audio" / (row["sample_id"] + ".wav")),
                    pronunciation=controls,
                )
            )
    if len(records) < 8:
        raise ValueError(f"Insufficient monophone data: {rejected}")
    for file, ordinary in [("mono", False), ("mixed", True)]:
        with (out / (file + ".jsonl")).open("x", encoding="utf8") as stream:
            for i, r in enumerate(records):
                item = dict(r)
                if ordinary and i % 5 == 0:
                    item.pop("pronunciation")
                print(json.dumps(item, ensure_ascii=False), file=stream)
    controls_by_id = {r["id"]: r["pronunciation"] for r in records}
    smoke = Path(os.environ["JOB"]) / "datasets/hsk_a/smoke_train.jsonl"
    with (out / "controlled.jsonl").open("x", encoding="utf8") as stream:
        for item in map(json.loads, smoke.read_text().splitlines()):
            if item["id"] in controls_by_id:
                print(
                    json.dumps(dict(item, pronunciation=controls_by_id[item["id"]]), ensure_ascii=False),
                    file=stream,
                )
    print(
        json.dumps(
            dict(
                samples=len(records),
                control_count=sum(len(r["pronunciation"]) for r in records),
                rejected=rejected,
                source="g2pw_mono",
                human_reviewed=False,
            ),
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    build()
