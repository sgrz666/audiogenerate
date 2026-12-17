"""For the larger run, pair within level and role, then compare against HSK 5-6 only."""

from common import J, save, read
from pathlib import Path
import collections
import os
import json

metadata = {
    r["sample_id"]: r
    for f in Path(os.environ["DATA"]).glob("*/metadata/samples.jsonl")
    for r in map(json.loads, f.open())
}
manifest = read("full/data.json")
train = manifest["train"]
for row in train:
    row["role"] = metadata[row["id"]]["role"]
    opts = [
        r
        for r in train
        if r["group"] != row["group"]
        and r["level"] == row["level"]
        and metadata[r["id"]]["role"] == row["role"]
    ]
    row["prompt"] = min(
        opts,
        key=lambda r: (
            r["seconds"] > 12,
            r["exam"] != row["exam"],
            abs(r["seconds"] - 6),
            -r["similarity"],
        ),
    )["id"]
    assert (J / "cache" / (row["prompt"] + ".pt")).is_file()
tests = read("evaluation.json")
blocked = set()
for test in tests:
    gt, ref = (metadata[test[k]["id"]] for k in ("gt", "ref"))
    assert (
        gt["speaker_key"] == ref["speaker_key"]
        and gt["role"] == ref["role"]
        and gt["question_no"] != ref["question_no"]
    )
    for r in (gt, ref):
        blocked.add((r["exam_key"], r["question_no"]))
for r in train + manifest["val"]:
    m = metadata[r["id"]]
    assert (m["exam_key"], m["question_no"]) not in blocked and m[
        "exam_key"
    ] != "HSK6-2"
for mode, rows in [("full", train), ("upper", [r for r in train if r["level"] >= 5])]:
    assert all(r["prompt"] in {x["id"] for x in rows} for r in rows)
    save(mode + "/data.json", dict(train=rows, val=manifest["val"]))
    print(
        mode,
        len(rows),
        sum(r["seconds"] for r in rows),
        collections.Counter(r["level"] for r in rows),
    )
