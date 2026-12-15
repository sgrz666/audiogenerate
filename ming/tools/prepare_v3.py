"""Create isolated V3 pilot manifests without any automatic pronunciation approval."""

import argparse
import json
from pathlib import Path
from sft.rl.rewards import normalize_text


def records(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines() if line.strip()]


def prepare(data, pending, output):
    heldout = {normalize_text(r["text"]) for r in records(pending)}
    train, validation = records(data / "pilot_train.jsonl"), records(data / "pilot_eval.jsonl")
    if any(normalize_text(r["text"]) in heldout or r["split"] != "train" for r in train):
        raise ValueError("Calibration leakage or non-training recording")
    evaluation = [r for r in validation if normalize_text(r["text"]) not in heldout]
    if not train or not evaluation:
        raise ValueError("Empty split")
    for key in ("exam_key", "question_key", "original_sha256", "id", "text"):

        def values(rows):
            return {normalize_text(r[key]) if key == "text" else r[key] for r in rows if r.get(key)}

        if values(train) & values(evaluation):
            raise ValueError(f"Cross-split {key} overlap")
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train", train), ("eval", evaluation)):
        with (output / (name + ".jsonl")).open("x", encoding="utf8") as f:
            for r in rows:
                print(json.dumps(r, ensure_ascii=False), file=f)
    print(
        json.dumps(
            dict(
                train=len(train),
                evaluation=len(evaluation),
                excluded=len(validation) - len(evaluation),
                reviewed_readings=False,
            )
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--pending", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("calibration"))
    args = parser.parse_args()
    prepare(args.data, args.pending, args.output)
