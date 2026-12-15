"""Bounded on-policy Ming 0.5B acoustic-head experiment for HSK role A."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean, pstdev


TRAIN_IDS = (
    "HSK1-1_Q06_U03", "HSK1-3_Q06_U03", "HSK1-5_Q09_U02", "HSK1-1_Q19_U02",
)
VALIDATION_IDS = ("HSK1-2_Q09_U02", "HSK2-2_Q18_U02", "HSK3-5_Q23_U04")
REFERENCE_ID = "HSK4-1_Q01_U03"


def group_weights(scores):
    """Signed within-prompt advantages. Floors avoid amplifying small fluctuations."""
    similarities = [item["sim"] for item in scores]
    text_rewards = [1.0 - item["cer"] for item in scores]
    result = [0.0] * len(scores)
    for values, weight, floor in ((text_rewards, 0.7, 0.05), (similarities, 0.3, 0.02)):
        center = fmean(values)
        scale = max(pstdev(values), floor)
        for i, value in enumerate(values):
            result[i] += weight * (value - center) / scale
    return result


def aggregate(records):
    counts = Counter()
    for record in records:
        for key in ("substitutions", "deletions", "insertions", "characters"):
            counts[key] += record[key]
    errors = sum(counts[key] for key in ("substitutions", "deletions", "insertions"))
    return dict(counts, cer=errors / counts["characters"], sim=fmean(r["sim"] for r in records),
                mean_seconds=fmean(r["seconds"] for r in records), clips=len(records))


def write_json(path, obj):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
    temporary.replace(path)


def sha256(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1] / "hh2")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--groups", type=int, choices=range(1, len(TRAIN_IDS) + 1), default=4)
    parser.add_argument("--group-size", type=int, choices=range(2, 9), default=4)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--beta", type=float, default=0.025)
    args = parser.parse_args()
    if not (0 < args.lr <= 0.001 and 0 < args.beta <= 10):
        parser.error("Expected a positive bounded learning rate and reference penalty")
    import soundfile as sf
    import torch
    from ming_policy import MingPolicy
    from rewards import Rewards

    root = args.root.resolve()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    manifest = root / "audit/experimental_adaptation_native/manifest.jsonl"
    rows = {r["sample_id"]: r for r in map(json.loads, manifest.read_text().splitlines())}
    train_ids = TRAIN_IDS[:args.groups]
    for split, ids in (("train", train_ids), ("validation", VALIDATION_IDS)):
        for key in ids:
            row = rows[key]
            if row["split"] != split or str(row["cluster"]) != "1":
                raise ValueError(f"Invalid partition or voice for {key}")
    if {rows[k]["exam_key"] for k in train_ids} & {rows[k]["exam_key"] for k in VALIDATION_IDS}:
        raise ValueError("Overlapping exams")
    reference = manifest.parent / "audio" / (REFERENCE_ID + ".wav")
    config = {"role": "A", "train_ids": train_ids, "validation_ids": VALIDATION_IDS,
              "reference_id": REFERENCE_ID, "manifest_sha256": sha256(manifest), "reference_sha256": sha256(reference),
              "adapter_sha256": sha256(root / "research/public_hsk/首尾缺字修复/A_best.pt"),
              "base_sha256": sha256(root / "models/Ming-3.0-tts-0.5b/model.safetensors"),
              "group_size": args.group_size, "lr": args.lr, "beta": args.beta,
              "torch": str(torch.__version__), "gpu": torch.cuda.get_device_name(0),
              "weights": {"one_minus_cer": 0.7, "speaker_cosine": 0.3},
              "std_floor": {"one_minus_cer": 0.05, "speaker_cosine": 0.02},
              "source_sha256": {n: sha256(Path(__file__).with_name(n)) for n in ("ming_policy.py","rewards.py","train.py")}}
    write_json(out / "config.json", config)
    reward = Rewards(root, reference)
    policy = MingPolicy(root, "A", "cuda:0")

    def sample(stage, key, seed):
        text = rows[key]["text"]
        samples, rate, replay = policy.rollout(text, seed)
        scored = reward.score(samples, rate, text)
        if not all(math.isfinite(scored[k]) for k in ("cer", "sim")):
            raise RuntimeError("Invalid reward")
        name = f"{stage}-{key}-{seed}.wav"
        sf.write(out / name, samples, rate, subtype="FLOAT")
        record = dict(scored, stage=stage, sample_id=key, text=text, seed=seed,
                      wav=name, seconds=len(samples)/rate)
        with (out / "utterances.jsonl").open("a", encoding="utf8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        print(f"{stage} {key} seed={seed} CER={scored['cer']:.4f} SIM={scored['sim']:.4f}", flush=True)
        return record, replay

    def evaluate(stage):
        results = [sample(stage, key, seed)[0] for key in VALIDATION_IDS for seed in (71, 101)]
        return aggregate(results)

    policy.save(out / "initial.pt")
    baseline = evaluate("before")
    updates = []
    for step, key in enumerate(train_ids, 1):
        candidates = [sample(f"train{step}", key, 1700 + step*100 + i)
                      for i in range(args.group_size)]
        advantages = group_weights([c[0] for c in candidates])
        if max(abs(x) for x in advantages) > 1e-8:
            diagnostics = policy.update([c[1] for c in candidates], advantages, args.lr, args.beta, 8800 + step)
        else:
            diagnostics = {"skipped": "identical group rewards"}
        updates.append(dict(step=step, sample_id=key, advantages=advantages, diagnostics=diagnostics))
        write_json(out / "updates.json", updates)
        print("update", updates[-1], flush=True)
    if all("skipped" in u["diagnostics"] for u in updates):
        raise RuntimeError("No nonzero group advantage")
    policy.save(out / "candidate.pt")
    policy.load(out / "candidate.pt")
    candidate = evaluate("after")
    report = {"baseline": baseline, "candidate": candidate,
              "delta_cer": candidate["cer"] - baseline["cer"], "delta_sim": candidate["sim"] - baseline["sim"],
              "candidate_sha256": sha256(out / "candidate.pt"),
              "peak_gpu_bytes": torch.cuda.max_memory_allocated(0)}
    write_json(out / "report.json", report)
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
