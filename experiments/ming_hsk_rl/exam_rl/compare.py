"""Verify evaluation pairings and summarize the original and hard HSK suites."""

import argparse
import json
from pathlib import Path
import random

from .study import atomic_json, file_hash, rows_from, summarize


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def read_records(directory, cases, run, arm):
    config = read_json(directory / "config.json")
    seeds = config["seeds"]
    if config["experiment"] != arm or file_hash(Path(config["cases"])) != config["cases_sha256"]:
        raise ValueError(f"Invalid evaluation provenance for {arm}")
    rows = [json.loads(line) for line in (directory / "utterances.jsonl").read_text(encoding="utf8").splitlines()]
    pairs = [(row["id"], row["seed"], row["text"], row["reference_id"]) for row in rows]
    expected = [(case["id"], seed, case["text"], case["reference_id"]) for case in cases for seed in seeds]
    if pairs != expected:
        raise ValueError(f"Incomplete evaluation or mismatched conditioning for {arm}")
    for row in rows:
        if row["wav"] and not (directory / row["wav"]).is_file():
            raise FileNotFoundError(directory / row["wav"])
        if not row["wav"] and not row["score"]["severe"]:
            raise ValueError(f"Missing waveform lacks a severe-failure record for {arm}/{row['id']}")
    if arm in {"E3", "E4", "E5", "E6"}:
        train = run / "training" / arm
        report = read_json(train / "training_report.json")
        candidate = train / "candidate.pt"
        if (file_hash(candidate) != report["checkpoint_sha256"]
                or report["checkpoint_sha256"] != config["rl_checksum"]
                or report["updates"] < 1 or report["lora_delta_l2"] <= 0 or not report["checkpoint_reloaded"]):
            raise ValueError(f"Missing or mismatched trained artifact for {arm}")
    if arm == "E2":
        training = read_json(run / "training" / "E2" / "training_report.json")
        checkpoint = Path(training["checkpoint"])
        collection = read_json(run / "training" / "E2_collect" / "collection_report.json")
        if (file_hash(checkpoint) != training["checkpoint_sha256"]
                or config["adapter_hashes"].get(str(checkpoint)) != training["checkpoint_sha256"]
                or collection["retained"] <= 0
                or file_hash(run / "training" / "E2_collect" / "retained.jsonl") != collection["retained_sha256"]):
            raise ValueError("E2 rejected/retained corpus and SFT checkpoint mismatch")
    return config, rows


def values(row):
    score = row["score"]
    errors = score["substitutions"] + score["deletions"] + score["insertions"]
    return errors, score["characters"], score["sim_cosine"] or 0.0, score["severe"]


def paired_intervals(pairs, text_by_id, draws=1500):
    """Bootstrap paired texts with all of their voices and seeds kept together."""
    clusters = {}
    for base, test in pairs:
        key = text_by_id[base["id"]]
        clusters.setdefault(key, []).append((values(base), values(test)))
    if len(clusters) < 2:
        return None
    totals = []
    for group in clusters.values():
        eb, ec, nc, sim, severe = 0, 0, 0, 0.0, 0
        for b, c in group:
            if b[1] != c[1]:
                raise ValueError("Paired CER references disagree")
            eb += b[0]
            ec += c[0]
            nc += b[1]
            sim += c[2] - b[2]
            severe += c[3] - b[3]
        totals.append((eb, ec, nc, sim, severe, len(group)))
    rng = random.Random(53031)
    results = {key: [] for key in ("micro_cer", "camplus_cosine", "severe_rate")}
    for _ in range(draws):
        selected = rng.choices(totals, k=len(totals))
        eb, ec, n, sim, severe, count = map(sum, zip(*selected))
        results["micro_cer"].append((ec - eb) / n)
        results["camplus_cosine"].append(sim / count)
        results["severe_rate"].append(severe / count)
    return {"text_clusters": len(totals), "draws": draws, "interval_95pct": {
        k: [sorted(v)[int(0.025 * draws)], sorted(v)[int(0.975 * draws)]] for k, v in results.items()
    }}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run", type=Path)
    cli.add_argument("--cases", type=Path, required=True)
    cli.add_argument("--clean-p1", type=Path, required=True)
    args = cli.parse_args()
    run = args.run.resolve()
    cases = rows_from(args.cases)
    clean_ids = {row["id"] for row in rows_from(args.clean_p1)}
    benchmark = {row["id"] for row in cases if row["split"] == "benchmark"}
    hard = {row["id"] for row in cases if row["split"] == "hard"}
    if len(benchmark) != 180 or not hard or not clean_ids <= benchmark or benchmark | hard != {r["id"] for r in cases}:
        raise ValueError("Require the 180 original cases, their clean subset, and the independent hard set")
    text_by_id = {row["id"]: "".join(c for c in row["text"] if c.isalnum()).lower() for row in cases}
    configs, records = {}, {}
    for arm in (f"E{k}" for k in range(7)):
        configs[arm], records[arm] = read_records(run / "eval" / arm, cases, run, arm)
        evidence = (run / "eval" / arm / "reward_assets.json").read_bytes()
        if evidence != (run / "eval/E0/reward_assets.json").read_bytes():
            raise ValueError(f"Evaluation reward model or reference drift for {arm}")
    if len({(cfg["cases_sha256"], tuple(cfg["seeds"]), cfg["base_weights_sha256"]) for cfg in configs.values()}) != 1:
        raise ValueError("Evaluation texts, random seeds or base weights differ across arms")
    if file_hash(args.cases) != configs["E0"]["cases_sha256"]:
        raise ValueError("The supplied evaluation manifest differs from the one used by the arms")
    anchor = {"E1": "E0", "E2": "E0", "E3": "E0", "E4": "E1", "E5": "E1", "E6": "E1"}
    output = {}
    for label, ids in (("original_p1", benchmark), ("p1_without_historical_sft_overlap", clean_ids),
                       ("independent_hard", hard)):
        by_arm = {arm: [r for r in samples if r["id"] in ids] for arm, samples in records.items()}
        output[label] = {"metrics": {arm: summarize(samples) for arm, samples in by_arm.items()},
                         "paired_intervals": {arm: {"against": baseline, "paired": paired_intervals(
                             zip(by_arm[baseline], by_arm[arm]), text_by_id)}
                             for arm, baseline in anchor.items()}}
    result_path = run / "comparison.json"
    atomic_json(result_path, output)
    print(f"Verified all seven arms against {len(benchmark)} original and {len(hard)} hard cases. Results in {result_path}")


if __name__ == "__main__":
    main()
