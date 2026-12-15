"""Verify the full seven-arm Ming study using the frozen runner and input manifests."""

import argparse
from functools import lru_cache
import json
import math
from pathlib import Path
import random
import sys

from exam_rl.compare import read_json, read_records
from exam_rl.data import normalized_text
from exam_rl.objectives import RewardWeights, advantages
from exam_rl.study import atomic_json, draw_seed, file_hash, summarize


ARMS = tuple(f"E{k}" for k in range(7))
METHODS = {"E3": "grow", "E4": "grow", "E5": "loca", "E6": "nft"}
INPUT_COUNTS = {"train": 1200, "sft_train": 736, "dev": 30, "benchmark": 180,
                "benchmark_clean": 87, "hard": 36, "eval": 216}
MEMORY_LIMIT = 23 * 1024**3


def require(condition, message):
    if not condition:
        raise ValueError(message)


@lru_cache(maxsize=None)
def hash_path(path):
    return file_hash(Path(path))


def load_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


def require_finished(study, arms=ARMS):
    missing = []
    for arm in arms:
        path = study / "job" / f"{arm}.exit"
        if not path.is_file() or path.read_text(encoding="ascii").strip() != "0":
            missing.append(arm)
    require(not missing, f"Successful terminal jobs required: {', '.join(missing)}")


def verify_inputs(study):
    root = study / "inputs"
    receipt = read_json(root / "data_report.json")
    require(receipt["original_waveform_hashes_verified"], "Input WAV verification is missing")
    code = study / "code"
    for line in (study / "code.sha256").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        path = (code / name).resolve()
        require(path.is_relative_to(code.resolve()) and hash_path(path) == digest, f"Frozen source mismatch: {name}")
    sets = {}
    for name, count in INPUT_COUNTS.items():
        path = root / f"{name}.jsonl"
        rows = load_jsonl(path)
        require(hash_path(path) == receipt["manifests"][name]["sha256"]
                and len(rows) == len({r["id"] for r in rows}) == count, f"Input manifest mismatch: {name}")
        sets[name] = rows
    for name, evidence in receipt["sources"].items():
        require(hash_path(Path(evidence["path"])) == evidence["sha256"], f"Original data source drift: {name}")
    refs = root / "references.json"
    require(hash_path(refs) == receipt["references_sha256"], "Reference manifest mismatch")
    references = read_json(refs)
    require(len(references) == 6, "Expected six fixed reference recordings")
    for key, ref in references.items():
        require(hash_path(Path(ref["wav"])) == ref["sha256"], f"Reference WAV mismatch: {key}")
    require(sets["eval"] == sets["benchmark"] + sets["hard"], "Ordered evaluation manifest mismatch")
    expected_clean = [row for row in sets["benchmark"] if not any(row["historical_train_overlap"].values())]
    require(expected_clean == sets["benchmark_clean"], "Historical overlap filter mismatch")
    for key in ("train", "dev", "benchmark", "hard"):
        expected = {"reference_wav": "wav", "reference_text": "text"}
        for row in sets[key]:
            ref = references[row["reference_id"]]
            require(all(row[field] == ref[origin] for field, origin in expected.items())
                    and row["role"] == ref["role"],
                    f"Prompt conditioning differs from verified reference for {row['id']}")
    partitions = {k: {normalized_text(r["text"]) for r in sets[k]} for k in ("train", "dev", "benchmark", "hard")}
    for i, (name, values) in enumerate(partitions.items()):
        for other in list(partitions)[i + 1:]:
            require(not (values & partitions[other]), f"Exact normalized overlap between {name} and {other}")
    return sets, receipt


def verify_step_coverage(directory, updates, consumed):
    logs = [read_json(path) for path in sorted(directory.glob("*.json"))]
    require(bool(logs) and logs[-1]["updates"] == updates, f"Expected {updates} committed updates in {directory}")
    require(logs[-1]["groups_consumed"] == consumed, f"Extra uncommitted replay in {directory}")
    groups = []
    last = 0
    for row in logs:
        norm = row["grad_norm"]
        require(math.isfinite(norm) and norm >= 0 and row["updates"] == last + int(norm > 0),
                f"Non-finite gradient or missing update in {directory}")
        groups.extend(row["groups"])
        require(len(groups) == row["groups_consumed"], f"Missing groups in {directory}")
        last = row["updates"]
    require([row["group_index"] for row in groups] == list(range(consumed)), f"Unexpected replay order in {directory}")
    return groups


def verify_online(study, arm, train, baseline, model_assets):
    import torch
    root = study / "training" / arm
    config = read_json(root / "config.json")
    require(config["experiment"] == arm and config["method"] == METHODS[arm] and config["mode"] == "online",
            f"Wrong objective or experiment for {arm}")
    require(config["updates_requested"] == 250 and config["groups_per_update"] == config["group_size"] == 4
            and config["rank"] == 8 and config["nfe"] == 10 and config["lr"] == 2e-6
            and config["anchor_beta"] == 0.025 and config["reward_weights"] == RewardWeights.defaults
            and config["hardware"]["allocator_limit_bytes"] == MEMORY_LIMIT,
            f"Frozen training schedule changed for {arm}")
    require(config["cases_sha256"] == hash_path(study / "inputs/train.jsonl")
            and config["adapter_hashes"] == baseline["adapter_hashes"]
            and config["base_weights_sha256"] == baseline["base_weights_sha256"]
            and read_json(root / "reward_assets.json")["model"] == model_assets,
            f"Training data, model or reward drift for {arm}")
    report = read_json(root / "training_report.json")
    require(report["updates"] == 250 and 1000 <= report["groups"] <= len(train)
            and report["rollouts"] == config["group_size"] * report["groups"]
            and 0 < report["gpu"]["peak_reserved_bytes"] <= MEMORY_LIMIT
            and report["checkpoint_reloaded"] and report["lora_delta_l2"] > 0,
            f"Missing full training or reload evidence for {arm}")
    replay = read_json(root / "native_replay_check.json")
    require(0 <= replay["relative_rms"] <= 0.1, f"Native replay mismatch for {arm}")
    groups = verify_step_coverage(root / "steps", report["updates"], report["groups"])
    ordered = list(train)
    random.Random(config["seed"]).shuffle(ordered)
    content_groups = local_groups = 0
    for group, case in zip(groups, ordered):
        index = group["group_index"]
        records = group["candidates"]
        pairs = [(r["id"], r["seed"]) for r in records]
        expected = [(case["id"], draw_seed(config["seed"], index, k)) for k in range(config["group_size"])]
        require(group["case"] == case["id"] and pairs == expected, f"Training replay inputs differ for {arm} group {index}")
        computed, variance = advantages([row["score"] for row in records], RewardWeights(config["reward_weights"]))
        require(all(math.isclose(actual, target, abs_tol=2e-7) for actual, target in zip(group["advantage"], computed, strict=True)),
                f"Saved reward advantages differ for {arm} group {index}")
        content_groups += variance["content"] > 1e-8
        local_groups += any(a > 0 and b > 0 for a, b in zip(group["known_error_patches"], group["known_correct_patches"], strict=True))
    require(content_groups == report["groups_with_content_signal"], f"Content signal count mismatch for {arm}")
    if arm == "E5":
        require(local_groups > 0, "E5 has no measured local content contrast")
    path = root / "candidate.pt"
    require(hash_path(path) == report["checkpoint_sha256"], f"Candidate checksum mismatch for {arm}")
    latest = torch.load(root / "latest.pt", weights_only=True, map_location="cpu")
    saved = torch.load(path, weights_only=True, map_location="cpu")
    require(saved["updates"] == latest["updates"] == 250 and saved["cursor"] == latest["cursor"] == report["groups"]
            and saved["identity"] == latest["identity"]
            and set(saved["lora"]) == set(latest["lora"])
            and all(torch.equal(value, latest["lora"][name]) for name, value in saved["lora"].items()),
            f"Reload and resume checkpoints disagree for {arm}")
    require(sum(value.numel() for value in saved["lora"].values()) == report["lora_parameters"] == 1081344
            and any(value.count_nonzero().item() for name, value in saved["lora"].items() if name.endswith("lora_B")),
            f"Live LoRA updates are missing for {arm}")
    if arm == "E6":
        require(latest["ema"].keys() == saved["lora"].keys() and
                any(not torch.equal(value, latest["ema"][name]) for name, value in saved["lora"].items()),
                "E6 EMA sampler state is missing or never diverged from the trained policy")
    return {"updates": 250, "groups": len(groups), "rollouts": report["rollouts"],
            "groups_with_content_signal": content_groups, "groups_with_local_contrast": local_groups,
            "peak_reserved_bytes": report["gpu"]["peak_reserved_bytes"], "sha256": report["checkpoint_sha256"]}


def verify_e2(study, train):
    path = study / "training"
    collection = path / "E2_collect"
    report = read_json(collection / "collection_report.json")
    selection = load_jsonl(collection / "selection.jsonl")
    retained = load_jsonl(collection / "retained.jsonl")
    config = read_json(collection / "config.json")
    expected = random.Random(config["seed"]).sample(train, 1050)
    require(report["prompts"] == len(selection) == 1050 and report["candidates"] == 2100
            and report["retained"] == len(retained) > 0 and [r["id"] for r in selection] == [r["id"] for r in expected]
            and [r["accepted"] for r in selection if r["accepted"]] == retained,
            "E2 selection bundle or prompt provenance mismatch")
    for index, row in enumerate(selection):
        candidates = row["candidates"]
        require(len(candidates) == 2 and [r["seed"] for r in candidates] == [draw_seed(config["seed"], index, k) for k in (0, 1)],
                f"E2 sampling seeds differ for {row['id']}")
        if row["accepted"]:
            audio = Path(row["accepted"]["audio"])
            slot = int(audio.stem.rsplit("-", 1)[-1])
            require(audio.is_file() and slot in (0, 1) and all(candidates[slot]["gate"].values()),
                    f"E2 clip did not pass the frozen selection gate: {row['id']}")
    sft = read_json(path / "E2/training_report.json")
    require(sft["steps"] == 67 and 0 < sft["retained_rows"] <= len(retained)
            and 0 < sft["gpu"]["peak_reserved_bytes"] <= MEMORY_LIMIT,
            "Full E2 official SFT run or memory evidence is missing")
    return {"prompts": len(selection), "accepted": len(retained), "sft_steps": sft["steps"],
            "peak_reserved_bytes": sft["gpu"]["peak_reserved_bytes"], "sha256": sft["checkpoint_sha256"]}


def verify_matrix(study, sets):
    import soundfile
    configs, coverage = {}, {}
    assets = read_json(study / "eval/E0/reward_assets.json")["model"]
    for model in assets["assets"].values():
        require(hash_path(Path(model["path"])) == model["sha256"], f"Evaluation model drift: {model['path']}")
    for arm in ARMS:
        folder = study / "eval" / arm
        config, rows = read_records(folder, sets["eval"], study, arm)
        configs[arm] = config
        evidence = read_json(folder / "reward_assets.json")
        require(evidence == read_json(study / "eval/E0/reward_assets.json")
                and config["seeds"] == [17] and config["nfe"] == 10 and config["generation_patch_cap"] == 384,
                f"Evaluation configuration drift for {arm}")
        scores = summarize(rows)
        result = read_json(folder / "report.json")
        require(all(result[key] == value for key, value in scores.items())
                and 0 < result["gpu"]["peak_reserved_bytes"] <= MEMORY_LIMIT,
                f"Evaluation report does not reproduce for {arm}")
        for case, row in zip(sets["eval"], rows, strict=True):
            require(row["role"] == case["role"] and row["split"] == case["split"], f"Arm {arm} case labeling drift")
            if row["wav"]:
                audio = soundfile.info(folder / row["wav"])
                require(audio.samplerate == 44100 and audio.channels == 1 and audio.frames > 0
                        and math.isclose(audio.duration, row["seconds"], abs_tol=1 / audio.samplerate),
                        f"Invalid audio in {arm}/{row['id']}")
        coverage[arm] = {"rows": len(rows), "wav_count": sum(bool(r["wav"]) for r in rows),
                         "severe": scores["severe"]}
    seed_config = configs["E0"]
    require(not seed_config["adapter_hashes"] and len(configs["E1"]["adapter_hashes"]) == 3, "Baseline weights changed")
    require(hash_path(Path(seed_config["base_path"]) / "model.safetensors") == seed_config["base_weights_sha256"],
            "Actual base weights differ from evaluation records")
    for arm, config in configs.items():
        require(config["cases_sha256"] == hash_path(study / "inputs/eval.jsonl")
                and config["base_weights_sha256"] == seed_config["base_weights_sha256"]
                and all(hash_path(Path(path)) == digest for path, digest in config["adapter_hashes"].items()),
                f"Evaluation weights or inputs drift for {arm}")
    return configs, coverage, assets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("--inputs-only", action="store_true")
    args = parser.parse_args()
    study = args.study.resolve()
    if not args.inputs_only:
        require_finished(study)
    sets, receipt = verify_inputs(study)
    print("Verified input counts, frozen code, sources, split separation and reference audio", flush=True)
    if args.inputs_only:
        return
    configs, coverage, assets = verify_matrix(study, sets)
    results = {"inputs": {k: len(v) for k, v in sets.items()}, "arms": coverage,
               "training": {"E2": verify_e2(study, sets["train"])}}
    for arm in METHODS:
        baseline = configs["E0" if arm == "E3" else "E1"]
        require(configs[arm]["adapter_hashes"] == baseline["adapter_hashes"], f"Unexpected evaluation base for {arm}")
        results["training"][arm] = verify_online(study, arm, sets["train"], baseline, assets)
    result = study / "audit.json"
    atomic_json(result, results)
    print(f"Verified complete train and evaluation coverage for all seven arms. Evidence in {result}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError) as error:
        sys.exit(str(error))
