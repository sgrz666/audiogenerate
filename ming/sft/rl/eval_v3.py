"""Compare complete, equally budgeted V3 arms on the same held-out items and seeds."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean

import numpy as np
import soundfile as sf

from sft.rl.eval_compare import paired_bootstrap
from sft.rl.trainer import _aggregate_eval

ARMS = (
    "a0_sft",
    "a1_quality_grow",
    "a2_multireward",
    "a3_group",
    "a4_pron_global",
    "a5_pron_local",
    "a6_pron_sft",
    "a3_ar_dit",
    "a3_temporal",
)


def records(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines() if line.strip()]


def require_pairs(rows, manifest, seeds):
    expected = {(r["id"], seed): (r["text"], r.get("reference_id")) for r in manifest for seed in seeds}
    actual = {(r["sample_id"], r["seed"]): (r["text"], r["reference_id"]) for r in rows}
    if (
        not expected
        or expected != actual
        or len(actual) != len(rows)
        or len(expected) != len(manifest) * len(seeds)
    ):
        raise ValueError("Incomplete, duplicate or mismatched evaluation pairs")


def local_summary(steps):
    diagnostics = [s["multireward_credit"] for s in steps if s["updated"] and s["multireward_credit"]]
    metrics = {}
    for key in (
        "local_activation_rate",
        "advantage_sign_flip_rate",
        "local_gradient_difference",
        "error_region_gradient_ratio",
    ):
        values = [d[key] for d in diagnostics if d.get(key) is not None]
        metrics[key] = {"steps": len(values), "mean": fmean(values) if values else None}
    totals = defaultdict(
        lambda: dict(
            total=0,
            paired=0,
            missing=0,
            defects=0,
            paired_defects=0,
            improved_defects=0,
            change_sum=0.0,
            defect_change_sum=0.0,
        )
    )
    for d in diagnostics:
        for dim, r in d.get("post_update_local_improvement", {}).items():
            out = totals[dim]
            for k in ("total", "paired", "missing", "defects", "paired_defects", "improved_defects"):
                out[k] += r[k]
            if r["paired"]:
                out["change_sum"] += r["paired"] * r["mean_change"]
            if r["paired_defects"]:
                out["defect_change_sum"] += r["paired_defects"] * r["defect_change"]
    for out in totals.values():
        for key, weight in (("change", "paired"), ("defect_change", "paired_defects")):
            total = out.pop(key + "_sum")
            out[key] = total / out[weight] if out[weight] else None
    return dict(mean_over_steps=metrics, training_regeneration=totals)


def read_arm(directory, manifest):
    def read(name):
        return json.loads((directory / name).read_text(encoding="utf8"))

    config = read("resolved_config.json")
    report = read("report.json")
    policy = read("policy_summary.json")
    rows = records(directory / "eval_after.jsonl")
    require_pairs(rows, manifest, config["eval_seeds"])
    if not all(
        report["invariants"].get(k)
        for k in ("reference_unchanged", "frozen_unchanged", "reference_no_grad")
    ):
        raise ValueError("Frozen model changed")
    for r in rows:
        x, rate = sf.read(directory / r["wav"])
        if (
            r["policy_version"] != report["policy_version"]
            or not x.size
            or not np.isfinite(x).all()
            or abs(len(x) / rate - r["duration_s"]) > 1 / rate
        ):
            raise ValueError(f"Invalid audio or policy version: {r['wav']}")
    n = config["max_steps"]
    steps = records(directory / "train.jsonl") if n else []
    if (
        [s["step"] for s in steps] != list(range(1, n + 1))
        or report["steps"] != n
        or sum(s["updated"] for s in steps) != report["updates_applied"]
    ):
        raise ValueError("Missing training steps or update mismatch")
    budget = config["prompts_per_step"] * config["rollout"]["group_size"]
    if any(s["rollout_count"] != budget for s in steps):
        raise ValueError("Rollout budget mismatch")
    result = dict(
        steps=n,
        updates=report["updates_applied"],
        training_candidates=n * budget,
        summary=_aggregate_eval(rows),
        local=local_summary(steps),
    )
    if result["summary"] != report["eval_after"]:
        raise ValueError(f"Metrics do not reproduce in {directory}")
    match = {
        k: config.get(k)
        for k in (
            "seed",
            "eval_seeds",
            "rollout",
            "rate_centers",
            "exclusive_defects",
            "model_path",
            "init_adapter_path",
            "prompts_per_step",
            "train_data",
            "eval_data",
            "learning_rate",
            "device",
        )
    }
    adapter = policy["init_adapter"]
    if directory.name == "a6_pron_sft":
        if not adapter.get("pronunciation", {}).get("checkpoint_sha256"):
            raise ValueError("Missing A6 pronunciation initialization")
        adapter = adapter["base"]
    match["base_sha256"] = adapter["checkpoint_sha256"]
    return match, rows, result, [s["sample_ids"] for s in steps]


def compare(root, manifest, arms):
    if not arms or arms[0] != ARMS[0] or len(arms) != len(set(arms)):
        raise ValueError("Start with A0 and supply each arm once")
    summaries, pairs, data = {}, {}, {}
    common = budget = None
    for arm in arms:
        match, rows, result, ids = read_arm(root / arm, manifest)
        if common is not None and match != common:
            raise ValueError(f"Unequal settings: {arm}")
        common = match
        if arm == ARMS[0]:
            if ids:
                raise ValueError("A0 must be evaluation only")
        else:
            if not ids or (budget is not None and budget != ids):
                raise ValueError("Unequal training order or budget")
            budget = ids
        data[arm] = rows
        summaries[arm] = result
        for base in (ARMS[0], ARMS[1], ARMS[2], ARMS[3], ARMS[4], ARMS[5], "a3_ar_dit"):
            if base not in data or base == arm:
                continue
            ci = paired_bootstrap(data[base], rows)
            for key, attr in (("delta_mos_proxy", "mos"), ("delta_campplus_sim", "campplus_sim")):
                if ci["interval_95pct"] and any(r.get(attr) is None for r in data[base] + rows):
                    ci["interval_95pct"][key] = None
            pairs[arm + " minus " + base] = ci
    return dict(arms=summaries, comparisons=pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--eval-data", type=Path, default=Path("calibration/eval.jsonl"))
    parser.add_argument("--arms", choices=ARMS, nargs="+", default=ARMS[:4])
    args = parser.parse_args()
    print(json.dumps(compare(args.root, records(args.eval_data), args.arms), indent=2, allow_nan=False))
