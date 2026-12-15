"""Audit actual paired V4 experiments, including independent local CAM++ measurements."""

import os
import json
from pathlib import Path
from statistics import fmean
import torch
import soundfile as sf
from sft.rl.rewards import SpeakerVerifier, mono_16k
from sft.rl.eval_v3 import read_arm, records
from sft.rl.eval_compare import paired_bootstrap


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def independent_voice(folder, steps, verifier, reference):
    differences = []
    for r in steps:
        if "post_stop_count" not in r["multireward_credit"]:
            continue
        step = r["step"]
        before = load(folder / "local_traces" / f"step{step:04d}.json")
        after = load(folder / "local_traces" / f"after_{step:04d}.json")
        for g, seed in enumerate(before["seeds"]):
            name = f"step{step:04d}_p0_g{g}_{r['sample_ids'][0]}_s{seed}.wav"
            results = []
            for prefix, items in [("", before["units"][g]), ("after_", after[g])]:
                wav, sr = sf.read(folder / "rollouts" / (prefix + name), dtype="float32")
                samples = mono_16k(wav, sr)
                by_position = {}
                for u in items:
                    if u["dimension"] != "speaker" or len(samples) < 38400:
                        continue
                    # 2.4 s around this candidate's matched phrase, indexed at 80 ms per frame.
                    center = round((u["first"] + u["last"]) * 0.04 * 16000)
                    start = max(0, min(center - 19200, len(samples) - 38400))
                    try:
                        sim = verifier.cosine(samples[start : start + 38400], reference)
                    except ValueError:
                        continue
                    by_position[u["start"], u["end"]] = float(sim)
                results.append(by_position)
            b, a = results
            differences.extend(a[k] - b[k] for k in b.keys() & a.keys())
    return dict(
        paired_windows=len(differences),
        mean_delta=fmean(differences) if differences else None,
        note="overlapping windows, descriptive only; CAM++ also conditions the base",
    )


def main():
    root = Path(os.environ["JOB"]) / "runs/rl_v4"
    cases = records(Path("calibration/eval.jsonl"))
    ref = records(Path("calibration/train.jsonl"))[0]["prompt_wav"]
    verifier = SpeakerVerifier(
        Path(os.environ["ROOT"]) / "model/evaluation-model/音色评测模型/campplus.onnx"
    )
    data = {}
    report = {}
    for name in ("sparse_off", "sparse_on"):
        folder = root / name
        cfg, data[name], metrics, ids = read_arm(folder, cases)
        steps = records(folder / "train.jsonl")
        if name == "sparse_off":
            control = (cfg, ids)
        else:
            assert control == (cfg, ids)
        assert len(steps) == 16 and len(data[name]) == 20
        assert all(r["updated"] for r in steps)
        checkpoint = torch.load(
            folder / "checkpoints/step_00000016.pt", map_location="cpu", weights_only=False
        )
        assert checkpoint["progress"]["updates_applied"] == 16
        assert all(x.isfinite().all() for x in checkpoint["trainable"].values())
        assert checkpoint["config"]["content_guard"]["enabled"]
        metrics["event_count"] = sum(r["event_count"] for r in steps)
        metrics["event_gradient_steps"] = sum(
            r["multireward_credit"].get("event_gradient_norm", 0) > 0 for r in steps
        )
        metrics["guard_triggers"] = sum(bool(x) for r in steps for x in r["content_guard_triggered"])
        metrics["local_camplus"] = independent_voice(folder, steps, verifier, ref)
        stats = {}
        for r in steps:
            for dim, x in r["multireward_credit"].get("post_update_local_improvement", {}).items():
                d = stats.setdefault(
                    dim, dict(repaired=0, degraded=0, paired_normal=0, paired_defects=0, missing=0)
                )
                for key in d:
                    d[key] += x[key]
        for d in stats.values():
            d["repair_rate"] = d["repaired"] / d["paired_defects"] if d["paired_defects"] else None
            d["degradation_rate"] = d["degraded"] / d["paired_normal"] if d["paired_normal"] else None
        metrics["transitions"] = stats
        report[name] = metrics
    if (root / "local_off/report.json").exists():
        cfg, data["local_off"], metrics, ids = read_arm(root / "local_off", cases)
        assert control == (cfg, ids)
        report["local_off"] = metrics
        for name in ("sparse_off", "sparse_on"):
            report[name + "_minus_local_off"] = paired_bootstrap(data["local_off"], data[name])
    report["on_minus_off"] = paired_bootstrap(data["sparse_off"], data["sparse_on"])
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    with (root / ("comparison_full.json" if "local_off" in report else "comparison.json")).open(
        "x", encoding="utf8"
    ) as f:
        json.dump(report, f, ensure_ascii=False, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
