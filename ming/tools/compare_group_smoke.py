"""Audit equal-seed V3 runs, checkpoints, local diagnostics and regenerated audio."""

from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import soundfile as sf
import torch


def check(test):
    if not test:
        raise ValueError("Evidence mismatch")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def inspect(folder):
    report = read(folder / "report.json")
    records = [json.loads(line) for line in (folder / "train.jsonl").read_text().splitlines()]
    config = read(folder / "resolved_config.json")
    check(len(records) == report["updates_applied"] == report["policy_version"] == 2)
    check(all(report["invariants"].values()))
    identity = [
        config[key]
        for key in (
            "model_path",
            "init_adapter_path",
            "train_data",
            "rollout",
            "seed",
            "group_relative",
            "learning_rate",
            "reward",
            "max_steps",
        )
    ]
    first_audio, file_hashes = {}, {}
    stats = []
    for step, record in enumerate(records, 1):
        check(record["updated"] and record["step"] == step and record["rollout_version"] == step - 1)
        check(record["stopped_count"] == record["rollout_count"] == 2)
        state = torch.load(
            folder / f"checkpoints/step_{step:08d}.pt", map_location="cpu", weights_only=False
        )
        check(state["progress"]["step"] == step and state["rl_state"]["policy_version"] == step)
        check(all(torch.isfinite(v).all() for v in state["trainable"].values()))
        diag = record["multireward_credit"]
        check(diag["max_mean_conservation_err"] < 1e-5 and diag["post_stop_count"] == 2)
        trace = read(folder / f"local_traces/step{step:04d}.json")
        after = read(folder / f"local_traces/after_{step:04d}.json")
        check(len(after) == len(trace["seeds"]) == 2)
        duration_change = []
        for g, seed in enumerate(trace["seeds"]):
            audio = folder / "rollouts" / f"step{step:04d}_p0_g{g}_{record['sample_ids'][0]}_s{seed}.wav"
            if step == 1:
                # Float WAV may have a timestamp in the PEAK chunk. Compare exact PCM + rate.
                samples, sr = sf.read(audio, dtype="float64")
                first_audio[audio.name] = hashlib.sha256(
                    sr.to_bytes(4, "little") + samples.astype("<f8").tobytes()
                ).hexdigest()
                file_hashes[audio.name] = hashlib.sha256(audio.read_bytes()).hexdigest()
            pair = [sf.read(path) for path in (audio, audio.with_name("after_" + audio.name))]
            check(all(len(x) > 0 and np.isfinite(x).all() and np.std(x) > 1e-7 for x, _ in pair))
            duration_change.append(len(pair[1][0]) / pair[1][1] - len(pair[0][0]) / pair[0][1])
        check(record["grad_norms"]["dit"] > 0)
        if config["trainable"]["mode"] == "ar_dit_lora":
            check(record["grad_norms"]["ar"] > 0)
        if config["temporal"]["enabled"]:
            for key in ("stop_head", "duration_head", "boundary_head"):
                check(record["grad_norms"][key] > 0 and record["param_deltas"][key] > 0)
        stats.append(
            dict(
                step=step,
                cer=record["mean_cer"],
                duration_change=duration_change,
                gradients=record["grad_norms"],
                loss=record["loss"],
                diagnostics={
                    k: diag[k]
                    for k in (
                        "local_activation_rate",
                        "advantage_sign_flip_rate",
                        "local_gradient_difference",
                        "error_region_gradient_ratio",
                        "error_frames",
                        "post_update_local_improvement",
                        "max_mean_conservation_err",
                    )
                },
            )
        )
    return identity, first_audio, dict(report=report, steps=stats, file_sha256=file_hashes)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    experiments = {}
    control = None
    for name in ("smoke_dit", "smoke_joint", "smoke_temporal"):
        config, inputs, results = inspect(root / name)
        if control is None:
            control = (config, inputs)
        check(control == (config, inputs))
        experiments[name] = results
    print(
        json.dumps(dict(first_step_pcm_rate_sha256=control[1], runs=experiments), indent=2, allow_nan=False)
    )
