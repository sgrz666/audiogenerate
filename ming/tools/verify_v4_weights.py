"""Compare checkpoints across stages and regression, without altering any training directory."""

import json
import os
from pathlib import Path

import torch
from sft.checkpoint import restore_parameters, trainable_state
from sft.model import load_network, configure_training
from sft.rl.policy import apply_sft_checkpoint


def main():
    root = Path(os.environ["JOB"])
    d = root / "runs/rl_v4"

    def read(stage, n):
        return torch.load(
            d / stage / f"checkpoints/step_{n:08d}.pt", map_location="cpu", weights_only=False
        )

    baseline = torch.load(
        root / "runs/original/checkpoints/step_00000001.pt", map_location="cpu", weights_only=False
    )
    original = baseline["trainable"]
    regression = read("regression", 1)["trainable"]
    assert original.keys() == regression.keys()
    assert all(torch.equal(t, regression[k]) for k, t in original.items())
    report = dict(identical_original_tensors=len(original))
    stages = ("mpa", "joint", "conflict", "controlled")
    for stage in stages:
        end = 2 if stage == "controlled" else 16
        final = read(stage, end)
        a = read(stage, end // 2)["trainable"]
        b = final["trainable"]
        assert a.keys() == b.keys()
        assert all(torch.isfinite(t).all() for t in b.values())
        deltas = {}
        for key in ("pronunciation_adapter.", "model.", "flowloss."):
            diffs = [
                (value.float() - a[k].float()).square().sum() for k, value in b.items() if k.startswith(key)
            ]
            if diffs:
                deltas[key] = float(torch.stack(diffs).sum().sqrt())
                assert deltas[key] > 0
        assert "pronunciation_adapter." in deltas
        if stage != "mpa":
            assert "model." in deltas
        if stage == "controlled":
            assert "flowloss." in deltas
        report[stage] = dict(
            steps=end, parameters=sum(t.numel() for t in b.values()), half_to_final_l2=deltas
        )
    cfg = final["config"]
    net, _ = load_network(cfg["model_path"], "cpu")
    apply_sft_checkpoint(net, cfg["init_adapter_path"])
    apply_sft_checkpoint(net, cfg["pronunciation_adapter"])
    configure_training(net, cfg)
    restore_parameters(net, b)
    actual = trainable_state(net)
    assert actual.keys() == b.keys() and all(torch.equal(b[k], actual[k]) for k in b)
    report["restored_rl_tensors"] = len(b)
    print(json.dumps(report))
    with (d / "weight_audit.json").open("x") as stream:
        json.dump(report, stream, indent=2)


if __name__ == "__main__":
    main()
