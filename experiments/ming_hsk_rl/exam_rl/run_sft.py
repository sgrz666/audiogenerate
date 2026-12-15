"""Run the Ming upstream SFT trainer on the rejection-sampled E2 corpus."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

import yaml

from .study import PROJECT, atomic_json, file_hash, locked_output, memory_peaks, setup_cuda


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=PROJECT)
    parser.add_argument("--retained", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=67)
    parser.add_argument("--max-gpu-gib", type=float, default=23)
    args = parser.parse_args()
    if args.steps < 1 or not 0 < args.max_gpu_gib <= 24:
        parser.error("Expected positive SFT updates and a CUDA cap no greater than 24 GiB")
    project, output, data = args.project.resolve(), args.output.resolve(), args.retained.resolve()
    upstream = project / "tools/Ming-3.0-tts"
    base = project / "model/audio-model-origin/Ming-3.0-tts-0.5b"
    config_path = upstream / "sft/configs/dense_lora.yaml"
    protocol = {"experiment": "E2", "source_manifest": str(data), "source_sha256": file_hash(data),
                "upstream_config_sha256": file_hash(config_path), "upstream_trainer_sha256": file_hash(upstream / "sft/train.py"),
                "base_weights_sha256": file_hash(base / "model.safetensors"),
                "max_steps": args.steps, "hardware": setup_cuda(args.max_gpu_gib)}
    with locked_output(output, protocol):
        prepared = output / "prepared.jsonl"
        checkpoint_root = output / "upstream-run"
        final = checkpoint_root / "checkpoints" / f"step_{args.steps:08d}.pt"
        if not final.exists():
            if not prepared.is_file():
                subprocess.run([sys.executable, "-m", "sft.prepare",
                                "--model_path", str(base), "--data", str(data),
                                "--output", str(prepared), "--cache_speakers"], cwd=upstream, check=True)
            config = yaml.safe_load(config_path.read_text(encoding="utf8"))
            config.update({"model_path": str(base), "train_data": str(prepared), "output_dir": str(checkpoint_root),
                           "epochs": 1, "max_steps": args.steps, "learning_rate": 5e-6,
                           "warmup_steps": min(20, max(0, args.steps // 3)),
                           "save_every_steps": min(10, args.steps), "log_every_steps": 1,
                           "keep_last_checkpoints": 2})
            config_file = output / "upstream.yaml"
            config_file.write_text(yaml.safe_dump(config), encoding="utf8")
            sys.path.insert(0, str(upstream))
            from sft.train import main as train
            sys.argv = [sys.argv[0], "--config", str(config_file)]
            if (checkpoint_root / "resolved_config.json").is_file() and list((checkpoint_root / "checkpoints").glob("step_*.pt")):
                sys.argv.extend(["--resume", "latest"])
            train()
        import torch
        # This file was produced by this run's official trainer. Its resume RNG
        # state contains a NumPy array; the exported adapter contains tensors
        # and plain metadata only.
        saved = torch.load(final, weights_only=False, map_location="cpu", mmap=True)
        if saved["progress"]["step"] != args.steps or not saved["trainable"]:
            raise ValueError("Official SFT checkpoint did not reach the requested step")
        from .study import save_state
        adapter = output / "sft_adapter.pt"
        save_state(adapter, {"trainable": saved["trainable"], "config": saved["config"]})
        torch.load(adapter, weights_only=True, map_location="cpu", mmap=True)
        report = {"checkpoint": str(adapter), "checkpoint_sha256": file_hash(adapter),
                  "upstream_resume_checkpoint": str(final), "steps": args.steps,
                  "retained_rows": len(prepared.read_text(encoding="utf8").splitlines()),
                  "trainable_tensors": len(saved["trainable"]), "gpu": memory_peaks()}
        atomic_json(output / "training_report.json", report)
        print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
