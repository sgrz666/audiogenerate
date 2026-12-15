"""Generate one WAV from a completed Ming exam study arm."""

import argparse
import json
import os
from pathlib import Path
import tempfile
import wave

import numpy as np


def publish_wav(path, samples, rate):
    """Atomically publish mono PCM16 audio without overwriting a recording."""
    audio = np.asarray(samples)
    if audio.ndim != 1 or len(audio) == 0 or not np.isfinite(audio).all():
        raise ValueError("Expected finite mono audio")
    pcm = np.rint(np.clip(audio, -1.0, 32767 / 32768) * 32768).astype("<i2")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(prefix="."+path.name+".", suffix=".wav",
                                     dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with wave.open(str(temporary), "wb") as sink:
            sink.setparams((1, 2, rate, 0, "NONE", "not compressed"))
            sink.writeframes(pcm.tobytes())
        os.link(temporary, path)
    finally:
        temporary.unlink()


def reference_for(study, role):
    from exam_rl.study import file_hash

    path = study / "inputs/references.json"
    receipt = json.loads((study / "inputs/data_report.json").read_text(encoding="utf8"))
    if file_hash(path) != receipt["references_sha256"]:
        raise ValueError("Reference manifest differs from the study receipt")
    manifest = json.loads(path.read_text(encoding="utf8"))
    matches = [row for row in manifest.values() if row["role"] == role and row["set"] == "archived_role"]
    if len(matches) != 1 or file_hash(Path(matches[0]["wav"])) != matches[0]["sha256"]:
        raise ValueError(f"Archived reference mismatch for voice {role}")
    return matches[0]


def synthesize(study, arm, role, text, seed, device):
    import torch
    from exam_rl import policy
    from exam_rl.study import file_hash, load_lora, setup_cuda

    state = study / "job" / f"{arm}.exit"
    if not state.is_file() or state.read_text().strip() != "0":
        raise ValueError(f"The study job for {arm} has not completed successfully")
    config = json.loads((study / "eval" / arm / "config.json").read_text(encoding="utf8"))
    base = Path(config["base_path"])
    if config["experiment"] != arm or config["mode"] != "eval":
        raise ValueError("Unexpected evaluation configuration")
    if file_hash(Path(policy.__file__)) != config["script_sha256"]["policy.py"]:
        raise ValueError("Use the study's frozen exam_rl package")
    if file_hash(base / "model.safetensors") != config["base_weights_sha256"]:
        raise ValueError("Base weights differ from the frozen checkpoint")
    for relative, digest in config["upstream_sha256"].items():
        if file_hash(Path(config["source"]) / relative) != digest:
            raise ValueError(f"Ming source differs from the study configuration: {relative}")
    adapters = {}
    if role in config["adapters"]:
        checkpoint = Path(config["adapters"][role])
        if file_hash(checkpoint) != config["adapter_hashes"][str(checkpoint)]:
            raise ValueError(f"SFT checkpoint differs from the study for voice {role}")
        adapters[role] = checkpoint
    reference = reference_for(study, role)
    if device == "cuda:0":
        setup_cuda(config["hardware"]["allocator_limit_bytes"] / 1024**3)
    else:
        torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.manual_seed(config["seed"])
    model = policy.Policy(base, Path(config["source"]), adapters or None,
                          {role: (Path(reference["wav"]), reference["text"])},
                          device=device, rank=config["rank"], nfe=config["nfe"],
                          max_patches=config["generation_patch_cap"])
    if config["rl_checkpoint"]:
        path = Path(config["rl_checkpoint"])
        if file_hash(path) != config["rl_checksum"]:
            raise ValueError(f"Final RL checkpoint differs from study evidence for {arm}")
        load_lora(path, model, config, expected_experiment=arm)
    case = {"text": text, "role": role, "reference_id": reference["id"],
            "reference_wav": reference["wav"], "reference_text": reference["text"]}
    result = model.rollout(case, seed)
    if not result.stopped:
        raise ValueError("Ming reached the generation limit before the stop prediction")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("--arm", required=True, choices=[f"E{i}" for i in range(7)])
    parser.add_argument("--role", required=True, choices=("A", "B", "C"))
    parser.add_argument("--text", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
    args = parser.parse_args()
    if not args.text.strip() or args.output.suffix.lower() != ".wav":
        parser.error("Use nonempty text and a .wav output path")
    out = args.output.resolve()
    if out.exists():
        raise FileExistsError(out)
    result = synthesize(args.study.resolve(), args.arm, args.role, args.text, args.seed, args.device)
    publish_wav(out, result.audio, result.sample_rate)
    print(json.dumps({"arm":args.arm, "role":args.role, "seed":args.seed, "wav":str(out),
                      "sample_rate":result.sample_rate, "seconds":len(result.audio)/result.sample_rate},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
