"""Repeat the archived ESD experiment with only a natural-language caption."""

import argparse
import os
import random
import shutil
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from ming_tts import MingTTS
from prosody_pipeline.utils import fingerprint, read, save
from run import seed_everything


def copy_archived(prior, row, sha_key, transcript=False):
    path = Path(row["audio"])
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    shutil.copyfile(prior / path, path)
    if fingerprint(path) != row[sha_key]:
        raise ValueError(f"Archive hash mismatch: {path}")
    if transcript:
        text = path.with_suffix(".txt")
        shutil.copyfile(prior / text, text)


def main(prior, instructions_file):
    previous_manifest = prior / "manifest.json"
    manifest = read(previous_manifest)
    instructions = read(instructions_file)
    model_dir = Path(os.environ["BASE"])
    runtime = Path(os.environ["MING_EXPERIMENT_RUNTIME"]) / "ming"
    required_hashes = [
        (model_dir / "model.safetensors", "weights_sha256"),
        (runtime / "ming_tts.py", "api_sha256"),
        (runtime / "tts_tasks.py", "task_contract_sha256"),
    ]
    for path, key in required_hashes:
        if fingerprint(path) != manifest[key]:
            raise ValueError(f"Original runtime mismatch: {path}")
    for row in manifest["outputs"]:
        if row["status"] != "ok":
            raise ValueError(f"Previous synthesis incomplete: {row['id']}")

    reference = manifest["reference"]
    copy_archived(prior, reference, "source_sha256", transcript=True)
    for case in manifest["cases"]:
        if set(case["gt"]) != set(instructions):
            raise ValueError(f"Incomplete instruction set for {case['id']}")
        for gt in case["gt"].values():
            copy_archived(prior, gt, "source_sha256", transcript=True)
    for row in manifest["outputs"]:
        copy_archived(prior, row, "sha256")
        row["arm"] = "tagged" if row["emotion"] else "untagged"

    model = MingTTS(str(model_dir), device="cuda:0", text_normalization=False)
    if model.sample_rate != manifest["sample_rate"] or model.device != "cuda:0":
        raise ValueError("Unexpected model sample rate or device")
    original_generate = model.model.generate
    actual = []

    def record(**kwargs):
        if kwargs["prompt_latent"] is not prompt_latent or not kwargs["spk_emb"]:
            raise RuntimeError("Decoder must use the original neutral reference latent and voice embedding")
        actual.append({field: kwargs[field] for field in (
            "instruction", "prompt", "prompt_text", "text", "cfg", "sigma",
            "temperature", "max_decode_steps", "use_zero_spk_emb",
        )})
        return original_generate(**kwargs)

    seed = manifest["seed"]
    seed_everything(seed)
    with torch.inference_mode():
        prompt_latent, _ = model.prepare_prompt(reference["audio"], True)
    model.model.generate = record
    manifest["freeform"] = {
        "prior_archive": str(prior),
        "prior_manifest_sha256": fingerprint(previous_manifest),
        "instructions_file_sha256": fingerprint(instructions_file),
        "instructions": instructions,
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "voice_condition": "same cached neutral audio latents, transcript and CAMPPlus embedding",
        "task": "FREEFORM",
    }
    save("manifest.json", manifest)
    jobs = [(case, emotion) for case in manifest["cases"] for emotion in instructions]
    random.Random(seed).shuffle(jobs)
    for case, emotion in jobs:
        group = emotion.lower()
        path = Path(case["id"], group, "freeform.wav")
        instruction = instructions[emotion]["instruction"]
        actual.clear()
        row = {
            "id": f'{case["id"]}-{group}-freeform',
            "case": case["id"], "emotion": emotion, "arm": "freeform", "task": "FREEFORM",
            "instruction": instruction, "input_text": case["input_text"], "audio": str(path),
            "reference_id": reference["id"], "status": "failed",
        }
        try:
            seed_everything(seed)
            y = model.synthesize(
                task="FREEFORM", text=case["input_text"], instruction=instruction,
                prompt_wav_path=reference["audio"], prompt_text=reference["input_text"],
                **manifest["synthesis"],
            ).detach().cpu().float().numpy().reshape(-1)
            sf.write(path, y, model.sample_rate, subtype="FLOAT")
            if (len(actual) != 1 or actual[0]["instruction"] != instruction
                    or actual[0]["text"] != case["input_text"] or not y.size
                    or not np.isfinite(y).all() or not np.any(y)):
                raise RuntimeError("Unexpected decoder payload or invalid waveform")
            row.update(status="ok", seconds=len(y) / model.sample_rate, sha256=fingerprint(path))
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
        row["actual"] = actual.copy()
        manifest["outputs"].append(row)
        save("manifest.json", manifest)
        print(row["id"], row["status"], row.get("seconds", row.get("error")), flush=True)
    if any(row["status"] != "ok" for row in manifest["outputs"]):
        raise SystemExit("Synthesis incomplete; inspect manifest.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prior", type=Path)
    parser.add_argument("--instructions", type=Path, default=Path("instructions.json"))
    args = parser.parse_args()
    if Path("manifest.json").exists():
        raise SystemExit("Choose a fresh output directory")
    main(args.prior, args.instructions)
