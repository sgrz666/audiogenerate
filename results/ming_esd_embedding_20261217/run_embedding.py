"""Repeat the ESD emotion arms with the original CAMPPlus embedding only."""

import argparse
import io
import os
import random
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio

from ming_tts import MingTTS, SPEAKER_EMBEDDING_DIM
from prosody_pipeline.utils import fingerprint, read, save
from run import seed_everything
from run_freeform import copy_archived


NEW_ARMS = {"tagged": "embedding_tagged", "freeform": "embedding_freeform"}
COMMON_DECODER_FIELDS = ("prompt", "text", "cfg", "sigma", "temperature")


def validate_runtime(manifest, model_dir):
    runtime = Path(os.environ["MING_EXPERIMENT_RUNTIME"]) / "ming"
    for path, key in (
        (model_dir / "model.safetensors", "weights_sha256"),
        (runtime / "ming_tts.py", "api_sha256"),
        (runtime / "tts_tasks.py", "task_contract_sha256"),
    ):
        if fingerprint(path) != manifest[key]:
            raise ValueError(f"Archived runtime mismatch: {path}")


def prior_jobs(manifest):
    jobs = []
    cases = {case["id"]: case for case in manifest["cases"]}
    seen = set()
    for row in manifest["outputs"]:
        if row["status"] != "ok" or row.get("reference_id") != manifest["reference"]["id"]:
            raise ValueError(f"Comparable base audio is absent: {row['id']}")
        row["speaker_condition"] = "acoustic_prefix_and_embedding"
        if row["arm"] in NEW_ARMS:
            key = (row["case"], row["emotion"], row["arm"])
            if key in seen or len(row["actual"]) != 1 or not row["actual"][0]["instruction"]:
                raise ValueError(f"Invalid comparison metadata: {row['id']}")
            seen.add(key)
            jobs.append(row)
    expected = {(case_id, emotion, arm) for case_id, case in cases.items()
                for emotion in case["gt"] for arm in NEW_ARMS}
    if seen != expected:
        raise ValueError("Missing comparative conditions")
    return jobs


def embedding_buffer(model, reference):
    # The original Ming prompt is already mono 16 kHz, so its speaker encoder
    # receives this same waveform directly in both experiments.
    waveform, sample_rate = torchaudio.load(reference["audio"], backend="soundfile")
    if sample_rate != 16000 or waveform.shape[0] != 1 or not waveform.numel():
        raise ValueError("Expected the original mono 16 kHz ESD reference")
    with torch.inference_mode():
        embedding = model.spkemb_extractor(waveform).detach().cpu().clone()
    if tuple(embedding.shape) != (1, SPEAKER_EMBEDDING_DIM) or not torch.isfinite(embedding).all():
        raise ValueError("CAMPPlus returned an invalid embedding")
    buffer = io.BytesIO()
    torch.save(embedding, buffer)
    return embedding, buffer


def main(prior):
    previous_manifest = prior / "manifest.json"
    manifest = read(previous_manifest)
    model_dir = Path(os.environ["BASE"])
    validate_runtime(manifest, model_dir)
    jobs = prior_jobs(manifest)

    reference = manifest["reference"]
    copy_archived(prior, reference, "source_sha256", transcript=True)
    for case in manifest["cases"]:
        for row in case["gt"].values():
            copy_archived(prior, row, "source_sha256", transcript=True)
    for row in manifest["outputs"]:
        copy_archived(prior, row, "sha256")

    model = MingTTS(str(model_dir), device="cuda:0", text_normalization=False)
    if model.sample_rate != manifest["sample_rate"]:
        raise ValueError("Unexpected model sample rate")
    seed = manifest["seed"]
    seed_everything(seed)
    embedding, vector_file = embedding_buffer(model, reference)
    original_generate = model.model.generate
    actual = []

    def record(**kwargs):
        if kwargs["prompt_latent"] is not None or kwargs["prompt_text"] is not None:
            raise RuntimeError("An acoustic prefix entered the embedding-only decoder")
        vectors = kwargs["spk_emb"]
        if not vectors or len(vectors) != 1 or not torch.equal(vectors[0].detach().cpu(), embedding):
            raise RuntimeError("Decoder did not receive the original CAMPPlus vector")
        actual.append({
            **{key: kwargs[key] for key in (*COMMON_DECODER_FIELDS, "instruction",
                                            "prompt_text", "max_decode_steps", "use_zero_spk_emb")},
            "has_prompt_latent": False, "speaker_embedding_dim": SPEAKER_EMBEDDING_DIM,
        })
        return original_generate(**kwargs)

    model.model.generate = record
    manifest["embedding_experiment"] = {
        "prior_archive": str(prior),
        "prior_manifest_sha256": fingerprint(previous_manifest),
        "reference_sha256": reference["source_sha256"],
        "speaker_encoder_sha256": fingerprint(model_dir / "campplus.onnx"),
        "condition": "CAMPPlus embedding from the same neutral WAV, no reference text or VAE latents",
        "embedding_storage": "in memory, not archived",
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
    }
    save("manifest.json", manifest)
    random.Random(seed).shuffle(jobs)
    for prior_row in jobs:
        arm = NEW_ARMS[prior_row["arm"]]
        path = Path(prior_row["case"], prior_row["emotion"].lower(), f"{arm}.wav")
        kwargs = (
            {"controls": {"emotion": prior_row["ming_label"]}}
            if prior_row["arm"] == "tagged" else {"instruction": prior_row["instruction"]}
        )
        row = {
            **{key: prior_row[key] for key in ("case", "emotion", "task", "input_text", "reference_id")},
            **kwargs,
            "id": f'{prior_row["id"]}-embedding',
            "baseline_id": prior_row["id"],
            "arm": arm,
            "speaker_condition": "embedding_only",
            "audio": str(path),
            "status": "failed",
        }
        actual.clear()
        try:
            seed_everything(seed)
            vector_file.seek(0)
            y = model.synthesize(
                task=row["task"], text=row["input_text"], spk_emb_path=vector_file,
                **manifest["synthesis"], **kwargs,
            ).detach().cpu().float().numpy().reshape(-1)
            sf.write(path, y, model.sample_rate, subtype="FLOAT")
            expected = prior_row["actual"][0]
            if (len(actual) != 1 or any(actual[0][key] != expected[key] for key in
                                        (*COMMON_DECODER_FIELDS, "instruction"))
                    or not y.size or not np.isfinite(y).all() or not np.any(y)):
                raise RuntimeError("Unexpected decoder inputs or invalid waveform")
            row.update(status="ok", sha256=fingerprint(path), seconds=len(y) / model.sample_rate)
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
    args = parser.parse_args()
    if Path("manifest.json").exists():
        raise SystemExit("Choose a fresh output directory")
    main(args.prior)
