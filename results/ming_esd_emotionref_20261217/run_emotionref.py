"""Direct-clone the three ESD lines from parallel, independent emotional references."""

import argparse
import os
import random
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from ming_tts import MingTTS
from prosody_pipeline.planner.schema import spoken
from prosody_pipeline.quality.audio_validator import cer
from prosody_pipeline.utils import fingerprint, mono, read, save
from run import EMOTIONS, copy_source, recognize, seed_everything, sensevoice
from run_freeform import copy_archived


ARMS = {"tagged": "emotionref_tagged", "freeform": "emotionref_freeform"}
COMMON_FIELDS = ("prompt", "text", "cfg", "sigma", "temperature")


def archive_inputs(prior, manifest):
    reference = manifest["reference"]
    copy_archived(prior, reference, "source_sha256", transcript=True)
    for case in manifest["cases"]:
        for row in case["gt"].values():
            copy_archived(prior, row, "source_sha256", transcript=True)
    jobs = [row for row in manifest["outputs"] if row["arm"] in ARMS]
    expected = {(case["id"], emotion, arm) for case in manifest["cases"]
                for emotion in case["gt"] for arm in ARMS}
    if {(r["case"], r["emotion"], r["arm"]) for r in jobs} != expected or len(jobs) != len(expected):
        raise ValueError("Expected one matched calm reference output per label, text and task")
    for row in jobs:
        if row["status"] != "ok" or row["reference_id"] != reference["id"] or len(row["actual"]) != 1:
            raise ValueError(f"Missing calm-reference control: {row['id']}")
        copy_archived(prior, row, "sha256")
        row["reference_emotion"] = "Neutral"
    manifest["outputs"] = jobs.copy()
    return jobs


def select_references(manifest):
    """Use all five original recordings of the previous neutral reference sentence."""
    neutral = manifest["reference"]
    speaker = manifest["speaker"]
    ident_suffix = int(neutral["id"].split("_")[1])
    dataset = Path(manifest["dataset"]) / speaker
    annotations = Path(manifest["annotation_file"])
    if fingerprint(annotations) != manifest["annotation_sha256"]:
        raise ValueError("Dataset annotations have changed")
    rows = {ident: (text, label) for ident, text, label in
            (line.split("\t") for line in annotations.read_text(encoding="utf-8-sig").splitlines()
             if line.strip())}
    excluded_ids = {gt["id"] for case in manifest["cases"] for gt in case["gt"].values()}
    excluded_texts = {spoken(case["input_text"]) for case in manifest["cases"]}
    recognizer = sensevoice()
    references = {}
    for offset, (emotion, (label, _)) in enumerate(EMOTIONS.items()):
        ident = f"{speaker}_{ident_suffix + offset * 350:06d}"
        text, metadata_label = rows[ident]
        if (ident in excluded_ids or spoken(text) in excluded_texts or
                metadata_label != label or text != neutral["input_text"]):
            raise ValueError(f"Reference independence, emotion or parallel transcript failed: {ident}")
        source = dataset / emotion / f"{ident}.wav"
        x, sr = sf.read(source, dtype="float32")
        info = sf.info(source)
        if (sr != 16000 or x.ndim != 1 or not np.isfinite(x).all()
                or not 2.5 <= info.duration <= 7.0 or np.max(np.abs(x)) >= 1.0):
            raise ValueError(f"Invalid/clipped reference: {source}")
        asr = recognize(recognizer, mono(x, sr))
        if not spoken(asr["text"]) or cer(text, asr["text"]) != 0:
            raise ValueError(f"Reference transcript could not be confirmed: {ident}")
        if emotion == "Neutral":
            if ident != neutral["id"] or fingerprint(source) != neutral["source_sha256"]:
                raise ValueError("Prior neutral reference mismatch")
            row = dict(neutral)
        else:
            row = copy_source(source, Path("reference", f"{emotion.lower()}.wav"), text, label)
        row.update(id=ident, emotion=emotion, sensevoice_preflight=asr,
                   transcript_status="dataset annotation, matched by SenseVoice",
                   preflight_peak=float(np.max(np.abs(x))))
        references[emotion] = row
        print(emotion, ident, info.duration, asr, flush=True)
    gt_hashes = {gt["source_sha256"] for case in manifest["cases"] for gt in case["gt"].values()}
    if gt_hashes & {reference["source_sha256"] for reference in references.values()}:
        raise ValueError("A reference duplicates a GT recording")
    return references


def main(prior):
    previous_manifest = prior / "manifest.json"
    manifest = read(previous_manifest)
    model_dir = Path(os.environ["BASE"])
    runtime = Path(os.environ["MING_EXPERIMENT_RUNTIME"]) / "ming"
    for path, key in (
        (model_dir / "model.safetensors", "weights_sha256"),
        (runtime / "ming_tts.py", "api_sha256"),
        (runtime / "tts_tasks.py", "task_contract_sha256"),
    ):
        if fingerprint(path) != manifest[key]:
            raise ValueError(f"Archived runtime mismatch: {path}")
    jobs = archive_inputs(prior, manifest)
    references = select_references(manifest)
    manifest["emotion_references"] = references

    model = MingTTS(str(model_dir), device="cuda:0", text_normalization=False)
    if model.sample_rate != manifest["sample_rate"]:
        raise ValueError("Model sample rate changed")
    seed = manifest["seed"]
    prompt_conditions = {}
    with torch.inference_mode():
        for emotion, ref in references.items():
            seed_everything(seed)
            prompt_conditions[emotion] = model.prepare_prompt(ref["audio"], True)

    manifest["emotionref_experiment"] = {
        "prior_archive": str(prior), "prior_manifest_sha256": fingerprint(previous_manifest),
        "reference_selection": "Same speaker and reference transcript as the archived calm reference, five separate ESD recordings, full clips, distinct from all target recordings and texts.",
        "seed_reset": "before encoding each reference and before every decoder call",
        "speaker_condition": "matching reference audio latent, transcript and CAMPPlus vector",
        "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
    }
    save("manifest.json", manifest)
    original_generate = model.model.generate
    actual = []
    active_emotion = None

    def record(**kwargs):
        latent, vectors = prompt_conditions[active_emotion]
        supplied = kwargs["spk_emb"]
        if (kwargs["prompt_latent"] is not latent or not supplied or len(supplied) != len(vectors)
                or any(not torch.equal(a, b) for a, b in zip(supplied, vectors))
                or kwargs["prompt_text"] != references[active_emotion]["input_text"]):
            raise RuntimeError("Decoder reference does not match the assigned emotion recording")
        actual.append({
            **{key: kwargs[key] for key in (*COMMON_FIELDS, "instruction", "prompt_text",
                                          "max_decode_steps", "use_zero_spk_emb")},
            "has_prompt_latent": True, "reference_id": references[active_emotion]["id"],
        })
        return original_generate(**kwargs)

    model.model.generate = record
    random.Random(seed).shuffle(jobs)
    for prior_row in jobs:
        active_emotion = prior_row["emotion"]
        ref = references[active_emotion]
        arm = ARMS[prior_row["arm"]]
        path = Path(prior_row["case"], active_emotion.lower(), f"{arm}.wav")
        kwargs = ({"controls": {"emotion": prior_row["ming_label"]}} if prior_row["arm"] == "tagged"
                  else {"instruction": prior_row["instruction"]})
        row = {
            **{key: prior_row[key] for key in ("case", "emotion", "task", "input_text")},
            **kwargs,
            "id": f'{prior_row["id"]}-emotionref',
            "baseline_id": prior_row["id"], "arm": arm,
            "reference_id": ref["id"], "reference_emotion": active_emotion,
            "audio": str(path), "status": "failed",
        }
        actual.clear()
        try:
            seed_everything(seed)
            y = model.synthesize(
                task=row["task"], text=row["input_text"], prompt_wav_path=ref["audio"],
                prompt_text=ref["input_text"], **manifest["synthesis"], **kwargs,
            ).detach().cpu().float().numpy().reshape(-1)
            sf.write(path, y, model.sample_rate, subtype="FLOAT")
            expected = prior_row["actual"][0]
            if (len(actual) != 1 or any(actual[0][key] != expected[key] for key in
                                        (*COMMON_FIELDS, "instruction", "prompt_text"))
                    or not y.size or not np.isfinite(y).all() or not np.any(y)):
                raise RuntimeError("Unexpected decoder payload or invalid waveform")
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
