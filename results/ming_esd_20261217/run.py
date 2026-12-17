"""Generate the single-speaker ESD experiment on sg using the installed Ming API."""

import argparse
import json
import os
import random
import shutil
from pathlib import Path

import numpy as np
import sherpa_onnx
import soundfile as sf
import torch

from ming_tts import MingTTS
from prosody_pipeline.planner.schema import spoken
from prosody_pipeline.quality.audio_validator import cer
from prosody_pipeline.utils import audio, fingerprint, save
from tts_tasks import build_task_instruction


SPEAKER = "0002"
TARGETS = (15, 22, 91)
EMOTIONS = {
    "Neutral": ("中立", "中性"),
    "Angry": ("生气", "愤怒"),
    "Happy": ("快乐", "高兴"),
    "Sad": ("伤心", "悲伤"),
    "Surprise": ("惊喜", "惊讶"),
}
SYNTHESIS = {
    "language_id": "zh",
    "use_spk_emb": True,
    "raw_text": True,
    "trim_silence": False,
    "pause_mode": "none",
    "cfg": 2.0,
    "sigma": 0.25,
    "temperature": 0.0,
    "max_decode_steps": 1000,
}
SEED = 42


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def sensevoice():
    model = next((Path(os.environ["EVAL"]) / "CER").glob("sherpa-onnx-sense-voice-*"))
    return sherpa_onnx.OfflineRecognizer.from_sense_voice(
        model=str(model / "model.int8.onnx"), tokens=str(model / "tokens.txt"),
        language="zh", use_itn=False, num_threads=2,
    )


def recognize(recognizer, x):
    stream = recognizer.create_stream()
    stream.accept_waveform(16000, x)
    recognizer.decode_stream(stream)
    result = stream.result
    return {
        "text": result.text.strip(),
        "emotion": getattr(result, "emotion", None),
        "event": getattr(result, "event", None),
    }


def copy_source(source, target, text, label):
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    info = sf.info(target)
    metadata = {
        "source": str(source),
        "audio": str(target),
        "speaker": SPEAKER,
        "dataset_label": label,
        "original_text": text,
        "input_text": text,
        "transcript_status": "dataset annotation, unchanged",
        "start_s": 0,
        "end_s": info.duration,
        "source_sha256": fingerprint(source),
    }
    target.with_suffix(".txt").write_text(text + "\n", encoding="utf8")
    return metadata


def select_reference(folder, rows, texts):
    candidates = []
    for wav in (folder / "Neutral").glob("*.wav"):
        text, label = rows[wav.stem]
        info = sf.info(wav)
        if (label == "中立" and 3.5 <= info.duration <= 6 and text.endswith("。")
                and 12 <= len(spoken(text)) <= 28 and spoken(text) not in texts):
            candidates.append((abs(info.duration - 4.5), wav, text))

    recognizer = sensevoice()
    inspected = []
    for _, wav, text in sorted(candidates):
        result = recognize(recognizer, audio(wav))
        score = cer(text, result["text"]) if result["text"] else None
        details = {**result, "cer": score, "source": str(wav), "original_text": text}
        inspected.append(details)
        if score == 0 and result["emotion"] in {"<|NEUTRAL|>", "NEUTRAL", "Neutral", None, ""}:
            return wav, text, inspected
    raise ValueError(f"No independent neutral reference passed ASR: {inspected}")


def prepare(dataset):
    folder = dataset / SPEAKER
    annotations = folder / f"{SPEAKER}.txt"
    rows = {ident: (text, label) for ident, text, label in
            (line.split("\t") for line in annotations.read_text(encoding="utf-8-sig").splitlines()
             if line.strip())}
    cases = []
    for number in TARGETS:
        target_id = f"{SPEAKER}_{number:06d}"
        text, _ = rows[target_id]
        gt = {}
        for offset, (emotion, (label, _)) in enumerate(EMOTIONS.items()):
            gt_id = f"{SPEAKER}_{number + offset * 350:06d}"
            if rows[gt_id] != (text, label):
                raise ValueError(f"GT metadata mismatch for {gt_id}")
            path = Path(target_id, emotion.lower(), "gt.wav")
            gt[emotion] = {"id": gt_id, **copy_source(
                folder / emotion / f"{gt_id}.wav", path, text, label)}
        cases.append({"id": target_id, "input_text": text, "gt": gt})

    ref_wav, ref_text, inspections = select_reference(
        folder, rows, {spoken(case["input_text"]) for case in cases})
    reference = {"id": ref_wav.stem, **copy_source(
        ref_wav, Path("reference/ref.wav"), ref_text, "中立")}
    reference["transcript_status"] = "dataset annotation, matched by SenseVoice"
    reference["selection_checks"] = inspections
    return {"dataset": str(dataset), "annotation_file": str(annotations),
            "annotation_sha256": fingerprint(annotations), "speaker": SPEAKER,
            "reference": reference, "cases": cases}


def run(manifest, model_dir):
    model = MingTTS(model_dir, device="cuda:0", text_normalization=False)
    original_generate = model.model.generate
    active = {}

    def record_call(**kwargs):
        if kwargs["prompt_latent"] is None or not kwargs["spk_emb"]:
            raise RuntimeError("Direct clone must include audio latents and speaker embedding")
        active["actual"].append({key: kwargs[key] for key in (
            "instruction", "prompt", "prompt_text", "text", "cfg", "sigma", "temperature")})
        return original_generate(**kwargs)

    model.model.generate = record_call
    ref = manifest["reference"]
    # Encode once with a fixed seed. Every arm then starts with the same cached
    # reference and the same RNG state for the decoder.
    seed_everything(SEED)
    with torch.inference_mode():
        model.prepare_prompt(ref["audio"], True)
    manifest.update({
        "model": "Ming-3.0-tts-0.5b",
        "model_dir": model_dir,
        "weights_sha256": fingerprint(Path(model_dir) / "model.safetensors"),
        "api_sha256": fingerprint(Path(os.environ["MING_EXPERIMENT_RUNTIME"]) / "ming/ming_tts.py"),
        "task_contract_sha256": fingerprint(Path(os.environ["MING_EXPERIMENT_RUNTIME"]) / "ming/tts_tasks.py"),
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "sample_rate": model.sample_rate,
        "seed": SEED,
        "synthesis": SYNTHESIS,
        "outputs": [],
    })
    save("manifest.json", manifest)
    jobs = [(case, emotion) for case in manifest["cases"] for emotion in (None, *EMOTIONS)]
    random.Random(SEED).shuffle(jobs)
    for case, emotion in jobs:
        tagged = emotion is not None
        label = EMOTIONS[emotion][1] if tagged else None
        group = emotion.lower() if tagged else "untagged"
        path = Path(case["id"], group, "tagged.wav") if tagged else Path(case["id"], "untagged.wav")
        active = {"id": f'{case["id"]}-{group}', "case": case["id"], "emotion": emotion,
                  "ming_label": label, "task": "EMOTION" if tagged else "TTS",
                  "input_text": case["input_text"], "audio": str(path),
                  "reference_id": ref["id"], "actual": [], "status": "failed"}
        try:
            seed_everything(SEED)
            y = model.synthesize(
                task=active["task"], text=case["input_text"],
                controls={"emotion": label} if tagged else None,
                prompt_wav_path=ref["audio"], prompt_text=ref["input_text"], **SYNTHESIS,
            ).detach().cpu().float().numpy().reshape(-1)
            sf.write(path, y, model.sample_rate, subtype="FLOAT")
            expected = build_task_instruction("EMOTION", emotion=label) if tagged else None
            actual = active["actual"]
            if (len(actual) != 1 or actual[0]["instruction"] != expected
                    or actual[0]["text"] != case["input_text"] or not np.isfinite(y).all()
                    or not y.size or not np.any(y)):
                raise RuntimeError("Unexpected decoder payload or invalid waveform")
            active.update(status="ok", seconds=len(y) / model.sample_rate, sha256=fingerprint(path))
        except Exception as exc:
            active["error"] = f"{type(exc).__name__}: {exc}"
        manifest["outputs"].append(active)
        save("manifest.json", manifest)
        print(active["id"], active["status"], active.get("seconds", active.get("error")), flush=True)
    if any(row["status"] != "ok" for row in manifest["outputs"]):
        raise SystemExit("At least one synthesis failed; inspect manifest.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse-inputs", type=Path, help="Prepared source manifest for this directory")
    args = parser.parse_args()
    if Path("manifest.json").exists():
        raise SystemExit("Choose a fresh output directory")
    if args.reuse_inputs:
        manifest = json.loads(args.reuse_inputs.read_text(encoding="utf8"))
    else:
        manifest = prepare(Path(os.environ["ROOT"]) / "datasets/Emotion Speech Dataset")
        save("inputs.json", manifest)
    run(manifest, os.environ["BASE"])
