"""Evaluate all decoded files and their reference and GT controls on sg."""

import csv
import os
from difflib import SequenceMatcher
from pathlib import Path

import librosa
import numpy as np
import onnxruntime as ort
import soundfile as sf
from scipy.signal import welch

from prosody_pipeline.planner.schema import spoken
from prosody_pipeline.quality.audio_validator import cosine
from prosody_pipeline.reference.rate_analyzer import regions
from prosody_pipeline.reference.speaker_encoder import independent
from prosody_pipeline.utils import fingerprint, mono, read, save
from run import recognize, sensevoice


def align_chars(text, hypothesis):
    expected, heard = spoken(text).lower(), spoken(hypothesis).lower()
    dp = np.zeros((len(expected) + 1, len(heard) + 1), dtype=int)
    dp[:, 0], dp[0, :] = range(len(expected) + 1), range(len(heard) + 1)
    for i, a in enumerate(expected, 1):
        for j, b in enumerate(heard, 1):
            dp[i, j] = min(dp[i - 1, j] + 1, dp[i, j - 1] + 1,
                           dp[i - 1, j - 1] + (a != b))
    edits = []
    i, j = len(expected), len(heard)
    while i or j:
        if i and j and dp[i, j] == dp[i - 1, j - 1] + (expected[i - 1] != heard[j - 1]):
            if expected[i - 1] != heard[j - 1]:
                edits.append({"op": "substitute", "char": expected[i - 1], "asr": heard[j - 1],
                              "position": i})
            i, j = i - 1, j - 1
        elif i and dp[i, j] == dp[i - 1, j] + 1:
            edits.append({"op": "delete", "char": expected[i - 1], "position": i})
            i -= 1
        else:
            edits.append({"op": "insert", "asr": heard[j - 1], "after_position": i})
            j -= 1
    start_match = SequenceMatcher(None, expected, heard, autojunk=False).get_opcodes()
    repeats = []
    for kind, a, b, c, d in start_match:
        if kind == "insert" and (expected[:a].endswith(heard[c:d]) or expected[b:].startswith(heard[c:d])):
            repeats.append({"text": heard[c:d], "after_position": a})
    return {
        "cer": int(dp[-1, -1]) / len(expected),
        "edit_count": int(dp[-1, -1]),
        "edit_trace": list(reversed(edits)),
        "adjacent_repeat_candidates": repeats,
        "edge_deletion_candidates": [
            edit for edit in reversed(edits)
            if edit["op"] == "delete" and edit["position"] in {1, len(expected)}
        ],
    }


def acoustic_stats(x, sample_rate):
    freq, power = welch(x, fs=16000, nperseg=min(1024, len(x)))
    speech_power = power[(freq >= 80) & (freq < 4000)].sum()
    ratios = {}
    for name, lo, hi in (("subbass", 0, 35), ("hum_band", 35, 80), ("high_band", 6000, 8000)):
        band_power = power[(freq >= lo) & (freq < hi)].sum()
        ratios[f"{name}_rel_db"] = float(10 * np.log10((band_power + 1e-20) / (speech_power + 1e-20)))
    f0, voiced, _ = librosa.pyin(x, fmin=65, fmax=650, sr=16000, frame_length=640, hop_length=160)
    valid = f0[voiced & np.isfinite(f0)]
    p10, median, p90 = np.percentile(valid, [10, 50, 90]).tolist() if valid.size else (None,) * 3
    return {"f0_p10_hz": p10, "f0_median_hz": median, "f0_p90_hz": p90,
            "f0_p90_to_p10_semitones": float(12 * np.log2(p90 / p10)) if valid.size else None,
            "voiced_frames": int(valid.size), "evaluated_sample_rate": 16000,
            "nyquist_hz_source": sample_rate / 2, **ratios}


def evaluate(row, asr, eres):
    path = Path(row["audio"])
    result = {**row, "evaluation_status": "ok", "errors": {}}
    try:
        raw, sr = sf.read(path, dtype="float32")
        x = mono(raw, sr)
        if not x.size or not np.isfinite(raw).all():
            raise ValueError("Invalid waveform")
        seconds = len(raw) / sr
        n = len(spoken(row["input_text"]))
        result.update(sha256=fingerprint(path), duration_s=seconds, chars=n, sample_rate=sr,
                      subtype=sf.info(path).subtype, file_cps=n / seconds,
                      peak=float(np.abs(raw).max()),
                      full_scale_samples=int(np.count_nonzero(np.abs(raw) >= 1.0)),
                      full_scale_fraction=float(np.mean(np.abs(raw) >= 1.0)))
    except Exception as exc:
        result.update(evaluation_status="failed", errors={"audio": str(exc)})
        return result, None

    try:
        speech = regions(x, gap_ms=120)
        lead, end = speech[0][0] / 1000, speech[-1][1] / 1000
        active = sum(b - a for a, b in speech) / 1000
        pauses = [right[0] - left[1] for left, right in zip(speech, speech[1:])]
        result.update(speech_spans_ms=speech, leading_silence_s=lead, trailing_silence_s=max(0, seconds - end),
                      active_s=active, effective_s=end - lead, effective_cps=n / (end - lead),
                      voiced_region_cps=n / active, pauses_ms=pauses, pause_count=len(pauses),
                      energy_silence_fraction=max(0, 1 - active / seconds))
    except Exception as exc:
        result["errors"]["vad"] = str(exc)

    try:
        result["sensevoice"] = recognize(asr, x)
        hypothesis = result["sensevoice"]["text"]
        if not spoken(hypothesis):
            raise ValueError("Empty recognition")
        result.update(align_chars(row["input_text"], hypothesis))
    except Exception as exc:
        result["errors"]["asr"] = str(exc)

    vector = None
    try:
        vector = independent(eres, x)
        if not np.isfinite(vector).all() or not np.linalg.norm(vector):
            raise ValueError("Invalid speaker embedding")
    except Exception as exc:
        result["errors"]["speaker"] = str(exc)
        vector = None

    try:
        result.update(acoustic_stats(x, sr))
        import pyloudnorm
        lufs = pyloudnorm.Meter(sr).integrated_loudness(raw)
        result["lufs"] = float(lufs) if np.isfinite(lufs) else None
    except Exception as exc:
        result["errors"]["acoustics"] = str(exc)
    if result["errors"]:
        result["evaluation_status"] = "partial"
    return result, vector


def main():
    manifest = read("manifest.json")
    rows = [{"id": manifest["reference"]["id"], "kind": "reference", **manifest["reference"]}]
    controls = {}
    for case in manifest["cases"]:
        controls[case["id"]] = {emotion: gt["id"] for emotion, gt in case["gt"].items()}
        rows.extend({"case": case["id"], "kind": "gt", "emotion": emotion, **gt}
                    for emotion, gt in case["gt"].items())
    rows.extend({"kind": "generated", **row} for row in manifest["outputs"])
    asr = sensevoice()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    model_root = Path(os.environ["EVAL"])
    eres_path = next(model_root.glob("*/eres2net_base.onnx"))
    eres = ort.InferenceSession(str(eres_path), options, providers=["CPUExecutionProvider"])
    results, embeddings = [], {}
    for row in rows:
        result, vector = evaluate(row, asr, eres)
        results.append(result)
        if vector is not None:
            embeddings[row["id"]] = vector
        print(row["id"], result["evaluation_status"], result.get("cer"), result.get("sensevoice"), result["errors"],
              flush=True)

    for row in results:
        vector = embeddings.get(row["id"])
        ref_vector = embeddings.get(manifest["reference"]["id"])
        row["cosine_neutral_ref"] = cosine(vector, ref_vector) if vector is not None and ref_vector is not None else None
        if row.get("case") and vector is not None:
            row["cosine_gt_by_emotion"] = {
                emotion: cosine(vector, embeddings[gt_id]) if gt_id in embeddings else None
                for emotion, gt_id in controls[row["case"]].items()}
            row["cosine_neutral_gt"] = row["cosine_gt_by_emotion"]["Neutral"]
            target_emotion = row.get("emotion")
            row["cosine_matched_gt"] = row["cosine_gt_by_emotion"].get(target_emotion)

    coverage = {
        kind: {key: sum(row["kind"] == kind and row["evaluation_status"] == key for row in results)
               for key in ("ok", "partial", "failed")}
        for kind in ("generated", "gt", "reference")
    }
    save("metrics.json", {"coverage": coverage, "speaker_model": str(eres_path),
                          "speaker_model_sha256": fingerprint(eres_path),
                          "asr": "sherpa-onnx SenseVoice small int8 zh, use_itn=False",
                          "analysis": "CER edit trace, ERes2Net, 10ms/120ms energy VAD, pYIN, LUFS, Welch",
                          "rows": results})
    columns = [
        "id", "case", "kind", "emotion", "audio", "input_text", "evaluation_status",
        "sample_rate", "subtype", "duration_s", "file_cps", "effective_cps", "voiced_region_cps",
        "asr_text", "asr_emotion", "asr_event", "cer", "edit_count", "cosine_neutral_ref",
        "cosine_neutral_gt", "cosine_matched_gt", "leading_silence_s", "trailing_silence_s", "pause_count",
        "energy_silence_fraction", "f0_median_hz", "f0_p90_to_p10_semitones", "lufs", "peak",
        "full_scale_samples", "subbass_rel_db", "hum_band_rel_db", "high_band_rel_db",
    ]
    with open("metrics.csv", "w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in results:
            asr_fields = {f"asr_{key}": value for key, value in row.get("sensevoice", {}).items()}
            writer.writerow({**row, **asr_fields})


if __name__ == "__main__":
    main()
