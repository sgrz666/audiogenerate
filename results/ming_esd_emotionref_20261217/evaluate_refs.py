"""Run the existing ESD quantitative evaluator with per-output reference controls."""

import os
from pathlib import Path

import onnxruntime as ort

from evaluate import evaluate, sensevoice
from prosody_pipeline.quality.audio_validator import cosine
from prosody_pipeline.utils import fingerprint, read, save


def main():
    manifest = read("manifest.json")
    references = manifest["emotion_references"]
    controls = {case["id"]: {emotion: gt["id"] for emotion, gt in case["gt"].items()}
                for case in manifest["cases"]}
    rows = [{"kind": "reference", **ref} for ref in references.values()]
    rows.extend({"kind": "gt", "case": case["id"], "emotion": emotion, **gt}
                for case in manifest["cases"] for emotion, gt in case["gt"].items())
    rows.extend({"kind": "generated", **row} for row in manifest["outputs"])
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate evaluation IDs")

    asr = sensevoice()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    eres_path = next(Path(os.environ["EVAL"]).glob("*/eres2net_base.onnx"))
    eres = ort.InferenceSession(str(eres_path), options, providers=["CPUExecutionProvider"])
    results, vectors = [], {}
    for row in rows:
        result, vector = evaluate(row, asr, eres)
        results.append(result)
        if vector is not None:
            vectors[row["id"]] = vector
        print(row["id"], result["evaluation_status"], result.get("cer"),
              result.get("sensevoice"), result["errors"], flush=True)

    def similarity(left, right):
        if left not in vectors or right not in vectors:
            return None
        return cosine(vectors[left], vectors[right])

    for row in results:
        ident = row["id"]
        row["cosine_neutral_ref"] = similarity(ident, references["Neutral"]["id"])
        if row["kind"] == "generated":
            row["cosine_actual_ref"] = similarity(ident, row["reference_id"])
        if row.get("case"):
            matched = controls[row["case"]]
            row["cosine_gt_by_emotion"] = {emotion: similarity(ident, gt_id)
                                           for emotion, gt_id in matched.items()}
            row["cosine_neutral_gt"] = row["cosine_gt_by_emotion"]["Neutral"]
            row["cosine_matched_gt"] = row["cosine_gt_by_emotion"][row["emotion"]]

    coverage = {
        kind: {status: sum(row["kind"] == kind and row["evaluation_status"] == status for row in results)
               for status in ("ok", "partial", "failed")}
        for kind in ("generated", "gt", "reference")
    }
    save("metrics.json", {
        "coverage": coverage, "speaker_model": str(eres_path),
        "speaker_model_sha256": fingerprint(eres_path),
        "asr": "sherpa-onnx SenseVoice small int8 zh, use_itn=False",
        "analysis": "CER edit trace, ERes2Net vs actual reference / original calm reference / each matched GT, 10ms/120ms energy VAD, pYIN, LUFS, Welch",
        "rows": results,
    })


if __name__ == "__main__":
    main()
