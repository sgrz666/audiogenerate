"""Verify a completed run and compare held-out speaker scores with CAM++."""
import argparse
import json
from pathlib import Path
from statistics import fmean
import numpy as np
from scipy.io import wavfile
import sherpa_onnx
import torch

from rewards import mono_16k
from train import aggregate, sha256, write_json


def verify(run, root):
    report = json.loads((run / "report.json").read_text())
    config = json.loads((run / "config.json").read_text())
    rows = [json.loads(x) for x in (run / "utterances.jsonl").read_text().splitlines()]
    updates = json.loads((run / "updates.json").read_text())
    before = [r for r in rows if r["stage"] == "before"]
    after = [r for r in rows if r["stage"] == "after"]
    pairs = [(r["sample_id"], r["seed"], r["text"]) for r in before]
    if not pairs or len(set(pairs)) != len(pairs) or pairs != [(r["sample_id"], r["seed"], r["text"]) for r in after]:
        raise ValueError("Mismatched evaluation pairs")
    if aggregate(before) != report["baseline"] or aggregate(after) != report["candidate"]:
        raise ValueError("Score summary does not reproduce")
    if sha256(run / "candidate.pt") != report["candidate_sha256"]:
        raise ValueError("Candidate checkpoint checksum mismatch")
    baseline = torch.load(run / "initial.pt", map_location="cpu", weights_only=True)
    final = torch.load(run / "candidate.pt", map_location="cpu", weights_only=True)
    delta = sum((v - baseline["head"][k]).square().sum() for k,v in final["head"].items()).sqrt().item()
    if not np.isfinite(delta) or delta <= 0 or final["updates"] != sum(u["diagnostics"].get("updated", False) for u in updates):
        raise ValueError("Checkpoint update verification failed")
    extractor = sherpa_onnx.SpeakerEmbeddingExtractor(sherpa_onnx.SpeakerEmbeddingExtractorConfig(
        model=str(root / "models/speaker/campplus.onnx"), num_threads=2, provider="cpu"))

    def embedding(path):
        sr, audio = wavfile.read(path)
        samples = mono_16k(audio, sr)
        stream = extractor.create_stream()
        stream.accept_waveform(16000, samples)
        stream.input_finished()
        vec = np.asarray(extractor.compute(stream), dtype=np.float64)
        return vec / np.linalg.norm(vec)

    ref = embedding(root / "audit/experimental_adaptation_native/audio" / (config["reference_id"] + ".wav"))
    cross = {stage: fmean(float(ref @ embedding(run / r["wav"])) for r in subset)
             for stage, subset in (("before", before), ("after", after))}
    check = {"paired_clips": len(pairs), "online_updates": final["updates"],
             "trainable_parameters": sum(v.numel() for v in final["head"].values()),
             "head_delta_l2_from_baseline": delta, "camplus_holdout_cosine": cross,
             "camplus_delta": cross["after"] - cross["before"]}
    write_json(run / "verification.json", check)
    print(json.dumps(check, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1] / "hh2")
    args = parser.parse_args()
    verify(args.run, args.root)
