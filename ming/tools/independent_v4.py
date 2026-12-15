"""Offline Paraformer re-transcription of paired rollout and holdout WAVs."""

from collections import Counter
from pathlib import Path
import os
import json
import soundfile as sf
from funasr import AutoModel
from sft.rl.rewards import minimum_edits, normalize_text, mono_16k


def compare(asr, audio, text):
    wav, sr = sf.read(audio, dtype="float32")
    response = asr.generate(input=mono_16k(wav, sr), batch_size=1, disable_pbar=True)
    if not response or "text" not in response[0]:
        raise RuntimeError(f"No ASR result: {audio}")
    hyp = normalize_text(response[0]["text"])
    ref = normalize_text(text)
    edits = minimum_edits(ref, hyp)
    cursor = 0
    errors = []
    for e in edits:
        if e.operation == "insert":
            errors.append(("boundary", cursor))
        else:
            cursor = e.reference_index + 1
            if e.operation != "match":
                errors.append(("char", e.reference_index))
    return dict(transcript=hyp, errors=errors, length=len(ref))


def main():
    asr = AutoModel(
        model=str(Path(os.environ["ROOT"]) / "model/evaluation-model/CER/paraformer-zh"),
        device="cpu",
        disable_update=True,
        disable_pbar=True,
        trust_remote_code=False,
    )
    root = Path(os.environ["JOB"]) / "runs/rl_v4"
    texts = {
        row["id"]: row["text"]
        for row in map(json.loads, Path("calibration/train.jsonl").read_text().splitlines())
    }
    summary = {}
    for arm in ("sparse_on", "sparse_off"):
        folder = root / arm
        stats = Counter()
        for wav in sorted((folder / "rollouts").glob("after_step*.wav")):
            before = wav.with_name(wav.name[6:])
            sample = next(k for k in texts if "_" + k + "_s" in wav.name)
            a, b = [compare(asr, path, texts[sample]) for path in [before, wav]]
            old, new = [set(map(tuple, x["errors"])) for x in (a, b)]
            stats.update(
                dict(
                    pairs=1,
                    error_sites=len(old),
                    repaired=len(old - new),
                    new_error_sites=len(new - old),
                    normal_sites=2 * a["length"] + 1 - len(old),
                )
            )
        for r in map(json.loads, (folder / "eval_after.jsonl").read_text().splitlines()):
            x = compare(asr, folder / r["wav"], r["text"])
            stats.update(dict(holdout_clips=1, edits=len(x["errors"]), characters=x["length"]))
        summary[arm] = dict(stats, cer=stats["edits"] / stats["characters"])
    print(json.dumps(summary))
    with (root / "independent.json").open("x") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
