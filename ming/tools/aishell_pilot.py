"""Evaluate an independent public test subset. Build a separate, real-recording SFT train subset."""

import os
import json
from pathlib import Path
import soundfile as sf
from sft.rl.group_credit import aligned
from sft.rl.tone_ctc import ToneCTC
from sft.rl.pronunciation import excerpt, digest
from sft.rl.rewards import ASR_DIR_NAME, SenseVoiceCTC, mono_16k
from tools.controlled_augmentation import transcribe


def main():
    root = Path(os.environ["JOB"])
    assets = root / "assets_v4/aishell3"
    model = ToneCTC(root / "assets_v4/hanziflow")
    path = Path(os.environ["ROOT"]) / "model/evaluation-model/CER" / ASR_DIR_NAME
    asr = SenseVoiceCTC(path / "model.int8.onnx", path / "tokens.txt")
    train = []
    evidence = []
    used = set()
    for split in ("test", "train"):
        for raw in (assets / (split + ".jsonl")).read_text().splitlines():
            row = json.loads(raw)
            path = assets / Path(row["file"]).name
            assert row["split"] == split and row["file"].startswith(split + "/")
            key = path.stem[:7]
            assert key not in used
            used.add(key)
            wav, sr = sf.read(path, dtype="float32")
            samples = mono_16k(wav, sr)
            text = row["text"]
            idx = row["index"]
            assert text[idx] == row["ch"] and row["pinyin"][idx] == row["target"]
            spans = aligned(transcribe(asr, samples, text), 0.6)
            if idx not in spans or spans[idx][4] != "match":
                evidence.append(dict(id=path.stem, split=split, reason="no reliable matching span"))
                continue
            a, b = excerpt(spans, idx, idx + 1, len(samples) / 16000)
            if split == "test":
                result = model.evidence(samples[int(a * 16000) : int(b * 16000)], row["choices"])
                evidence.append(dict(id=path.stem, split=split, target=row["target"], evidence=result))
            else:
                # Selection uses the published gold reading, never the acoustic model's own prediction.
                target = row["target"]
                controls = [dict(start=idx, end=idx + 1, pinyin=target, text=text[idx], source="aishell3")]
                train.append(
                    dict(
                        id=path.stem, text=text, audio=str(path), language="Chinese", pronunciation=controls
                    )
                )
                evidence.append(
                    dict(
                        id=path.stem,
                        split=split,
                        target=target,
                        sha256=digest(path),
                        start_s=a,
                        end_s=b,
                        source="AISHELL-3",
                        text=text,
                    )
                )
    valid = [r for r in evidence if r.get("evidence") and r["evidence"]["margin"] != 0]
    assert len(train) >= 8
    summary = dict(
        train=len(train),
        test=sum(r["split"] == "test" for r in evidence),
        covered=len(valid),
        correct=sum(r["evidence"]["predicted"] == r["target"] for r in valid),
        hsk_calibration=False,
    )
    print(json.dumps(summary))
    with (root / "runs/rl_v4/aishell.json").open("x", encoding="utf8") as stream:
        json.dump(dict(summary=summary, examples=evidence), stream, ensure_ascii=False, indent=2)
    with Path("calibration/aishell_train.jsonl").open("x", encoding="utf8") as stream:
        ordinary = list(map(json.loads, Path("calibration/mixed.jsonl").read_text().splitlines()))
        for r in train + [x for x in ordinary if not x.get("pronunciation")][: len(train) // 4]:
            print(json.dumps(r, ensure_ascii=False), file=stream)
    with Path("calibration/aishell_focus.jsonl").open("x", encoding="utf8") as stream:
        for r in evidence:
            if r["split"] != "train" or "sha256" not in r:
                continue
            annotation = dict(
                id=r["id"],
                text=r["text"],
                sha256=r["sha256"],
                split="train",
                annotation_source="AISHELL-3/train/content.txt",
                spans=[
                    dict(start_s=r["start_s"], end_s=r["end_s"], target=r["target"], actual=r["target"])
                ],
            )
            print(json.dumps(annotation, ensure_ascii=False), file=stream)


if __name__ == "__main__":
    main()
