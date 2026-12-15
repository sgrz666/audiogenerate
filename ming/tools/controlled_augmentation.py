"""Offline counterfactual augmentation: change a character while retaining its recorded pronunciation.

Only train-split unambiguous monophone examples with independent acoustic support qualify.
Augmented text is never used as a reference for evaluation. No classifier scores enter RL.
"""

import json
from pathlib import Path
import os
import soundfile as sf
from dataclasses import asdict
from sft.rl.rewards import ASR_DIR_NAME, SenseVoiceCTC, normalize_text, mono_16k, minimum_edits
from sft.rl.group_credit import aligned
from sft.rl.tone_ctc import ToneCTC
from sft.rl.pronunciation import excerpt


def transcribe(asr, x, text):
    hyp, times = asr.transcribe(x)
    return dict(
        duration_s=len(x) / 16000,
        reference_normalized=normalize_text(text),
        character_timestamps=[asdict(t) if t else None for t in times],
        edits=[asdict(e) for e in minimum_edits(normalize_text(text), normalize_text(hyp))],
    )


def augment():
    assets = Path(os.environ["ROOT"]) / "model/evaluation-model/CER" / ASR_DIR_NAME
    asr = SenseVoiceCTC(assets / "model.int8.onnx", assets / "tokens.txt")
    backend = ToneCTC(Path(os.environ["JOB"]) / "assets_v4/hanziflow")
    manifest = {
        r["sample_id"]: r
        for r in map(json.loads, (Path(os.environ["DATA"]) / "manifest.jsonl").read_text().splitlines())
    }
    rows = list(map(json.loads, Path("calibration/mono.jsonl").read_text().splitlines()))
    swaps = {
        "买": ("卖", "mai4"),
        "卖": ("买", "mai3"),
        "月": ("乐", "le4"),
        "书": ("树", "shu4"),
        "坐": ("走", "zou3"),
        "去": ("住", "zhu4"),
        "天": ("田", "tian2"),
        "住": ("去", "qu4"),
    }
    used = set()
    selected = []
    for r in rows:
        if manifest[r["id"]]["split"] != "train":
            raise ValueError("Unexpected non-training item")
        for item in r["pronunciation"]:
            ch = item["text"]
            if ch not in swaps or ch in used:
                continue
            wav, rate = sf.read(r["audio"], dtype="float32")
            x = mono_16k(wav, rate)
            spans = aligned(transcribe(asr, x, r["text"]), 0.6)
            i = item["start"]
            if i not in spans or spans[i][4] != "match":
                continue
            a, b = excerpt(spans, i, i + 1, len(x) / 16000)
            new, alt = swaps[ch]
            out = backend.evidence(x[int(a * 16000) : int(b * 16000)], [item["pinyin"], alt])
            if not out or out["margin"] < 2:
                continue
            pos = [j for j, c in enumerate(r["text"]) if c.isalnum()][i]
            assert r["text"][pos] == ch
            text = r["text"][:pos] + new + r["text"][pos + 1 :]
            control = dict(item, text=new, source="counterfactual")
            selected.append(dict(r, id=r["id"] + "-cf", text=text, pronunciation=[control]))
            used.add(ch)
            print(
                json.dumps(
                    dict(id=r["id"], original=ch, condition=control, margin=out["margin"], reviewed=False),
                    ensure_ascii=False,
                )
            )
            break
        if len(selected) >= 4:
            break
    if not selected:
        raise ValueError("No eligible conflict training rows")
    # Limit to at most four rows in the 70-example pilot.
    mixed = list(map(json.loads, Path("calibration/mixed.jsonl").read_text().splitlines()))
    with Path("calibration/conflict.jsonl").open("x", encoding="utf8") as stream:
        for r in mixed + selected:
            print(json.dumps(r, ensure_ascii=False), file=stream)
    print("Accepted", len(selected), "out of", len(mixed) + len(selected))


if __name__ == "__main__":
    augment()
