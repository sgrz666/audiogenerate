"""HSK1 manifest, offline Chinese alignment and per-take evaluation."""

import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from funasr import AutoModel
from scipy.signal import resample_poly
from spkemb_extractor import SpkembExtractor

from prosody_pipeline.planner.schema import spoken
from prosody_pipeline.reference.alignment import Analyzer

root = Path(os.environ["ROOT"])
data = root / "datasets/HSK听力分类训练_2494条"
opts = dict(device="cpu", disable_update=True, disable_pbar=True, ncpu=2)
fa = Analyzer.__new__(Analyzer)
fa.fa = AutoModel(model=os.environ["FA_ZH"], **opts)
cam = SpkembExtractor("base/campplus.onnx")


def signal(path):
    x, sr = sf.read(path, dtype="float32")
    if x.ndim == 2:
        x = x.mean(1)
    return resample_poly(x, 16000, sr).astype("float32")


def extract(x, text):
    vector = cam(torch.tensor(x)[None]).flatten().numpy()
    # FunASR caps inter-onset intervals at 240 ms. Recover the full
    # interval from consecutive onsets and subtract sustained quiet runs.
    stamps = fa.align(x, text)
    rms = np.sqrt(np.mean(x[: len(x) // 160 * 160].reshape(-1, 160) ** 2, axis=1))
    quiet = rms < max(1e-5, np.percentile(rms, 95) * 0.035)
    edges = np.flatnonzero(np.diff(np.r_[0, quiet, 0])).reshape(-1, 2)
    pauses = [(int(a * 10), int(b * 10)) for a, b in edges if b - a >= 10]
    ms = []
    for (a, _), (b, _) in zip(stamps, stamps[1:] + [[len(x) // 16, 0]]):
        ms.append(b - a - sum(max(0, min(b, y) - max(a, z)) for z, y in pauses))
    if min(ms) < 30 or max(ms) > 1910:
        raise ValueError(f"out of bounds {ms}")
    return dict(
        stamps=stamps,
        ms=ms,
        pauses=pauses,
        vector=(vector / np.linalg.norm(vector)).tolist(),
        seconds=len(x) / 16000,
    )


def prepare():
    rows = []
    for r in csv.DictReader(
        (data / "labels.tsv").open(encoding="utf-8-sig"), delimiter="\t"
    ):
        if r["级别"] != "1" or r["结论"] != "可用":
            continue
        split = {"HSK1-2": "val", "HSK1-4": "test"}.get(r["套卷"], "train")
        d = dict(
            id=r["sample_id"],
            text=r["文案"],
            path=str(data / r["音频"]),
            split=split,
            paper=r["套卷"],
            q=r["题号"],
            role=r["角色"],
            tag=r["说话人"],
            review=r["已复核"],
            cut=r["音频切分"],
        )
        try:
            if d["role"] == "考试提示" or (
                split == "train" and spoken(d["text"]) == "不客气"
            ):
                raise ValueError("excluded: cross-split text")
            if d["review"] != "是" or d["cut"] != "正常":
                raise ValueError("unchecked")
            d.update(extract(signal(d["path"]), d["text"]))
        except Exception as e:
            d["error"] = str(e)
        rows.append(d)
        print(d["id"], d.get("ms"), d.get("error", ""), flush=True)
    assert len(rows) == 180
    for d in rows:
        if "error" in d:
            continue
        group = [
            v
            for v in rows
            if "vector" in v
            and v["paper"] == d["paper"]
            and v["q"] != d["q"]
            and v["tag"] == d["tag"]
            and spoken(v["text"]) != spoken(d["text"])
        ]
        if d["split"] == "train":
            continue
        candidates = [
            (float(np.dot(d["vector"], v["vector"])), v["id"])
            for v in group
            if v["role"] == d["role"]
        ]
        if candidates:
            d["similarity"], d["ref"] = max(candidates)
        if not candidates or d["similarity"] < 0.60:
            d["error"] = "no independent same-role reference above 0.60"
    Path("rows.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))


if __name__ == "__main__" and sys.argv[1] == "prepare":
    prepare()
