"""Offline scoring; reruns only files without a completed record."""

import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from analyze import AutoModel, cam, extract, opts, root, signal, spoken

asr = AutoModel(model=str(root / "model/asr/SenseVoiceSmall"), **opts)


def edits(a, b):
    prev = [(i, 0, i, 0) for i in range(len(b) + 1)]
    for i, x in enumerate(a, 1):
        cur = [(i, i, 0, 0)]
        for j, y in enumerate(b, 1):
            cost, d, u, s = prev[j - 1]
            c1, d1, u1, s1 = prev[j]
            c2, d2, u2, s2 = cur[-1]
            cur.append(
                min(
                    (cost + (x != y), d, u, s + (x != y)),
                    (c1 + 1, d1 + 1, u1, s1),
                    (c2 + 1, d2, u2 + 1, s2),
                )
            )
        prev = cur
    return prev[-1]


def score(p):
    meta = json.loads((p.parent / "source.json").read_text())
    text = meta["text"]
    x = signal(p)
    y, sr = sf.read(p)
    rms = np.sqrt(np.mean(y**2))
    freqs = np.fft.rfftfreq(len(y), 1 / sr)
    power = np.abs(np.fft.rfft(y)) ** 2
    rec = dict(
        path=str(p),
        seconds=len(y) / sr,
        peak=float(max(abs(y))),
        clip=float(np.mean(abs(y) >= 1)),
        db=float(20 * np.log10(rms + 1e-12)),
        hf=float(power[freqs > 8000].sum() / (power.sum() + 1e-12)),
    )
    try:
        result = asr.generate(input=x, language="zh", use_itn=False)[0]["text"]
        hyp = spoken(re.sub(r"<\|.*?\|>", "", result))
        gt = spoken(text)
        cost, d, u, s = edits(gt, hyp)
        rec.update(
            asr=hyp,
            cer=cost / len(gt),
            deletion=d,
            insertion=u,
            sub=s,
            repeat=bool(re.search(r"(.{2,})\1", hyp)) and hyp != gt,
            edge_mismatch=not hyp or hyp[0] != gt[0] or hyp[-1] != gt[-1],
        )
    except Exception as e:
        rec["asr_error"] = repr(e)
    try:
        rec.update(extract(x, text))
    except Exception as e:
        rec["align_error"] = repr(e)
        v = cam(torch.tensor(x)[None]).flatten().numpy()
        rec["vector"] = (v / np.linalg.norm(v)).tolist()
    for key in ["gt", "ref"]:
        rec[key + "_sim"] = float(
            np.dot(
                rec["vector"],
                rows[meta["gt" if key == "gt" else "reference"]]["vector"],
            )
        )
    rec.pop("vector")
    return rec


rows = {r["id"]: r for r in json.loads(Path("rows.json").read_text())}
for _ in range(900):
    pending = False
    for p in sorted(Path("results").glob("*/*.wav")):
        dst = p.with_suffix(".metrics.json")
        if p.stem in ["gt", "ref"] or dst.exists():
            continue
        if time.time() - p.stat().st_mtime < 1:
            pending = True
            continue
        rec = score(p)
        dst.write_text(json.dumps(rec, ensure_ascii=False))
        print(p, rec.get("asr"), rec.get("ms"), rec.get("asr_error"), flush=True)
    if not pending and (len(sys.argv) == 1 or Path("complete").exists()):
        break
    time.sleep(2)
