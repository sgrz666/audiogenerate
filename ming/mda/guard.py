"""Paired duration interference sweep, run from an isolated child of the first run."""

import json
import random
import shutil
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from mda.adapter import MDA
from ming_tts import MingTTS
from safetensors.torch import load_file

split, arm, cap = sys.argv[1:]
rows = {r["id"]: r for r in json.loads(Path("rows.json").read_text())}
tts = MingTTS("base", text_normalization=False)
net = tts.model
if arm != "A":
    net.mda = (
        MDA(group=arm, max_ratio=None if cap == "raw" else float(cap)).cuda().eval()
    )
    net.mda.load_state_dict(load_file("../" + arm + ".safetensors"))
keys = [
    "HSK1-2_" + s
    for s in ("Q11_U04", "Q12_U02", "Q13_U02", "Q16_U04", "Q17_U02", "Q19_U03")
]
if split == "test":
    keys = sorted(f.name for f in Path("../results").iterdir())
for key in keys:
    d = rows[key]
    f = Path("results") / key
    f.mkdir(exist_ok=True, parents=True)
    if split == "test":
        src = Path("../results") / key
        meta = json.loads((src / "source.json").read_text())
        if not (f / "source.json").exists():
            for n in (
                "gt.wav",
                "ref.wav",
                "A.wav",
                "A.metrics.json",
                arm + "_ref.wav",
                arm + "_ref.metrics.json",
                arm + "_ref.plan.json",
                "source.json",
            ):
                shutil.copyfile(src / n, f / n)
    else:
        meta = dict(
            gt=key,
            reference=d["ref"],
            cosine=d["similarity"],
            text=d["text"],
            ref_text=rows[d["ref"]]["text"],
            role=d["role"],
            speaker=d["tag"],
        )
        if arm == "A":
            for k, i in [("gt", key), ("ref", d["ref"])]:
                shutil.copyfile(rows[i]["path"], f / (k + ".wav"))
            (f / "source.json").write_text(json.dumps(meta, ensure_ascii=False))
    kw = {}
    name = "A"
    if arm != "A":
        ms = np.array(json.loads((f / "A.metrics.json").read_text())["ms"])
        target = (
            np.clip(
                np.rint(ms * np.mean(rows[meta["reference"]]["ms"]) / ms.mean() / 10)
                * 10,
                10,
                1910,
            )
            .astype(int)
            .tolist()
        )
        name = arm + "_" + cap
        kw["durations_ms"] = target
        tok = net.tokenizer(d["text"], add_special_tokens=False)["input_ids"]
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            x = net.get_input_embeddings()(torch.tensor(tok, device="cuda"))
            net.mda.max_ratio = None
            y = net.mda(
                x, net.tokenizer, dict(text=d["text"], ids=tok, start=0), target
            )
            ratio = ((y - x).float().norm(dim=-1) / x.float().norm(dim=-1)).tolist()
            net.mda.max_ratio = None if cap == "raw" else float(cap)
        (f / (name + ".plan.json")).write_text(
            json.dumps(dict(ms=target, raw_ratio=ratio, cap=cap, group=arm))
        )
    if (f / (name + ".wav")).exists():
        continue
    torch.manual_seed(1217)
    random.seed(1217)
    np.random.seed(1217)
    y = tts.synthesize(
        task="TTS",
        text=d["text"],
        prompt_wav_path=str(f / "ref.wav"),
        use_spk_emb=True,
        cfg=2.0,
        sigma=0.25,
        temperature=0.0,
        raw_text=True,
        max_decode_steps=180,
        trim_silence=False,
        pause_mode="none",
        **kw,
    )
    sf.write(
        f / (name + ".wav"),
        y.flatten().float().cpu().numpy(),
        tts.sample_rate,
        subtype="FLOAT",
    )
    print(key, name, flush=True)
