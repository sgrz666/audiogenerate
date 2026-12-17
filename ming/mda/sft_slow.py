"""SFT speed label comparison on the archived HSK1 clone pairs."""

import hashlib
import json
import random
import shutil
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from ming_tts import MingTTS
from sft.model import load_network
from sft.rl.policy import apply_sft_checkpoint
from tts_tasks import build_task_generation_kwargs

mode = sys.argv[1]
assert mode in ("plain", "slow")
if (
    hashlib.file_digest(open("A_best.pt", "rb"), "sha256").hexdigest()
    != "9be91bfd14278372dfd78457c0d13a96f096fd1bd17cbbdc06bf0f1cf1012a4b"
):
    raise ValueError("Wrong SFT checkpoint")
rows = {r["id"]: r for r in json.loads(Path("rows.json").read_text())}
sources = sorted(Path("../results").glob("*/source.json"))
assert len(sources) == 18
for source in sources:
    m = json.loads(source.read_text())
    g, r = rows[m["gt"]], rows[m["reference"]]
    assert (
        g["paper"] == r["paper"] == "HSK1-4"
        and g["q"] != r["q"]
        and g["role"] == r["role"]
        and g["tag"] == r["tag"]
    )
    assert g["text"] == m["text"] and r["text"] == m["ref_text"] and m["cosine"] >= 0.6
    assert g["review"] == r["review"] == "是" and g["cut"] == r["cut"] == "正常"
    assert "".join(c for c in g["text"] if c.isalnum()) != "".join(
        c for c in r["text"] if c.isalnum()
    )
    f = Path("results") / g["id"]
    f.mkdir(exist_ok=True, parents=True)
    for n in ("gt.wav", "ref.wav", "source.json"):
        if not (f / n).exists():
            shutil.copyfile(source.parent / n, f / n)
tts = MingTTS("base", text_normalization=False)
net, _ = load_network("base", "cuda")
print(apply_sft_checkpoint(net, "A_best.pt"), flush=True)
tts.model = net.to(torch.bfloat16).eval()
for source in sources:
    f = Path("results") / source.parent.name
    m = json.loads(source.read_text())
    path = f / (mode + ".wav")
    if path.exists():
        continue
    kw = (
        dict(task="BASIC", controls={"speed": "慢速"})
        if mode == "slow"
        else dict(task="TTS")
    )
    kw.update(
        text=m["text"],
        prompt_wav_path=str(f / "ref.wav"),
        use_spk_emb=True,
        cfg=2.0,
        sigma=0.25,
        temperature=0.0,
    )
    req = build_task_generation_kwargs(**kw)
    (f / (mode + ".plan.json")).write_text(
        json.dumps(
            dict(kwargs=kw, instruction=req["instruction"], seed=1217),
            ensure_ascii=False,
        )
    )
    random.seed(1217)
    np.random.seed(1217)
    torch.manual_seed(1217)
    y = tts.synthesize(
        **kw, raw_text=True, max_decode_steps=180, trim_silence=False, pause_mode="none"
    )
    sf.write(path, y.flatten().float().cpu().numpy(), tts.sample_rate, subtype="FLOAT")
    print(path, y.numel() / tts.sample_rate, flush=True)
