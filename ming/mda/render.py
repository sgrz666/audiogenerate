"""Run raw, unsegmented Ming TTS with the same CAM++ prompt across arms."""

import json
import random
import shutil
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from ming_tts import MingTTS

rows = json.loads(Path("rows.json").read_text())
tts = MingTTS("base", text_normalization=False)
net = tts.model
group = sys.argv[1]
if group != "A":
    from mda.adapter import MDA, slots
    from safetensors.torch import load_file

    net.mda = MDA(group=group).cuda().eval()
    net.mda.load_state_dict(load_file(group + ".safetensors"))
out = Path("results")
out.mkdir(exist_ok=True)
targets = {}
for d in rows:
    if d["split"] == "test" and "error" not in d:
        if d["id"] in {"HSK1-4_Q09_U02", "HSK1-4_Q20_U02"}:
            continue  # balance reader sexes while keeping reference files disjoint
        targets.setdefault(d["text"], d)
for d in targets.values():
    candidates = [
        (np.dot(d["vector"], r["vector"]), r["id"], r)
        for r in rows
        if r["split"] == "test"
        and "vector" in r
        and r["role"] == d["role"]
        and r["tag"] == d["tag"]
        and r["q"] != d["q"]
        and r["text"] not in (d["text"],)
        and r not in targets.values()
    ]
    if not candidates or max(candidates)[0] < 0.60:
        print("SKIP", d["id"])
        continue
    sim, rid, ref = max(candidates)
    folder = out / d["id"]
    folder.mkdir(exist_ok=True)
    if sys.argv[1] == "A":
        for name, r in [("gt", d), ("ref", ref)]:
            shutil.copyfile(r["path"], folder / (name + ".wav"))
        (folder / "source.json").write_text(
            json.dumps(
                dict(
                    gt=d["id"],
                    reference=rid,
                    cosine=sim,
                    text=d["text"],
                    ref_text=ref["text"],
                    role=d["role"],
                    speaker=d["tag"],
                ),
                ensure_ascii=False,
            )
        )

    def render(name, **kw):
        path = folder / (name + ".wav")
        if path.exists():
            return
        random.seed(1217)
        np.random.seed(1217)
        torch.manual_seed(1217)
        y = tts.synthesize(
            task="TTS",
            text=d["text"],
            prompt_wav_path=str(folder / "ref.wav"),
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
            path, y.flatten().float().cpu().numpy(), tts.sample_rate, subtype="FLOAT"
        )
        print(path, y.numel() / tts.sample_rate, flush=True)

    if sys.argv[1] == "A":
        render("A")
        continue
    base = json.loads((folder / "A.metrics.json").read_text())
    if "ms" not in base:
        print("NO ALIGNMENT", folder)
        continue
    ms = np.array(base["ms"], dtype=float)
    plan = {"ref": ms * np.mean(ref["ms"]) / ms.mean()}
    ids = net.tokenizer(d["text"], add_special_tokens=False)["input_ids"]
    mapping = slots(net.tokenizer, dict(text=d["text"], ids=ids, start=0))
    pairs = [i for i in range(len(ms) - 1) if mapping[i][0][0] == mapping[i + 1][0][0]]
    idx = pairs[0] if pairs else len(ms) // 2 - 1
    if d["q"] in ("6", "9", "11", "16", "20"):
        plan.update(slow=ms / 0.8, normal=ms, fast=ms / 1.2)
        for key, v in [
            ("left", [450, 200]),
            ("right", [200, 450]),
            ("word", ms[idx : idx + 2] * 1.5),
        ]:
            plan[key] = ms.copy()
            plan[key][idx : idx + 2] = v
    for mode, arr in plan.items():
        name = group + "_" + mode
        dur = np.clip(np.rint(arr / 10) * 10, 10, 1910).astype(int).tolist()
        (folder / (name + ".plan.json")).write_text(
            json.dumps(
                dict(ms=dur, index=idx, same_token=bool(pairs), mode=mode, group=group)
            )
        )
        render(name, durations_ms=dur)
