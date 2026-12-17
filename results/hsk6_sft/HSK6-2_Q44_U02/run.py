from pathlib import Path
import hashlib
import json
import os
import sys
import torch
import soundfile as sf
import numpy as np
from ming_tts import MingTTS
from prosody_pipeline.planner.schema import spoken

p = Path(os.environ["S"]) / "research/public_hsk/首尾缺字修复/B_best.pt"
with p.open("rb") as f:
    sha = hashlib.file_digest(f, "sha256").hexdigest()
assert sha == "d8ae04dc2df63ce889d0a1eac0c4eb30c4802314f1a07ffb006079b868470a96"
d = torch.load(p, map_location="cpu", weights_only=True)
m = MingTTS(os.environ["BASE"], device="cuda:0", text_normalization=False)
weights = dict(m.model.named_parameters())
params = d["trainable"]
lora = d["config"]["lora"]
used = set()
pairs = 0
heads = 0
with torch.no_grad():
    for k, v in params.items():
        if ".lora_B." in k:
            continue
        used.add(k)
        if ".lora_A." in k:
            dest = (
                k.split(".lora_A.")[0].replace("model.base_model.model.", "model.", 1)
                + ".weight"
            )
            b = k.replace(".lora_A.", ".lora_B.")
            used.add(b)
            w = weights[dest]
            updated = w.float() + (params[b].float() @ v.float()).to(w.device) * (
                lora["lora_alpha"] / lora["r"]
            )
            pairs += 1
        else:
            w = weights[k]
            updated = v
            heads += 1
        assert w.shape == updated.shape and torch.isfinite(updated).all()
        w.copy_(updated)
assert used == set(params) and pairs == 96 and heads == 245
print("Loaded B", pairs, heads, flush=True)


def synth(tag):
    old = json.loads((Path(os.environ["OUT"]) / (tag + ".json")).read_text())
    args = old["args"]
    assert (
        args["text"] == Path("input.txt").read_text().strip()
        and args["prompt_text"] == Path("ref.txt").read_text().strip()
    )
    if args["task"] == "FREEFORM":
        assert args["instruction"] == Path("instruction.txt").read_text().strip()
    m._prompt_cache.clear()
    parts = []
    checks = []

    def write(name, x):
        assert np.isfinite(x).all() and len(x)
        sf.write(name, x, m.sample_rate, subtype="FLOAT")
        z, s = sf.read(name, dtype="float32")
        assert s == m.sample_rate and np.array_equal(z, x)
        checks.append(
            dict(
                file=name,
                seconds=len(z) / s,
                peak=float(abs(z).max()),
                samples_over_range=int(np.sum(abs(z) >= 1)),
                subtype="FLOAT",
            )
        )

    generate = m.model.generate

    def capture(**kw):
        y = generate(**kw)
        parts.append(kw["text"])
        write(f"{tag}_{len(parts):02d}.wav", y.cpu().float().numpy().reshape(-1))
        print(tag, len(parts), flush=True)
        return y

    m.model.generate = capture
    torch.manual_seed(old["seed"])
    y = m.synthesize(**args).cpu().float().numpy().reshape(-1)
    m.model.generate = generate
    assert parts == old["parts"] and spoken("".join(parts)) == spoken(args["text"])
    write(tag + ".wav", y)
    Path(tag + ".json").write_text(
        json.dumps(
            dict(
                args=args,
                seed=old["seed"],
                parts=parts,
                seconds=len(y) / m.sample_rate,
                adapter=p.name,
                sha256=sha,
                lora=lora,
                pairs=pairs,
                heads=heads,
                torch=torch.__version__,
                gpu=torch.cuda.get_device_name(),
                checks=checks,
            ),
            ensure_ascii=False,
            indent=2,
        )
    )


for tag in sys.argv[1:]:
    synth(tag)
