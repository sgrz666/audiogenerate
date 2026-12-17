"""Frozen Ming SFT, shared seed, validation noise and budget."""

import json
import math
import random
from pathlib import Path

import torch
from mda.adapter import MDA
from safetensors.torch import load_file, save_file
from sft.data import load_audio
from sft.model import DenseSFT, load_network

torch.manual_seed(1217)
net, folder = load_network("base", "cuda")
net.eval().requires_grad_(False)
sft = DenseSFT(net, folder, speaker_dropout=0).eval()
sets = {"train": [], "val": []}
for d in json.loads(Path("rows.json").read_text()):
    if d["split"] not in sets or "error" in d:
        continue
    r = dict(
        _id=d["id"],
        audio=d["path"],
        text=d["text"],
        speaker_condition="target",
        durations_ms=d["ms"],
    )
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        r["_waveform"] = load_audio(r["audio"], net.audio.config.sample_rate)
        r["_speaker"] = sft.speaker(r)
        r["_latent"] = sft.encode(r.pop("_waveform"))
        r["_steps"] = math.ceil(len(r["_latent"]) / net.patch_size)
    sets[d["split"]].append(r)
print("cached", len(sets["train"]), len(sets["val"]), flush=True)


def loss(batch):
    with torch.autocast("cuda", torch.bfloat16):
        return sft(batch)["loss"]


@torch.no_grad()
def validate():
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(123)
        return (
            torch.stack(
                [loss(sets["val"][i : i + 6]) for i in range(0, len(sets["val"]), 6)]
            )
            .mean()
            .item()
        )


for group in ["B1", "B2", "C"]:
    torch.manual_seed(1217)
    rng = random.Random(1217)
    table = load_file("ctrl_nc.safetensors")["table"] if group == "C" else None
    net.mda = MDA(group=group, table=table).cuda()
    params = [p for p in net.mda.parameters() if p.requires_grad]
    assert all(
        n.startswith("mda.") for n, p in net.named_parameters() if p.requires_grad
    )
    opt = torch.optim.AdamW(params, lr=0.0003)
    best = float("inf")
    print(
        group,
        "initial",
        validate(),
        "params",
        sum(p.numel() for p in params),
        flush=True,
    )
    for step in range(1, 121):
        batch = rng.sample(sets["train"], 6)
        if rng.random() < 0.1:
            # Skip gradients on the unconditional branch while keeping the update budget fixed.
            batch = [
                dict(r, durations_ms=None) if i == 0 else r for i, r in enumerate(batch)
            ]
        opt.zero_grad(set_to_none=True)
        value = loss(batch)
        value.backward()
        grad = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        if step == 1 or step % 20 == 0:
            score = validate()
            print(group, step, value.item(), grad.item(), score, flush=True)
            if score < best:
                best = score
                save_file(
                    net.mda.state_dict(),
                    group + ".safetensors",
                    metadata={"step": str(step), "group": group},
                )
