"""Cache teacher-forced AR states, train progress and stop on HSK1 only."""

import json
import math
import random
from pathlib import Path

import torch
from mda.progress import Progress
from safetensors.torch import save_file
from sft.data import load_audio
from sft.model import DenseSFT, load_network
from torch.nn import functional as F

torch.manual_seed(1217)
net, folder = load_network("base", "cuda")
net.eval().requires_grad_(False)
sft = DenseSFT(net, folder, speaker_dropout=0).eval()
sets = {"train": [], "val": []}
with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
    for r in json.loads(Path("rows.json").read_text()):
        if r["split"] not in sets or "error" in r:
            continue
        d = dict(
            _id=r["id"],
            text=r["text"],
            audio=r["path"],
            speaker_condition="target",
            _waveform=load_audio(r["path"], net.audio.config.sample_rate),
        )
        d["_speaker"] = sft.speaker(d)
        d["_latent"] = sft.encode(d.pop("_waveform"))
        n = d["_steps"] = math.ceil(len(d["_latent"]) / net.patch_size)
        flow, *_ = sft.forward_acoustic_conditions([d])
        z = flow["cond"]
        flow.pop("patch_size")
        step = torch.arange(1, n + 1, device=z.device, dtype=torch.float32)
        flow.update(
            step=step,
            total=torch.full_like(step, n),
            chars=torch.full_like(step, len(r["ms"])),
            logits=net.stop_head(z)[:, 0].float(),
        )
        sets[r["split"]].append(flow)
print("cached", *[len(v) for v in sets.values()], flush=True)
torch.manual_seed(1217)
model = Progress().cuda()
opt = torch.optim.AdamW(model.parameters(), lr=0.0005)
rng = random.Random(1217)


def run(batch):
    data = {k: torch.cat([r[k] for r in batch]) for k in batch[0]}
    t, n, c, logits = [data.pop(k) for k in ("step", "total", "chars", "logits")]
    delta, bias = model(data["cond"], t, n, c)
    with torch.autocast("cuda", torch.bfloat16):
        with torch.no_grad():
            ref = net.flowloss.cfm(
                **data, patch_size=net.patch_size, reduction="details"
            )
        pred = net.flowloss.cfm(
            **dict(data, cond=(data["cond"] + delta).to(data["cond"].dtype)),
            patch_size=net.patch_size,
            reduction="details",
            noise=ref["noise"],
            time=ref["time"],
        )
    mask = ref["valid_mask"]
    fit = pred["frame_error"][mask].mean()
    keep = F.mse_loss(pred["prediction"][mask].float(), ref["prediction"][mask].float())
    ratio = delta.square().mean(-1) / data["cond"].float().square().mean(-1).clamp_min(
        1e-8
    )
    # Same next-patch stop decision as inference. Ignore the two ambiguous patches before end.
    score = logits[:, 1] - logits[:, 0] + bias
    stop = (F.softplus(-score[t == n]).mean() + F.softplus(score[t < n - 2]).mean()) / 2
    return torch.stack(
        [
            fit + keep * 0.5 + 0.02 * ratio.mean() + 0.01 * stop,
            fit,
            keep,
            ratio.detach().mean().sqrt(),
            stop,
        ]
    )


@torch.no_grad()
def val():
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(123)
        return (
            torch.stack(
                [run(sets["val"][i : i + 5]) for i in range(0, len(sets["val"]), 5)]
            )
            .mean(0)
            .tolist()
        )


best = float("inf")
print(0, val(), flush=True)
for i in range(1, 161):
    opt.zero_grad(set_to_none=True)
    loss = run(rng.sample(sets["train"], 6))
    loss[0].backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    opt.step()
    if i % 20 == 0:
        stats = val()
        print(i, stats, flush=True)
        if stats[0] < best:
            best = stats[0]
            save_file(
                model.state_dict(), "progress.safetensors", metadata={"step": str(i)}
            )
