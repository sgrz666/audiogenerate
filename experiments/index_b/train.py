"""Independent B-voice GPT and CFM experiments, no base checkpoint writes."""

import sys
import time
import random
import json
from functools import lru_cache
from collections import defaultdict
import torch
from adapter import attach, params, load
from common import J, read, save, seed, engine
from vendor import forward as fw

mode, kind = sys.argv[1:3]
assert kind in ("gpt", "cfm")
path = J / mode / kind
path.mkdir(parents=True, exist_ok=True)
assert not (path / "result.json").exists()
seed(42)
data = read(mode + "/data.json")
tts = engine()
model = tts.gpt if kind == "gpt" else tts.s2mel.models["cfm"]
if kind == "gpt":
    fw.configure_gpt_for_training(model, False, 0.0)
    model.gpt.config.use_cache = False
else:
    model.train()
    for mod in model.modules():
        if isinstance(mod, torch.nn.Dropout):
            mod.p = 0.0
layers = attach(model, kind)
ps = params(layers)
assert set(p for p in model.parameters() if p.requires_grad) == set(ps.values())
lr = 5e-5 if kind == "gpt" else 2e-5
opt = torch.optim.AdamW(ps.values(), lr=lr, weight_decay=0.01)
epochs = 3
print("trainable", sum(p.numel() for p in ps.values()), flush=True)


@lru_cache(512)
def fetch(uid):
    return torch.load(
        J / "cache" / (uid + ".pt"), weights_only=True, map_location="cpu"
    )


def loss(row):
    a, b = fetch(row["prompt"]), fetch(row["id"])

    def one(x):
        return x.unsqueeze(0).cuda()

    def length(n):
        return torch.tensor([n], device="cuda")

    if kind == "gpt":
        return fw.gpt_training_forward(
            model,
            one(a["style"]),
            one(a["emo_vec"]),
            length(b["lang_token"]),
            one(b["text_tokens"]),
            length(b["n_text_tokens"]),
            one(b["codes"]),
            length(b["n_codes"]),
        ).mel_loss()
    mel = one(torch.cat([a["mel"], b["mel"]], 1)).float()
    mu = one(torch.cat([a["mu_prompt"], b["mu_target"]], 0)).float()
    return fw.cfm_training_forward(
        model,
        mel,
        length(mel.size(-1)),
        length(a["mel_len"]),
        mu,
        one(a["style"]),
        deterministic=True,
    )[0]


@torch.no_grad()
def validate():
    levels = defaultdict(list)
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(117)
        for r in data["val"]:
            levels[r["level"]].append(float(loss(r)))
    return {str(k): sum(v) / len(v) for k, v in levels.items()}


def avg(d):
    return sum(d.values()) / len(d)


def snapshot(f):
    torch.save({k: v.detach().cpu() for k, v in ps.items()}, path / f)


def update(rows):
    opt.zero_grad(set_to_none=True)
    total = 0.0
    for r in rows:
        v = loss(r) / len(rows)
        v.backward()
        total += float(v.detach())
    norm = float(
        torch.nn.utils.clip_grad_norm_(list(ps.values()), 1.0, error_if_nonfinite=True)
    )
    assert norm > 0 and all(w.grad is not None for w in ps.values())
    opt.step()
    return total, norm


initial = validate()
print("initial", initial)
if mode == "pilot":
    with torch.random.fork_rng(devices=[0]):
        probe = []
        for step in range(6):
            torch.manual_seed(123)
            probe.append(update(data["train"][:1])[0])
        print("probe", probe)
        assert min(probe[1:]) < probe[0]
    for layer in layers.values():
        layer.b.data.zero_()
    opt.state.clear()
else:
    probe = []
best = float("inf")
history = []
for epoch in range(epochs):
    rows = list(data["train"])
    random.Random(42 + epoch).shuffle(rows)
    start = time.time()
    values = []
    for i in range(0, len(rows), 3):
        val, norm = update(rows[i : i + 3])
        values.append(val)
        if i % 60 == 0:
            print("batch", epoch, i, val, norm)
    scores = validate()
    result = dict(
        epoch=epoch + 1,
        seconds=time.time() - start,
        loss=sum(values) / len(values),
        validation=scores,
        mean=avg(scores),
    )
    history.append(result)
    print(json.dumps(result))
    save(path / "history.json", history)
    if result["mean"] < best:
        best = result["mean"]
        snapshot("best.pt")
snapshot("last.pt")
load(layers, path / "best.pt")
reloaded = validate()
for layer in layers.values():
    layer.enabled = False
off = validate()
print("restore", off, reloaded)
assert abs(avg(off) - avg(initial)) < 0.0001 and abs(avg(reloaded) - best) < 0.0001
save(
    path / "result.json",
    dict(
        kind=kind,
        rank=8,
        alpha=16,
        seed=42,
        lr=lr,
        batch=3,
        trainable=sum(w.numel() for w in ps.values()),
        probe=probe,
        initial=initial,
        off=off,
        reloaded=reloaded,
        history=history,
        best=best,
        base=avg(initial),
        gpu_peak=torch.cuda.max_memory_allocated(),
    ),
)
