import json
import os
import random
from pathlib import Path
import torch

J = Path(os.environ["JOB"])


def read(name):
    return json.loads((J / name).read_text(encoding="utf8"))


def save(name, data):
    p = J / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8"
    )


def engine():
    from indextts.infer_v2_5 import IndexTTS2

    md = os.environ["MD"]
    return IndexTTS2(
        cfg_path=md + "/config.yaml", model_dir=md, use_bf16=True, device="cuda:0"
    )


def accepted(r):
    return (
        r["similarity"] >= 0.65
        and r.get("cer", 1) <= 0.08
        and r["status"] == "automatic"
    )


def pool():
    return [
        json.loads(line)
        for line in (J / "screen.jsonl").read_text().splitlines(keepends=True)
        if line.endswith("\n")
    ]


def seed(n):
    import numpy as np

    random.seed(n)
    np.random.seed(n)
    torch.manual_seed(n)
