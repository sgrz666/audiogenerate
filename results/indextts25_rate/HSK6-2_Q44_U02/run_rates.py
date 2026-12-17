import os
import json
import random
import subprocess
from pathlib import Path
import numpy as np
import torch
import soundfile as sf
from indextts.infer_v2_5 import IndexTTS2

import sys

root = Path(os.environ["DR"])

model_dir = Path(os.environ["ROOT"]) / "model/IndexTTS-2.5"
model = IndexTTS2(
    cfg_path=str(model_dir / "config.yaml"),
    model_dir=str(model_dir),
    use_bf16=True,
    device="cuda:0",
)
split = model.split_text_by_tokens
join = model.insert_interval_silence
parts = []
durations = []


def capture_text(*a, **kw):
    segments = split(*a, **kw)
    parts.extend(segments)
    print("Parts:", parts, flush=True)
    return segments


def capture_audio(wavs, sampling_rate=22050, interval_silence=200):
    assert len(wavs) == len(parts)
    for i, w in enumerate(wavs, 1):
        x = w.detach().cpu().numpy().reshape(-1).astype(np.int16)
        sf.write(root / f"index_{i:02d}.wav", x, sampling_rate, subtype="PCM_16")
        durations.append(len(x) / sampling_rate)
    return join(wavs, sampling_rate=sampling_rate, interval_silence=interval_silence)


model.split_text_by_tokens = capture_text
model.insert_interval_silence = capture_audio

rates = json.loads((root / "rates.json").read_text())
for name in sys.argv[1:]:
    factor = rates["factors"][name]["factor"]
    root = Path(os.environ["DR"]) / name
    root.mkdir(exist_ok=False)
    target = root / "index.wav"
    parts.clear()
    durations.clear()
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    options = dict(
        lang="ZH",
        max_text_tokens_per_segment=120,
        interval_silence=200,
        duration_factor=factor,
        text_normalization=True,
    )
    model.infer(
        spk_audio_prompt=str(root.parent / "ref.wav"),
        text=(root.parent / "input.txt").read_text().strip(),
        output_path=str(target),
        **options,
    )
    meta = dict(
        version=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=os.environ["IR"], text=True
        ).strip(),
        model=model_dir.name,
        device=torch.cuda.get_device_name(),
        torch=torch.__version__,
        seed=42,
        use_bf16=True,
        options=options,
        parts=parts,
        durations=durations,
        seconds=sf.info(target).duration,
    )
    (root / "index.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
