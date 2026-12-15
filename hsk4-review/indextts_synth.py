"""Synthesize the 14 HSK4 feedback cases + Q28 declarative control with IndexTTS-2.5."""

from __future__ import annotations

import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import soundfile as sf
import torch

REPO_DIR = Path("/data/shangguanrz/projectsss/speakgenerate/experiments/model-test/repos/index-tts")
MODEL_DIR = Path("/data/shangguanrz/projectsss/speakgenerate/model/IndexTTS-2.5")
SEED = 71


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main() -> None:
    sys.path.insert(0, str(REPO_DIR))
    from indextts.infer_v2_5 import IndexTTS2

    out = Path(__file__).resolve().parent
    job = out.parent
    ref = json.loads((job / "datasets/hsk_a/pilot_eval.jsonl").read_text(encoding="utf-8").splitlines()[0])
    ref_wav = ref["prompt_wav"]
    cases = json.loads((out / "cases.json").read_text(encoding="utf-8"))
    cases.append({"unit_id": "decl", "text": "你昨天睡得很晚。"})

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    t_load = time.perf_counter()
    model = IndexTTS2(
        cfg_path=str(MODEL_DIR / "config.yaml"),
        model_dir=str(MODEL_DIR),
        use_bf16=True,
        device=device,
        use_qwen_emo=False,
    )
    print(f"loaded IndexTTS-2.5 on {device} in {time.perf_counter() - t_load:.2f}s ref={ref_wav}", flush=True)

    overwrite = bool(os.environ.get("OVERWRITE"))
    for case in cases:
        uid = case["unit_id"]
        target = out / "audio" / f"idx_{uid}.wav"
        if target.exists() and not overwrite:
            print(f"skip {uid} (exists)", flush=True)
            continue
        t0 = time.perf_counter()
        seed_all(SEED)
        model.infer(
            spk_audio_prompt=str(ref_wav),
            text=case["text"],
            lang="ZH",
            output_path=str(target),
            use_emo_text=False,
        )
        wav, sr = sf.read(str(target), dtype="float32")
        wav = np.asarray(wav).reshape(-1)
        assert wav.size > 0 and np.isfinite(wav).all(), f"{uid}: invalid audio"
        sf.write(str(target), wav, sr, subtype="PCM_16")
        print(
            f"{uid} dur={len(wav) / sr:.3f}s sr={sr} peak={float(np.abs(wav).max()):.3f} elapsed={time.perf_counter() - t0:.2f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
