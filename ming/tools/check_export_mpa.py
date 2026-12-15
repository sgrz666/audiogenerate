"""Load a fully exported model through the normal public TTS path, no checkpoint overlays."""

import os
import json
from pathlib import Path
import numpy as np
import torch
from ming_tts import MingTTS


def main():
    directory = Path(os.environ["JOB"]) / "runs/rl_v4"
    tts = MingTTS(str(directory / "exported"), device="cuda:0", text_normalization=False)
    from safetensors import safe_open

    with safe_open(str(directory / "exported/model.safetensors"), framework="pt", device="cpu") as sf:
        state = tts.model.pronunciation_adapter.state_dict()
        for key, value in state.items():
            assert torch.equal(value.cpu(), sf.get_tensor("pronunciation_adapter." + key))
    case = json.loads(Path("calibration/controlled.jsonl").read_text().splitlines()[0])
    with torch.inference_mode():
        torch.manual_seed(17)
        tts.prepare_prompt(case["prompt_wav"], True)
        signals = {}
        for label in ("hang2", "xing2"):
            torch.manual_seed(71)
            wave = tts.synthesize(
                task="TTS",
                text="他在银行工作",
                language_id="Chinese",
                raw_text=True,
                prompt_wav_path=case["prompt_wav"],
                prompt_text=case["prompt_text"],
                use_spk_emb=True,
                pronunciation=[dict(start=3, end=4, text="行", pinyin=label)],
                trim_silence=False,
                max_decode_steps=128,
                output_path=str(directory / f"export_{label}.wav"),
            )
            signals[label] = wave.cpu().float().numpy()
            assert np.isfinite(signals[label]).all() and np.std(signals[label]) > 1e-6
    print(
        json.dumps(
            dict(
                weights_equal=True,
                sample_counts={k: v.size for k, v in signals.items()},
                different_waveforms=not np.array_equal(*signals.values()),
            )
        )
    )


if __name__ == "__main__":
    main()
