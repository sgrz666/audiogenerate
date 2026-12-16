import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ming"))


class MingEngine:
    def __init__(self, base, device="cuda:0"):
        from ming_tts import MingTTS

        self.model = MingTTS(str(base), device=device, text_normalization=False)
        self.sr = self.model.sample_rate

    def synthesize(self, text, instruction, embedding, seed, clone=None):
        torch.manual_seed(seed)
        args = dict(
            task="FREEFORM", instruction=instruction, spk_emb_path=str(embedding)
        )
        if clone:
            args = dict(task="TTS", prompt_wav_path=str(clone[0]), prompt_text=clone[1])
        wave = self.model.synthesize(
            text=text,
            raw_text=True,
            use_spk_emb=True,
            use_zero_spk_emb=False,
            trim_silence=False,
            **args,
        )
        return wave.float().cpu().numpy().reshape(-1)
