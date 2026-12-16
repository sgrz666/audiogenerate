"""Generate paired raw samples. D is derived from C in the scoring pass."""

import json
import os
from pathlib import Path

import soundfile as sf
import torch

from prosody_pipeline.synthesis.ming_engine import MingEngine

NEUTRAL = "请用自然平稳的普通话朗读，吐字清晰，语速适中。"
CASES = [
    ("他本以为自己没有通过考试。", "略带失落，语速稍慢，强调没有通过。"),
    ("没想到，他获得了全班第一名！", "克制而欣喜，轻快地强调全班第一名。"),
    ("你真的打算明天就出发吗？", "略带疑惑，句末自然上扬。"),
    ("请大家把准考证放在桌子上。", "沉稳清楚地播报，强调准考证。"),
    ("小王明天要去北京参加比赛。", "平静叙述，重点强调明天。"),
    ("小王明天要去北京参加比赛。", "平静叙述，重点强调北京。"),
    ("这本书是姐姐昨天送给我的。", "自然地强调姐姐。"),
    ("这本书是姐姐昨天送给我的。", "自然地强调昨天。"),
    *[
        ("春天来了，花都开了，小草也绿了。", f"自然朗读，在春天来了之后停顿{ms}毫秒。")
        for ms in (100, 250, 500, 800)
    ],
]


def generate(out, base):
    engine = MingEngine(base)
    refs = json.loads(Path("refs/refs.json").read_text(encoding="utf8"))
    for ref in refs:
        voice = ref["voice_id"]
        wav = Path("refs") / Path(ref["ref_wav"]).name
        folder = out / voice
        folder.mkdir(exist_ok=True, parents=True)
        emb = folder / "speaker_embedding.pt"
        torch.save(engine.model._load_prompt([str(wav)])[1][0].cpu(), emb)
        for seed in (42, 43):
            for i, (text, inst) in enumerate(CASES):
                for group in "CBA":
                    dest = folder / f"{seed}-{i}-{group}.wav"
                    if dest.exists():
                        sf.info(dest)
                        continue
                    clone = (wav, ref["ref_text"]) if group == "A" else None
                    wave = engine.synthesize(
                        text, inst if group == "C" else NEUTRAL, emb, seed, clone
                    )
                    sf.write(dest, wave, engine.sr, subtype="FLOAT")
                    print(dest, len(wave) / engine.sr, flush=True)


if __name__ == "__main__":
    generate(Path("runs/pilot"), os.environ["BASE"])
