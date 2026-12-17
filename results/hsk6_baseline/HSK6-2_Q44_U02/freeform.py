import os
import sys
import json
import torch
import soundfile as sf
from pathlib import Path
from ming_tts import MingTTS
from prosody_pipeline.planner.schema import spoken

cfg = float(sys.argv[1])
tag = f"freeform{cfg}"
m = MingTTS(os.environ["BASE"], device="cuda:0", text_normalization=False)
text = Path("input.txt").read_text().strip()
args = dict(
    task="FREEFORM",
    instruction=Path("instruction.txt").read_text().strip(),
    language_id="Chinese",
    text=text,
    prompt_wav_path="ref.wav",
    prompt_text=Path("ref.txt").read_text().strip(),
    use_spk_emb=True,
    raw_text=False,
    max_length=42,
    trim_silence=True,
    pause_mode="hsk",
    cfg=cfg,
    sigma=0.25,
    temperature=0.0,
)
parts = []
generate = m.model.generate


def log(**kw):
    y = generate(**kw)
    parts.append(kw["text"])
    sf.write(
        f"{tag}_{len(parts):02d}.wav",
        y.cpu().float().numpy().reshape(-1),
        m.sample_rate,
        subtype="FLOAT",
    )
    print(tag, len(parts), kw["text"], flush=True)
    return y


m.model.generate = log
torch.manual_seed(42)
y = m.synthesize(**args).cpu().float().numpy().reshape(-1)
assert spoken("".join(parts)) == spoken(text)
sf.write(tag + ".wav", y, m.sample_rate, subtype="FLOAT")
Path(tag + ".json").write_text(
    json.dumps(
        dict(
            args=args,
            seed=42,
            parts=parts,
            seconds=len(y) / m.sample_rate,
            peak=float(abs(y).max()),
            torch=torch.__version__,
            gpu=torch.cuda.get_device_name(),
        ),
        ensure_ascii=False,
        indent=2,
    )
)
