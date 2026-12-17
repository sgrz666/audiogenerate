"""One shared stock model, independent toggles and no resampling of outputs."""

from pathlib import Path
import shutil
import os
import sys
from common import J, engine, read, save, seed
from adapter import attach, load
import soundfile as sf

mode = sys.argv[1]
kinds = sys.argv[2:]
cases = read("evaluation.json")
if mode in ("full", "upper"):
    root = Path(os.environ["OUT"])
    cases.append(
        dict(
            gt=dict(
                id="HSK6-2_Q44_U02",
                level=6,
                audio=str(root / "gt.wav"),
                text=(root / "input.txt").read_text().strip(),
            ),
            ref=dict(
                id="HSK6-2_Q37_U02",
                audio=str(root / "ref.wav"),
                text=(root / "ref.txt").read_text().strip(),
            ),
        )
    )
tts = engine()
layers = {}
for k in kinds:
    obj = tts.gpt if k == "gpt" else tts.s2mel.models["cfm"]
    layers[k] = attach(obj, k)
    load(layers[k], J / mode / k / "best.pt")
    obj.eval()
original = tts.insert_interval_silence


def capture(wavs, sampling_rate=22050, interval_silence=200):
    assert len(wavs) == len(parts)
    if len(wavs) > 1:
        for j, w in enumerate(wavs):
            sf.write(
                dest / f"{name}_{j:02d}.wav",
                w.cpu().numpy().flatten().astype("int16"),
                sampling_rate,
            )
    return original(
        wavs, sampling_rate=sampling_rate, interval_silence=interval_silence
    )


tts.insert_interval_silence = capture
split = tts.split_text_by_tokens


def record(*a, **kw):
    out = split(*a, **kw)
    parts.extend(out)
    return out


tts.split_text_by_tokens = record
for case in cases:
    dest = J / mode / "listen" / case["gt"]["id"]
    dest.mkdir(parents=True, exist_ok=True)
    for key in ("gt", "ref"):
        shutil.copyfile(case[key]["audio"], dest / (key + ".wav"))
    save(dest / "case.json", case)
    for name in ["base", *kinds] + (["both"] if len(kinds) == 2 else []):
        if mode == "upper" and name == "base":
            continue
        if (dest / (name + ".json")).exists():
            continue
        for k in layers:
            for layer in layers[k].values():
                layer.enabled = name in (k, "both")
        seed(42)
        parts = []
        output = dest / (name + ".wav")
        if output.exists():
            raise FileExistsError(output)
        tts.infer(
            spk_audio_prompt=str(dest / "ref.wav"),
            text=case["gt"]["text"],
            lang="ZH",
            output_path=str(output),
            duration_factor=1.0,
            interval_silence=200,
            max_text_tokens_per_segment=120,
        )
        save(
            dest / (name + ".json"),
            dict(
                parts=parts,
                seed=42,
                duration_factor=1.0,
                seconds=sf.info(output).duration,
            ),
        )
        print("SAMPLE", name, dest, flush=True)
