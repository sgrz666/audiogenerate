import argparse
import os
from pathlib import Path
import time
import soundfile as sf
import numpy as np

from .generate import CASES, generate
from .summarize import summarize
from ..utils import DEFAULT, config, digest, read, save, mono
from ..pipeline import process
from ..reference.profile import analyze
from ..reference.alignment import Analyzer
from ..synthesis.ming_engine import MingEngine
from ..quality.audio_validator import inspect_audio


def gap(m):
    center = m["stamps"][3][1]
    gaps = [
        (a[1], b[0])
        for a, b in zip(m["spans"], m["spans"][1:])
        if a[1] - 180 <= center <= b[0] + 100
    ]
    return min(gaps, key=lambda p: abs(p[0] - center)) if gaps else (0, 0)


def pilot(cfg, watch=False):
    root = Path("runs/pilot")
    if not watch:
        generate(root, os.environ["BASE"])
    analyzer = Analyzer()
    engine = MingEngine(os.environ["BASE"], cfg["device"])
    records = []
    for ref in read("refs/refs.json"):
        voice = ref["voice_id"]
        folder = Path("profiles") / voice
        profile = analyze(
            analyzer, Path("refs") / Path(ref["ref_wav"]).name, folder, cfg
        )
        for seed in (42, 43):
            out = root / voice / str(seed)
            for sub in ("segments_raw", "segments_corrected"):
                (out / sub).mkdir(parents=True, exist_ok=True)
            for i, (text, inst) in enumerate(CASES):
                target = [100, 250, 500, 800][i - 8] if i >= 8 else None
                focus = {
                    0: ["没有通过"],
                    1: ["全班第一名"],
                    3: ["准考证"],
                    4: ["明天", "北京"],
                    5: ["明天", "北京"],
                    6: ["姐姐", "昨天"],
                    7: ["姐姐", "昨天"],
                }.get(i, [])
                row = dict(
                    segment_id=i + 1,
                    normalized_text=text,
                    instruction=inst,
                    emotion="自然",
                    emotion_intensity=0.4,
                    relative_speed=1,
                    emphasis=focus,
                    target_rate=profile["rate"],
                    pause_after_ms=0,
                )
                path = root / voice / f"{seed}-{i}-A.wav"
                deadline = time.monotonic() + 1800
                while watch and not path.exists() and time.monotonic() < deadline:
                    time.sleep(2)
                wave = None
                for g in "ABCD":
                    dest = root / voice / f"{seed}-{i}-{g}.wav"
                    if g == "D":
                        wave, rec = process(
                            engine,
                            analyzer,
                            row,
                            profile,
                            folder / "speaker_embedding.pt",
                            dict(cfg, seed=seed),
                            out,
                            digest(profile["key"], seed, row, cfg),
                            initial=wave,
                        )
                        m = rec["metrics"]
                        if target:
                            a, b = gap(m)
                            if b > a:
                                j, k = [round(t * engine.sr / 1000) for t in (a, b)]
                                wave = np.concatenate(
                                    [
                                        wave[:j],
                                        np.zeros(
                                            round(engine.sr * target / 1000), np.float32
                                        ),
                                        wave[k:],
                                    ]
                                )
                                m = inspect_audio(
                                    analyzer, mono(wave, engine.sr), row, profile, cfg
                                )
                        sf.write(dest, wave, engine.sr, subtype="FLOAT")
                    else:
                        wave, sr = sf.read(dest, dtype="float32")
                        assert sr == engine.sr
                        m = inspect_audio(analyzer, mono(wave, sr), row, profile, cfg)
                    a, b = gap(m) if target else (0, 0)
                    records.append(
                        dict(
                            voice=voice,
                            seed=seed,
                            case=i,
                            group=g,
                            file=str(dest),
                            target_ms=target,
                            pause_ms=b - a if target else None,
                            **m,
                        )
                    )
                save(root / "metrics.json", records)
                print(voice, seed, i, flush=True)
    summarize(root)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--watch", action="store_true")
    p.add_argument("--config", default=DEFAULT)
    args = p.parse_args()
    pilot(config(args.config), args.watch)
