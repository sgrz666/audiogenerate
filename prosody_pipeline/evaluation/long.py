import os
import argparse
import time
import soundfile as sf
from pathlib import Path
from ..pipeline import run
from ..planner.schema import spoken
from ..reference.alignment import Analyzer
from ..synthesis.ming_engine import MingEngine
from ..utils import config, read


class Replay:
    """Reuse matched raw candidates from a previous run, then remeasure for each budget."""

    def __init__(self, engine, source, cfg):
        self.engine = engine
        self.sr = engine.sr
        self.source = source
        manifest = read(source / "run_manifest.json")
        model = Path(os.environ["BASE"]) / "model.safetensors"
        identity = [
            str(model.resolve()),
            model.stat().st_size,
            model.stat().st_mtime_ns,
        ]
        if (
            manifest["profile"] != read("profiles/NARRATOR/speaker_profile.json")["key"]
            or manifest["config"] != cfg
            or manifest["model"] != identity
        ):
            raise ValueError("Incompatible source run")
        self.tags = {
            r["normalized_text"]: f"{r['segment_id']:04d}"
            for r in read(source / "plan.json")
        }

    def synthesize(self, text, inst, emb, seed):
        if text in self.tags:
            info = self.source / "segments_corrected" / (self.tags[text] + ".json")
            deadline = time.monotonic() + 1800
            while not info.exists() and time.monotonic() < deadline:
                if read(self.source / "run_manifest.json")["status"] != "running":
                    break
                time.sleep(3)
            if info.exists():
                for attempt in read(info)["attempts"]:
                    if attempt["seed"] == seed and attempt["instruction"] == inst:
                        x, sr = sf.read(
                            self.source / "segments_raw" / attempt["file"],
                            dtype="float32",
                        )
                        if sr == self.sr:
                            return x
        return self.engine.synthesize(text, inst, emb, seed)


def material():
    rows = []
    for i, line in enumerate(
        Path(__file__).with_name("reading.txt").read_text(encoding="utf8").splitlines(),
        1,
    ):
        mood, word, speed = {
            4: ("失望", "失望", 0.95),
            8: ("惊喜", "这么多", 1.05),
            10: ("疑惑", "明天", 0.98),
            21: ("欣喜", "外公", 1.05),
            37: ("意外", "雨声", 0.97),
        }.get(i, ("平静", "", 1))
        rows.append(
            dict(
                segment_id=i,
                text=line,
                emotion=mood,
                emotion_intensity=0.4,
                relative_speed=speed,
                emphasis=[word] if word else [],
                pause_after_ms=400,
                instruction="以中文听力考试的叙述风格自然朗读，保持音色稳定。",
            )
        )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("sizes", nargs="*", type=int)
    parser.add_argument("--reuse", type=Path)
    parser.add_argument("--output", type=Path, default=Path("runs/reading"))
    args = parser.parse_args()
    cfg = config()
    a = Analyzer()
    e = MingEngine(os.environ["BASE"])
    rows = material()
    if args.reuse:
        e = Replay(e, args.reuse, cfg)
    for n in args.sizes or [300, 800, 1500]:
        cut = min(
            range(1, len(rows) + 1),
            key=lambda k: abs(sum(len(spoken(r["text"])) for r in rows[:k]) - n),
        )
        text = "".join(r["text"] for r in rows[:cut])
        run(e, a, text, rows[:cut], "profiles/NARRATOR", args.output / f"long{n}", cfg)
