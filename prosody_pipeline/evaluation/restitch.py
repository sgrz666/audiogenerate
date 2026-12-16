"""Re-evaluate the delivery stage on frozen, previously selected candidates."""

import argparse
from pathlib import Path
import soundfile as sf

from ..pipeline import finish, flags
from ..planner.schema import spoken
from ..synthesis import ming_engine  # noqa: F401
from ..utils import read, save, fingerprint


def restitch(source, out):
    manifest = read(source / "run_manifest.json")
    if manifest["status"] not in ("review", "warning", "ok"):
        raise ValueError("Source run incomplete")
    profile = read("profiles/NARRATOR/speaker_profile.json")
    if manifest["profile"] != profile["key"]:
        raise ValueError("Profile mismatch")
    targets = read(source / "rate_budget.json")
    records, waves = [], []
    for row in targets:
        path = source / "segments_corrected" / f"{row['segment_id']:04d}.wav"
        record = read(path.with_suffix(".json"))
        if record["sha"] != fingerprint(path):
            raise ValueError("Candidate changed")
        x, sr = sf.read(path, dtype="float32")
        m = record["metrics"]
        m["length_delta"] = len(spoken(m["recognized"])) - row["chars"]
        record["warnings"] = flags(m, manifest["config"])
        records.append(record)
        waves.append(x)
    out.mkdir(exist_ok=True, parents=True)
    manifest.update(source=str(source), stage="restitch")
    save(out / "plan.json", read(source / "plan.json"))
    save(out / "rate_budget.json", targets)
    return finish(
        waves, records, targets, sr, profile, manifest["config"], out, manifest
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("sizes", nargs="*", type=int)
    args = parser.parse_args()
    for size in args.sizes or [300, 800, 1500]:
        stats = restitch(
            Path(f"runs/reading/long{size}"), Path(f"runs/delivery/long{size}")
        )
        print(
            size,
            stats["chars"],
            stats["deviation"],
            stats["cer"],
            stats["within_5"],
            stats["pause_mae_ms"],
        )
