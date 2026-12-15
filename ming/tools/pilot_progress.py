"""Read-only status of isolated V3 pilots. File counts never imply a live process."""

import argparse
import json
from pathlib import Path
import re


def worker(pid, workspace, config):
    """Check PID, working directory and the exact --config argument against /proc."""
    process = Path("/proc") / str(pid)
    try:
        argv = (process / "cmdline").read_bytes().decode().split("\0")
        if "sft.train" not in argv or "--config" not in argv:
            return False
        folder = (process / "cwd").resolve(strict=True)
        source = folder / argv[argv.index("--config") + 1]
        return folder == workspace and source.resolve() == config.resolve()
    except (FileNotFoundError, ProcessLookupError):
        return False


def status(root, arm, pid, workspace):
    output = root / arm
    log = root / ("a0.log" if arm == "a0_sft" else arm + ".log")

    def count(key):
        file = output / key
        if not file.is_file():
            return 0
        with file.open("rb") as f:
            return sum(line.endswith(b"\n") for line in f)

    live = worker(pid, workspace, root / (arm + ".yaml"))
    report = output / "report.json"
    if report.is_file():
        details = json.loads(report.read_text())
        state = "reported"
        updates = details["updates_applied"]
    else:
        state = "running" if live else "stopped_without_report"
        updates = None
    with log.open("rb") as f:
        f.seek(max(0, log.stat().st_size - 8192))
        progress = re.findall(rb"(\d+)/256 \[", f.read())
    return dict(
        arm=arm,
        pid=pid,
        live=live,
        state=state,
        steps=count("train.jsonl"),
        updates=updates,
        candidates=len(list((output / "rollouts").glob("step*.wav"))),
        regenerated=len(list((output / "rollouts").glob("after_*.wav"))),
        evaluation=count("eval_after.jsonl"),
        last_patch=int(progress[-1]) if live and progress else None,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("workers", nargs="+", help="arm=pid from the original launch")
    args = parser.parse_args()
    for arg in args.workers:
        arm, pid = arg.split("=")
        print(json.dumps(status(args.root, arm, int(pid), Path.cwd())))
