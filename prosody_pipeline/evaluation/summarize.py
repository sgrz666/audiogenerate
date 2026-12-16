"""Re-score short gaps independently of the effective-rate VAD threshold."""

from pathlib import Path
from statistics import mean

from .generate_report import report
from ..utils import read, save, audio
from ..reference.rate_analyzer import regions


def measured_gap(x, stamps):
    # The four pause probes share the boundary after 春天来了.
    end, start = stamps[3][1], stamps[4][0]
    spans = regions(x, 60)
    candidates = [
        (a[1], b[0])
        for a, b in zip(spans, spans[1:])
        if a[1] <= start + 100
        and b[0] >= end - 100
        and a[1] >= end - 260
        and b[0] <= start + 260
    ]
    if not candidates:
        return 0
    a, b = min(candidates, key=lambda t: abs(t[0] - end) + abs(t[1] - start))
    return b - a


def summarize(root):
    rows = read(root / "metrics.json")
    if len(rows) != 288 or len({r["file"] for r in rows}) != 288:
        raise ValueError("Incomplete matrix")
    for r in rows:
        if r["target_ms"]:
            r["pause_ms"] = measured_gap(audio(r["file"]), r["stamps"])
    save(root / "rescored.json", rows)
    report(root, rows)
    focus = {}
    for word, i, j in [("明天", 4, 5), ("北京", 5, 4), ("姐姐", 6, 7), ("昨天", 7, 6)]:
        diff = []
        for r in rows:
            if r["case"] != i or r["group"] != "C":
                continue
            alt = next(
                t
                for t in rows
                if t["group"] == "C"
                and t["case"] == j
                and t["voice"] == r["voice"]
                and t["seed"] == r["seed"]
            )
            a, b = r["emphasis"][word], alt["emphasis"][word]
            diff.append(
                {k: a[k] - b[k] for k in a if a[k] is not None and b[k] is not None}
            )
        focus[word] = {
            k: mean(d[k] for d in diff if k in d) for k in set().union(*diff)
        }
    save(root / "focus.json", focus)
    pauses = {
        g: {
            str(ms): [
                r["pause_ms"] for r in rows if r["target_ms"] == ms and r["group"] == g
            ]
            for ms in (100, 250, 500, 800)
        }
        for g in "ABCD"
    }
    save(root / "pauses.json", pauses)


if __name__ == "__main__":
    summarize(Path("runs/pilot"))
