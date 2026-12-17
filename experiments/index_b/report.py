"""Offline, no external dependencies. Copies no source recordings outside the run."""

import json
import csv
import random
import hashlib
import sys
from pathlib import Path
import statistics as st

root = Path(sys.argv[1])


def read(f):
    return json.loads(f.read_text(encoding="utf8"))


def save(name, data):
    (root / name).write_text(
        json.dumps(data, indent=2, ensure_ascii=False), encoding="utf8"
    )


def path(f):
    return f.relative_to(root).as_posix()


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


models = {}
rows = []
answers = {}
randomizer = random.Random(42)
for mode in ["pilot", "full", "upper"]:
    models[mode] = {}
    for k in ("gpt", "cfm"):
        p = root / mode / k
        r = read(p / "result.json")
        models[mode][k] = dict(
            base=r["base"],
            best=r["best"],
            by_level=r["reloaded"],
            change=r["best"] / r["base"] - 1,
            sha256=sha(p / "best.pt"),
            parameters=r["trainable"],
        )
    for d in sorted((root / mode / "listen").glob("HSK*")):
        case = read(d / "case.json")
        ms = read(d / "metrics.json")
        for k in ("base", "gpt", "cfm", "both"):
            if k not in ms:
                assert k == "base" and mode == "upper"
                continue
            v = ms[k]
            assert (
                sha(d / v["file"]) == v["sha"]
                and sha(d / v["listen"]["file"]) == v["listen"]["sha"]
            )
            rows.append(
                dict(
                    mode=mode,
                    kind=k,
                    id=d.name,
                    level=case["gt"]["level"],
                    path=path(d / v["listen"]["file"]),
                    seconds=v["seconds"],
                    gt_speed=ms["gt"]["cps"],
                    speed=v["cps"],
                    speed_error=v["cps"] / ms["gt"]["cps"] - 1,
                    gt=v["speaker_gt"],
                    anchor=v["speaker_b"],
                    ref=v["speaker_ref"],
                    cer=v["cer"],
                    delta=v["delta_chars"],
                    peak_count=v["full_scale"],
                    lf_change=v["lf_change"],
                    max_gap=max(v["pauses"], default=0),
                    asr=v["asr"],
                    chunks=len(v["raw"]),
                )
            )
assert len(rows) == 51
save("summary.json", dict(models=models, rows=rows))
with (root / "scores.csv").open("w", newline="", encoding="utf-8-sig") as f:
    out = csv.DictWriter(f, list(rows[0]))
    out.writeheader()
    out.writerows(rows)

cases = []
for d in sorted((root / "full/listen").glob("HSK*"), reverse=True):
    c = read(d / "case.json")
    labels = dict(base="基座", gpt="GPT", cfm="CFM", both="GPT + CFM")
    variants = []
    for r in rows:
        if r["id"] != d.name:
            continue
        name = r["mode"] + "-" + r["kind"]
        title = labels[r["kind"]]
        if r["kind"] != "base":
            title = (
                {"pilot": "试点", "upper": "五六级", "full": "混合"}[r["mode"]]
                + " · "
                + title
            )
        elif r["mode"] == "pilot":
            continue
        variants.append(dict(**r, label=title))
    randomizer.shuffle(variants)
    cases.append(
        dict(
            id=d.name,
            text=c["gt"]["text"],
            gt=path(d / "gt_listen.wav"),
            ref=path(d / "ref_listen.wav"),
            refid=c["ref"]["id"],
            variants=variants,
        )
    )
page = (
    Path(__file__)
    .with_name("listen.html")
    .read_text(encoding="utf8")
    .replace("/*DATA*/", json.dumps(cases, ensure_ascii=False).replace("</", "<\\/"))
)
(root / "index.html").write_text(page, encoding="utf8")
for mode in ("pilot", "full", "upper"):
    for k in ("base", "gpt", "cfm", "both"):
        tests = [
            r for r in rows if r["mode"] == mode and r["kind"] == k and r["level"] < 6
        ]
        if tests:
            print(
                mode,
                k,
                len(tests),
                *[
                    round(st.mean(r[key] for r in tests), 4)
                    for key in ("gt", "anchor", "cer")
                ],
                round(st.mean(abs(r["speed_error"]) for r in tests), 4),
            )
for r in rows:
    if r["level"] == 6:
        print(
            r["mode"],
            r["kind"],
            *[
                round(r[k], 4)
                for k in ("seconds", "gt", "anchor", "cer", "lf_change", "peak_count")
            ],
        )
