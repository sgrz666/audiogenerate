"""Archive all takes and select a waveform without consulting GT."""

import collections
import csv
import html
import json
import statistics
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from quality import choose_take


def read(p):
    return Path(p).read_text(encoding="utf8")


def get(p):
    return json.loads(read(p))


def norm(t):
    return "".join(c for c in t if c.isalnum())


rows = {r["id"]: r for r in get("rows.json")}
ar = "--progress" in sys.argv
arms = (
    [
        ("A", "原版"),
        ("stop", "仅停止"),
        ("p1", "进度 8%"),
        ("p3", "进度 15%"),
        ("short", "缩短目标"),
    ]
    if ar
    else None
)
candidate = "p3" if ar else "B1_0.15"
data = []
selection = []
sections = []
for f in sorted(Path("results").iterdir()):
    meta = get(f / "source.json")
    gt = rows[f.name]
    ref = rows[meta["reference"]]
    assert (
        gt["q"] != ref["q"]
        and gt["role"] == ref["role"]
        and gt["paper"] == ref["paper"]
    )
    assert (
        norm(gt["text"]) != norm(ref["text"])
        and gt["tag"] == ref["tag"]
        and meta["cosine"] >= 0.60
    )
    split = gt["split"]
    raw = "B1_raw" if split == "val" else "B1_ref"
    plan = get(f / "B1_0.15.plan.json")
    ms = plan["ms"]
    assert ms == get(f / ((candidate if ar else raw) + ".plan.json"))["ms"]

    def metrics(name):
        return get(f / (name + ".metrics.json"))

    proposed = metrics(candidate)
    if ar:
        proposed["reached_decode_limit"] = len(get(f / "p3.plan.json")["trace"]) >= 180
    ok, reason = choose_take(metrics("A"), proposed, ms)
    choice = candidate if ok else "A"
    selection.append(
        dict(
            id=f.name,
            split=split,
            choice=choice,
            reason=reason,
            path=str((f / (choice + ".wav")).as_posix()),
        )
    )

    def play(n):
        path = (f / (n + ".wav")).as_posix()
        return f'<audio controls preload="none" src="{path}"></audio>'

    body = ""
    for name, label in arms or [
        ("A", "原版"),
        (raw, "未限幅"),
        ("B1_0.05", "5%"),
        ("B1_0.15", "15%"),
    ]:
        if name == "B1_0.05" and split == "test":
            continue
        if name == "short" and split == "val":
            continue
        a = metrics(name)
        x, sr = sf.read(a["path"])
        step = sr // 100
        rms = np.sqrt((x[: len(x) // step * step].reshape(-1, step) ** 2).mean(1))
        quiet = rms < max(1e-5, np.percentile(rms, 95) * 0.035)
        edges = np.flatnonzero(np.diff(np.r_[0, quiet, 0])).reshape(-1, 2)
        item = dict(
            id=f.name,
            split=split,
            arm=label,
            selected=name == choice,
            text=gt["text"],
            ref=ref["id"],
            ref_text=ref["text"],
            target_ms=ms,
            **a,
        )
        item.update(
            silence=float(quiet.mean()),
            pause_ms=int(sum(10 * (b - a) for a, b in edges if b - a >= 10)),
            overall_cpm=len(ms) * 60 / a["seconds"],
            noise_flag=a["hf"] > 0.04 or a["clip"] > 0,
        )
        if ar:
            item["source_mode"] = name
            item["reference_plan_ms"] = item.pop("target_ms")
            item["gt_seconds"] = gt["seconds"]
            item["gt_active_ms"] = sum(gt["ms"])
            item["gt_cpm"] = 60000 * len(ms) / sum(gt["ms"])
            item.update(
                lead_ms=int(next((b * 10 for a, b in edges if a == 0 and b >= 10), 0)),
                tail_ms=int(
                    next(
                        (
                            (b - a) * 10
                            for a, b in edges
                            if b == len(quiet) and b - a >= 10
                        ),
                        0,
                    )
                ),
            )
            item["internal_ms"] = item["pause_ms"] - item["lead_ms"] - item["tail_ms"]
            if name != "A":
                ar_plan = get(f / (name + ".plan.json"))
                item.update(steps=ar_plan["steps"], actual_steps=len(ar_plan["trace"]))
                item["total_error_seconds"] = abs(
                    a["seconds"] - 0.08 * ar_plan["steps"]
                )
                item["reached_decode_limit"] = item["actual_steps"] >= 180
        if a.get("ms"):
            if ar:
                item["active_ms"] = sum(a["ms"])
                item["gt_mae"] = float(np.mean(abs(np.array(gt["ms"]) - a["ms"])))
            item.update(
                speed_error=abs(sum(gt["ms"]) / sum(a["ms"]) - 1),
                target_error=abs(sum(ms) / sum(a["ms"]) - 1),
                cpm=60000 * len(ms) / sum(a["ms"]),
                target_mae=float(np.mean(abs(np.array(ms) - a["ms"]))),
            )
        data.append(item)
        flag = " ✓" if name == choice else ""
        if item.get("reached_decode_limit"):
            flag += " ⚠ 达到上限，尾部尖音"
        body += f"<tr><td>{label}{flag}</td><td>{play(name)}</td><td>{a['seconds']:.2f} s</td><td>{a['cer']:.1%}</td><td>{html.escape(a['asr'])}</td><td>{a['ref_sim']:.3f}</td><td>{item['pause_ms']}</td></tr>"
    sections.append(
        f"<section><small>{split} · {f.name} · {gt['role']} · {gt['tag']}</small><h2>{html.escape(gt['text'])}</h2><div>真人 {play('gt')}　参考 {play('ref')} {html.escape(ref['text'])} · {ref['id']}</div><table><tr><th>方案</th><th>试听</th><th>时长</th><th>字错率</th><th>ASR</th><th>参考相似度</th><th>静音 ms</th></tr>{body}</table></section>"
    )


def write(name, items):
    with open(name, "w", encoding="utf-8-sig", newline="") as fp:
        w = csv.DictWriter(
            fp, fieldnames=list(dict.fromkeys(k for r in items for k in r))
        )
        w.writeheader()
        w.writerows(items)


write("scores.csv", data)
write("selection.csv", selection)
summary = []
for split in ("test", "val"):
    for arm in (
        [label for _, label in arms] + ["自动选择"]
        if ar
        else ("原版", "未限幅", "5%", "15%", "自动选择")
    ):
        group = [
            r
            for r in data
            if r["split"] == split
            and (r["selected"] if arm == "自动选择" else r["arm"] == arm)
        ]
        if not group:
            continue
        row = dict(
            split=split,
            arm=arm,
            n=len(group),
            errors=sum(r["cer"] > 0 for r in group),
            over=sum(r["peak"] >= 1 for r in group),
        )
        for key in [
            "cer",
            "speed_error",
            "target_error",
            "gt_sim",
            "ref_sim",
            "cpm",
            "pause_ms",
            "target_mae",
            *(
                [
                    "seconds",
                    "active_ms",
                    "internal_ms",
                    "tail_ms",
                    "lead_ms",
                    "overall_cpm",
                    "gt_mae",
                    "gt_cpm",
                ]
                if ar
                else []
            ),
        ]:
            buckets = collections.defaultdict(list)
            for r in group:
                if key in r:
                    buckets[norm(r["text"])].append(r[key])
            row[key] = (
                round(statistics.mean(map(statistics.mean, buckets.values())), 6)
                if buckets
                else None
            )
        print(row)
        summary.append(row)
write("summary.csv", summary)
print(
    "coverage",
    len(data),
    collections.Counter((r["split"], r["reason"]) for r in selection),
)
Path("index.html").write_text(
    """<!doctype html><html lang=zh><meta charset=utf-8><title>Ming · 残差限幅复测</title><style>body{font:16px/1.5 system-ui;color:#143b39;background:#ecf2f1;max-width:1100px;margin:auto;padding:25px}section{background:white;padding:24px;border-radius:16px;margin:18px auto;overflow:auto}table{width:100%;margin-top:16px;text-align:left;border-collapse:collapse}td,th{padding:6px;border-top:1px solid #d8ddde;white-space:nowrap}audio{width:240px;vertical-align:middle;height:36px}a{color:#086963}small{color:#526667}h2{margin:6px 0 16px}</style><h1>Ming · HSK1 残差限幅复测</h1><p>✓ 标记自动选择的原始录音。第 4 卷测试排在前面，第 2 卷用于选择限幅比例。建议低音量开始。</p><a href="scores.csv">逐条指标</a>　<a href="selection.csv">选择记录</a>　<a href="summary.csv">汇总</a>""".replace(
        "残差限幅复测", "AR 进度与停止控制" if ar else "残差限幅复测"
    ).replace(
        "用于选择限幅比例",
        "用于选择参数。缩短目标是方向对照，不参与自动选择"
        if ar
        else "用于选择限幅比例",
    )
    + "".join(sorted(sections, key=lambda s: ">val " in s))
    + """<script>document.addEventListener('play',e=>document.querySelectorAll('audio').forEach(a=>{if(a!==e.target)a.pause()}),true)</script></html>""",
    encoding="utf8",
)
