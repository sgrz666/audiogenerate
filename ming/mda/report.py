"""Run in the archive root after scoring. No network calls."""

import collections
import csv
import html
import json
import statistics
from pathlib import Path

import numpy as np
import soundfile as sf


def read(p):
    return json.loads(Path(p).read_text(encoding="utf8"))


def norm(s):
    return "".join(c for c in s if c.isalnum())


def macro(items, key):
    groups = collections.defaultdict(list)
    for r in items:
        if r.get(key) is not None:
            groups[norm(r["text"])].append(r[key])
    return (
        round(statistics.mean(map(statistics.mean, groups.values())), 5)
        if groups
        else None
    )


rows = {r["id"]: r for r in read("rows.json")}
samples = []
cards = []
modes = dict(
    ref="参考语速",
    normal="1.0×",
    slow="0.8×",
    fast="1.2×",
    left="拉长前字",
    right="拉长后字",
    word="词组延长",
)


def player(p):
    assert p.exists()
    return f'<audio controls preload="none" src="{p.as_posix()}"></audio>'


for f in sorted(Path("results").iterdir()):
    m = read(f / "source.json")
    gt = rows[m["gt"]]
    ref = rows[m["reference"]]
    assert (
        gt["q"] != ref["q"]
        and gt["role"] == ref["role"]
        and norm(gt["text"]) != norm(ref["text"])
    )
    body = ""
    for p in sorted(f.glob("*.wav")):
        if p.stem in ("gt", "ref"):
            continue
        a = read(p.with_suffix(".metrics.json"))
        plan = (
            read(p.with_suffix(".plan.json"))
            if p.stem != "A"
            else dict(group="A", mode="ref")
        )
        g = plan["group"]
        r = dict(
            id=f.name,
            text=m["text"],
            reference=m["reference"],
            group=plan["group"],
            mode=plan["mode"],
            target=plan.get("ms"),
            **a,
        )
        x, sr = sf.read(p)
        rms = np.sqrt(
            (x[: len(x) // (sr // 100) * (sr // 100)].reshape(-1, sr // 100) ** 2).mean(
                1
            )
        )
        quiet = rms < max(1e-5, np.percentile(rms, 95) * 0.035)
        r.update(
            silence=float(quiet.mean()),
            overall_cpm=60 * len(gt["ms"]) / a["seconds"],
            noise_flag=a["hf"] > 0.04 or a["clip"] > 0,
            gt_seconds=gt["seconds"],
        )
        if a.get("ms"):
            ms = np.array(a["ms"])
            r.update(
                active_cpm=60000 / float(ms.mean()),
                gt_cpm=60000 / np.mean(gt["ms"]),
                speed_error=abs(sum(gt["ms"]) / int(ms.sum()) - 1),
                gt_mae=float(np.abs(ms - gt["ms"]).mean()),
                pause_ms=sum(b - z for z, b in a["pauses"]),
                pause_error=abs(
                    sum(b - z for z, b in a["pauses"])
                    - sum(b - z for z, b in gt["pauses"])
                ),
            )
            if r["target"]:
                r.update(
                    mae=float(np.abs(ms - r["target"]).mean()),
                    target_error=abs(sum(r["target"]) / int(ms.sum()) - 1),
                )
            if r["mode"] in ("left", "right", "word", "fast", "slow"):
                other = read(f / (g + "_normal.metrics.json")).get("ms")
                if other:
                    j = plan["index"]
                    base = np.array(other)
                    if r["mode"] in ("slow", "fast"):
                        r["direction"] = int(
                            (ms.sum() - base.sum()) * (1 if r["mode"] == "slow" else -1)
                            > 0
                        )
                    else:
                        idx = (
                            [j, j + 1]
                            if r["mode"] == "word"
                            else [j + int(r["mode"] == "right")]
                        )
                        mask = np.ones(len(ms), dtype=bool)
                        mask[[j, j + 1]] = False
                        r.update(
                            index=j,
                            same_token=plan["same_token"],
                            drift=float(np.mean(abs(ms[mask] / base[mask] - 1)))
                            if mask.any()
                            else None,
                            local_mae=float(
                                np.mean(abs(ms[idx] - np.array(r["target"])[idx]))
                            ),
                        )
                        if r["mode"] == "left":
                            right = read(f / (g + "_right.metrics.json")).get("ms")
                            if right:
                                r["swap"] = int(
                                    ms[j] > right[j] and ms[j + 1] < right[j + 1]
                                )
                        if r["mode"] == "word":
                            r["direction"] = int(ms[idx].sum() > base[idx].sum())
        samples.append(r)
        if r["group"] != "A":
            body += f"""<tr data-mode="{r["mode"]}"><td>{g} · {modes[r["mode"]]}</td><td>{player(p)}</td><td>{a["seconds"]:.2f}s</td><td>{html.escape(a.get("asr", "未测"))}</td><td>{a["gt_sim"]:.3f}</td><td>{r.get("mae", "—") if not r.get("mae") else round(r["mae"])}</td><td><details><summary>逐字 ms</summary>目标 {r["target"]}<br>实测 {a.get("ms")}</details></td></tr>"""
    cards.append(f"""<section><small>{f.name} · {m["role"]} · {m["speaker"]}</small><h2>{html.escape(m["text"])}</h2>
    <div class="row"><label>GT 原音 {gt["seconds"]:.2f}s {player(f / "gt.wav")}</label>
    <label>参考 · {html.escape(m["ref_text"])} {player(f / "ref.wav")}</label>
    <label>A · 原版 Ming {player(f / "A.wav")}</label></div>
    <p>参考 {ref["id"]} · 同卷不同题 · CAM++ {m["cosine"]:.3f} · <a href="{f.as_posix()}/source.json">来源</a></p>
    <table><thead><tr><th>方案</th><th>原始合成</th><th>时长</th><th>ASR</th><th>音色 / GT</th><th>MAE ms</th><th>字时长</th></tr></thead>{body}</table></section>""")


def save(name, items):
    with open(name, "w", encoding="utf-8-sig", newline="") as out:
        w = csv.DictWriter(
            out, fieldnames=list(dict.fromkeys(k for r in items for k in r))
        )
        w.writeheader()
        w.writerows(items)


save("scores.csv", samples)
summary = []
for group in ("A", "B1", "B2", "C"):
    for mode in modes:
        items = [r for r in samples if r["mode"] == mode and r["group"] == group]
        if items:
            row = dict(group=group, mode=mode, n=len(items))
            row.update(
                {
                    k: macro(items, k)
                    for k in "speed_error cer gt_sim ref_sim gt_mae mae local_mae drift target_error direction swap seconds active_cpm gt_cpm pause_error".split()
                }
            )
            summary.append(row)
            print(
                group,
                mode,
                *[
                    row[k]
                    for k in "n speed_error cer gt_sim mae drift direction swap".split()
                ],
            )
save("summary.csv", summary)
print(
    "coverage",
    len(samples),
    {
        k: sum(bool(r.get(k)) for r in samples)
        for k in [
            "asr_error",
            "align_error",
            "clip",
            "noise_flag",
            "edge_mismatch",
            "repeat",
            "deletion",
            "insertion",
        ]
    },
)
Path("index.html").write_text(
    """<!doctype html><html lang=zh><meta charset=utf-8><meta name=viewport content="width=device-width, initial-scale=1"><title>HSK1 · Ming 时长实验</title>
<style>body{font:16px/1.55 system-ui;background:#f1f4f3;color:#183530;max-width:1180px;margin:auto;padding:24px}section,nav{background:white;border-radius:14px;padding:22px;margin:18px 0;overflow:auto}nav{position:sticky;top:0;z-index:2;background:#174840;color:white}nav a{color:#bcffdb}a{color:#14635a}audio{display:block;width:245px;height:38px;margin:6px 0}table{width:100%;text-align:left;border-collapse:collapse}td,th{padding:8px;border-top:1px solid #dfe7e3;white-space:nowrap}p,small{color:#52736b}.row{display:flex;gap:28px;flex-wrap:wrap}select{font:inherit;padding:5px;border-radius:6px}h2{margin:5px 0 18px}</style>
<h1>HSK1 · Ming 时长控制实验</h1><p>B1 冻结随机表　B2 训练随机表　C 冻结 CtrlSpeech 表（仅限非商业研究）。均为原始输出。局部与倍速测试仅在部分题目开展，展开逐字数据可比较目标与实测。</p>
<nav>试听条件　<select id="filter"><option value="all">全部</option>"""
    + "".join(f'<option value="{k}">{v}</option>' for k, v in modes.items())
    + """</select>　<a href="scores.csv">逐条结果</a>　<a href="summary.csv">分组汇总</a></nav>"""
    + "".join(cards)
    + """
<script>document.querySelector('#filter').onchange=function(){for(const tr of document.querySelectorAll('[data-mode]'))tr.hidden=this.value!='all'&&tr.dataset.mode!=this.value;for(const s of document.querySelectorAll('section'))s.hidden=!s.querySelector('[data-mode]:not([hidden])')};document.addEventListener('play',e=>document.querySelectorAll('audio').forEach(a=>{if(a!==e.target)a.pause()}),true)</script></html>""",
    encoding="utf8",
)
