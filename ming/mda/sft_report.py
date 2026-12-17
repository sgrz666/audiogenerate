"""Build the standalone SFT listening comparison and paired rate report."""

import collections
import csv
import html
import json
import statistics
from pathlib import Path

import numpy as np
import soundfile as sf


def get(p):
    return json.loads(Path(p).read_text(encoding="utf8"))


def save(name, items):
    with open(name, "w", encoding="utf-8-sig", newline="") as fp:
        w = csv.DictWriter(
            fp, fieldnames=list(dict.fromkeys(k for r in items for k in r))
        )
        w.writeheader()
        w.writerows(items)


def cpm(r):
    return 60000 * len(r["ms"]) / sum(r["ms"])


rows = {r["id"]: r for r in get("rows.json")}
data = []
cards = []
labels = {"plain": "SFT 无标签", "slow": "SFT 慢速", "matched": "慢速后变速"}
for f in sorted(Path("results").iterdir()):
    meta = get(f / "source.json")
    gt, ref = rows[meta["gt"]], rows[meta["reference"]]
    assert (
        gt["q"] != ref["q"]
        and gt["role"] == ref["role"]
        and gt["paper"] == ref["paper"]
    )
    assert gt["tag"] == ref["tag"] and meta["cosine"] >= 0.6
    plan = get(f / "matched.plan.json")
    factor = plan["tempo"]

    def play(name):
        path = f / (name + ".wav")
        assert path.exists()
        return f'<audio controls preload="none" src="{path.as_posix()}"></audio>'

    body = ""
    for name, label in labels.items():
        a = get(f / (name + ".metrics.json"))
        x, sr = sf.read(a["path"])
        step = sr // 100
        rms = np.sqrt((x[: len(x) // step * step].reshape(-1, step) ** 2).mean(1))
        quiet = rms < max(1e-5, np.percentile(rms, 95) * 0.035)
        edges = np.flatnonzero(np.diff(np.r_[0, quiet, 0])).reshape(-1, 2)
        pauses = [(int(z) * 10, int(b) * 10) for z, b in edges if b - z >= 10]
        item = dict(
            id=f.name,
            text=gt["text"],
            ref=ref["id"],
            ref_text=ref["text"],
            arm=name,
            gt_cpm=cpm(gt),
            ref_cpm=cpm(ref),
            tempo=factor if name == "matched" else 1,
            silence=float(quiet.mean()),
            pause_ms=sum(b - z for z, b in pauses),
            tail_ms=sum(b - z for z, b in pauses if b == 10 * len(quiet)),
            overall_cpm=len(gt["ms"]) * 60 / a["seconds"],
            noise_flag=a["hf"] > 0.04 or a["clip"] > 0,
            **a,
        )
        if a.get("ms"):
            item.update(
                cpm=cpm(a),
                ref_error=abs(cpm(a) / cpm(ref) - 1),
                gt_error=abs(cpm(a) / cpm(gt) - 1),
                gt_mae=float(np.mean(abs(np.array(gt["ms"]) - a["ms"]))),
            )
        data.append(item)
        rate = round(item["cpm"]) if "cpm" in item else "未测"
        body += f'<div class="take"><b>{label}</b>{play(name)}<span>{a["seconds"]:.2f} 秒 · {rate} 字/分 · CER {a["cer"]:.1%}</span><small>识别　{html.escape(a["asr"])}</small></div>'
    cards.append(
        (
            factor,
            f.name,
            f"""<section id="{f.name}"><small>{f.name} · {gt["role"]} · {gt["tag"]}</small><h2>{html.escape(gt["text"])} <em>{factor:.3f}×</em></h2>
    <div class="row"><div>GT 原音 · {cpm(gt):.0f} 字/分 {play("gt")}</div><div>克隆参考 · {cpm(ref):.0f} 字/分 {play("ref")}</div><div><small>参考原文 · {ref["id"]}</small>{html.escape(ref["text"])}<small>同卷独立题 · 声纹余弦 {meta["cosine"]:.3f}</small></div></div>
    <div class="row">{body}</div><button>连听三版</button> <a href="{f.as_posix()}/matched.plan.json">变速参数</a></section>""",
        )
    )
save("scores.csv", data)
summary = []
for name in labels:
    group = [r for r in data if r["arm"] == name]
    row = dict(
        arm=name,
        n=len(group),
        align_fail=sum("ms" not in r for r in group),
        over=sum(r["peak"] >= 1 for r in group),
    )
    for k in [
        "gt_cpm",
        "ref_cpm",
        "cpm",
        "ref_error",
        "gt_error",
        "seconds",
        "overall_cpm",
        "cer",
        "ref_sim",
        "gt_sim",
        "pause_ms",
        "tail_ms",
        "gt_mae",
    ]:
        b = collections.defaultdict(list)
        for r in group:
            if k in r:
                b["".join(c for c in r["text"] if c.isalnum())].append(r[k])
        row[k] = (
            round(statistics.mean(map(statistics.mean, b.values())), 6) if b else None
        )
    summary.append(row)
save("summary.csv", summary)
ranking = {"HSK1-4_Q16_U03": 0, "HSK1-4_Q09_U03": 1, "HSK1-4_Q19_U03": 2}
cards.sort(key=lambda t: ranking.get(t[1], 3))
Path("index.html").write_text(
    """<!doctype html><html lang=zh><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>HSK1 · 慢速试听</title>
<style>body{font:16px/1.6 system-ui;color:#173843;background:#edf3f2;max-width:1120px;margin:auto;padding:24px}section{background:white;margin:22px 0;padding:24px;border-radius:18px;box-shadow:0 4px 14px #17384308}audio{width:100%;display:block;height:40px;margin:10px 0}h2{margin:3px 0 16px}em{float:right;color:#177669;font:600 20px system-ui}.row{display:grid;gap:20px;grid-template-columns:repeat(3,minmax(0,1fr));border-top:1px solid #dae4e4;padding:16px 0}small{color:#536970;display:block}button,select{background:#115e56;color:white;border:0;padding:8px 14px;border-radius:8px;font:inherit;cursor:pointer}a{color:#116962;margin-left:10px}nav{position:sticky;top:0;background:#edf3f2;padding:12px 0;z-index:2}.take:last-child b{color:#12796d}@media(max-width:780px){.row{grid-template-columns:1fr}body{padding:12px}section{padding:16px}}</style>
<h1>HSK1 · 慢速标签与保调变速</h1><p>每条取同一份克隆参考。右上角是第三版实际使用的倍速系数，播放控件保持 1×。语速扣除了持续静音。建议低音量试听。</p>
<nav><select onchange="location.hash=this.value">"""
    + "".join(
        f'<option value="{i}">{i}　{html.escape(rows[i]["text"])}</option>'
        for _, i, _ in cards
    )
    + """</select><a href="scores.csv">逐条评测</a><a href="summary.csv">汇总</a></nav>"""
    + "".join(c for _, _, c in cards)
    + """
<script>const players=[...document.querySelectorAll('audio')];let queue=[];for(const a of players){a.onplay=()=>{if(queue[0]!==a)queue=[];players.forEach(b=>{if(b!==a)b.pause()})};a.onended=()=>{if(queue[0]===a){queue.shift();queue[0]?.play()}}}for(const b of document.querySelectorAll('button'))b.onclick=()=>{queue=[...b.closest('section').querySelectorAll('.take audio')];queue.forEach(a=>a.currentTime=0);queue[0].play()};</script></html>""",
    encoding="utf8",
)
