"""Create a local paired listening page from recorded MPA probes. Audio remains local."""

import base64
import html
import json
import sys
from pathlib import Path
from urllib.parse import quote


def page(root, embed=False):
    variants = {
        "joint_probes": "联合训练",
        "conflict_probes": "冲突增强",
        "public_probes": "公开录音重点训练",
    }
    records = {}
    for folder in variants:
        path = root / folder / "probes.jsonl"
        if not path.exists():
            continue
        for row in map(json.loads, path.read_text(encoding="utf8").splitlines()):
            wav = root / folder / row["wav"]
            if not wav.is_file() or wav.stat().st_size < 80:
                raise ValueError(wav)
            rows = records.setdefault((row["text"], row["seed"]), {})
            rows.setdefault(folder, []).append(row)
    cards = []
    for (text, seed), items in records.items():
        body = []
        for directory, rows in items.items():
            if len(rows) != 3:
                raise ValueError("Missing on/off pair")
            body.append(f'<h3>{variants[directory]}</h3><div class="row">')
            for row in rows:
                name = html.escape(row["requested"] or "关闭条件")
                source = quote(directory + "/" + row["wav"])
                if embed:
                    data = (root / directory / row["wav"]).read_bytes()
                    source = "data:audio/wav;base64," + base64.b64encode(data).decode("ascii")
                evidence = row["uncalibrated_acoustics"]
                label = html.escape(evidence["predicted"]) if evidence else "未知"
                body.append(
                    f'<div><b>{name}</b><audio controls preload="none" src="{source}"></audio>'
                    f"<span>声学预测 {label}</span></div>"
                )
            body.append("</div>")
        cards.append(
            f"<article><h2>{html.escape(text)} <small>种子 {seed}</small></h2>{''.join(body)}</article>"
        )
    if not cards:
        raise ValueError("No probes")
    return (
        """<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Ming 发音控制听评</title><style>
body{max-width:1060px;font:16px/1.55 system-ui;margin:3em auto;padding:0 1em;color:#183832;background:#f6f7f1}
article{margin:2em 0;background:white;border:1px solid #d0dbd3;padding:1em 2em}
small,span{color:#536c65;font-size:14px}h3{font-size:15px;margin:1.5em 0 .4em}h2{margin:.3em 0}
.row{display:grid;grid-template-columns:repeat(auto-fit,minmax(235px,1fr));gap:1em}
audio{width:100%;display:block;margin:5px 0} span{display:none}body:has(input:checked) span{display:block}
</style><h1>Ming 发音控制听评</h1>
<p>同一文本、提示音频和种子。每行依次试听关闭发音条件及两种指定读音。请听实际发音，模型预测未经人工校准。</p>
<label><input type="checkbox"> 显示声学预测</label>"""
        + "".join(cards)
        + """
<script>document.addEventListener("play",e=>{for(const a of document.querySelectorAll("audio"))
if(a!==e.target)a.pause()},true)</script></html>"""
    )


if __name__ == "__main__":
    root = Path(sys.argv[1])
    embed = "--embed" in sys.argv
    contents = page(root, embed)
    with (root / ("listen-offline.html" if embed else "listen.html")).open("x", encoding="utf8") as stream:
        stream.write(contents)
