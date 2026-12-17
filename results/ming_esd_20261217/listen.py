"""Build the offline comparison page from archived experiment files."""

import json
from html import escape
from pathlib import Path


LABELS = {
    "Neutral": "中性", "Angry": "愤怒", "Happy": "高兴", "Sad": "悲伤", "Surprise": "惊讶",
}
SENSE_LABELS = {k.upper(): v for k, v in LABELS.items()} | {"SURPRISED": "惊讶"}


def load(name):
    return json.loads(Path(name).read_text(encoding="utf-8"))


def player(row, label, show_text=False):
    ident = escape(row["id"])
    path = escape(row["audio"])
    sensor = (row.get("sensevoice", {}).get("emotion") or "").strip("<|>")
    sensor = SENSE_LABELS.get(sensor, sensor or "未测")
    metadata = [f'{row["duration_s"]:.2f} 秒', f'SenseVoice 判为{sensor}']
    if row.get("cosine_neutral_ref") is not None and row["kind"] != "reference":
        metadata.append(f'参考音色 {row["cosine_neutral_ref"]:.3f}')
    if row.get("cer") is not None:
        metadata.append(f'CER {row["cer"]:.0%}')
    meta = " · ".join(metadata)
    transcript = f'<p>{escape(row["input_text"])}</p>' if show_text else ""
    return f"""<div class="player">
      <div class="label"><strong>{escape(label)}</strong><a href="{path}">WAV</a></div>
      <div class="meta">{ident} · {meta}</div>
      {transcript}
      <audio controls preload="none" src="{path}" aria-label="{escape(label)} {ident}"></audio>
    </div>"""


def build():
    manifest = load("manifest.json")
    metrics = load("metrics.json")
    rows = {row["id"]: row for row in metrics["rows"]}
    reference = player(rows[manifest["reference"]["id"]], "实际中性克隆参考", show_text=True)
    review_path = Path("blind_review_offline.json")
    review_link = (
        f'<a href="{review_path.name}">模型盲听记录</a>' if review_path.is_file() else ""
    )
    sections = []
    nav = []
    for case in manifest["cases"]:
        ident = escape(case["id"])
        title = escape(case["input_text"])
        nav.append(f'<a href="#{ident}">{title}</a>')
        tiles = []
        for emotion, label in LABELS.items():
            gt = player(rows[case["gt"][emotion]["id"]], "真人原音")
            tagged = player(rows[f"{ident}-{emotion.lower()}"], "Ming · 有标签")
            tiles.append(f'<div class="emotion"><h3>{label}</h3>{gt}{tagged}</div>')
        baseline = player(rows[f"{ident}-untagged"], "Ming · 无标签")
        sections.append(f'<section id="{ident}"><h2>{title}</h2>{baseline}{"".join(tiles)}</section>')

    return f"""<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Ming 情绪标签对照试听</title>
<style>
:root {{ color-scheme: light; --text:#202629; --muted:#4a585b; --ink:#065a54;
        --border:#d5e0de; --paper:#f7faf8; font: 16px/1.55 "Microsoft YaHei", sans-serif; }}
body {{ margin:0; color:var(--text); background:var(--paper); }}
main {{ max-width:960px; margin:auto; padding:40px 20px; }}
header {{ border-top:6px solid var(--ink); padding-top:22px; }}
h1,h2,h3,p {{ margin:0; }}
h1 {{ font-size:clamp(1.7rem, 4vw, 2.4rem); }}
h2 {{ font-size:1.28rem; margin-bottom:12px; }}
h3 {{ font-size:1rem; padding-top:12px; }}
header p {{ margin-top:10px; color:var(--muted); }}
a {{ color:var(--ink); text-underline-offset:3px; }}
a:focus-visible {{ outline:2px solid var(--ink); outline-offset:3px; }}
nav,.files {{ display:flex; flex-wrap:wrap; gap:8px 20px; margin:14px 0; }}
section {{ background:white; border:1px solid var(--border); border-radius:10px;
           padding:20px; margin-top:20px; scroll-margin-top:16px; }}
.player {{ padding:10px 12px; border-radius:7px; min-width:0; background:#edf4f2; }}
.player p {{ margin-top:4px; }}
.label {{ display:flex; justify-content:space-between; gap:8px; }}
.meta {{ font-size:.83rem; color:var(--muted); overflow-wrap:anywhere; }}
audio {{ margin:7px 0 1px; width:100%; display:block; }}
.emotion {{ display:grid; grid-template-columns:4.2em repeat(2,minmax(0,1fr)); gap:12px;
            padding-top:14px; margin-top:14px; border-top:1px solid var(--border); }}
@media(max-width:640px) {{
 main {{ padding:22px 12px; }}
 section {{ padding:14px; }}
 .emotion {{ grid-template-columns:minmax(0,1fr); gap:8px; }}
 h3 {{ padding-top:0; }}
}}
</style>
<main>
<header>
  <h1>Ming 情绪标签对照试听</h1>
  <p>ESD 说话人 {escape(manifest["speaker"])} · 3 句台词 · 5 种情绪 · 共用一条中性参考</p>
  <p>每句先播放无标签版，再对照各情绪的真人原音和有标签版。WAV 为原始归档，保留音量差异。</p>
  <nav aria-label="选择台词">{"".join(nav)}</nav>
  <div class="files"><a href="README.md">实验结论与复现</a><a href="metrics.csv">逐条指标 CSV</a>
    <a href="metrics.json">逐条指标 JSON</a><a href="manifest.json">推理和选样记录</a>
    {review_link}</div>
</header>
<section aria-label="平静参考">{reference}</section>
{"".join(sections)}
</main>
<script>
document.addEventListener("play", (event) => {{
  for (const player of document.querySelectorAll("audio")) {{
    if (player !== event.target) player.pause();
  }}
}}, true);
</script>
</html>
"""


if __name__ == "__main__":
    Path("index.html").write_text(build(), encoding="utf-8")
