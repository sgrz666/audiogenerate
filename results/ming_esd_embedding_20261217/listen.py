"""Render the offline comparison and a joined CSV from the archived records."""

import csv
import json
from html import escape
from pathlib import Path


LABELS = {"Neutral": "中性", "Angry": "愤怒", "Happy": "高兴", "Sad": "悲伤", "Surprise": "惊讶"}
SENSE_LABELS = {name.upper(): label for name, label in LABELS.items()} | {"SURPRISED": "惊讶"}


def load(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def sense_emotion(row):
    token = (row.get("sensevoice", {}).get("emotion") or "").strip("<|>")
    return SENSE_LABELS.get(token, token or "未测")


def audio_card(row, label, reviews, highlighted=False):
    heard = reviews.get(row["id"], {}).get("emotion", "未测")
    parts = [f'{row["duration_s"]:.2f} 秒', f'SenseVoice {sense_emotion(row)}', f'盲听 {heard}']
    if row.get("cer") is not None:
        parts.append(f'CER {row["cer"]:.0%}')
    if row.get("cosine_neutral_ref") is not None and row["kind"] != "reference":
        parts.append(f'参考音色 {row["cosine_neutral_ref"]:.3f}')
    path, ident = escape(row["audio"]), escape(row["id"])
    metadata = escape(" · ".join(parts))
    classname = "card new" if highlighted else "card"
    return f"""<div class="{classname}">
      <div class="label"><strong>{escape(label)}</strong><a href="{path}" aria-label="{escape(label)} 原始 WAV {ident}">WAV</a></div>
      <div class="meta">{ident} · {metadata}</div>
      <audio controls preload="none" src="{path}" aria-label="{escape(label)} {ident}"></audio>
    </div>"""


def make_csv(manifest, rows, reviews):
    by_id = {row["id"]: row for row in rows}
    target_gt = {case["id"]: case["gt"] for case in manifest["cases"]}
    with open("metrics.csv", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        columns, base_rows = reader.fieldnames, list(reader)
    extra_columns = [
        "arm", "speaker_condition", "baseline_id", "target_gt_id", "target_emotion",
        "actual_instruction", "blind_emotion", "blind_emotion_evidence", "blind_artifact",
    ]
    with open("comparison.csv", "w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=[*extra_columns, *columns])
        writer.writeheader()
        for row in base_rows:
            item = by_id[row["id"]]
            review = reviews.get(row["id"], {})
            gt = target_gt.get(row["case"], {}).get(row["emotion"], {})
            writer.writerow({
                **row,
                "arm": item.get("arm", item["kind"]), "speaker_condition": item.get("speaker_condition"),
                "baseline_id": item.get("baseline_id"), "target_gt_id": gt.get("id"),
                "target_emotion": LABELS.get(row["emotion"]),
                "actual_instruction": item["actual"][0].get("instruction") if item.get("actual") else None,
                "blind_emotion": review.get("emotion"), "blind_emotion_evidence": review.get("emotion_evidence"),
                "blind_artifact": review.get("artifact"),
            })


def display_summary(rows, reviews):
    arms = {
        "tagged": "带前缀 · 标签", "embedding_tagged": "仅向量 · 标签",
        "freeform": "带前缀 · 自然语言", "embedding_freeform": "仅向量 · 自然语言",
    }
    data = []
    for arm, name in arms.items():
        chosen = [r for r in rows if r.get("arm") == arm and r.get("emotion") != "Neutral"]
        recognized = sum(sense_emotion(r) == LABELS[r["emotion"]] for r in chosen)
        blind = sum(reviews.get(r["id"], {}).get("emotion") == LABELS[r["emotion"]] for r in chosen)
        data.append(f"<tr><th scope='row'>{name}</th><td>{recognized}/{len(chosen)}</td><td>{blind}/{len(chosen)}</td></tr>")
    return f"""<table>
      <caption>四种非中性情绪的识别命中</caption>
      <thead><tr><th scope="col">条件</th><th scope="col">SenseVoice</th><th scope="col">模型盲听</th></tr></thead>
      <tbody>{"".join(data)}</tbody>
    </table>"""


def make_page(manifest, rows, reviews):
    by_id = {row["id"]: row for row in rows}
    reference = by_id[manifest["reference"]["id"]]
    reference_card = audio_card(reference, "同一条平静参考", reviews)
    instructions = manifest["freeform"]["instructions"]
    nav, sections = [], []
    for case in manifest["cases"]:
        ident, title = escape(case["id"]), escape(case["input_text"])
        nav.append(f'<a href="#{ident}">{title}</a>')
        blocks = []
        untagged = audio_card(by_id[f"{ident}-untagged"], "带前缀 · 无标签", reviews)
        for emotion, label in LABELS.items():
            key = f"{ident}-{emotion.lower()}"
            gt = audio_card(by_id[case["gt"][emotion]["id"]], "真人原音", reviews)
            old_tagged = audio_card(by_id[key], "带前缀 · 标签", reviews)
            old_freeform = audio_card(by_id[f"{key}-freeform"], "带前缀 · 自然语言", reviews)
            tagged = audio_card(by_id[f"{key}-embedding"], "仅向量 · 标签", reviews, highlighted=True)
            freeform = audio_card(
                by_id[f"{key}-freeform-embedding"], "仅向量 · 自然语言", reviews, highlighted=True)
            prompt = escape(instructions[emotion]["instruction"])
            blocks.append(f"""<div class="emotion">
              <h3>{label}</h3>
              <div class="grid">
                <div class="pair">{gt}{untagged}</div>
                <div class="pair">{old_tagged}{tagged}</div>
                <div class="pair">{old_freeform}{freeform}</div>
              </div>
              <details><summary>沿用的自然语言指令</summary><p>{prompt}</p></details>
            </div>""")
        sections.append(f'<section id="{ident}"><h2>{title}</h2>{"".join(blocks)}</section>')
    summary = display_summary(rows, reviews)
    return f"""<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Ming 情绪控制 · 声学前缀对照</title>
<style>
:root {{ color-scheme:light; --ink:#065a54; --muted:#4a585b; --border:#d5e0de;
         --paper:#f7faf8; color:#202629; font:16px/1.55 "Microsoft YaHei",sans-serif; }}
body {{ margin:0; background:var(--paper); }}
main {{ max-width:1260px; margin:auto; padding:34px 20px; }}
header {{ border-top:6px solid var(--ink); padding-top:20px; }}
h1,h2,h3,p {{ margin:0; }}
h1 {{ font-size:clamp(1.65rem,3.8vw,2.4rem); }}
h2 {{ font-size:1.25rem; }}
h3 {{ font-size:1.05rem; margin-bottom:8px; }}
header p,.ref p,details p {{ margin-top:7px; }}
a,summary {{ color:var(--ink); text-underline-offset:3px; }}
a:focus-visible,summary:focus-visible {{ outline:2px solid var(--ink); outline-offset:3px; }}
nav,.files {{ display:flex; flex-wrap:wrap; gap:7px 18px; margin:12px 0; }}
section {{ background:white; border:1px solid var(--border); border-radius:10px;
         padding:17px; margin-top:16px; scroll-margin-top:14px; }}
.overview {{ display:grid; grid-template-columns:minmax(0,1.45fr) minmax(0,1fr); gap:18px; align-items:start; }}
.ref p {{ margin:0 0 8px; }}
table {{ width:100%; border-collapse:collapse; font-size:.88rem; }}
caption {{ text-align:left; font-weight:bold; margin-bottom:4px; }}
td,th {{ padding:4px 7px; text-align:left; border-bottom:1px solid var(--border); }}
.card {{ padding:8px 11px; border-radius:7px; min-width:0; background:#edf4f2; }}
.card.new {{ outline:1px solid #87b7ad; background:#e3f1eb; }}
.label {{ display:flex; justify-content:space-between; gap:5px; }}
.meta {{ font-size:.79rem; color:var(--muted); overflow-wrap:anywhere; }}
audio {{ width:100%; display:block; margin-top:5px; }}
.emotion {{ padding-top:11px; margin-top:13px; border-top:1px solid var(--border); }}
.grid {{ display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:10px; }}
.pair {{ display:grid; gap:8px; min-width:0; }}
details {{ margin-top:7px; }}
summary {{ cursor:pointer; font-size:.9rem; }}
@media(max-width:850px) {{
 .grid,.overview {{ grid-template-columns:minmax(0,1fr); }}
 .pair {{ grid-template-columns:repeat(2,minmax(0,1fr)); }}
}}
@media(max-width:540px) {{
 main {{ padding:20px 12px; }}
 section {{ padding:12px; }}
 .pair {{ grid-template-columns:minmax(0,1fr); }}
}}
</style>
<main>
<header>
  <h1>Ming 情绪控制 · 声学前缀对照</h1>
  <p>ESD 说话人 {escape(manifest["speaker"])} · 三句相同台词 · 五种情绪 · 同一条平静参考提取音色</p>
  <p>每种情绪同时呈现真人原音、此前无标签版，以及标签和自然语言各自的有前缀与仅向量对照。</p>
  <nav aria-label="选择台词">{"".join(nav)}</nav>
  <div class="files"><a href="README.md">结果和复现</a><a href="comparison.csv">逐条对照 CSV</a>
  <a href="metrics.json">定量记录</a><a href="blind_review_offline.json">模型盲听</a>
  <a href="manifest.json">推理记录</a></div>
</header>
<section class="overview" aria-label="参考与情绪识别汇总">
  {summary}
  <div class="ref"><p>{escape(reference["input_text"])}</p>{reference_card}</div>
</section>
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
    manifest = load("manifest.json")
    rows = load("metrics.json")["rows"]
    reviews = {row["id"]: row["parsed"] for row in load("blind_review_offline.json")["rows"]
               if row["status"] == "ok"}
    make_csv(manifest, rows, reviews)
    Path("index.html").write_text(make_page(manifest, rows, reviews), encoding="utf8")
