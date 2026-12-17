"""Render the offline four-way listening page and its joined evaluation CSV."""

import csv
import json
from html import escape
from pathlib import Path


LABELS = {
    "Neutral": "中性", "Angry": "愤怒", "Happy": "高兴", "Sad": "悲伤", "Surprise": "惊讶",
}
SENSE_LABELS = {name.upper(): label for name, label in LABELS.items()} | {"SURPRISED": "惊讶"}


def load(name):
    return json.loads(Path(name).read_text(encoding="utf8"))


def player(row, label, listen):
    emotion = (row.get("sensevoice", {}).get("emotion") or "").strip("<|>")
    recognized = SENSE_LABELS.get(emotion, emotion or "未测")
    blind = listen.get(row["id"], {})
    blind_emotion = blind.get("emotion", "未测")
    line = f'{row["duration_s"]:.2f} 秒 · SenseVoice {recognized} · 盲听 {blind_emotion}'
    if row.get("cer") is not None:
        line += f' · CER {row["cer"]:.0%}'
    if row["kind"] != "reference" and row.get("cosine_neutral_ref") is not None:
        line += f' · 音色 {row["cosine_neutral_ref"]:.3f}'
    ident, path = escape(row["id"]), escape(row["audio"])
    return f"""<div class="player">
      <div class="label"><strong>{escape(label)}</strong><a href="{path}" aria-label="{escape(label)} WAV {ident}">WAV</a></div>
      <div class="meta">{ident} · {escape(line)}</div>
      <audio controls preload="none" src="{path}" aria-label="{escape(label)} {ident}"></audio>
    </div>"""


def write_csv(metrics, reviews, manifest):
    by_id = {row["id"]: row for row in metrics["rows"]}
    with open("metrics.csv", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        old_columns = reader.fieldnames
        rows = list(reader)
    columns = ["arm", *old_columns, "instruction", "target_gt_id",
               "model_blind_emotion", "model_blind_artifact", "model_blind_evidence"]
    targets = {case["id"]: case["gt"] for case in manifest["cases"]}
    with open("comparison.csv", "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            ident = row["id"]
            full = by_id[ident]
            review = reviews.get(ident, {})
            target = targets.get(row["case"], {}).get(row["emotion"], {})
            writer.writerow({
                **row, "arm": full.get("arm", full["kind"]),
                "instruction": full["actual"][0].get("instruction") if full.get("actual") else None,
                "target_gt_id": target.get("id"), "model_blind_emotion": review.get("emotion"),
                "model_blind_artifact": review.get("artifact"), "model_blind_evidence": review.get("emotion_evidence"),
            })


def build(manifest, metrics, reviews):
    by_id = {row["id"]: row for row in metrics["rows"]}
    reference = by_id[manifest["reference"]["id"]]
    reference_player = player(reference, "实际平静参考", reviews)
    instructions = manifest["freeform"]["instructions"]
    nav, sections = [], []
    for case in manifest["cases"]:
        ident, title = escape(case["id"]), escape(case["input_text"])
        nav.append(f'<a href="#{ident}">{title}</a>')
        untagged = player(by_id[f"{ident}-untagged"], "Ming · 无标签", reviews)
        blocks = []
        for emotion, label in LABELS.items():
            gt = player(by_id[case["gt"][emotion]["id"]], "真人原音", reviews)
            tagged = player(by_id[f"{ident}-{emotion.lower()}"], "Ming · 标签", reviews)
            freeform = player(by_id[f"{ident}-{emotion.lower()}-freeform"], "Ming · 自然语言", reviews)
            prompt = escape(instructions[emotion]["instruction"])
            basis = escape(instructions[emotion]["basis"])
            blocks.append(f"""<div class="emotion">
              <h3>{label}</h3>
              <div class="grid">{gt}{untagged}{tagged}{freeform}</div>
              <details><summary>实际指令和拟定依据</summary><p>{prompt}</p><p class="meta">{basis}</p></details>
            </div>""")
        sections.append(f'<section id="{ident}"><h2>{title}</h2>{"".join(blocks)}</section>')

    return f"""<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Ming 情绪自然语言四方对照</title>
<style>
:root {{ color-scheme:light; --text:#202629; --muted:#4a585b; --ink:#065a54;
        --border:#d5e0de; --paper:#f7faf8; font:16px/1.55 "Microsoft YaHei", sans-serif; }}
body {{ margin:0; color:var(--text); background:var(--paper); }}
main {{ max-width:1260px; margin:auto; padding:36px 20px; }}
header {{ border-top:6px solid var(--ink); padding-top:20px; }}
h1,h2,h3,p {{ margin:0; }}
h1 {{ font-size:clamp(1.7rem, 4vw, 2.4rem); }}
h2 {{ font-size:1.27rem; }}
h3 {{ font-size:1.05rem; margin-bottom:9px; }}
header p, details p {{ margin-top:7px; }}
a {{ color:var(--ink); text-underline-offset:3px; }}
a:focus-visible, summary:focus-visible {{ outline:2px solid var(--ink); outline-offset:3px; }}
nav,.files {{ display:flex; flex-wrap:wrap; gap:7px 18px; margin:12px 0; }}
section {{ background:#fff; border:1px solid var(--border); border-radius:10px;
           padding:18px; margin-top:18px; scroll-margin-top:14px; }}
.player {{ padding:10px; border-radius:7px; min-width:0; background:#edf4f2; }}
.player:last-child {{ border-bottom:2px solid var(--ink); }}
.ref {{ max-width:480px; }}
.ref p {{ margin:0 0 8px; }}
.label {{ display:flex; justify-content:space-between; gap:6px; }}
.meta {{ font-size:.79rem; color:var(--muted); overflow-wrap:anywhere; }}
audio {{ margin:7px 0 1px; width:100%; display:block; }}
.emotion {{ padding-top:12px; margin-top:12px; border-top:1px solid var(--border); }}
.grid {{ display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:10px; }}
details {{ margin-top:7px; }}
summary {{ cursor:pointer; color:var(--ink); font-size:.9rem; }}
@media(max-width:1000px) {{ .grid {{ grid-template-columns:repeat(2,minmax(0,1fr)); }} }}
@media(max-width:425px) {{
 main {{ padding:20px 12px; }}
 section {{ padding:12px; }}
 .grid {{ grid-template-columns:minmax(0,1fr); }}
}}
</style>
<main>
<header>
  <h1>Ming 情绪四方对照</h1>
  <p>ESD 说话人 {escape(manifest["speaker"])} · 三句相同台词 · 五种情绪 · 共用一条平静参考</p>
  <p>每行并排对照真人、无标签、标签和自然语言。音频保留原始响度，可以展开查看实际指令。</p>
  <nav aria-label="选择台词">{"".join(nav)}</nav>
  <div class="files"><a href="README.md">实验结论和复现</a><a href="comparison.csv">四方逐条 CSV</a>
  <a href="metrics.json">定量记录</a><a href="blind_review_offline.json">模型盲听</a>
  <a href="manifest.json">推理记录</a></div>
</header>
<section class="ref" aria-label="平静参考"><p>{escape(reference["input_text"])}</p>{reference_player}</section>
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
    metrics = load("metrics.json")
    reviews = {row["id"]: row["parsed"] for row in load("blind_review_offline.json")["rows"]
               if row["status"] == "ok"}
    write_csv(metrics, reviews, manifest)
    Path("index.html").write_text(build(manifest, metrics, reviews), encoding="utf8")
