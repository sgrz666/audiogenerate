"""Build an offline page and one CSV for the matched-reference comparison."""

import csv
import json
from html import escape
from pathlib import Path


LABELS = {"Neutral": "中性", "Angry": "愤怒", "Happy": "高兴", "Sad": "悲伤", "Surprise": "惊讶"}
SENSE_LABELS = {key.upper(): value for key, value in LABELS.items()} | {
    "SURPRISED": "惊讶", "EMO_UNKNOWN": "未判定",
}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def sense_emotion(row):
    token = (row.get("sensevoice", {}).get("emotion") or "").strip("<|>")
    return SENSE_LABELS.get(token, token or "未测")


def card(row, label, review, emphasis=False):
    path, ident = escape(row["audio"]), escape(row["id"])
    heard = review.get(row["id"], {}).get("emotion", "未测")
    stats = [f'{row["duration_s"]:.2f} 秒', f'SenseVoice {sense_emotion(row)}', f'盲听 {heard}']
    if row.get("cosine_actual_ref") is not None:
        stats.append(f'实际参考音色 {row["cosine_actual_ref"]:.3f}')
    if row.get("cer") is not None:
        stats.append(f'CER {row["cer"]:.0%}')
    return f"""<div class="card{' accent' if emphasis else ''}">
      <div class="label"><strong>{escape(label)}</strong><a href="{path}" aria-label="{escape(label)} WAV {ident}">WAV</a></div>
      <div class="meta">{ident} · {escape(" · ".join(stats))}</div>
      <audio controls preload="none" src="{path}" aria-label="{escape(label)} {ident}"></audio>
    </div>"""


def comparison_table(rows, reviews):
    names = {
        "tagged": "平静参考 · 标签", "emotionref_tagged": "对应情绪参考 · 标签",
        "freeform": "平静参考 · 自然语言", "emotionref_freeform": "对应情绪参考 · 自然语言",
    }
    items = []
    for arm, name in names.items():
        group = [r for r in rows if r.get("arm") == arm and r.get("emotion") != "Neutral"]
        sense = sum(sense_emotion(r) == LABELS[r["emotion"]] for r in group)
        blind = sum(reviews.get(r["id"], {}).get("emotion") == LABELS[r["emotion"]] for r in group)
        items.append(f"<tr><th scope='row'>{name}</th><td>{sense}/{len(group)}</td><td>{blind}/{len(group)}</td></tr>")
    return f"""<table><caption>非中性目标识别命中</caption>
      <thead><tr><th scope="col">条件</th><th scope="col">SenseVoice</th><th scope="col">模型盲听</th></tr></thead>
      <tbody>{"".join(items)}</tbody></table>"""


def make_csv(manifest, rows, reviews):
    fields = [
        "id", "arm", "kind", "case", "emotion", "audio", "input_text", "reference_id",
        "reference_emotion", "reference_audio", "baseline_id", "actual_instruction",
        "evaluation_status", "asr_text", "asr_emotion", "asr_event", "cer", "edit_count",
        "edit_trace", "adjacent_repeat_candidates", "edge_deletion_candidates",
        "blind_emotion", "blind_evidence", "blind_content", "blind_naturalness", "blind_artifact",
        "duration_s", "effective_cps", "file_cps", "sample_rate", "subtype",
        "cosine_actual_ref", "cosine_neutral_ref", "cosine_neutral_gt", "cosine_matched_gt",
        "leading_silence_s", "trailing_silence_s", "pause_count", "pauses_ms",
        "f0_median_hz", "f0_p90_to_p10_semitones", "lufs", "peak", "full_scale_samples",
        "subbass_rel_db", "hum_band_rel_db", "high_band_rel_db",
    ]
    refs = {ref["id"]: ref["audio"] for ref in manifest["emotion_references"].values()}
    with open("comparison.csv", "w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            asr = row.get("sensevoice", {})
            blind = reviews.get(row["id"], {})
            writer.writerow({
                **row, "arm": row.get("arm", row["kind"]),
                "reference_audio": refs.get(row.get("reference_id")),
                "actual_instruction": row["actual"][0].get("instruction") if row.get("actual") else None,
                "asr_text": asr.get("text"), "asr_emotion": asr.get("emotion"), "asr_event": asr.get("event"),
                "blind_emotion": blind.get("emotion"), "blind_content": blind.get("content"),
                "blind_evidence": blind.get("emotion_evidence"), "blind_artifact": blind.get("artifact"),
                "blind_naturalness": blind.get("naturalness"),
            })


def build(manifest, rows, reviews):
    by_id = {row["id"]: row for row in rows}
    refs = manifest["emotion_references"]
    reference_cards = "".join(
        f'<div id="reference-{emotion}">{card(by_id[ref["id"]], LABELS[emotion] + "参考", reviews)}</div>'
        for emotion, ref in refs.items()
    )
    nav, cases = [], []
    for case in manifest["cases"]:
        ident, text = escape(case["id"]), escape(case["input_text"])
        nav.append(f'<a href="#{ident}">{text}</a>')
        lines = []
        for emotion, label in LABELS.items():
            key = f"{ident}-{emotion.lower()}"
            gt = card(by_id[case["gt"][emotion]["id"]], "真人原音", reviews)
            old_tagged = card(by_id[key], "平静参考 · 标签", reviews)
            new_tagged = card(by_id[f"{key}-emotionref"], "对应情绪参考 · 标签", reviews, True)
            old_free = card(by_id[f"{key}-freeform"], "平静参考 · 自然语言", reviews)
            new_free = card(by_id[f"{key}-freeform-emotionref"], "对应情绪参考 · 自然语言", reviews, True)
            instruction = escape(manifest["freeform"]["instructions"][emotion]["instruction"])
            lines.append(f"""<div class="emotion">
              <h3>{label} <a href="#reference-{emotion}">实际克隆参考</a></h3>
              <div class="grid">
                {gt}<div class="pair">{old_tagged}{new_tagged}</div><div class="pair">{old_free}{new_free}</div>
              </div>
              <details><summary>沿用的自然语言指令</summary><p>{instruction}</p></details>
            </div>""")
        cases.append(f'<section id="{ident}"><h2>{text}</h2>{"".join(lines)}</section>')

    return f"""<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Ming 情绪克隆 · 平静参考与对应情绪参考</title>
<style>
:root {{ color-scheme:light; --ink:#065a54; --muted:#4a585b; --border:#d5e0de;
        --paper:#f7faf8; color:#202629; font:16px/1.55 "Microsoft YaHei",sans-serif; }}
body {{ margin:0; background:var(--paper); }}
main {{ max-width:1260px; margin:auto; padding:34px 20px; }}
header {{ border-top:6px solid var(--ink); padding-top:18px; }}
h1,h2,h3,p {{ margin:0; }}
h1 {{ font-size:clamp(1.65rem,3.8vw,2.4rem); }}
h2 {{ font-size:1.24rem; }}
h3 {{ font-size:1.02rem; margin-bottom:7px; }}
h3 a {{ margin-left:8px; font-size:.84rem; font-weight:normal; }}
header p,details p,.refs-text {{ margin-top:7px; }}
a,summary {{ color:var(--ink); text-underline-offset:3px; }}
a:focus-visible,summary:focus-visible {{ outline:2px solid var(--ink); outline-offset:3px; }}
nav,.files {{ display:flex; flex-wrap:wrap; gap:7px 18px; margin:12px 0; }}
section {{ background:#fff; border:1px solid var(--border); border-radius:10px;
           padding:17px; margin-top:16px; scroll-margin-top:14px; }}
table {{ width:min(100%,650px); border-collapse:collapse; font-size:.9rem; }}
caption {{ text-align:left; font-weight:bold; margin-bottom:4px; }}
td,th {{ padding:4px 8px; text-align:left; border-bottom:1px solid var(--border); }}
.references {{ display:grid; grid-template-columns:repeat(5,minmax(0,1fr)); gap:10px; margin-top:9px; }}
.card {{ padding:8px 11px; border-radius:7px; min-width:0; background:#edf4f2; }}
.card.accent {{ outline:1px solid #87b7ad; background:#e3f1eb; }}
.label {{ display:flex; justify-content:space-between; gap:5px; }}
.meta {{ font-size:.79rem; color:var(--muted); overflow-wrap:anywhere; }}
audio {{ width:100%; display:block; margin-top:5px; }}
.emotion {{ padding-top:11px; margin-top:13px; border-top:1px solid var(--border); }}
.grid {{ display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:10px; align-items:start; }}
.pair {{ display:grid; gap:8px; min-width:0; }}
details {{ margin-top:7px; }}
summary {{ cursor:pointer; font-size:.9rem; }}
@media(max-width:1000px) {{ .references {{ grid-template-columns:repeat(3,minmax(0,1fr)); }} }}
@media(max-width:780px) {{
 .grid {{ grid-template-columns:minmax(0,1fr); }}
 .pair,.references {{ grid-template-columns:repeat(2,minmax(0,1fr)); }}
}}
@media(max-width:540px) {{
 main {{ padding:20px 12px; }}
 section {{ padding:12px; }}
 .pair,.references {{ grid-template-columns:minmax(0,1fr); }}
}}
</style>
<main>
<header>
  <h1>Ming 情绪克隆 · 更换参考音频</h1>
  <p>ESD 说话人 {escape(manifest["speaker"])} · 同三句台词 · 五条独立于目标的克隆参考</p>
  <p>每行播放真人、标签两版及自然语言两版。浅绿底为新合成，试听保留原始响度。</p>
  <nav aria-label="选择台词">{"".join(nav)}</nav>
  <div class="files"><a href="README.md">结果与复现</a><a href="comparison.csv">逐条对照 CSV</a>
  <a href="metrics.json">定量记录</a><a href="blind_review_offline.json">模型盲听</a>
  <a href="manifest.json">推理与来源记录</a></div>
</header>
<section>{comparison_table(rows, reviews)}</section>
<section aria-label="克隆参考"><h2>实际克隆参考</h2>
  <p class="refs-text">{escape(refs["Neutral"]["input_text"])} 五条参考的台词完全相同。</p>
  <div class="references">{reference_cards}</div>
</section>
{"".join(cases)}
</main>
<script>
document.addEventListener("play", (event) => {{
  for (const audio of document.querySelectorAll("audio")) {{
    if (audio !== event.target) audio.pause();
  }}
}}, true);
</script>
</html>
"""


if __name__ == "__main__":
    manifest = read("manifest.json")
    rows = read("metrics.json")["rows"]
    reviews = {row["id"]: row["parsed"] for row in read("blind_review_offline.json")["rows"]
               if row["status"] == "ok"}
    make_csv(manifest, rows, reviews)
    Path("index.html").write_text(build(manifest, rows, reviews), encoding="utf8")
