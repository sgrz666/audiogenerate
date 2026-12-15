"""Export an audition index for the independent Mandarin hard cases."""

import argparse
import re
from pathlib import Path
from urllib.parse import quote

from audit_study import ARMS, require_finished, verify_inputs
from exam_rl.compare import read_records
from exam_rl.reward import minimum_edits, normalize_content


def cell(value):
    return str(value).replace("|", "｜").replace("\n", " ")


def cue_rows(case, record):
    score = record["score"]
    reference = normalize_content(case.get("spoken_text") or case["text"])
    hypothesis = score.get("normalized_transcript") or normalize_content(score["transcript"])
    alignment = {edit.reference_index: edit.hypothesis_index for edit in minimum_edits(reference, hypothesis)
                 if edit.reference_index is not None}
    timings = score.get("character_timestamps", [])
    cues = []
    for span in case.get("critical_spans", []):
        phrase = normalize_content(span["text"])
        for match in re.finditer(re.escape(phrase), reference):
            observed = []
            for ref_index in range(*match.span()):
                hyp_index = alignment.get(ref_index)
                if hyp_index is not None and hyp_index < len(timings) and (point := timings[hyp_index]):
                    if point["confidence"] >= 0.35:
                        observed.append(point)
            cue = span["text"]
            if span.get("reading"):
                cue += f"（{span['reading']}）"
            if observed:
                start = max(0.0, observed[0]["start_s"] - 0.20)
                end = min(record["seconds"], observed[-1]["end_s"] + 0.20)
                if end > start:
                    coverage = f"，对齐 {len(observed)}/{len(phrase)} 字"
                    frame = f"{start:.2f}–{end:.2f}s{coverage}"
                else:
                    frame = "需试听整句"
            else:
                frame = "需试听整句"
            cues.append(f"{cue} {frame}")
    return " · ".join(cues)


def failed_pauses(score):
    spans = []
    for pause in score.get("pause_observations", []):
        duration = pause["duration_s"]
        if duration is None or not pause["min_s"] <= duration <= pause["max_s"]:
            value = "未定位" if duration is None else f"{duration:.2f}s"
            spans.append(f"第 {pause['after_char']} 字后 {value}")
    for start, stop in score.get("unexpected_pause_intervals_s", []):
        spans.append(f"额外停顿 {start:.2f}–{stop:.2f}s")
    return " · ".join(spans) or "符合时窗"


def write_review(study, baseline_only):
    arms = ("E0", "E1") if baseline_only else ARMS
    require_finished(study, arms)
    sets, _ = verify_inputs(study)
    by_arm = {}
    seeds = None
    for arm in arms:
        cfg, records = read_records(study / "eval" / arm, sets["eval"], study, arm)
        if seeds and cfg["seeds"] != seeds:
            raise ValueError("The audition arms must use the same seeds")
        seeds = cfg["seeds"]
        by_arm[arm] = {(row["id"], row["seed"]): row for row in records}
    title = "中文困难题基线听辨索引" if baseline_only else "中文困难题七组听辨索引"
    sections = [
        f"# {title}", "",
        f"覆盖 {len(sets['hard'])} 个独立困难句、{len(arms)} 组模型和 {len(seeds)} 个共同种子。"
        "音频时间由 ASR 对齐估计。带读法的名字和多音字可按标注复听。"
        "转写、编辑和严重错误标记为自动评分。", "",
    ]
    for case in sets["hard"]:
        sections.extend([
            f"## {case['id']}　音色 {case['role']}", "", case["text"], "",
            f"目标语速 {case['target_cpm']:.0f} 字/分钟", "",
            "| 组别与种子 | 音频 | 转写 | 替换/删除/插入 | 语速 | 关键位置 | 停顿 | 自动严重标记 |",
            "|---|---|---|---|---|---|---|---|",
        ])
        for arm in arms:
            for seed in seeds:
                row = by_arm[arm][case["id"], seed]
                score = row["score"]
                wav = row["wav"]
                audio = f"[WAV]({quote(f'eval/{arm}/{wav}')})" if wav else "生成失败"
                errors = "/".join(str(score[key]) for key in ("substitutions", "deletions", "insertions"))
                cpm = score.get("cpm", 0)
                pace = f"{cpm:.1f}" if cpm > 0 else "未测"
                pauses = failed_pauses(score) if "pause_observations" in score else "未测"
                flags = "、".join(score["severe_flags"]) or "无"
                cols = (f"{arm} / {seed}", audio, score["transcript"], errors, pace,
                        cue_rows(case, row), pauses, flags)
                sections.append("| " + " | ".join(cell(col) for col in cols) + " |")
        sections.append("")
    filename = "hard_review_baseline.md" if baseline_only else "hard_review.md"
    path = study / filename
    temporary = path.with_suffix(".partial")
    temporary.write_text("\n".join(sections), encoding="utf8")
    temporary.replace(path)
    print(f"{len(sets['hard']) * len(arms) * len(seeds)} paired hard-case rows in {path}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("study", type=Path)
    cli.add_argument("--baseline-only", action="store_true")
    args = cli.parse_args()
    write_review(args.study.resolve(), args.baseline_only)
