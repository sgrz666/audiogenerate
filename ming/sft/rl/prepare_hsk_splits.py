"""Build leak-free, exam-partitioned HSK RL training and evaluation JSONL manifests.

Reuses leakage-guard logic from server exam_rl/data.py (sha256 4eca3be9...):
- Exam-level partitioning (zero shared exam_key between train, validation, test)
- Exact & normalized text deduplication
- Question-key and original waveform SHA-256 exclusion
- Near-duplicate bigram Jaccard >= 0.85 exclusion (for strings >= 12 chars)
- Resolves audio paths via `$DATA/audio/<sample_id>.wav` without mutating source manifest.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re

from sft.rl.rewards import normalize_text


REFERENCE_A_ID = "HSK4-1_Q01_U03"
REFERENCE_A_TEXT = "不好意思,房间有点乱,我昨天刚搬过来,还没来得及收拾。"
LEGACY_TRAIN_IDS = ("HSK1-1_Q06_U03", "HSK1-3_Q06_U03", "HSK1-5_Q09_U02", "HSK1-1_Q19_U02")
LEGACY_VAL_IDS = ("HSK1-2_Q09_U02", "HSK2-2_Q18_U02", "HSK3-5_Q23_U04")
DIGIT_RE = re.compile(r"[\d零〇一二两三四五六七八九十百千万亿点]")


def question_key(sample_id: str) -> str:
    return sample_id.rsplit("_", 1)[0]


def bigrams(text: str) -> set[str]:
    return {text[i:i + 2] for i in range(len(text) - 1)}


def split_overlap(left: list[dict], right: list[dict]) -> dict[str, int]:
    lt = {normalize_text(r["text"]) for r in left}
    rt = {normalize_text(r["text"]) for r in right}
    lq = {r.get("question_key") for r in left} - {None}
    rq = {r.get("question_key") for r in right} - {None}
    le = {r.get("exam_key") for r in left} - {None}
    re_ = {r.get("exam_key") for r in right} - {None}
    ls = {r.get("original_sha256") for r in left} - {None}
    rs = {r.get("original_sha256") for r in right} - {None}
    near = 0
    l_bi = [bigrams(t) for t in lt if len(t) >= 12]
    for t in rt:
        if len(t) >= 12:
            p = bigrams(t)
            if any(100 * len(p & o) >= 85 * len(p | o) for o in l_bi):
                near += 1
    return {
        "normalized_text": len(lt & rt),
        "question_key": len(lq & rq),
        "exam_key": len(le & re_),
        "original_sha256": len(ls & rs),
        "near_duplicate_bigram_085": near,
    }


def _hardness_score(row: dict) -> tuple[int, int, str]:
    txt = row["text"]
    norm = normalize_text(txt)
    has_num = 1 if DIGIT_RE.search(txt) else 0
    level = int(row.get("level", 1)) if str(row.get("level", "")).isdigit() else 1
    # Prefer higher HSK levels, numeric spans, and longer sentences (more CER/prosody signal).
    score = level * 20 + has_num * 25 + min(len(norm), 60)
    return (-score, -len(norm), row["id"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(os.environ["DATA"]))
    parser.add_argument("--hard-bank", type=Path,
                        default=Path(os.environ["ROOT"]) / "experiments/rl-ming/exam_rl/hard_cases.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--pilot-train-size", type=int, default=36)
    parser.add_argument("--pilot-val-size", type=int, default=8)
    args = parser.parse_args()

    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    data_dir = args.data_dir.resolve()
    manifest_path = data_dir / "manifest.jsonl"
    ref_wav = (data_dir / "audio" / f"{REFERENCE_A_ID}.wav").resolve()
    if not ref_wav.is_file():
        raise FileNotFoundError(ref_wav)

    raw_rows = [json.loads(l) for l in manifest_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    by_id = {r["sample_id"]: r for r in raw_rows}

    def format_native(r: dict, split_label: str) -> dict:
        wav = (data_dir / "audio" / f"{r['sample_id']}.wav").resolve()
        if not wav.is_file():
            raise FileNotFoundError(wav)
        lvl = int(r["level"]) if str(r.get("level", "")).isdigit() else 4
        target_cpm = 205.0 if lvl <= 2 else (225.0 if lvl <= 4 else 245.0)
        return {
            "id": r["sample_id"],
            "text": r["text"],
            "language": "Chinese",
            "split": split_label,
            "role": "A",
            "exam_key": r["exam_key"],
            "level": r["level"],
            "question_key": question_key(r["sample_id"]),
            "original_sha256": r["original_sha256"],
            "audio": str(wav),
            "prompt_wav": str(ref_wav),
            "prompt_text": REFERENCE_A_TEXT,
            "reference_id": REFERENCE_A_ID,
            "target_cpm": target_cpm,
        }

    # Load independently authored Role-A hard cases
    hard_raw = json.loads(args.hard_bank.read_text(encoding="utf-8"))
    hard_a = []
    for h in hard_raw:
        if h["role"] != "A":
            continue
        phrases = h["phrases"]
        text = "".join(phrases)
        after = 0
        pauses = []
        for ph, (lo, hi) in zip(phrases[:-1], h["pause_windows"]):
            after += len(normalize_text(ph))
            pauses.append({"after_char": after, "min_s": lo, "max_s": hi})
        hard_a.append({
            "id": h["id"],
            "text": text,
            "language": "Chinese",
            "split": "hard",
            "role": "A",
            "exam_key": None,
            "question_key": None,
            "original_sha256": None,
            "prompt_wav": str(ref_wav),
            "prompt_text": REFERENCE_A_TEXT,
            "reference_id": REFERENCE_A_ID,
            "target_cpm": float(h["target_cpm"]),
            "pause_targets": pauses,
            "tags": h.get("tags", []),
        })

    legacy_train = [format_native(by_id[k], "train") for k in LEGACY_TRAIN_IDS]
    legacy_val = [format_native(by_id[k], "validation") for k in LEGACY_VAL_IDS]
    smoke_train = legacy_train[:2]

    # Role-A validation pool (from the 6 validation exams)
    val_pool = [format_native(r, "validation") for r in raw_rows if r["split"] == "validation" and str(r["cluster"]) == "1"]
    val_pool.sort(key=_hardness_score)
    pilot_val = val_pool[:args.pilot_val_size]

    # Role-A test pool (reserved, never in train)
    test_pool = [format_native(r, "test") for r in raw_rows if r["split"] == "test" and str(r["cluster"]) == "1"]

    # Build leak-free pilot train pool from Role-A train exams, excluding reference & all val/test/hard overlaps
    reserved = [
        {"text": REFERENCE_A_TEXT, "question_key": question_key(REFERENCE_A_ID),
         "original_sha256": by_id[REFERENCE_A_ID]["original_sha256"]},
        *val_pool, *test_pool, *hard_a,
    ]
    res_texts = {normalize_text(r["text"]) for r in reserved}
    res_q = {r.get("question_key") for r in reserved} - {None}
    res_sha = {r.get("original_sha256") for r in reserved} - {None}
    res_bi = [bigrams(t) for t in res_texts if len(t) >= 12]

    train_candidates = [
        format_native(r, "train")
        for r in raw_rows
        if r["split"] == "train" and str(r["cluster"]) == "1"
    ]
    train_candidates.sort(key=_hardness_score)
    pilot_train: list[dict] = []
    seen_t = set(res_texts)
    seen_bi = list(res_bi)
    for row in train_candidates:
        if len(pilot_train) >= args.pilot_train_size:
            break
        nt = normalize_text(row["text"])
        if not nt or nt in seen_t or row["question_key"] in res_q or row["original_sha256"] in res_sha:
            continue
        if len(nt) >= 12:
            p = bigrams(nt)
            if any(100 * len(p & o) >= 85 * len(p | o) for o in seen_bi):
                continue
            seen_bi.append(p)
        seen_t.add(nt)
        pilot_train.append(row)

    # Also build a 4-utterance hard-train smoke set (top 4 hardest train items) to guarantee CER contrast if HSK1 has CER=0
    hard_smoke_train = pilot_train[:4]
    pilot_eval = pilot_val + hard_a[:6]

    splits = {
        "smoke_train": smoke_train,
        "hard_smoke_train": hard_smoke_train,
        "legacy_4x4_train": legacy_train,
        "legacy_3_val": legacy_val,
        "pilot_train": pilot_train,
        "pilot_val": pilot_val,
        "pilot_hard": hard_a,
        "pilot_eval": pilot_eval,
    }
    audit = {
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "reference_id": REFERENCE_A_ID,
        "reference_wav": str(ref_wav),
        "reference_sha256": hashlib.sha256(ref_wav.read_bytes()).hexdigest(),
        "overlaps": {
            "pilot_train_vs_pilot_val": split_overlap(pilot_train, pilot_val),
            "pilot_train_vs_pilot_hard": split_overlap(pilot_train, hard_a),
            "pilot_train_vs_test_pool": split_overlap(pilot_train, test_pool),
            "legacy_train_vs_legacy_val": split_overlap(legacy_train, legacy_val),
        },
        "splits": {},
    }
    for name, checks in audit["overlaps"].items():
        if any(checks.values()):
            raise RuntimeError(f"Split leakage detected in {name}: {checks}")

    for name, rows in splits.items():
        p = out / f"{name}.jsonl"
        with p.open("w", encoding="utf-8", newline="\n") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        audit["splits"][name] = {
            "path": str(p),
            "rows": len(rows),
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            "exams": sorted({r["exam_key"] for r in rows if r.get("exam_key")}),
        }

    (out / "split_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(audit, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
