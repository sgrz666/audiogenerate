import argparse
import csv
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
AUDIO_ROOT = ROOT / "audio"
METADATA_ROOT = ROOT / "metadata"
OUTPUT = ROOT / "audio_manifest.js"
EXPERIMENTS = ("ming_0.5b_sft", "ming_tiny_sft")
PATH_FIELDS = ("path", "audio_path", "wav", "audio", "file", "候选", "音频")


def normalize_source_path(value):
    return str(value or "").strip().replace("\\", "/").removeprefix("./")


def _optional_bool(value):
    value = str(value or "").strip().lower()
    if value in ("1", "true", "yes", "y", "是", "通过"):
        return True
    if value in ("0", "false", "no", "n", "否", "未通过"):
        return False
    return None


def _optional_number(value):
    value = str(value or "").strip()
    if not value:
        return None
    try:
        return float(value)
    except ValueError:
        return None


def _source_experiment(source_file, metadata_root):
    try:
        parts = source_file.relative_to(metadata_root).parts
    except ValueError:
        parts = source_file.parts
    return next((part for part in parts if part in EXPERIMENTS), None)


def _audio_key(value, experiment, audio_paths, basenames):
    normalized = normalize_source_path(value).lstrip("/")
    if not normalized:
        return None
    candidates = [normalized]
    if experiment and not normalized.startswith(experiment + "/"):
        candidates.insert(0, experiment + "/" + normalized)
    for candidate in candidates:
        if candidate in audio_paths:
            return candidate
    matches = basenames.get(Path(normalized).name, [])
    return matches[0] if len(matches) == 1 else None


def _speaker_from_path(relative):
    for part in Path(relative).parts[1:-1]:
        if part in ("A", "B", "C"):
            return part
        if part.startswith("首次验证_") and part[-1:] in ("A", "B", "C"):
            return part[-1]
    return None


def _attach_source_row(record, row, source, metadata_root):
    record["evidence"].append(source.relative_to(metadata_root).as_posix())
    record["metadata_status"] = "recorded"

    text = row.get("text") or row.get("reference") or row.get("原文")
    if text:
        record["text"] = text

    speaker = row.get("role") or row.get("目标音色") or row.get("category")
    if speaker:
        record["speaker"] = speaker

    for source_field, target_field in (
        ("case_id", "case_id"),
        ("seed", "seed"),
        ("boundary", "reference_boundary"),
        ("group", "test_group"),
        ("category", "category"),
        ("elapsed", "generation_seconds"),
        ("seconds", "audio_seconds"),
        ("duration", "audio_seconds"),
        ("transcript", "asr_transcript"),
        ("考试可用性", "human_acceptability"),
        ("音色", "human_voice_likeness"),
        ("问题", "human_issues"),
        ("备注", "human_notes"),
    ):
        value = row.get(source_field)
        if value not in (None, ""):
            record[target_field] = value

    metrics = record["metrics"]
    for source_field, target_field in (
        ("exact", "exact_text_match"),
        ("first", "first_character_complete"),
        ("head", "first_character_complete"),
        ("last3", "last_three_characters_complete"),
        ("tail", "last_three_characters_complete"),
    ):
        value = _optional_bool(row.get(source_field))
        if value is not None:
            metrics[target_field] = value

    cosine = _optional_number(row.get("target_cosine"))
    if cosine is not None:
        metrics["target_voice_similarity"] = cosine
    duration = _optional_number(row.get("duration") or row.get("seconds"))
    if duration is not None:
        record["audio_seconds"] = duration


def _read_jsonl(source):
    rows = []
    with source.open(encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(f"{source}:{line_number}: invalid JSON: {error}") from error
    return rows


def _manual_audio_key(row, audio_paths):
    version = normalize_source_path(row.get("版本"))
    case = str(row.get("题段") or "").strip()
    if not version or not case:
        return None
    matches = [
        path for path in audio_paths
        if path.endswith("/" + case + ".wav") and version in path
    ]
    return matches[0] if len(matches) == 1 else None


def build_audio_records(audio_root, source_files):
    audio_root = Path(audio_root)
    metadata_root = audio_root.parent / "metadata"
    wav_files = sorted(
        path for path in audio_root.rglob("*")
        if path.is_file() and path.suffix.lower() == ".wav"
    )
    records = {}
    basenames = {}
    for path in wav_files:
        relative = path.relative_to(audio_root).as_posix()
        experiment = relative.split("/", 1)[0]
        if experiment not in EXPERIMENTS:
            continue
        records[relative] = {
            "audio": relative,
            "experiment": experiment,
            "batch": Path(relative).parent.as_posix(),
            "file_name": path.name,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "text": None,
            "speaker": _speaker_from_path(relative),
            "metrics": {},
            "metadata_status": "not_recorded",
            "evidence": [],
        }
        basenames.setdefault(path.name, []).append(relative)

    audio_paths = set(records)
    for source in map(Path, source_files):
        if not source.is_file():
            raise FileNotFoundError(f"Metadata source not found: {source}")
        if source.suffix.lower() == ".csv":
            with source.open(encoding="utf-8-sig", newline="") as stream:
                rows = list(csv.DictReader(stream))
            for row in rows:
                experiment = _source_experiment(source, metadata_root)
                key = None
                for field in PATH_FIELDS:
                    if row.get(field):
                        key = _audio_key(row[field], experiment, audio_paths, basenames)
                        if key:
                            break
                if key:
                    _attach_source_row(records[key], row, source, metadata_root)
                elif row.get("版本") and row.get("题段"):
                    key = _manual_audio_key(row, audio_paths)
                    if key:
                        _attach_source_row(records[key], row, source, metadata_root)
        elif source.suffix.lower() == ".jsonl":
            for row in _read_jsonl(source):
                experiment = _source_experiment(source, metadata_root)
                relative_parent = source.parent.relative_to(metadata_root)
                audio_name = row.get("audio") or row.get("file") or row.get("output")
                if not audio_name and row.get("case_id"):
                    audio_name = str(row["case_id"]) + ".wav"
                if not audio_name:
                    continue
                relative = normalize_source_path(str(relative_parent / audio_name))
                key = _audio_key(relative, experiment, audio_paths, basenames)
                if key:
                    _attach_source_row(records[key], row, source, metadata_root)

    return list(records.values())


def _read_reference_manifest(metadata_root, audio_root):
    candidates = list(metadata_root.rglob("cloud_reference_manifest.json"))
    if not candidates:
        raise FileNotFoundError(
            f"Reference manifest not found beneath metadata directory: {metadata_root}"
        )
    if len(candidates) != 1:
        raise ValueError(
            f"Expected one cloud_reference_manifest.json beneath {metadata_root}, "
            f"found {len(candidates)}"
        )
    references = json.loads(candidates[0].read_text(encoding="utf-8-sig"))
    result = []
    for item in references:
        audio = audio_root / "references" / item["audio"]
        actual_hash = hashlib.sha256(audio.read_bytes()).hexdigest() if audio.is_file() else None
        result.append(
            {
                "role": item["role"],
                "audio": f"references/{item['audio']}" if actual_hash == item["sha256"] else None,
                "sample_id": Path(item["audio"]).stem,
                "text": item["text"],
                "sha256": item["sha256"],
                "verified": actual_hash == item["sha256"],
            }
        )
    return result


def _read_csv_rows(path):
    if not path.is_file():
        raise FileNotFoundError(f"Evaluation source not found: {path}")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _build_experiment_summaries(metadata_root, references):
    abc_path = metadata_root / "ming_0.5b_sft" / "ABC逐条实测.csv"
    abc = _read_csv_rows(abc_path)
    exact = [_optional_bool(row.get("exact")) for row in abc]
    first = [_optional_bool(row.get("first")) for row in abc]
    tail = [_optional_bool(row.get("last3")) for row in abc]
    cosine = [_optional_number(row.get("target_cosine")) for row in abc]
    cosine = [value for value in cosine if value is not None]

    tiny_path = metadata_root / "ming_tiny_sft" / "Tiny四版本逐条人工解盲.csv"
    tiny_rows = _read_csv_rows(tiny_path)
    tiny_versions = {}
    for row in tiny_rows:
        version = row.get("版本") or "未记录"
        summary = tiny_versions.setdefault(
            version,
            {"count": 0, "usable": 0, "voice_much": 0, "voice_like": 0},
        )
        summary["count"] += 1
        summary["usable"] += row.get("考试可用性") == "可直接采用"
        summary["voice_much"] += row.get("音色") == "很像"
        summary["voice_like"] += row.get("音色") == "较像"

    tiny_plan = metadata_root / "ming_tiny_sft" / "保全与集中训练计划.md"
    if not tiny_plan.is_file():
        raise FileNotFoundError(f"Experiment configuration not found: {tiny_plan}")
    tiny_plan_text = tiny_plan.read_text(encoding="utf-8-sig")
    tiny_steps = 1056 if "1,056 个训练样本步" in tiny_plan_text else None
    return [
        {
            "id": "ming_0.5b_sft",
            "title": "Ming 0.5B SFT",
            "description": "0.5B 语音克隆微调与 A/B/C 音色、参考文本边界及首尾完整性验证。",
            "configuration": [
                "ABC 验证使用 3 个音色角色、8 道题、3 个随机种子和两种参考文本边界。",
                "验证脚本记录 CFG=2、sigma=0.25、temperature=0、max_decode_steps=1000。",
            ],
            "references": [item for item in references if item["role"] in ("A", "B", "C")],
            "metrics": {
                "abc_records": len(abc),
                "exact_text_match": sum(value is True for value in exact),
                "first_character_complete": sum(value is True for value in first),
                "last_three_characters_complete": sum(value is True for value in tail),
                "target_voice_similarity_mean": (
                    sum(cosine) / len(cosine) if cosine else None
                ),
            },
            "metric_note": "SenseVoice 转写与 ERes2Net 声纹匹配为机器筛查，不代表人工自然度评分。",
            "evidence": ["ming_0.5b_sft/ABC逐条实测.csv"],
        },
        {
            "id": "ming_tiny_sft",
            "title": "Ming Tiny SFT",
            "description": "A/B/C 三个角色分别微调与同题留出、分段长卷听核。",
            "configuration": [
                "比较仅更新声学输出投影与输出投影加条件投影 rank-8 残差两种训练方案。",
                "每种方案使用相同划分；训练说明记录 1,056 个训练样本步。",
                "留出合成记录 CFG=2、sigma=0.25、temperature=0、flow_steps=10、max_decode_steps=1000。",
            ],
            "references": [item for item in references if item["role"] in ("A", "B", "C")],
            "metrics": {"blind_listening_by_version": tiny_versions, "training_steps_per_method": tiny_steps},
            "metric_note": "盲听可用性与音色相似判断为人工听评，和机器转写分开呈现。",
            "evidence": [
                "ming_tiny_sft/Tiny四版本逐条人工解盲.csv",
                "ming_tiny_sft/保全与集中训练计划.md",
            ],
        },
    ]


def build_manifest(audio_root=AUDIO_ROOT, metadata_root=METADATA_ROOT):
    audio_root = Path(audio_root)
    metadata_root = Path(metadata_root)
    source_files = sorted(
        path for path in metadata_root.rglob("*")
        if path.is_file() and path.suffix.lower() in (".csv", ".jsonl")
    )
    records = build_audio_records(audio_root, source_files)
    references = _read_reference_manifest(metadata_root, audio_root)
    return {
        "experiments": _build_experiment_summaries(metadata_root, references),
        "references": references,
        "records": records,
        "record_count": len(records),
    }


def write_manifest(manifest, output=OUTPUT):
    payload = json.dumps(manifest, ensure_ascii=False, separators=(",", ":"))
    payload = payload.replace("<", "\\u003c")
    Path(output).write_text(
        "window.WYR_AUDIO_MANIFEST = " + payload + ";\n",
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser(description="Build the local WYR audio manifest.")
    parser.add_argument("--audio-root", type=Path, default=AUDIO_ROOT)
    parser.add_argument("--metadata-root", type=Path, default=METADATA_ROOT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    manifest = build_manifest(args.audio_root, args.metadata_root)
    write_manifest(manifest, args.output)
    print(f"Wrote {len(manifest['records'])} audio records to {args.output}")


if __name__ == "__main__":
    main()
