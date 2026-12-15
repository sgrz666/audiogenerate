"""Build the fixed HSK P1 benchmark, a separate hard test and new training splits."""

import argparse
import csv
from collections import Counter
import hashlib
import json
import math
from pathlib import Path, PureWindowsPath
import re
from statistics import median
import tempfile
import unicodedata


PROJECT_ROOT = Path("/data/shangguanrz/projectsss/speakgenerate")
HARD_BANK = Path(__file__).with_name("hard_cases.json")
P1_VOICES = ("MALE", "FEMALE", "NARRATOR")
ROLE_OF_VOICE = dict(zip(P1_VOICES, ("A", "B", "C")))
ROLE_OF_CLUSTER = {"1": "A", "0": "B", "2": "C"}
EDITED_REFERENCE_IDS = {
    "A": "HSK4-1_Q01_U03",
    "B": "HSK5-3_Q13_U02",
    "C": "HSK6-3_Q16_U01",
}
EDITED_REFERENCE_TEXT = {
    "A": "不好意思,房间有点乱,我昨天刚搬过来,还没来得及收拾。",
    "B": "这个演员把小说里的人物演活了简直跟我心目中的女主角一模一样。",
    "C": "第二部分第十六到三十题请选出正确答案现在开始第十六到二十题。",
}
P1_REFERENCE_SHA256 = {
    "MALE": "3b07f28479a562f5940861511c71ff013cd1670992aafdf94bcce077e9d9b76a",
    "FEMALE": "17ceb7c22a0a7624df5b9d1106b29bb9e634176dc366ef680dedfedcfa5d1421",
    "NARRATOR": "a0e0e10157af7bb527a277d78d6d66612ee049cfffc633dca62b255b79adfcfa",
}
P1_TEXT_SHA256 = "2c5504e9d272cdd036d0c95c6f201fa6ba8f979196fe094b301bf7fdac35d650"
P1_REFS_SHA256 = "02459469fb16576d1e1b249d73530f1402b9aa2feae94417251589f2ef9f4b06"
SAMPLE_ID = re.compile(r"HSK[1-6]-(?:[1-5]|outline)_Q\d+_U\d+")


def normalized_text(text):
    """Match the reward's CER character convention."""
    folded = unicodedata.normalize("NFKC", text).casefold()
    return "".join(char for char in folded if char.isalnum())


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_jsonl(path):
    with path.open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def load_p1(benchmark_root):
    """Validate the executed P1 inputs and return them in the original order."""
    rows = [row for row in read_jsonl(benchmark_root / "texts/all.jsonl") if row["phase"] == "P1"]
    serialized = json.dumps(rows, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    if hashlib.sha256(serialized.encode()).hexdigest() != P1_TEXT_SHA256:
        raise ValueError("P1 texts/all.jsonl differs from the historical 60-row benchmark")
    with (benchmark_root / "texts/p1.csv").open(encoding="utf-8-sig", newline="") as stream:
        comparison = list(csv.DictReader(stream))
    fields = ("text_id", "text", "level", "category", "pinyin_hint", "source_sample_id", "source_audio")
    if len(comparison) != 60 or any(
        str(row[field]) != other[field]
        for row, other in zip(rows, comparison)
        for field in fields
    ):
        raise ValueError("P1 texts/p1.csv disagrees with the historical run order or inputs")

    refs_path = benchmark_root / "refs/refs.json"
    if file_sha256(refs_path) != P1_REFS_SHA256:
        raise ValueError("P1 refs/refs.json differs from the historical reference manifest")
    by_voice = {row["voice_id"]: row for row in read_json(refs_path)}
    refs = []
    for voice in P1_VOICES:
        record = by_voice[voice]
        wav = benchmark_root / "refs" / Path(record["ref_wav"]).name
        if file_sha256(wav) != P1_REFERENCE_SHA256[voice]:
            raise ValueError(f"Unexpected P1 reference waveform for {voice}: {wav}")
        refs.append({
            "id": record["ref_sample_id"], "voice_id": voice, "role": ROLE_OF_VOICE[voice],
            "wav": str(wav), "text": record["ref_text"], "sha256": P1_REFERENCE_SHA256[voice],
            "set": "p1_original", "source": record,
        })
    return rows, refs


def question_key(sample_id):
    return sample_id.rsplit("_", 1)[0] if sample_id else None


def history_overlap(source, historical_train, waveform_sha256=None):
    """Retain evidence for historical supervision contamination without editing P1."""
    text = source["text"]
    normalized = normalized_text(text)
    sample_id = source["source_sample_id"]
    targets = sorted(historical_train, key=lambda row: row["sample_id"])
    return {
        "exact_text_sample_ids": [row["sample_id"] for row in targets if text == row["text"]],
        "normalized_text_sample_ids": [
            row["sample_id"] for row in targets if normalized == normalized_text(row["text"])
        ],
        "same_source_sample_ids": [row["sample_id"] for row in targets if sample_id == row["sample_id"]],
        "same_question_sample_ids": [
            row["sample_id"] for row in targets
            if sample_id and question_key(sample_id) == question_key(row["sample_id"])
        ],
        "same_waveform_sample_ids": [
            row["sample_id"] for row in targets if waveform_sha256 and waveform_sha256 == row["original_sha256"]
        ],
    }


def case(id_, text, split, reference, source, target_cpm=None, original_waveform=None):
    return {
        "id": id_,
        "text": text,
        "role": source["role"],
        "split": split,
        "reference_id": reference["id"],
        "reference_wav": reference["wav"],
        "reference_text": reference["text"],
        "target_cpm": target_cpm,
        "pause_targets": [],
        "original_waveform": str(original_waveform) if original_waveform else None,
        "source": source,
    }


def hard_cases(references, hard_bank=HARD_BANK):
    """Materialize manually marked phrase boundaries using reward text indices."""
    cases = []
    for authored in read_json(hard_bank):
        id_, phrases = authored["id"], authored["phrases"]
        text = "".join(phrases)
        role = authored["role"]
        source = {"dataset": "authored_hard_cases", "id": id_, "role": role}
        row = case(id_, text, "hard", references[role], source, authored["target_cpm"])
        windows = authored["pause_windows"]
        if len(phrases) < 2 or len(windows) != len(phrases) - 1 or any(
            not normalized_text(phrase) for phrase in phrases
        ):
            raise ValueError(f"{id_} requires one pause between each adjacent phrase")
        if not (math.isfinite(row["target_cpm"]) and row["target_cpm"] > 0):
            raise ValueError(f"{id_} requires a positive target pace")
        after_char = 0
        for phrase, (lower, upper) in zip(phrases[:-1], windows, strict=True):
            after_char += len(normalized_text(phrase))
            if not (0 < lower <= upper < 2):
                raise ValueError(f"{id_} has an invalid semantic pause window")
            row["pause_targets"].append({"after_char": after_char, "min_s": lower, "max_s": upper})
        spans = authored["critical_spans"]
        if not spans or any(
            span["text"] not in text or ("count" in span and text.count(span["text"]) != span["count"])
            for span in spans
        ):
            raise ValueError(f"{id_} has a critical span absent from its spoken text")
        row.update(tags=authored["tags"], critical_spans=spans, pace_basis="manual_exam_target")
        cases.append(row)
    if len(cases) != len({row["id"] for row in cases}) or len(cases) != len(
        {normalized_text(row["text"]) for row in cases}
    ):
        raise ValueError("Hard-case IDs and normalized text must be unique")
    return cases


def bigrams(text):
    return {text[i:i + 2] for i in range(len(text) - 1)}


def select_unique(candidates, count, heldout, seed):
    """Select reproducibly from prefiltered sources with cross-split leakage guards."""
    reserved_texts = {normalized_text(row["text"]) for row in heldout}
    reserved_questions = {row["source"].get("question_key") for row in heldout} - {None}
    reserved_waveforms = {row["source"].get("original_sha256") for row in heldout} - {None}
    close_texts = [bigrams(text) for text in sorted(reserved_texts) if len(text) >= 12]
    order = sorted(candidates, key=lambda row: (
        row["source"].get("dataset") == "hsk_audit",
        hashlib.sha256(f"{seed}|{row['id']}".encode()).digest(),
    ))
    selected = []
    for row in order:
        if len(selected) == count:
            break
        source = row["source"]
        text = normalized_text(row["text"])
        waveform = source.get("original_sha256")
        if not text or text in reserved_texts or source.get("question_key") in reserved_questions:
            continue
        if waveform and waveform in reserved_waveforms:
            continue
        if len(text) >= 12:
            pairs = bigrams(text)
            # Match the archived split protocol's >= .85 bigram Jaccard guard.
            if any(100 * len(pairs & other) >= 85 * len(pairs | other) for other in close_texts):
                continue
        selected.append(row)
        reserved_texts.add(text)
        if waveform:
            reserved_waveforms.add(waveform)
    return selected


def indexed(rows, label):
    by_id = {row["sample_id"]: row for row in rows}
    if len(by_id) != len(rows) or any(not SAMPLE_ID.fullmatch(id_) for id_ in by_id):
        raise ValueError(f"{label} contains duplicate or invalid sample IDs")
    return by_id


def audit_waveform(corpus_root, row):
    archive = PureWindowsPath(row["archive"])
    path = PureWindowsPath(row["audio_path"])
    if path.is_absolute() or path.drive or ".." in path.parts or path.name != f"{row['sample_id']}.wav":
        raise ValueError(f"Unexpected source audio path: {row['audio_path']}")
    return corpus_root / archive.stem / Path(*path.parts)


def source_metadata(row, role, dataset):
    return {
        "dataset": dataset,
        "id": row["sample_id"],
        "role": role,
        "level": row["level"],
        "exam_key": row["exam_key"],
        "question_key": question_key(row["sample_id"]),
        "utterance_role": row["role"],
        "text_review_status": row["text_review_status"],
        "speaker_assignment_status": row["speaker_assignment_status"],
        "original_sha256": row["audio_sha256"],
    }


def span_cpm(text, row):
    if row is None:
        return None
    start, end = row.get("speech_start_in_clip_s"), row.get("speech_end_in_clip_s")
    if start is not None and end is not None and 0 <= start < end:
        return round(60 * len(normalized_text(text)) / (end - start), 3)
    return None


def benchmark_cases(p1, p1_refs, audit, historical_train, corpus_root):
    original_pace = {
        item["text_id"]: span_cpm(item["text"], audit.get(item["source_sample_id"]))
        for item in p1
    }
    corpus_median = round(median(value for value in original_pace.values() if value is not None), 3)
    cases = []
    for item in p1:
        source_id = item["source_sample_id"]
        original = audit[source_id] if source_id else None
        audio_path = audit_waveform(corpus_root, original) if original else None
        overlap = history_overlap(item, historical_train, original["audio_sha256"] if original else None)
        cpm = original_pace[item["text_id"]]
        for ref in p1_refs:
            source = {
                "dataset": "p1_historical", "id": source_id or item["text_id"],
                "role": ref["role"], "exam_key": item["source_exam_key"], "level": item["level"],
                "question_key": question_key(source_id),
                "original_sha256": original["audio_sha256"] if original else None,
                "source_kind": item["source"], "legacy_source_audio": item["source_audio"],
                "source_duration_s": item["source_duration_s"], "text_review_status": item["review_status"],
            }
            row = case(
                f"{item['text_id']}-{ref['voice_id']}", item["text"], "benchmark", ref, source,
                cpm if cpm is not None else corpus_median, audio_path,
            )
            row.update(
                text_id=item["text_id"], voice_id=ref["voice_id"], level=item["level"],
                category=item["category"], pinyin_hint=item["pinyin_hint"],
                pace_basis="recorded_speech_span" if cpm is not None else "benchmark_corpus_median",
                historical_train_overlap=overlap,
                p1_historical_overlap=any(overlap.values()),
            )
            cases.append(row)
    return cases


def domain_references(native_dir, native, audit, historical_train):
    references = {}
    for role, id_ in EDITED_REFERENCE_IDS.items():
        original = native[id_]
        wav = native_dir / "audio" / f"{id_}.wav"
        text = EDITED_REFERENCE_TEXT[role]
        voice = audit[id_]["global_speaker_id"]
        if (
            original["split"] != "train" or ROLE_OF_CLUSTER[original["cluster"]] != role
            or ROLE_OF_VOICE[voice] != role or normalized_text(original["text"]) != normalized_text(text)
            or file_sha256(wav) != original["original_sha256"]
        ):
            raise ValueError(f"The archived reference for role {role} changed: {id_}")
        references[role] = {
            "id": id_, "voice_id": voice, "role": role, "wav": str(wav), "text": text,
            "sha256": original["original_sha256"], "set": "archived_role",
            "historical_train_overlap": history_overlap(
                {"source_sample_id": id_, "text": text}, historical_train, original["original_sha256"]
            ),
        }
    return references


def native_cases(rows, audit, exam_split, references, native_dir):
    cases = {"train": [], "dev": [], "native_test": []}
    for row in rows:
        id_ = row["sample_id"]
        original = audit[id_]
        role = ROLE_OF_CLUSTER[row["cluster"]]
        if (
            row["split"] != exam_split[row["exam_key"]] or row["exam_key"] != original["exam_key"]
            or role != ROLE_OF_VOICE[original["global_speaker_id"]]
            or row["original_sha256"] != original["audio_sha256"]
            or normalized_text(row["text"]) != normalized_text(original["text"])
        ):
            raise ValueError(f"Archived roles, splits, text or checksum disagree for {id_}")
        split = {"train": "train", "validation": "dev", "test": "native_test"}[row["split"]]
        source = source_metadata(original, role, "native_adaptation")
        source.update(native_split=row["split"], cluster=row["cluster"], human_approved=row["human_approved"])
        record = case(
            id_, row["text"], split, references[role], source,
            span_cpm(row["text"], original), native_dir / "audio" / f"{id_}.wav",
        )
        record.update(pace_basis="recorded_speech_span", native_sft_pair=split == "train")
        cases[split].append(record)
    return cases


def audit_candidates(audit, native, exam_split, references, corpus_root):
    for row in audit.values():
        role = ROLE_OF_VOICE.get(row["global_speaker_id"])
        text = row["text"]
        if (
            row["sample_id"] in native or exam_split[row["exam_key"]] != "train" or role is None
            or row["speaker_assignment_status"] not in ("automatic", "user_confirmed")
            or row["text_review_status"] != "automatic_unproofread" or row["checks"]
            or not 6 <= len(normalized_text(text or "")) <= 160
        ):
            continue
        source = source_metadata(row, role, "hsk_audit")
        record = case(
            row["sample_id"], text, "train", references[role], source,
            span_cpm(text, row), audit_waveform(corpus_root, row),
        )
        record.update(pace_basis="recorded_speech_span", native_sft_pair=False)
        yield record


def reference_reservations(references):
    return [{
        "text": ref["text"], "source": {
            "question_key": question_key(ref["id"]), "original_sha256": ref["sha256"],
        },
    } for ref in references]


def check_original_waveforms(rows, verify_hashes):
    original_paths = {}
    for row in rows:
        if row["original_waveform"]:
            original_paths[Path(row["original_waveform"])] = row["source"]["original_sha256"]
    for path, digest in original_paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"Missing original waveform: {path}")
        if verify_hashes and file_sha256(path) != digest:
            raise ValueError(f"Original waveform checksum mismatch: {path}")


def split_overlap(left, right):
    left_text = {normalized_text(row["text"]) for row in left}
    right_text = {normalized_text(row["text"]) for row in right}
    overlap = {"normalized_text": len(left_text & right_text)}
    for key in ("question_key", "original_sha256"):
        left_values = {row["source"].get(key) for row in left} - {None}
        right_values = {row["source"].get(key) for row in right} - {None}
        overlap[key] = len(left_values & right_values)
    return overlap


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def prepare(project_root, output, train_size=1000, dev_size=30, seed=20261113,
            benchmark_root=None, handoff_root=None, corpus_root=None, verify_audio=False):
    """Write one immutable snapshot with source hashes and measured split coverage."""
    if not 1000 <= train_size <= 3000 or not 20 <= dev_size <= 30:
        raise ValueError("Expected 1000–3000 training prompts and 20–30 development prompts")
    project_root = project_root.resolve()
    benchmark_root = (benchmark_root or project_root / "experiments/model-test").resolve()
    handoff_root = (handoff_root or project_root / "wyr~sgrz").resolve()
    corpus_root = (corpus_root or project_root / "data").resolve()
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"Use a new output directory: {output}")

    p1, p1_refs = load_p1(benchmark_root)
    audit_path = handoff_root / "experiments/audit/manifest.jsonl"
    native_dir = audit_path.parent / "experimental_adaptation_native"
    native_path = native_dir / "manifest.jsonl"
    protocol_path = handoff_root / "experiments/research/experimental_adaptation_20261113/protocol.json"
    exam_split = read_json(protocol_path)["split_protocol"]["exam_split"]
    audit = indexed(read_jsonl(audit_path), "HSK audit")
    native = indexed(read_jsonl(native_path), "Native adaptation")
    historical_train = [row for row in native.values() if row["split"] == "train"]
    edited_refs = domain_references(native_dir, native, audit, historical_train)
    for ref in p1_refs:
        ref["historical_train_overlap"] = history_overlap(
            {"source_sample_id": ref["id"], "text": ref["text"]}, historical_train, ref["sha256"]
        )
    refs = [*p1_refs, *edited_refs.values()]
    benchmark = benchmark_cases(p1, p1_refs, audit, historical_train, corpus_root)
    benchmark_clean = [row for row in benchmark if not row["p1_historical_overlap"]]
    hard = hard_cases(edited_refs)
    seen_corpus = {normalized_text(row["text"] or "") for row in audit.values()}
    p1_texts = {normalized_text(row["text"]) for row in benchmark}
    if any(normalized_text(row["text"]) in seen_corpus or normalized_text(row["text"]) in p1_texts for row in hard):
        raise ValueError("An independently authored hard case matches the historical corpus")

    real = native_cases(native.values(), audit, exam_split, edited_refs, native_dir)
    reserved = [*benchmark, *hard, *real["native_test"], *reference_reservations(refs)]
    # Keep all original validation content out of training, including rows omitted from dev.
    dev = select_unique(real["dev"], dev_size, [*reserved, *real["train"]], seed)
    train = select_unique(
        [*real["train"], *audit_candidates(audit, native, exam_split, edited_refs, corpus_root)],
        train_size, [*reserved, *real["dev"]], seed,
    )
    if len(train) != train_size or len(dev) != dev_size:
        raise ValueError(f"After exclusions found {len(train)} training and {len(dev)} development prompts")
    for label, rows in (("train", train), ("dev", dev)):
        if {row["role"] for row in rows} != set(EDITED_REFERENCE_IDS):
            raise ValueError(f"Missing historical roles in the {label} split")
    disjointness = {
        "train_dev": split_overlap(train, dev),
        "train_benchmark": split_overlap(train, benchmark),
        "train_hard": split_overlap(train, hard),
        "dev_benchmark": split_overlap(dev, benchmark),
        "dev_hard": split_overlap(dev, hard),
        "benchmark_hard": split_overlap(benchmark, hard),
    }
    if any(count for checks in disjointness.values() for count in checks.values()):
        raise ValueError(f"Shared text, source questions or original waveforms: {disjointness}")
    check_original_waveforms([*train, *dev, *benchmark], verify_audio)
    sft_pairs = [row for row in train if row["native_sft_pair"]]
    manifests = {
        "train": train, "sft_train": sft_pairs, "dev": dev, "benchmark": benchmark,
        "benchmark_clean": benchmark_clean, "hard": hard, "eval": [*benchmark, *hard],
    }
    sources = {
        "p1_run_texts": benchmark_root / "texts/all.jsonl", "p1_csv": benchmark_root / "texts/p1.csv",
        "p1_refs": benchmark_root / "refs/refs.json", "native_manifest": native_path,
        "hsk_audit_manifest": audit_path, "native_split_protocol": protocol_path, "hard_bank": HARD_BANK,
    }
    receipt = {
        "schema_version": 1, "seed": seed, "normalized_text": "NFKC, casefold, alphanumeric",
        "near_text_minimum_chars": 12, "near_text_bigram_jaccard": 0.85,
        "sources": {name: {"path": str(path), "sha256": file_sha256(path)} for name, path in sources.items()},
        "original_waveform_hashes_verified": verify_audio,
        "archived_native_split_counts": dict(Counter(row["split"] for row in native.values())),
        "new_split_intersections": disjointness,
        "historical_p1_overlap_by_text_id": {
            key: sum(bool(row["historical_train_overlap"][key]) for row in benchmark[::len(P1_VOICES)])
            for key in benchmark[0]["historical_train_overlap"]
        },
        "historical_p1_reference_overlap": {
            ref["voice_id"]: ref["historical_train_overlap"] for ref in p1_refs
        },
        "exam_partitions": exam_split,
        "manifests": {},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".exam-rl-", dir=output.parent) as temporary:
        stage = Path(temporary) / "dataset"
        stage.mkdir()
        for name, rows in manifests.items():
            path = stage / f"{name}.jsonl"
            with path.open("w", encoding="utf-8", newline="\n") as stream:
                for row in rows:
                    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            receipt["manifests"][name] = {
                "sha256": file_sha256(path), "rows": len(rows),
                "normalized_texts": len({normalized_text(row["text"]) for row in rows}),
                "roles": dict(Counter(row["role"] for row in rows)),
                "sources": dict(Counter(row["source"]["dataset"] for row in rows)),
                "pace_basis": dict(Counter(row["pace_basis"] for row in rows)),
            }
        write_json(stage / "references.json", {ref["id"]: ref for ref in refs})
        receipt["references_sha256"] = file_sha256(stage / "references.json")
        write_json(stage / "data_report.json", receipt)
        stage.rename(output)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--benchmark-root", type=Path)
    parser.add_argument("--handoff-root", type=Path)
    parser.add_argument("--corpus-root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-size", type=int, default=1000)
    parser.add_argument("--dev-size", type=int, default=30)
    parser.add_argument("--seed", type=int, default=20261113)
    parser.add_argument("--verify-audio", action="store_true")
    args = parser.parse_args()
    receipt = prepare(
        args.project_root, args.output, args.train_size, args.dev_size, args.seed,
        args.benchmark_root, args.handoff_root, args.corpus_root, args.verify_audio,
    )
    print(json.dumps({"output": str(args.output), "manifests": receipt["manifests"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
