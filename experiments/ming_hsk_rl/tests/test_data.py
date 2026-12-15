import json
from pathlib import Path

from exam_rl.data import (
    EDITED_REFERENCE_IDS,
    P1_VOICES,
    hard_cases,
    history_overlap,
    load_p1,
    normalized_text,
    select_unique,
)


ROOT = Path(__file__).resolve().parents[3]


def test_p1_loads_original_order_text_and_unmodified_voices():
    sources, references = load_p1(ROOT)
    assert len(sources) == 60
    assert len({source["text"] for source in sources}) == 60
    assert len({normalized_text(source["text"]) for source in sources}) == 59
    assert sources[0]["text_id"] == "P1-HSK1-01"
    assert sources[-1]["text_id"] == "P1-PR-12"
    assert sources[1]["text"] == "王先生,十月八号去中国。"
    assert [ref["voice_id"] for ref in references] == list(P1_VOICES)
    assert references[0]["id"] == "HSK5-1_Q17_U03"
    assert references[1]["id"] == "HSK3-1_Q40_U09"
    assert references[2]["id"] == "HSK4-2_Q44_U01"


def test_historical_overlap_distinguishes_text_audio_and_question():
    source = {"text": "我也去。", "source_sample_id": "HSK2-3_Q03_U04"}
    old_train = [
        {"sample_id": "HSK2-3_Q03_U02", "text": "我也去！", "original_sha256": "same"},
        {"sample_id": "HSK2-3_Q02_U01", "text": "我也去。", "original_sha256": "other"},
        {"sample_id": "HSK2-3_Q03_U03", "text": "明天见。", "original_sha256": "different"},
    ]
    overlap = history_overlap(source, old_train, "same")
    assert overlap["exact_text_sample_ids"] == ["HSK2-3_Q02_U01"]
    assert overlap["normalized_text_sample_ids"] == ["HSK2-3_Q02_U01", "HSK2-3_Q03_U02"]
    assert overlap["same_question_sample_ids"] == ["HSK2-3_Q03_U02", "HSK2-3_Q03_U03"]
    assert overlap["same_waveform_sample_ids"] == ["HSK2-3_Q03_U02"]
    assert overlap["same_source_sample_ids"] == []


def test_hard_cases_include_semantic_pause_indices_and_critical_readings():
    references = {
        role: {"id": id_, "wav": f"/tmp/{role}.wav", "text": "参考文本。"}
        for role, id_ in EDITED_REFERENCE_IDS.items()
    }
    rows = hard_cases(references)
    assert len(rows) == 36
    assert len({normalized_text(row["text"]) for row in rows}) == 36
    assert {row["role"] for row in rows} == {"A", "B", "C"}
    assert all(row["split"] == "hard" and row["original_waveform"] is None for row in rows)
    assert all(row["target_cpm"] > 0 and row["pause_targets"] for row in rows)
    assert {"dates", "names", "polyphones", "truncation", "repetition", "exam_pace"} <= {
        tag for row in rows for tag in row["tags"]
    }
    row = rows[0]
    assert row["pause_targets"][0]["after_char"] == len(normalized_text("请核对报名日期，"))
    assert all(
        span["text"] in row["text"]
        for row in rows for span in row["critical_spans"]
    )


def test_selection_excludes_repeat_transcripts_near_holdout_and_shared_question():
    def row(id_, text, role="A"):
        return {
            "id": id_,
            "text": text,
            "role": role,
            "source": {"question_key": id_.rsplit("_", 1)[0]},
        }

    candidates = [
        row("HSK2-1_Q01_U02", "另外一句。"),
        row("HSK2-1_Q02_U01", "请明天下午三点准时到图书馆！"),
        row("HSK2-1_Q03_U01", "第一节车厢的出口在左边。"),
        row("HSK2-1_Q04_U01", "第一节车厢的出口在左边！", "B"),
        row("HSK2-1_Q05_U01", "先领取卡，再排队。", "B"),
    ]
    heldout = [row("HSK2-1_Q01_U01", "请明天下午三点准时到图书馆门口。")]
    selected = select_unique(candidates, 3, heldout, seed=17)
    ids = {row["id"] for row in selected}
    assert "HSK2-1_Q01_U02" not in ids
    assert "HSK2-1_Q02_U01" not in ids
    assert "HSK2-1_Q05_U01" in ids
    assert len(ids & {"HSK2-1_Q03_U01", "HSK2-1_Q04_U01"}) == 1
    assert json.dumps(selected) == json.dumps(select_unique(candidates[::-1], 3, heldout, seed=17))
