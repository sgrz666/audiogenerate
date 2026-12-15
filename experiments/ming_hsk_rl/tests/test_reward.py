import json
from itertools import product

import numpy as np
import pytest

from exam_rl.reward import (
    Edit,
    Rewards,
    TimeSpan,
    build_patch_credit,
    critical_text_measurements,
    ctc_align,
    minimum_edits,
    normalize_content,
    pause_measurements,
    silence_regions,
)
from rewards import character_errors


def test_minimum_edits_localize_failures_and_preserve_existing_cer_tie_break():
    edits = minimum_edits("现在开始吧", "目前开始啊啊吧")
    assert edits[0] == Edit("substitute", 0, 0)
    assert [edit.hypothesis_index for edit in edits if edit.operation == "insert"] == [4, 5]
    assert minimum_edits("认真复习", "认习")[1:3] == [
        Edit("delete", 1, None), Edit("delete", 2, None),
    ]
    texts = ["".join(chars) for size in range(3) for chars in product("甲乙", repeat=size)]
    for reference, hypothesis in product(texts, repeat=2):
        edit_counts = tuple(
            sum(e.operation == operation for e in minimum_edits(reference, hypothesis))
            for operation in ("substitute", "delete", "insert")
        )
        assert edit_counts == character_errors(reference, hypothesis)


def test_ctc_forced_alignment_places_repeated_tokens_on_opposite_sides_of_blank():
    logits = np.array([
        [8., 0., 0.],
        [0., 8., 0.],
        [8., 0., 0.],
        [0., 8., 0.],
        [0., 0., 8.],
    ])
    aligned = ctc_align(logits, [1, 1, 2], blank_id=0)
    assert [(start, end) for start, end, _ in aligned] == [(1, 2), (3, 4), (4, 5)]
    assert all(confidence > .99 for _, _, confidence in aligned)
    assert ctc_align(logits[:2], [1, 1], blank_id=0) == []


def test_omission_marks_the_boundary_and_preserves_unknown_audio_tail():
    edits = minimum_edits("请认真听", "请听")
    credit = build_patch_credit(
        edits, [TimeSpan(.1, .3), TimeSpan(.7, .9)], duration_s=1.0, patch_count=10,
    )
    assert credit["patch_labels"] == [-1, 1, 1, 0, 0, 0, 0, 1, 1, -1]
    assert credit["patch_recall"][3:7] == [0.0] * 4
    assert credit["patch_precision"][3:7] == [1.0] * 4
    assert credit["patch_confidence"][0] == credit["patch_confidence"][-1] == 0.0


def test_substitution_and_repetition_reduce_only_measured_patch_precision():
    edits = minimum_edits("请听题", "请请看题")
    timings = [TimeSpan(.1, .2), TimeSpan(.25, .35), TimeSpan(.4, .5), TimeSpan(.7, .8)]
    credit = build_patch_credit(edits, timings, duration_s=1.0, patch_count=10)
    assert credit["patch_labels"][1] == 0
    assert credit["patch_labels"][4] == 0
    assert credit["patch_precision"][1] == credit["patch_precision"][4] == 0.0
    assert credit["patch_recall"][1] == credit["patch_recall"][4] == 1.0
    assert credit["patch_labels"][-1] == -1


def test_failed_alignment_does_not_assign_good_credit_but_confirms_silence():
    edits = minimum_edits("点头", "点头")
    credit = build_patch_credit(
        edits, [None, TimeSpan(.6, .8, confidence=.1)], duration_s=1.0,
        patch_count=10, anomalous_silence=[(.2, .5)],
    )
    assert credit["patch_labels"] == [-1, -1, 0, 0, 0, -1, -1, -1, -1, -1]
    assert credit["patch_coverage"] == pytest.approx(.3)


def test_a_silence_at_the_wrong_character_boundary_lowers_pause_reward():
    edits = minimum_edits("甲乙，丙丁".replace("，", ""), "甲乙丙丁")
    targets = [{"after_char": 2, "min_s": .2, "max_s": .4}]
    timings = [TimeSpan(.1, .2), TimeSpan(.45, .55), TimeSpan(.8, .9), TimeSpan(1.2, 1.3)]
    on_target = pause_measurements(targets, edits, timings, [(.55, .8)])
    off_target = pause_measurements(targets, edits, timings, [(.2, .45)])
    assert on_target["pause"] == pytest.approx(1.0)
    assert on_target["pause_observations"][0]["duration_s"] == pytest.approx(.25)
    assert off_target["pause"] < .5
    assert off_target["pause_observations"][0]["duration_s"] == 0.0


def test_silence_regions_measure_leading_internal_and_trailing_separately():
    assert silence_regions([(.4, .8), (1.1, 1.5)], 2.1) == (
        .4, [(.8, 1.1)], pytest.approx(.6),
    )


def test_normalizes_full_width_characters_for_cer_and_pause_offsets():
    assert normalize_content("Ａ８，甲！") == "a8甲"


def test_critical_spans_track_each_occurrence_in_edit_alignment():
    reference, hypothesis = "请记好二八号重复二八号", "请记好二八号重复二六号"
    observations = critical_text_measurements(
        [{"text": "二八号", "count": 2}], reference, hypothesis,
        minimum_edits(reference, hypothesis),
    )
    assert observations[0]["expected_count"] == 2
    assert observations[0]["matched_count"] == observations[0]["recognized_count"] == 1
    assert observations[0]["ok"] is False


def test_silence_hard_fails_with_finite_zero_rewards_and_unmeasured_patches(tmp_path):
    rewards = Rewards(tmp_path, {"A": tmp_path / "reference.wav"})
    result = rewards.score(
        np.zeros(16000, dtype=np.float32), 16000, {"text": "你好", "role": "A", "target_cpm": 180},
        stopped=False, patch_count=5,
    )
    assert result["severe"]
    assert {"all_silence", "generation_cap"} <= set(result["severe_flags"])
    assert result["reward"] == -1.0
    assert result["cer"] == 1.0
    assert result["duration_s"] == 1.0
    assert result["sim_cosine"] == 0.0
    assert result["sim_available"] is False
    assert result["patch_labels"] == [-1] * 5
    assert all(result[key] == 0.0 for key in ("content", "sim", "speed", "pause", "naturalness"))
    json.dumps(result, allow_nan=False)


def test_uses_spoken_text_and_preserves_pacing_provenance(tmp_path):
    rewards = Rewards(tmp_path, {"A": tmp_path / "reference.wav"})
    result = rewards.score(
        np.zeros(16000, dtype=np.float32), 16000,
        {"text": "第10题", "spoken_text": "第十题", "role": "A", "target_cpm": 180,
         "pace_basis": "benchmark_corpus_median", "critical_spans": [{"text": "十"}]},
        stopped=True, patch_count=5,
    )
    assert result["characters"] == 3
    assert result["pace_basis"] == "benchmark_corpus_median"
    assert "critical_content_error" in result["severe_flags"]
