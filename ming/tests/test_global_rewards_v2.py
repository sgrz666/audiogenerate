"""Unit tests for V2 global quality-first rewards, ContentGuard, robust normalization & scheduler."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from sft.rl.advantages import calibrate_std_floors, compute_group_advantages
from sft.rl.reward_scheduler import QUALITY_FIRST_DEFAULT_WEIGHTS, RewardScheduler
from sft.rl.rewards import (
    ContentGuardConfig,
    SAMPLE_RATE,
    TimeSpan,
    calibrate_content_guard_thresholds,
    calibrate_speaker_similarity,
    detect_acoustic_defects,
    evaluate_content_guard,
    minimum_edits,
    pause_measurements,
    resolve_target_cpm_band,
    speaking_rate_measurements,
    _pause_targets,
)


def _sine_speech(duration_s: float, f0_start: float = 180.0, f0_end: float = 180.0, amp: float = 0.25) -> np.ndarray:
    n = int(round(duration_s * SAMPLE_RATE))
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    f = np.linspace(f0_start, f0_end, n)
    phase = 2.0 * np.pi * np.cumsum(f) / SAMPLE_RATE
    return (amp * np.sin(phase)).astype(np.float32)


def test_speaker_calibration_short_and_normal_clips():
    ok = calibrate_speaker_similarity(0.84, active_speech_s=2.5, ref_rms_db=-20.0)
    assert ok["speaker_valid"] is True
    assert ok["speaker_reliability"] == pytest.approx(1.0)
    assert ok["speaker_calibrated"] == pytest.approx(0.84)

    short = calibrate_speaker_similarity(0.90, active_speech_s=0.20, ref_rms_db=-20.0)
    assert short["speaker_valid"] is False
    assert short["speaker_reliability"] == 0.0

    missing = calibrate_speaker_similarity(None, active_speech_s=2.0)
    assert missing["speaker_valid"] is False


def test_pause_measurements_five_dimensions():
    text = "今天天气很好，我们去公园散步。"
    ref = "今天天气很好我们去公园散步"
    edits = minimum_edits(ref, ref)
    # 12 chars: 0..5 at 0.0..1.2s, gap [1.2, 1.45] (0.25s good comma pause), 6..11 at 1.45..2.65s
    timings = [TimeSpan(i * 0.2, (i + 1) * 0.2, 0.9) for i in range(6)] + [
        TimeSpan(1.45 + i * 0.2, 1.45 + (i + 1) * 0.2, 0.9) for i in range(6)
    ]
    targets = _pause_targets(text, [], len(ref), exam_type="dialogue")
    res = pause_measurements(targets, edits, timings, gaps=[(1.2, 1.45)], leading_s=0.05, trailing_s=0.10)
    assert res["prosody_valid"] is True
    assert res["expected_pause_hit_rate"] == pytest.approx(1.0)
    assert res["pause_duration_score"] > 0.95
    assert res["boundary_truncation_score"] == pytest.approx(1.0)
    assert res["prosody_v2"] > 0.95

    # Unexpected internal silence + tail truncation should lower prosody_v2
    bad = pause_measurements(
        targets, edits, timings, gaps=[(0.4, 0.95)], truncated_tail=True, trailing_s=1.6
    )
    assert bad["prosody_v2"] < res["prosody_v2"] - 0.25
    assert bad["boundary_truncation_score"] < 0.7


def test_acoustic_defect_detector_flags_clipping_and_volume_jump_but_allows_mandarin_tone():
    # Natural Mandarin Tone-4 falling glide (280Hz -> 165Hz, ~9.2 semitones over 0.25s) must NOT trigger pitch_glitch!
    tone4 = _sine_speech(1.0, f0_start=260.0, f0_end=175.0, amp=0.20)
    clean = detect_acoustic_defects(tone4, speech=[(0.0, 1.0)], edits=[], timings=[], anomalous_silence=[])
    assert clean["counts_by_type"].get("pitch_glitch", 0) == 0
    assert clean["counts_by_type"].get("clipping", 0) == 0
    assert clean["defect_free_score"] > 0.95

    # Inject hard clipping in [0.3, 0.4] and sudden +18dB volume jump at 0.7s
    bad = tone4.copy()
    bad[int(0.30 * SAMPLE_RATE):int(0.40 * SAMPLE_RATE)] = 0.995
    bad[int(0.65 * SAMPLE_RATE):int(0.95 * SAMPLE_RATE)] *= 6.0
    bad = np.clip(bad, -1.0, 1.0)
    res = detect_acoustic_defects(bad, speech=[(0.0, 1.0)], edits=[], timings=[], anomalous_silence=[])
    assert res["counts_by_type"].get("clipping", 0) >= 1
    assert res["defect_free_score"] < clean["defect_free_score"]


def test_speaking_rate_uses_hsk_bands_and_penalizes_rush_or_elongation():
    band = resolve_target_cpm_band(hsk_level="hsk2")
    assert band[0] < band[1] < band[2] and band[1] == 185.0

    ref = "我们今天去学校上课学习汉语"
    edits = minimum_edits(ref, ref)
    # Normal pace ~200 CPM (0.3s per char)
    t_norm = [TimeSpan(i * 0.30, (i + 1) * 0.30, 0.9) for i in range(len(ref))]
    r_norm = speaking_rate_measurements(edits, t_norm, [(0.0, len(ref) * 0.30)], hyp_len=len(ref), cpm_band=(170.0, 200.0, 230.0))
    # Rushed pace ~500 CPM (0.12s per char)
    t_fast = [TimeSpan(i * 0.12, (i + 1) * 0.12, 0.9) for i in range(len(ref))]
    r_fast = speaking_rate_measurements(edits, t_fast, [(0.0, len(ref) * 0.12)], hyp_len=len(ref), cpm_band=(170.0, 200.0, 230.0))
    assert r_norm["speaking_rate_valid"] is True
    assert r_norm["speaking_rate_v2"] > 0.90
    assert r_fast["rush_window_count"] > 0
    assert r_fast["speaking_rate_v2"] < r_norm["speaking_rate_v2"] - 0.30


def test_content_guard_bounded_independent_penalty_and_calibration():
    cfg = ContentGuardConfig(enabled=True, max_total_penalty=1.5, severe_advantage_cap=0.0)
    clean_sc = {"cer": 0.0, "severe_flags": [], "stopped": True, "number_accuracy": 1.0}
    bad_sc = {"cer": 0.45, "severe_flags": ["omission", "repetition", "truncated_tail"], "stopped": False, "number_accuracy": 0.0}
    g_clean = evaluate_content_guard(clean_sc, cfg)
    g_bad = evaluate_content_guard(bad_sc, cfg)
    assert g_clean.penalty == 0.0 and not g_clean.is_severe
    assert -1.5 <= g_bad.penalty < -1.0 and g_bad.is_severe
    assert "abnormal_stop" in g_bad.triggered and "number_error" in g_bad.triggered

    cal = calibrate_content_guard_thresholds([{"cer": 0.0}, {"cer": 0.0}, {"cer": 0.10}, {"cer": 0.22}, {"cer": 0.30}])
    assert 0.15 <= cal["severe_cer_threshold"] <= 0.40


def test_robust_quality_normalization_valid_mask_std_floor_and_content_guard_cap():
    # Candidate 0 has high speaker/MOS but severe content error; Candidate 2 has missing MOS (must NOT be treated as 0!).
    comps = {
        "cer": [0.50, 1.00, 1.00, 1.00],
        "speaker": [0.95, 0.80, 0.82, 0.81],
        "naturalness": [0.95, 0.80, None, 0.82],
        "prosody": [0.90, 0.90, 0.90, 0.90],  # Zero variance -> strictly zero advantage!
    }
    vmasks = {
        "cer": [True, True, True, True],
        "speaker": [True, True, True, True],
        "naturalness": [True, True, False, True],
        "prosody": [True, True, True, True],
    }
    weights = {"cer": 0.05, "speaker": 0.45, "naturalness": 0.30, "prosody": 0.20}
    res = compute_group_advantages(
        comps, weights, group_size=4, std_mode="robust_quality", valid_masks=vmasks,
        content_guard_penalties=[-1.2, 0.0, 0.0, 0.0],
        content_guard_severe=[True, False, False, False],
        severe_advantage_cap=0.0, adv_clip_max=3.0,
    )
    # Zero-variance prosody outputs strictly zero norm
    assert all(x == 0.0 for x in res["per_reward_norm"]["prosody"][0])
    # Missing naturalness entry (idx 2) receives 0.0 normalized value (NOT a fabricated huge negative score)
    assert res["per_reward_norm"]["naturalness"][0][2] == 0.0
    assert res["per_reward_valid_ratio"]["naturalness"] == pytest.approx(0.75)
    # Candidate 0 with severe content error CANNOT obtain positive composite advantage despite best speaker & MOS
    assert res["flat_advantages"][0].item() <= 0.0
    # Calibration helper sanity check
    floors = calibrate_std_floors({"speaker": [[0.80, 0.82, 0.85, 0.81]]}, repeat_noise_stds={"speaker": 0.004})
    assert floors["speaker"] >= 0.008


def test_v2_reward_scheduler_quality_first_and_reliability_dynamic():
    qf = RewardScheduler("quality_first")
    d1 = qf.get_weights(1)
    assert d1.weights == QUALITY_FIRST_DEFAULT_WEIGHTS

    rd = RewardScheduler("reliability_dynamic", QUALITY_FIRST_DEFAULT_WEIGHTS, min_weight_ratio=0.25)
    for _ in range(4):
        rd.observe_step(
            {"cer": 1.0, "speaker": 1.0, "prosody": 1.0, "naturalness": 0.2, "speaking_rate": 1.0},
            {"cer": False, "speaker": True, "prosody": True, "naturalness": False, "speaking_rate": True},
        )
    d2 = rd.get_weights(5)
    assert sum(d2.weights.values()) == pytest.approx(1.0)
    # Speaker (valid & has signal) should gain relative share over unreliable naturalness
    assert d2.weights["speaker"] / d2.weights["naturalness"] > (0.35 / 0.20)
