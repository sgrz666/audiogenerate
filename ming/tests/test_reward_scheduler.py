"""Unit tests for static, JoyAI paper, and HSK curriculum reward schedulers."""

from __future__ import annotations

from sft.rl.reward_scheduler import RewardScheduler


def test_static_scheduler():
    sched = RewardScheduler("static", {"cer": 0.7, "speaker": 0.3, "prosody": 0.0})
    d1 = sched.get_weights(1)
    d2 = sched.get_weights(500)
    assert d1.weights == {"cer": 0.7, "speaker": 0.3}
    assert d2.weights == d1.weights


def test_joyai_paper_5to1_then_1to5():
    sched = RewardScheduler("joyai_paper", joyai_switch_step=10, joyai_normalize=True)
    early = sched.get_weights(5)
    late = sched.get_weights(11)
    assert early.stage == "joyai_early_5to1"
    assert abs(early.weights["cer"] / early.weights["speaker"] - 5.0) < 1e-9
    assert late.stage == "joyai_late_1to5"
    assert abs(late.weights["speaker"] / late.weights["cer"] - 5.0) < 1e-9


def test_hsk_curriculum_three_stages():
    sched = RewardScheduler("hsk_curriculum", {"cer": 0.5, "speaker": 0.3, "naturalness": 0.2}, total_steps=9)
    s1 = sched.get_weights(1)
    s2 = sched.get_weights(5)
    s3 = sched.get_weights(8)
    assert s1.stage == "hsk_stage1_content" and s1.weights["cer"] > s1.weights["speaker"]
    assert s2.stage == "hsk_stage2_speaker_naturalness" and s2.weights["speaker"] > s2.weights["cer"]
    assert s3.stage == "hsk_stage3_exam_specialization"
    assert s3.weights["speaking_rate"] > 0 and s3.weights["prosody"] > 0
