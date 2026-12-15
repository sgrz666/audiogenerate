"""Unit tests for Stage-2 modular multi-dimensional local reward engine."""

from __future__ import annotations

from dataclasses import asdict
import numpy as np
import pytest
import torch

from sft.rl.local_rewards import (
    ContentLocalRewardExtractor,
    LocalRewardResult,
    MultiLocalRewardEngine,
    NaturalnessLocalRewardExtractor,
    NullPhonemeVerifier,
    PauseLocalRewardExtractor,
    SpeakerLocalRewardExtractor,
    SpeakingRateLocalRewardExtractor,
)
from sft.rl.rewards import SAMPLE_RATE, TimeSpan, minimum_edits


def test_local_reward_result_contract_and_patch_packing():
    res = LocalRewardResult(
        dimension="pause",
        quality=torch.tensor([0.9, 0.2, 0.8, 0.9, 0.5]),
        valid_mask=torch.tensor([True, True, False, True, True]),
        confidence=torch.tensor([0.8, 0.9, 0.7, 0.0, 0.6]),  # idx 2 invalid, idx 3 zero-conf -> becomes invalid
    )
    assert res.valid_mask.tolist() == [True, True, False, False, True]
    assert res.quality[2].item() == 0.0 and res.quality[3].item() == 0.0
    assert res.confidence[2].item() == 0.0 and res.confidence[3].item() == 0.0

    packed = res.to_patches(patch_size=2)
    assert packed.quality.shape == (3, 2)
    # Padded frame [2, 1] must be invalid with 0 quality & 0 confidence
    assert packed.valid_mask[2, 1].item() is False
    assert packed.quality[2, 1].item() == 0.0
    assert packed.confidence[2, 1].item() == 0.0


def test_content_local_extractor_calibrated_confidence_and_null_phoneme():
    ref = "我坐出租车去学校"
    hyp = "我坐出车去学校"  # '租' deleted
    edits = minimum_edits(ref, hyp)
    timings = [asdict(TimeSpan(i * 0.2, (i + 1) * 0.2, 0.92 if i != 3 else 0.55)) for i in range(len(hyp))]
    sc = {
        "duration_s": 2.0,
        "edits": [asdict(e) for e in edits],
        "character_timestamps": timings,
        "anomalous_silence": [],
        "transcript": hyp,
    }
    ext = ContentLocalRewardExtractor()
    assert isinstance(ext.phoneme_verifier, NullPhonemeVerifier)
    assert ext.phoneme_verifier.available is False

    out = ext.extract(sc, valid_frames=25, use_asr=True, text=ref)
    assert out.quality.shape == (25,)
    assert out.diagnostics["phoneme_verifier_available"] is False
    # Tail frames beyond 1.4s (> frame 18) must remain unknown
    assert not out.valid_mask[20:].any()
    # Deletion boundary around 0.6s (frame ~7) must be flagged quality == 0
    assert (out.valid_mask[6:9] & (out.quality[6:9] == 0.0)).any()


def test_pause_local_extractor_missing_too_long_unexpected_without_inventing_latents():
    # Duration 3.2s, 40 frames (80ms/frame)
    sc = {
        "duration_s": 3.2,
        "speech_regions_s": [(0.0, 1.0), (1.8, 3.0)],
        "character_timestamps": [
            {"start_s": 0.1, "end_s": 0.3, "confidence": 0.9},
            {"start_s": 0.3, "end_s": 0.5, "confidence": 0.9},
            {"start_s": 1.8, "end_s": 2.0, "confidence": 0.9},
            {"start_s": 2.0, "end_s": 2.2, "confidence": 0.9},
        ],
        "pause_observations": [
            # Missing pause at boundary 0.3s -> marks real adjacent frames around 0.3s (frames 2..5)
            {"after_char": 1, "min_s": 0.20, "max_s": 0.60, "duration_s": 0.0, "gap_s": None, "boundary_s": 0.30, "confidence": 0.9, "status": "missing", "score": 0.26},
            # Too-long pause at [1.0, 1.8] (0.8s > max 0.5s) -> marks actual silence frames [12..23)
            {"after_char": 2, "min_s": 0.12, "max_s": 0.50, "duration_s": 0.80, "gap_s": (1.0, 1.8), "boundary_s": 1.4, "confidence": 0.9, "status": "too_long", "score": 0.14},
        ],
        "unexpected_pause_intervals_s": [(2.4, 2.85)],
        "leading_silence_s": 0.0,
        "trailing_silence_s": 0.2,
        "severe_flags": [],
    }
    ext = PauseLocalRewardExtractor()
    out = ext.extract(sc, valid_frames=40)
    assert out.quality.shape == (40,)  # Exact real frame count, NEVER invents extra frames!
    ev_types = {e.event_type for e in out.events}
    assert {"missing_pause", "pause_too_long", "unexpected_pause"}.issubset(ev_types)
    # Over-long silence interior frames (around 1.4s -> frame 17) must have low quality < 0.35
    assert out.valid_mask[17].item() is True
    assert out.quality[17].item() < 0.35
    # Unexpected silence interior frames (around 2.6s -> frame 32) must have low quality < 0.35
    assert out.valid_mask[32].item() is True
    assert out.quality[32].item() < 0.35


def test_speaking_rate_local_extractor_excludes_error_regions_and_uses_multisyllable_windows():
    # 12 chars: chars 0..5 normal (~200 CPM, 0.30s/char), char 6 substituted (error!), chars 7..11 rushed (~480 CPM, 0.125s/char)
    ref = "今天天气很好我们去公园玩"
    hyp = "今天天气很好错我们去公园"
    edits = minimum_edits(ref, hyp)
    timings = (
        [asdict(TimeSpan(i * 0.30, (i + 1) * 0.30, 0.90)) for i in range(6)]
        + [asdict(TimeSpan(1.80, 2.00, 0.90))]  # substituted/inserted error region
        + [asdict(TimeSpan(2.00 + i * 0.125, 2.00 + (i + 1) * 0.125, 0.90)) for i in range(5)]
    )
    sc = {
        "duration_s": 3.0,
        "edits": [asdict(e) for e in edits],
        "character_timestamps": timings,
        "normalized_transcript": hyp,
        "target_cpm": 200.0,
        "target_cpm_band": [170.0, 230.0],
    }
    ext = SpeakingRateLocalRewardExtractor(window_chars=4, hop_chars=2, min_window_chars=3)
    out = ext.extract(sc, valid_frames=38)
    assert out.diagnostics["excluded_error_chars"] >= 1
    assert out.diagnostics["valid_windows"] >= 2
    # Normal region (frames 2..18) should have higher quality than rushed region (frames 26..33)
    norm_q = out.quality[2:18][out.valid_mask[2:18]].mean().item()
    fast_q = out.quality[26:33][out.valid_mask[26:33]].mean().item()
    assert norm_q > fast_q + 0.25


def test_speaker_local_extractor_sliding_window_and_short_unknown():
    # Synthetic 4.8s waveform; fake embed_fn simulates speaker drift in the second half (t > 2.0s)
    dur = 4.8
    wav = np.sin(2 * np.pi * 200 * np.arange(int(dur * SAMPLE_RATE)) / SAMPLE_RATE).astype(np.float32) * 0.2
    call_idx = {"n": 0}

    def fake_sim(seg, _ref):
        i = call_idx["n"]
        call_idx["n"] += 1
        # Earlier windows high sim (0.88), later windows drift down (0.62)
        return 0.88 if i < 2 else 0.62

    ext = SpeakerLocalRewardExtractor(window_s=2.4, hop_s=0.5, min_active_s=1.2, embed_fn=fake_sim)
    sc = {"duration_s": dur, "speech_regions_s": [(0.0, 4.6)]}
    out = ext.extract(wav, "ref.wav", sc, valid_frames=60)
    assert out.diagnostics["valid_windows"] >= 4
    assert out.valid_mask[:50].any()
    assert out.quality[5].item() > out.quality[50].item() + 0.15
    assert any(e.event_type == "speaker_drift" for e in out.events)

    # Short utterance (< window_s) must stay completely unknown (valid_mask=False)
    short = ext.extract(wav[:SAMPLE_RATE], "ref.wav", {"duration_s": 1.0, "speech_regions_s": [(0.0, 0.9)]}, valid_frames=12)
    assert not short.valid_mask.any()


def test_naturalness_local_extractor_never_broadcasts_mos():
    sc = {
        "duration_s": 2.4,
        "mos": 4.2,
        "speech_regions_s": [(0.0, 2.4)],
        "acoustic_defects": [
            {"type": "clipping", "start_s": 0.8, "end_s": 1.1, "severity": 0.9, "confidence": 0.95},
        ],
    }
    ext = NaturalnessLocalRewardExtractor()
    out = ext.extract(sc, valid_frames=30)
    assert out.diagnostics["uses_broadcast_mos"] is False
    # Clean region quality = 1.0, clipping region [10..14) quality <= 0.25
    assert out.quality[2].item() == pytest.approx(1.0)
    assert out.quality[11].item() < 0.25


def test_multilocal_engine_batch_packs_all_five_dimensions():
    class FakeRollout:
        waveform = np.sin(2 * np.pi * 200 * np.arange(int(3.2 * SAMPLE_RATE)) / SAMPLE_RATE).astype(np.float32) * 0.2
        sample_rate = SAMPLE_RATE
        prompt_wav = "ref.wav"
        text = "今天天气很好，我们去公园散步。"
        stopped = True

    ref = "今天天气很好我们去公园散步"
    edits = [asdict(e) for e in minimum_edits(ref, ref)]
    timings = [asdict(TimeSpan(i * 0.22, (i + 1) * 0.22, 0.9)) for i in range(len(ref))]
    sc = {
        "duration_s": 3.2,
        "speech_span_s": 2.8,
        "speech_regions_s": [(0.0, 2.9)],
        "edits": edits,
        "character_timestamps": timings,
        "normalized_transcript": ref,
        "anomalous_silence": [],
        "pause_observations": [],
        "unexpected_pause_intervals_s": [],
        "acoustic_defects": [],
        "target_cpm": 225.0,
    }
    engine = MultiLocalRewardEngine()
    engine.speaker.embed_fn = lambda _seg, _ref: 0.85
    bundle = engine.extract_batch([FakeRollout(), FakeRollout()], [sc, sc], [40, 35], patch_size=1)
    assert bundle.counts == [40, 35]
    assert set(bundle.per_dim.keys()) == {"content", "speaker", "pause", "naturalness", "speaking_rate"}
    for res in bundle.per_dim.values():
        assert res.quality.shape == (75, 1)
