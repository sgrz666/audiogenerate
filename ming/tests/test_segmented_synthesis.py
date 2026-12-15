"""Tests for sentence-segmented Ming synthesis and HSK pause stitching."""

from __future__ import annotations

import importlib
import sys
import types
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from frontend.audio_processing import (
    HSK_PAUSE_SECONDS,
    concat_chunks_with_pauses,
    pause_seconds_for_fragment,
    trim_edge_silence,
)
from frontend.text_processing import split_text


def _make_tone(sr: int, lead_s: float, active_s: float, tail_s: float, amp: float = 0.2, dims: int = 1) -> torch.Tensor:
    lead = torch.zeros(int(round(sr * lead_s)))
    t = torch.arange(int(round(sr * active_s)), dtype=torch.float32) / sr
    active = amp * torch.sin(2.0 * torch.pi * 220.0 * t)
    tail = torch.zeros(int(round(sr * tail_s)))
    wav = torch.cat([lead, active, tail], dim=-1)
    return wav.unsqueeze(0) if dims == 2 else wav


def test_hsk_pause_targets_within_reward_bands():
    assert pause_seconds_for_fragment("甲、") == pytest.approx(0.18)
    assert pause_seconds_for_fragment("听说菜挺好的，") == pytest.approx(0.28)
    assert pause_seconds_for_fragment("说得好。”") == pytest.approx(0.45)
    assert pause_seconds_for_fragment("什么时候？") == pytest.approx(0.45)
    assert pause_seconds_for_fragment("太棒了！") == pytest.approx(0.45)
    assert pause_seconds_for_fragment("等等……") == pytest.approx(0.38)
    assert pause_seconds_for_fragment("你好。", exam_type="dialogue") == pytest.approx(0.495)
    assert HSK_PAUSE_SECONDS["。"] > HSK_PAUSE_SECONDS["，"] > HSK_PAUSE_SECONDS["、"]


def test_trim_edge_silence_preserves_safe_pads_and_handles_silent():
    sr = 16000
    wav = _make_tone(sr, lead_s=0.40, active_s=0.50, tail_s=0.60, dims=2)
    trimmed, head_pad, tail_pad = trim_edge_silence(
        wav, sr, head_pad_seconds=0.03, tail_pad_seconds=0.04, trim_head=True, trim_tail=True
    )
    assert trimmed.shape[0] == 1
    assert head_pad == pytest.approx(int(0.03 * sr), abs=1)
    assert tail_pad == pytest.approx(int(0.04 * sr), abs=1)
    # 0.03 + 0.50 + 0.04 = 0.57s (within 1 frame tolerance)
    assert trimmed.shape[-1] / sr == pytest.approx(0.57, abs=0.025)

    silent = torch.zeros(1, sr)
    s_trim, _, _ = trim_edge_silence(silent, sr, tail_pad_seconds=0.04)
    assert s_trim.shape[-1] == int(0.04 * sr)


def test_concat_chunks_with_pauses_hits_target_without_double_counting():
    sr = 16000
    # Deliberately give each chunk oversized leading/trailing silence.
    c0 = _make_tone(sr, lead_s=0.10, active_s=0.40, tail_s=0.50, dims=2)
    c1 = _make_tone(sr, lead_s=0.35, active_s=0.40, tail_s=0.50, dims=2)
    c2 = _make_tone(sr, lead_s=0.35, active_s=0.40, tail_s=0.50, dims=2)
    frags = ["第一句，", "第二句。", "第三句。"]

    out, pauses = concat_chunks_with_pauses(
        [c0, c1, c2], frags, sr, return_pauses=True
    )
    assert out.shape[0] == 1
    assert len(pauses) == 2
    assert pauses[0] == pytest.approx(0.28, abs=0.005)
    assert pauses[1] == pytest.approx(0.45, abs=0.005)
    # Leading 0.10s + 3*0.40s active + 0.28s + 0.45s + final tail 0.15s = 2.18s
    assert out.shape[-1] / sr == pytest.approx(2.18, abs=0.05)


def test_split_text_splits_long_hsk4_paragraph_into_short_clauses():
    long_text = (
        "有些人可以很容易原谅别人，却很难原谅自己。"
        "这些人一般对自己要求十分严格，总想把事情做到最好，否则就会怀疑自己的能力。"
        "其实，任何人都不可能把每件事都做得很好。"
        "不要给自己太大压力，这样你才会获得更多快乐。"
    )
    frags = split_text(long_text, max_length=24)
    assert len(frags) == 5
    assert "".join(frags) == long_text


def _ensure_stub_module(name: str, attrs: dict):
    if name not in sys.modules:
        mod = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(mod, k, v)
        sys.modules[name] = mod
        return True
    return False


def test_ming_tts_synthesize_resets_prompt_per_fragment_and_uses_hsk_pauses(monkeypatch):
    added = []
    for mod_name, attrs in [
        ("torchaudio", {"save": lambda *a, **k: None, "load": lambda *a, **k: None}),
        ("modeling_bailingmm", {"BailingMMNativeForConditionalGeneration": object}),
        ("spkemb_extractor", {"SpkembExtractor": object}),
        ("frontend.toolkit", {
            "add_period": lambda s: s,
            "normalize_text_kit": lambda s: s,
            "preprosess_text": lambda s: s,
        }),
    ]:
        if _ensure_stub_module(mod_name, attrs):
            added.append(mod_name)

    try:
        ming_tts_mod = importlib.import_module("ming_tts")
        sr = 16000
        calls = []
        clean_prompt = torch.randn(1, 8, 64)
        clean_spk = [torch.randn(1, 192)]

        class FakeModel:
            def generate(self, **kwargs):
                calls.append(kwargs)
                return _make_tone(sr, lead_s=0.25, active_s=0.30, tail_s=0.40, dims=2)

        tts = object.__new__(ming_tts_mod.MingTTS)
        tts.model = FakeModel()
        tts.sample_rate = sr
        tts.text_normalization = False
        tts._normalizer = None
        tts.prepare_prompt = lambda path, use_spk: (clean_prompt, clean_spk if use_spk else None)

        long_text = (
            "生活中我们往往会遇到一些伤心事。"
            "有的人习惯把这些事放在心里，不对别人说。"
            "其实写写日记或者跟朋友聊聊天儿，都能让自己不那么难受。"
        )
        wav = tts.synthesize(
            task="TTS",
            text=long_text,
            prompt_wav_path="ref.wav",
            prompt_text="参考文本。",
            use_spk_emb=True,
            max_length=24,
        )
        assert len(calls) == 4
        # Every fragment reuses the exact same clean prompt_latent object.
        assert all(c["prompt_latent"] is clean_prompt for c in calls)
        assert all(c["prompt_text"] == "参考文本。" for c in calls)
        assert wav.dim() == 2 and wav.shape[0] == 1

        # Compare pause_mode="none" still runs cleanly for backward compatibility.
        calls.clear()
        wav_none = tts.synthesize(
            task="TTS",
            text=long_text,
            prompt_wav_path="ref.wav",
            prompt_text="参考文本。",
            use_spk_emb=True,
            max_length=24,
            pause_mode="none",
        )
        assert len(calls) == 4
        assert wav_none.shape[-1] != wav.shape[-1]
    finally:
        for mod_name in added:
            sys.modules.pop(mod_name, None)


def test_synthesize_segmented_utterance_splits_and_stitches(monkeypatch):
    added = []
    for mod_name, attrs in [
        ("torchaudio", {"functional": SimpleNamespace(resample=lambda x, *a: x)}),
        ("soundfile", {"read": lambda *a, **k: (np.zeros(1), 16000)}),
        ("spkemb_extractor", {"SpkembExtractor": object}),
    ]:
        if _ensure_stub_module(mod_name, attrs):
            added.append(mod_name)

    try:
        rollout_mod = importlib.import_module("sft.rl.rollout")
        sr = 16000
        seen = []

        def fake_rollout(network, prompt_cache, case, seed, **kwargs):
            seen.append((case["text"], seed, kwargs["max_decode_steps"]))
            wav = _make_tone(sr, lead_s=0.20, active_s=0.30, tail_s=0.35, dims=1).numpy()
            return rollout_mod.RolloutSample(
                sample_id=case["id"],
                text=case["text"],
                language="Chinese",
                prompt_wav=case.get("prompt_wav"),
                prompt_text=case.get("prompt_text"),
                reference_id=None,
                seed=seed,
                policy_version=0,
                waveform=wav,
                sample_rate=sr,
                gen_latent=torch.zeros(4, 64),
                prompt_latent=None,
                aligned_prompt_waveform=None,
                speaker=None,
                behavior_condition=torch.zeros(1, 1, 8),
                behavior_history=torch.zeros(1, 4, 64),
                stopped=True,
                stop_position=0,
                valid_frames=4,
                patch_count=1,
                failure_reason=None,
                elapsed_s=0.01,
            )

        monkeypatch.setattr(rollout_mod, "rollout_utterance", fake_rollout)
        fake_cache = SimpleNamespace(sample_rate=sr)
        case = {
            "id": "u027",
            "text": "前面的山路有点儿危险，大家走的时候要小心一些。走过这段山路，就到目的地了。大家再坚持一下。",
            "prompt_wav": "ref.wav",
            "prompt_text": "参考。",
        }
        res = rollout_mod.synthesize_segmented_utterance(
            None, fake_cache, case, seed=71, max_length=24, max_decode_steps=256
        )
        assert len(res.fragments) == 2
        assert seen == [
            (res.fragments[0], 71, 256),
            (res.fragments[1], 72, 256),
        ]
        assert res.stopped is True
        assert res.failure_reason is None
        assert len(res.pauses_s) == 1
        assert res.pauses_s[0] == pytest.approx(0.45, abs=0.005)
        assert res.waveform.ndim == 1 and res.waveform.size > 0

        # Explicit pronunciation on multi-segment text must reject silent drift.
        bad_case = dict(case, pronunciation=[{"start": 0, "end": 1, "text": "前", "pinyin": "qian2"}])
        with pytest.raises(ValueError, match="raw_text=True"):
            rollout_mod.synthesize_segmented_utterance(None, fake_cache, bad_case, seed=71)
    finally:
        for mod_name in added:
            sys.modules.pop(mod_name, None)
