import io
import json
from types import SimpleNamespace
from unittest.mock import Mock
import urllib.request

import numpy as np
import pytest
import torch

from prosody_pipeline.planner.llm_annotator import annotate
from prosody_pipeline.planner.segmenter import rules
from prosody_pipeline.synthesis.ming_engine import MingEngine
from prosody_pipeline.pipeline import process
from prosody_pipeline.utils import config, read


def test_llm_payload(monkeypatch):
    for key, value in dict(
        LLM_BASE_URL="https://example.invalid/v1",
        LLM_API_KEY="fixture",
        LLM_MODEL="test",
    ).items():
        monkeypatch.setenv(key, value)
    text = "听力材料。"
    content = json.dumps({"segments": rules(text)})

    def fake(req, timeout):
        data = json.loads(req.data)
        assert req.full_url == "https://example.invalid/v1/chat/completions"
        assert data["messages"][1]["content"] == text
        assert set(data) == {"model", "temperature", "messages"}
        return io.BytesIO(
            json.dumps({"choices": [{"message": {"content": content}}]}).encode()
        )

    monkeypatch.setattr(
        urllib.request, "build_opener", lambda *_: SimpleNamespace(open=fake)
    )
    assert annotate(text, "https://example.invalid/v1") == rules(text)


def test_freeform_arguments():
    e = MingEngine.__new__(MingEngine)
    e.model = Mock()
    e.model.synthesize.return_value = torch.zeros(1, 8000)
    e.synthesize("正文。", "稍慢。", "test.pt", 42)
    kw = e.model.synthesize.call_args.kwargs
    assert kw["task"] == "FREEFORM" and kw["instruction"] == "稍慢。"
    assert kw["raw_text"] and kw["use_spk_emb"] and not kw["use_zero_spk_emb"]
    assert kw["spk_emb_path"] == "test.pt"
    assert not {"controls", "prompt_text", "prompt_wav_path"}.intersection(kw)


def test_silent_audio_never_passes(tmp_path, monkeypatch):
    for directory in ("segments_raw", "segments_corrected"):
        (tmp_path / directory).mkdir()
    engine = Mock(sr=16000)
    engine.synthesize.return_value = np.zeros(16000, dtype="float32")
    row = rules("今天。")[0]
    row.update(normalized_text="今天。", target_rate=4)

    def fail(*args):
        raise ValueError("No speech")

    monkeypatch.setattr("prosody_pipeline.pipeline.inspect_audio", fail)
    with pytest.raises(ValueError, match="No usable"):
        process(engine, None, row, {}, None, config(), tmp_path, "key")
    assert engine.synthesize.call_count == 3
    assert len(read(tmp_path / "segments_corrected/0001.failed.json")) == 3
    assert not (tmp_path / "final.wav").exists()


def test_retain_native_silence(monkeypatch):
    from prosody_pipeline.quality.rate_corrector import stretch

    def fake(cmd, input, **kwargs):
        assert "rubberband=tempo=1.08:pitch=1" in cmd
        return SimpleNamespace(stdout=input[: 4 * int(16000 / 1.08)])

    monkeypatch.setattr("subprocess.run", fake)
    x = np.r_[np.ones(16000), np.zeros(2400), np.ones(16000)].astype("float32")
    y = stretch(x, 16000, [[0, 1000], [1150, 2150]], 1.08)
    assert np.count_nonzero(y == 0) == 2400
    assert len(y) == 2400 + 2 * int(16000 / 1.08)
