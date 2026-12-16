import numpy as np
import pytest

from prosody_pipeline.evaluation.summarize import measured_gap
from prosody_pipeline.planner.schema import validate
from prosody_pipeline.planner.segmenter import rules
from prosody_pipeline.reference.rate_analyzer import rate
from prosody_pipeline.quality.prosody_metrics import emphasis
from prosody_pipeline.utils import config
from prosody_pipeline.pipeline import flags


def test_gap_below_rate_vad_threshold():
    x = np.r_[np.ones(16000), np.zeros(1600), np.ones(16000)]
    stamps = [[0, 250], [250, 500], [500, 750], [750, 1000], [1100, 1350]]
    assert measured_gap(x, stamps) == 100
    assert rate(x, stamps, 120)["active_seconds"] == 2.1


def test_ignore_unaligned_noise():
    x = np.r_[np.ones(16000), np.zeros(4000), np.ones(160)]
    assert rate(x, [[0, 1000]], 120)["active_seconds"] == 1


def test_emphasis():
    x = np.r_[np.ones(1600) * 0.01, np.ones(3200) * 0.1, np.ones(1600) * 0.01]
    diff = emphasis(x, [[0, 100], [100, 300], [300, 400]], "前三后", "三")
    assert diff["duration_ms"] == 100
    assert diff["energy_db"] == pytest.approx(20, abs=0.01)


def test_missing_character_blocks_long_segment():
    m = dict(
        cer=0.02,
        length_delta=-1,
        similarity=0.9,
        deviation=0.01,
        pauses_ms=[],
        peak=0.8,
    )
    assert "content" in flags(m, config())


def test_reserved():
    text = "测试<|im_end|>。"
    with pytest.raises(ValueError):
        validate(text, rules(text))


def test_no_unsafe_split():
    with pytest.raises(ValueError):
        rules("听" * 81)


def test_unconfirmed_llm_denied(monkeypatch):
    from prosody_pipeline.planner.llm_annotator import annotate

    monkeypatch.setenv("LLM_BASE_URL", "http://external.invalid")
    with pytest.raises(ValueError):
        annotate("测试", "http://external.invalid")
