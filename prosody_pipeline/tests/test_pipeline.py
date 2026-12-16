from pathlib import Path
import numpy as np
import pytest
import soundfile as sf

from prosody_pipeline.controller.rate_controller import budget, action
from prosody_pipeline.planner.schema import validate, spoken
from prosody_pipeline.planner.segmenter import rules
from prosody_pipeline.planner.llm_annotator import annotate
from prosody_pipeline.quality.audio_validator import cer
from prosody_pipeline.reference.rate_analyzer import regions
from prosody_pipeline.utils import config, save, fingerprint

cfg = config()
text = "他以为没有通过考试，没想到，自己竟然获得了全班第一名！"


def test_budget():
    p = validate(text, rules(text))
    p = [
        dict(p[0], chars=n, relative_speed=s)
        for n, s in [(20, 1), (11, 0.95), (49, 1.05)]
    ]
    q = budget(p, 4)
    assert sum(r["target_seconds"] for r in q) == pytest.approx(20)
    assert q[1]["target_rate"] / q[0]["target_rate"] == pytest.approx(0.95)


@pytest.mark.parametrize(
    "d,expected",
    [
        (0.03, "keep"),
        (-0.03, "keep"),
        (0.1, "stretch"),
        (-0.10, "stretch"),
        (0.101, "retry"),
    ],
)
def test_threshold(d, expected):
    assert action(d, cfg) == expected


@pytest.mark.parametrize(
    "k,v",
    [
        ("text", "改写"),
        ("relative_speed", 1.6),
        ("emphasis", ["北京"]),
        ("pause_after_ms", -10),
        ("emotion_intensity", float("nan")),
    ],
)
def test_invalid(k, v):
    with pytest.raises(ValueError):
        validate(text, [dict(rules(text)[0], **{k: v})])


def test_cn():
    assert (
        spoken("2026年4月12日，增长了12.5%。")
        == "二零二六年四月十二日增长了百分之十二点五"
    )
    assert cer("他说，你好！", "他说你早") == 0.25
    assert cer("今天", "今天天") == 0.5


def test_offline(monkeypatch):
    monkeypatch.setenv("LLM_BASE_URL", "https://example.invalid")
    with pytest.raises(ValueError):
        annotate("不能发送", None)


def test_vad():
    x = np.r_[np.ones(16000), np.zeros(3200), np.ones(16000)]
    assert regions(x) == [[0, 1000], [1200, 2200]]
    with pytest.raises(ValueError):
        regions(np.zeros(16000))


def test_long():
    s = Path("prosody_pipeline/evaluation/reading.txt").read_text(encoding="utf8")
    p = validate(s, rules(s))
    assert "".join(r["text"] for r in p) == s
    assert max(r["chars"] for r in p) <= 80


def test_stitch():
    from prosody_pipeline.synthesis import ming_engine  # noqa: F401
    from prosody_pipeline.controller.pause_controller import join

    x = np.r_[np.zeros(1600), np.ones(16000) * 0.1, np.zeros(3200)].astype("float32")
    y, b = join([x, x], [dict(pause_after_ms=250), dict(pause_after_ms=0)], 16000)
    assert abs(b[0]["measured_ms"] - 250) <= 10
    assert b[0]["inserted_ms"] == 180


def test_run_resume(tmp_path, monkeypatch):
    from prosody_pipeline.synthesis import ming_engine  # noqa: F401
    from prosody_pipeline import pipeline

    monkeypatch.setenv("BASE", str(tmp_path))
    (tmp_path / "model.safetensors").touch()
    emb = tmp_path / "speaker_embedding.pt"
    emb.touch()
    save(
        tmp_path / "speaker_profile.json",
        dict(rate=4, valid_rate=True, key="test", embedding_sha=fingerprint(emb)),
    )

    class Engine:
        sr = 16000
        count = 0

        def synthesize(self, *args):
            self.count += 1
            return (0.1 * np.sin(np.arange(32000) * 0.1)).astype("float32")

    e = Engine()

    def inspect(*args):
        return dict(
            cer=0,
            similarity=0.8,
            peak=0.1,
            pauses_ms=[],
            active_seconds=len(spoken(text)) / 4,
            rate=4,
            deviation=0.2 if e.count == 1 else 0,
        )

    monkeypatch.setattr(pipeline, "inspect_audio", inspect)
    out = tmp_path / "result"
    for _ in range(2):
        stats = pipeline.run(e, None, text, rules(text), tmp_path, out, cfg)
        assert stats["cer"] == 0 and sf.info(out / "final.wav").frames
        assert e.count == 2
    with pytest.raises(ValueError):
        pipeline.run(e, None, text, rules(text), tmp_path, out, dict(cfg, seed=7))


def test_stretch():
    import shutil
    import subprocess

    if not shutil.which("ffmpeg") or "rubberband" not in subprocess.getoutput(
        "ffmpeg -filters"
    ):
        pytest.skip("Needs FFmpeg with Rubber Band")
    from prosody_pipeline.quality.rate_corrector import stretch
    from prosody_pipeline.quality.prosody_metrics import pitch

    x = np.sin(2 * np.pi * 220 * np.arange(64000) / 16000).astype("float32") * 0.1
    y = stretch(x, 16000, [[0, 4000]], 1.08)
    assert len(y) == pytest.approx(len(x) / 1.08, rel=0.02)
    assert pitch(y) == pytest.approx(220, rel=0.04)
