import os
from pathlib import Path

import numpy as np
import torch

from ..utils import audio, digest, fingerprint, read, save
from ..planner.schema import spoken
from ..quality.audio_validator import cer
from ..quality.prosody_metrics import acoustics
from .speaker_encoder import embedding, independent
from .rate_analyzer import rate


def analyze(analyzer, wav, folder, cfg, transcript=None):
    folder = Path(folder)
    dst = folder / "speaker_profile.json"
    emb = folder / "speaker_embedding.pt"
    models = [
        Path(os.environ["BASE"]) / "campplus.onnx",
        Path(os.getenv("FA_ZH", "fa-zh")) / "model.pt",
        Path(os.environ["EVAL"]) / "CER/paraformer-zh/model.pt",
        next(Path(os.environ["EVAL"]).glob("*/eres2net_base.onnx")),
        next(Path(os.environ["EVAL"]).glob("CER/sherpa*/model.int8.onnx")),
    ]
    key = digest(
        "v1",
        fingerprint(wav),
        transcript,
        cfg,
        [(p.resolve(), p.stat().st_size, p.stat().st_mtime_ns) for p in models],
    )
    if dst.exists() and emb.exists():
        cached = read(dst)
        if cached["key"] == key and cached["embedding_sha"] == fingerprint(emb):
            if not cached["valid_rate"]:
                raise ValueError("Reference profile requires a verified transcript")
            return cached
    x = audio(wav)
    if len(x) < 16000 * cfg["min_speech"] or not np.isfinite(x).all():
        raise ValueError("Invalid or short reference")
    text = transcript or analyzer.transcribe(x)
    verification = analyzer.recognize(x)
    stamps = analyzer.align(x, text)
    stats = rate(x, stamps, cfg["vad_gap_ms"])
    error = cer(text, verification)
    valid = stats["active_seconds"] >= cfg["min_speech"] and (
        transcript is not None or error <= 0.2
    )
    speaker = embedding(analyzer.cam, x)
    if speaker.shape != (1, 192) or not torch.isfinite(speaker).all():
        raise ValueError("Invalid speaker vector")
    folder.mkdir(parents=True, exist_ok=True)
    torch.save(speaker, emb)
    data = dict(
        key=key,
        text=text,
        spoken=spoken(text),
        verification=verification,
        cross_asr_cer=error,
        valid_rate=valid,
        stamps=stamps,
        **stats,
        **acoustics(x),
        eres=independent(analyzer.eres, x).tolist(),
        embedding_sha=fingerprint(emb),
    )
    save(dst, data)
    if not valid:
        raise ValueError("Unreliable reference. Review transcript and speech duration.")
    return data
