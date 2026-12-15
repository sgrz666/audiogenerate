"""Pluggable Mandarin HSK TTS reward suite (V1 + V2 Quality-First & Content Guard).

Provenance:
- Reused from sgrz666/audio-gen (8cf3ae58) & exam_rl/reward.py (sha256 e625607b):
  normalize_text, minimum_edits, character_errors, mono_16k, ctc_align, SenseVoiceCTC,
  SileroVAD, energy_regions, silence_regions, pause_measurements, SpeakerVerifier.
- V2 Engineering Extensions (feature/ming-multireward-loca-v2):
  1. Speaker calibration (duration / active speech / reference audio quality) & optional
     local speaker consistency summary. CAM++ remains strictly held-out evaluation only
     with explicit disclosure of potential coupling to Ming's internal campplus.onnx.
  2. Expanded 5-part pause/prosody evaluation (expected pause hit, duration compliance,
     unexpected silence, head/tail boundary truncation, exam/dialogue turn norms).
  3. Independent acoustic defect detection (clipping/pops, volume jumps, repetition,
     unexpected silence, tone-aware pitch glitches, abnormal syllable elongation) paired
     with global Distill-MOS (explicitly tagged as machine proxy, never human MOS).
  4. HSK-level & task-type calibrated speaking rate (overall + active CPM, aligned valid
     syllable count, local rate stability, elongation & rush penalties).
  5. Bounded independent ContentGuard penalties & real-candidate threshold calibration.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
from itertools import groupby
from math import ceil, exp, gcd, isfinite
import os
from pathlib import Path
import re
from statistics import fmean, median
import sys
from typing import Any, Mapping, Sequence
from unicodedata import normalize

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
from scipy.special import logsumexp


SAMPLE_RATE = 16000
DEFAULT_ROOT = Path(os.environ.get("ROOT", "/data/shangguanrz/projectsss/speakgenerate/wyr~sgrz"))
EXAM_MODELS_PYTHON = DEFAULT_ROOT / "experiments/rl-ming/exam_models/python"
if EXAM_MODELS_PYTHON.is_dir() and str(EXAM_MODELS_PYTHON) not in sys.path:
    sys.path.insert(0, str(EXAM_MODELS_PYTHON))

ASR_DIR_NAME = "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17"
PUNCTUATION_PAUSES = {
    "、": (0.06, 0.32), ",": (0.12, 0.50), ":": (0.12, 0.55),
    ";": (0.16, 0.60), "。": (0.20, 0.80), ".": (0.20, 0.80),
    "?": (0.20, 0.80), "!": (0.20, 0.80), "…": (0.15, 0.65),
}
# Project-specific initial HSK target speaking-rate bands (CPM: [min, target, max]).
# Intended to be calibrated against real human HSK recordings per level and task type.
HSK_TARGET_CPM_PROFILES: dict[str, tuple[float, float, float]] = {
    "default": (185.0, 225.0, 265.0),
    "hsk1": (140.0, 170.0, 200.0),
    "hsk2": (155.0, 185.0, 215.0),
    "hsk3": (175.0, 205.0, 235.0),
    "hsk4": (190.0, 220.0, 250.0),
    "hsk5": (200.0, 230.0, 265.0),
    "hsk6": (205.0, 238.0, 275.0),
    "dialogue": (190.0, 225.0, 260.0),
    "monologue": (185.0, 220.0, 255.0),
    "listening_question": (175.0, 210.0, 245.0),
}
EXAM_TURN_PAUSE_RANGES: dict[str, tuple[float, float]] = {
    "dialogue_turn": (0.30, 0.90),
    "question_prompt": (0.25, 0.85),
    "section_break": (0.40, 1.10),
}
CN_DIGITS = "零〇一二两三四五六七八九十百千万亿点"
NUMBER_SPAN_RE = re.compile(rf"(?:\d+(?:\.\d+)?|[{CN_DIGITS}]+)")


@dataclass(frozen=True)
class Edit:
    operation: str
    reference_index: int | None
    hypothesis_index: int | None


@dataclass(frozen=True)
class TimeSpan:
    start_s: float
    end_s: float
    confidence: float = 1.0


@dataclass(frozen=True)
class ContentGuardConfig:
    """Configuration for independent bounded content correctness penalties."""

    enabled: bool = False
    critical_content: bool = False
    severe_penalty: bool = True
    number_error_penalty: bool = True
    omission_penalty: bool = True
    repetition_penalty: bool = True
    abnormal_stop_penalty: bool = True
    boundary_missing_penalty: bool = True
    # Calibratable thresholds (override via calibrate_content_guard_thresholds on real rollouts).
    severe_cer_threshold: float = 0.25
    extreme_cer_threshold: float = 0.50
    min_omission_run: int = 2
    # Penalty magnitudes (negative contributions applied outside reward standardization).
    severe_cer_weight: float = 0.80
    omission_weight: float = 0.35
    repetition_weight: float = 0.45
    boundary_missing_weight: float = 0.30
    number_error_weight: float = 0.35
    abnormal_stop_weight: float = 0.50
    max_total_penalty: float = 1.50
    # Upper cap on composite advantage when severe errors occur (prevents speaker/MOS overriding broken content).
    severe_advantage_cap: float | None = 0.0

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any] | None) -> "ContentGuardConfig":
        if not raw:
            return cls()
        valid = {k: v for k, v in raw.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


@dataclass
class ContentGuardResult:
    penalty: float
    triggered: list[str] = field(default_factory=list)
    breakdown: dict[str, float] = field(default_factory=dict)
    is_severe: bool = False


def normalize_text(text: str) -> str:
    folded = normalize("NFKC", text).casefold()
    return "".join(ch for ch in folded if ch.isalnum())


def character_errors(reference: str, hypothesis: str) -> tuple[int, int, int]:
    """Return (substitutions, deletions, insertions) for minimum edit distance."""
    edits = minimum_edits(reference, hypothesis)
    counts = Counter(e.operation for e in edits)
    return counts["substitute"], counts["delete"], counts["insert"]


def minimum_edits(reference: str, hypothesis: str) -> list[Edit]:
    """Character edit path with deterministic diagonal > delete > insert tie-breaking."""
    m, n = len(reference), len(hypothesis)
    cost = np.zeros((m + 1, n + 1), dtype=np.int32)
    choices = np.zeros((m + 1, n + 1), dtype=np.uint8)
    cost[:, 0] = np.arange(m + 1)
    cost[0, :] = np.arange(n + 1)
    choices[1:, 0] = 1
    choices[0, 1:] = 2
    for i, expected in enumerate(reference, 1):
        for j, spoken in enumerate(hypothesis, 1):
            diag = cost[i - 1, j - 1] + (expected != spoken)
            dele = cost[i - 1, j] + 1
            ins = cost[i, j - 1] + 1
            if diag <= dele and diag <= ins:
                cost[i, j] = diag
            elif dele <= ins:
                cost[i, j], choices[i, j] = dele, 1
            else:
                cost[i, j], choices[i, j] = ins, 2
    edits: list[Edit] = []
    i, j = m, n
    while i or j:
        move = choices[i, j]
        if move == 1:
            i -= 1
            edits.append(Edit("delete", i, None))
        elif move == 2:
            j -= 1
            edits.append(Edit("insert", None, j))
        else:
            i, j = i - 1, j - 1
            op = "match" if reference[i] == hypothesis[j] else "substitute"
            edits.append(Edit(op, i, j))
    return edits[::-1]


def mono_16k(audio: Any, sr: int) -> np.ndarray:
    """Convert mono/PCM/tensor waveform to contiguous float32 16 kHz numpy array."""
    if not isinstance(sr, (int, np.integer)) or sr <= 0:
        raise ValueError("Audio sample rate must be a positive integer")
    if hasattr(audio, "detach"):
        audio = audio.detach().float().cpu().numpy()
    samples = np.asarray(audio)
    if samples.ndim == 2:
        samples = samples[:, 0] if samples.shape[1] <= 8 else samples[0]
    if samples.ndim != 1 or samples.size == 0:
        raise ValueError("Expected a nonempty mono waveform")
    if samples.dtype.kind in "iu":
        midpoint = 2 ** (8 * samples.dtype.itemsize - 1)
        offset = midpoint if samples.dtype.kind == "u" else 0
        samples = (samples.astype(np.float64) - offset) / midpoint
    elif samples.dtype.kind != "f":
        raise ValueError("Expected floating-point audio or integer PCM")
    samples = np.asarray(samples, dtype=np.float32)
    if not np.isfinite(samples).all():
        raise ValueError("Waveform contains nonfinite samples")
    if int(sr) != SAMPLE_RATE:
        factor = gcd(int(sr), SAMPLE_RATE)
        samples = resample_poly(samples, SAMPLE_RATE // factor, int(sr) // factor)
    if not np.isfinite(samples).all() or np.std(samples, dtype=np.float64) < 1e-7:
        raise ValueError("Waveform is silent or invalid after resampling")
    return np.ascontiguousarray(samples, dtype=np.float32)


def ctc_align(logits: np.ndarray, token_ids: list[int], *, blank_id: int) -> list[tuple[int, int, float]]:
    """Viterbi forced alignment over CTC frame logits with blank & repeat transitions."""
    frames = logits.shape[0]
    if not frames or not len(token_ids):
        return []
    states = np.full(2 * len(token_ids) + 1, blank_id, dtype=int)
    states[1::2] = token_ids
    skip = np.zeros(len(states), dtype=bool)
    skip[3::2] = states[3::2] != states[1:-2:2]
    backtrack = np.zeros((frames, len(states)), dtype=np.uint8)
    prev = np.full(len(states), -np.inf)
    prev[:2] = logits[0, states[:2]]
    for frame in range(1, frames):
        cands = np.stack([
            prev,
            np.r_[-np.inf, prev[:-1]],
            np.where(skip, np.r_[-np.inf, -np.inf, prev[:-2]], -np.inf),
        ])
        backtrack[frame] = cands.argmax(axis=0)
        prev = cands.max(axis=0) + logits[frame, states]
    final = len(states) - 2 + int(prev[-1] > prev[-2])
    if not np.isfinite(prev[final]):
        return []
    path = np.zeros(frames, dtype=int)
    for frame in range(frames - 1, -1, -1):
        path[frame] = final
        final -= backtrack[frame, final]
    aligned: list[tuple[int, int, float]] = []
    for state in range(1, len(states), 2):
        idx = np.flatnonzero(path == state)
        start, end = int(idx[0]), int(idx[-1]) + 1
        block = logits[start:end]
        conf = float(np.exp(block[:, states[state]] - logsumexp(block, axis=1)).mean())
        aligned.append((start, end, conf))
    return aligned


def _cpu_session(path: Path, threads: int):
    import onnxruntime

    opts = onnxruntime.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    return onnxruntime.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])


class SenseVoiceCTC:
    """SenseVoiceSmall INT8 ONNX recognizer with exact CTC character timestamps."""

    def __init__(self, model_path: Path, tokens_path: Path, threads: int = 2):
        import kaldi_native_fbank as fbank

        self.fbank = fbank
        self.session = _cpu_session(model_path, threads)
        meta = self.session.get_modelmeta().custom_metadata_map
        if meta.get("model_type") != "sense_voice_ctc":
            raise ValueError(f"Expected sense_voice_ctc metadata in {model_path}")
        self.blank = int(meta.get("blank_id", 0))
        self.window = int(meta["lfr_window_size"])
        self.shift = int(meta["lfr_window_shift"])
        self.fft_scale = 1 if int(meta["normalize_samples"]) else 32768
        self.language = np.array([meta["lang_zh"]], dtype=np.int32)
        self.text_norm = np.array([meta["without_itn"]], dtype=np.int32)
        self.neg_mean = np.fromstring(meta["neg_mean"], sep=",", dtype=np.float32)
        self.inv_std = np.fromstring(meta["inv_stddev"], sep=",", dtype=np.float32)
        self.tokens: dict[int, str] = {}
        for line in tokens_path.read_text(encoding="utf-8").splitlines():
            if line:
                sym, idx = line.rsplit(" ", 1)
                self.tokens[int(idx)] = sym
        self.fbank_opts = fbank.FbankOptions()
        self.fbank_opts.frame_opts.dither = 0
        self.fbank_opts.frame_opts.window_type = "hamming"
        self.fbank_opts.frame_opts.snip_edges = True
        self.fbank_opts.mel_opts.num_bins = 80
        self.fbank_opts.mel_opts.high_freq = 0

    def transcribe(self, samples_16k: np.ndarray) -> tuple[str, list[TimeSpan | None]]:
        fb = self.fbank.OnlineFbank(self.fbank_opts)
        fb.accept_waveform(SAMPLE_RATE, (samples_16k * self.fft_scale).tolist())
        fb.input_finished()
        if fb.num_frames_ready == 0:
            return "", []
        feats = np.array([fb.get_frame(i) for i in range(fb.num_frames_ready)], dtype=np.float32)
        centers = np.arange(0, len(feats), self.shift)[:, None]
        offsets = np.arange(self.window) - (self.window - 1) // 2
        idx = np.clip(centers + offsets, 0, len(feats) - 1)
        stacked = (feats[idx].reshape(len(centers), -1) + self.neg_mean) * self.inv_std
        outputs = self.session.run(None, {
            "x": stacked[None, :, :],
            "x_length": np.array([len(stacked)], dtype=np.int32),
            "language": self.language,
            "text_norm": self.text_norm,
        })
        logits = outputs[0][0, 4:]
        token_ids = [int(t) for t, _ in groupby(logits.argmax(axis=-1)) if t != self.blank]
        symbols = ["" if self.tokens[t].startswith("<") and self.tokens[t].endswith(">") else self.tokens[t]
                   for t in token_ids]
        transcript = "".join(symbols).replace("▁", " ").strip()
        aligned = ctc_align(logits, token_ids, blank_id=self.blank)
        norm_len = len(normalize_text(transcript))
        if not aligned:
            return transcript, [None] * norm_len
        frame_s = self.shift * 0.010
        duration = len(samples_16k) / SAMPLE_RATE
        timings: list[TimeSpan | None] = []
        for sym, (first, last, conf) in zip(symbols, aligned, strict=True):
            count = len(normalize_text(sym))
            if not count:
                continue
            start = max(0.0, 0.0125 + frame_s * (first - 0.5))
            end = min(duration, 0.0125 + frame_s * (last - 0.5))
            edges = np.linspace(start, end, num=count + 1)
            timings.extend(TimeSpan(float(a), float(b), conf) for a, b in zip(edges[:-1], edges[1:]))
        if len(timings) != norm_len:
            timings = [None] * norm_len
        return transcript, timings


class SileroVAD:
    """Silero v5.1.2 ONNX voice activity detector on 512-sample 16 kHz frames."""

    def __init__(self, model_path: Path):
        self.session = _cpu_session(model_path, 1)

    def regions(self, samples_16k: np.ndarray) -> list[tuple[float, float]]:
        chunk = 512
        state = np.zeros((2, 1, 128), dtype=np.float32)
        context = np.zeros((1, 64), dtype=np.float32)
        rate = np.array(SAMPLE_RATE, dtype=np.int64)
        padded = np.pad(samples_16k, (0, -len(samples_16k) % chunk)).reshape(-1, chunk)
        start = quiet = None
        out: list[tuple[float, float]] = []
        for frame, win in enumerate(padded):
            inp = np.concatenate((context, win[None, :]), axis=1)
            prob, state = self.session.run(None, {"input": inp, "state": state, "sr": rate})
            p = float(prob.item())
            context = inp[:, -64:]
            if p >= 0.50:
                quiet = None
                if start is None:
                    start = frame
            elif start is not None and p < 0.35:
                if quiet is None:
                    quiet = frame
                if frame - quiet >= 3:
                    if quiet - start >= 3:
                        out.append((start * chunk / SAMPLE_RATE, quiet * chunk / SAMPLE_RATE))
                    start = quiet = None
        if start is not None and len(samples_16k) - start * chunk >= 3 * chunk:
            out.append((start * chunk / SAMPLE_RATE, len(samples_16k) / SAMPLE_RATE))
        return out


def _merge_regions(regions: list[tuple[float, float]]) -> list[tuple[float, float]]:
    merged: list[tuple[float, float]] = []
    for s, e in sorted(regions):
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(e, merged[-1][1]))
        elif s < e:
            merged.append((s, e))
    return merged


def _intersect_regions(a: list[tuple[float, float]], b: list[tuple[float, float]]) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    i = j = 0
    while i < len(a) and j < len(b):
        s = max(a[i][0], b[j][0])
        e = min(a[i][1], b[j][1])
        if s < e:
            out.append((s, e))
        if a[i][1] <= b[j][1]:
            i += 1
        else:
            j += 1
    return out


def energy_regions(samples_16k: np.ndarray) -> list[tuple[float, float]]:
    """LoCA Appendix D waveform energy activity detection (50ms window, 20ms hop)."""
    window, hop = 800, 320
    starts = np.arange(0, len(samples_16k), hop)
    ends = np.minimum(starts + window, len(samples_16k))
    power = np.r_[0.0, np.cumsum(samples_16k.astype(np.float64) ** 2)]
    rms = np.sqrt(np.maximum(0.0, power[ends] - power[starts]) / np.maximum(1, ends - starts))
    limit = float(np.clip(0.15 * np.percentile(rms, 95), 0.0003, 0.003))
    active = rms > limit
    begin = np.flatnonzero(active & ~np.r_[False, active[:-1]])
    finish = np.flatnonzero(active & ~np.r_[active[1:], False])
    return _merge_regions([(starts[i] / SAMPLE_RATE, ends[j] / SAMPLE_RATE) for i, j in zip(begin, finish)])


def silence_regions(speech: list[tuple[float, float]], duration_s: float):
    if not speech:
        return duration_s, [], 0.0
    gaps = [(l[1], r[0]) for l, r in zip(speech, speech[1:])]
    return speech[0][0], gaps, max(0.0, duration_s - speech[-1][1])


def _reliable_span(span: TimeSpan | None, threshold: float) -> bool:
    return (
        span is not None
        and 0.0 <= span.start_s < span.end_s
        and isfinite(span.end_s)
        and threshold <= span.confidence <= 1.0
    )


def _pause_targets(
    text: str,
    configured: list[dict],
    characters: int,
    *,
    exam_type: str | None = None,
) -> list[dict]:
    targets: dict[int, dict] = {}
    after = 0
    norm = normalize("NFKC", text).casefold()
    # Optional exam/dialogue scaling: listening questions & dialogue turns allow slightly clearer pauses.
    scale_lo, scale_hi = 1.0, 1.0
    if exam_type in {"dialogue", "listening_question"}:
        scale_lo, scale_hi = 1.05, 1.15
    for idx, ch in enumerate(norm):
        after += len(normalize_text(ch))
        if ch not in PUNCTUATION_PAUSES or not 0 < after < characters:
            continue
        if ch in ".," and idx and idx + 1 < len(norm) and norm[idx - 1].isdigit() and norm[idx + 1].isdigit():
            continue
        lo, hi = PUNCTUATION_PAUSES[ch]
        lo, hi = round(lo * scale_lo, 4), round(hi * scale_hi, 4)
        if hi > targets.get(after, {}).get("max_s", 0.0):
            targets[after] = {
                "after_char": after,
                "min_s": lo,
                "max_s": hi,
                "punctuation": ch,
                "source": "punctuation",
            }
    for t in configured:
        after = int(t["after_char"])
        if "kind" in t and t["kind"] in EXAM_TURN_PAUSE_RANGES:
            def_lo, def_hi = EXAM_TURN_PAUSE_RANGES[t["kind"]]
            lo = float(t.get("min_s", def_lo))
            hi = float(t.get("max_s", def_hi))
            src = f"exam:{t['kind']}"
        else:
            lo, hi = float(t["min_s"]), float(t["max_s"])
            src = str(t.get("source", "manifest"))
        if 0 < after < characters and 0.0 <= lo <= hi:
            targets[after] = {"after_char": after, "min_s": lo, "max_s": hi, "source": src}
    return [targets[k] for k in sorted(targets)]


def pause_measurements(
    targets: list[dict],
    edits: list[Edit],
    timings: list[TimeSpan | None],
    gaps: list[tuple[float, float]],
    *,
    confidence: float = 0.35,
    unexpected_s: float = 0.24,
    leading_s: float = 0.0,
    trailing_s: float = 0.0,
    truncated_head: bool = False,
    truncated_tail: bool = False,
    onset_clipped: bool = False,
    offset_clipped: bool = False,
) -> dict[str, Any]:
    """Evaluate 5-part pause/prosody alignment with full boundary diagnostics."""
    ref_to_hyp = {
        e.reference_index: e.hypothesis_index
        for e in edits
        if e.reference_index is not None and e.hypothesis_index is not None
    }
    unused = set(range(len(gaps)))
    obs = []
    hits = 0
    measurable_targets = 0
    exam_scores: list[float] = []

    for target in targets:
        after = target["after_char"]
        i, j = ref_to_hyp.get(after - 1), ref_to_hyp.get(after)
        observed = None
        observed_gap = None
        boundary_s = None
        pair_conf = 0.0
        status = "unmeasured"
        if i is not None and j == i + 1 and i < len(timings) and j < len(timings):
            left, right = timings[i], timings[j]
            if _reliable_span(left, confidence) and _reliable_span(right, confidence):
                pair_conf = float(min(left.confidence, right.confidence))
                a = 0.5 * (left.start_s + left.end_s)
                b = 0.5 * (right.start_s + right.end_s)
                boundary_s = 0.5 * (left.end_s + right.start_s)
                between = [k for k in sorted(unused) if a <= 0.5 * (gaps[k][0] + gaps[k][1]) <= b]
                observed = 0.0
                if between:
                    sel = max(between, key=lambda k: gaps[k][1] - gaps[k][0])
                    unused.remove(sel)
                    observed_gap = gaps[sel]
                    observed = observed_gap[1] - observed_gap[0]
                measurable_targets += 1
                if observed >= max(0.04, 0.5 * target["min_s"]):
                    hits += 1
                if observed < 0.04 and target["min_s"] >= 0.06:
                    status = "missing"
                elif observed < target["min_s"]:
                    status = "too_short"
                elif observed > target["max_s"]:
                    status = "too_long"
                else:
                    status = "good"
        if observed is None:
            quality = 0.0
        else:
            err = max(target["min_s"] - observed, observed - target["max_s"], 0.0)
            quality = exp(-err / 0.15)
            if str(target.get("source", "")).startswith("exam:"):
                exam_scores.append(quality)
        obs.append({
            **target,
            "duration_s": observed,
            "gap_s": observed_gap,
            "boundary_s": boundary_s,
            "confidence": pair_conf,
            "status": status,
            "score": quality,
        })

    unexpected = [gaps[k] for k in sorted(unused) if gaps[k][1] - gaps[k][0] > unexpected_s]
    excess = max((b - a - unexpected_s for a, b in unexpected), default=0.0)
    unexpected_score = exp(-excess / 0.4)

    # Boundary truncation & silence cleanliness (head/tail).
    boundary_pen = 0.0
    if truncated_head:
        boundary_pen += 0.35
    if truncated_tail:
        boundary_pen += 0.35
    if onset_clipped:
        boundary_pen += 0.20
    if offset_clipped:
        boundary_pen += 0.20
    if leading_s > 0.80:
        boundary_pen += min(0.30, (leading_s - 0.80) * 0.25)
    if trailing_s > 1.00:
        boundary_pen += min(0.35, (trailing_s - 1.00) * 0.25)
    boundary_score = float(exp(-boundary_pen))

    measured_obs = [r for r in obs if r["duration_s"] is not None]
    expected_duration_score = fmean(r["score"] for r in measured_obs) if measured_obs else (1.0 if not targets else 0.0)
    expected_hit_rate = (hits / measurable_targets) if measurable_targets > 0 else (1.0 if not targets else 0.0)
    exam_norm_score = fmean(exam_scores) if exam_scores else expected_duration_score
    measurable = any(_reliable_span(s, confidence) for s in timings)

    # Keep V1 `pause` formula exact for backward compatibility; expose richer `prosody_v2` too.
    v1_expected = fmean(row["score"] for row in obs) if obs else 1.0
    v1_pause = v1_expected * unexpected_score if measurable else 0.0
    prosody_v2 = (
        0.45 * expected_duration_score
        + 0.15 * expected_hit_rate
        + 0.20 * unexpected_score
        + 0.15 * boundary_score
        + 0.05 * exam_norm_score
    ) if measurable else 0.0

    return {
        "pause": float(v1_pause),
        "prosody_v2": float(prosody_v2),
        "prosody_valid": bool(measurable),
        "expected_pause_hit_rate": float(expected_hit_rate),
        "pause_duration_score": float(expected_duration_score),
        "unexpected_silence_score": float(unexpected_score),
        "boundary_truncation_score": float(boundary_score),
        "exam_norm_score": float(exam_norm_score),
        "pause_observations": obs,
        "pause_coverage": (measurable_targets / len(targets) if targets else float(measurable)),
        "unexpected_pause_intervals_s": unexpected,
    }


def _has_repetition(hypothesis: str, edits: list[Edit]) -> bool:
    return bool(find_repetition_spans(hypothesis, edits))


def find_repetition_spans(hypothesis: str, edits: list[Edit]) -> list[tuple[int, int]]:
    """Return hypothesis character index spans `[start, end)` corresponding to abnormal repetitions."""
    added = {e.hypothesis_index for e in edits if e.operation == "insert"}
    if not added:
        return []
    spans: list[tuple[int, int]] = []
    for mid in range(1, len(hypothesis)):
        max_sz = min(mid, len(hypothesis) - mid)
        for sz in range(2, max_sz + 1):
            if hypothesis[mid - sz:mid] == hypothesis[mid:mid + sz]:
                if sum(i in added for i in range(mid - sz, mid + sz)) >= sz:
                    spans.append((mid - sz, mid + sz))
                    break
        if mid + 1 < len(hypothesis) and hypothesis[mid - 1:mid + 2] == hypothesis[mid] * 3:
            if any(k in added for k in (mid - 1, mid, mid + 1)):
                spans.append((mid - 1, mid + 2))
    # Merge overlapping char spans
    merged: list[tuple[int, int]] = []
    for s, e in sorted(spans):
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged


def _number_accuracy(reference_text: str, hypothesis_text: str, *, ordered=False) -> tuple[float | None, list[str]]:
    ref_norm = normalize("NFKC", reference_text)
    hyp_norm = normalize("NFKC", hypothesis_text)
    spans = NUMBER_SPAN_RE.findall(ref_norm)
    if not spans:
        return None, []
    if not ordered:
        return sum(1 for span in spans if span in hyp_norm)/len(spans),spans
    recognized = NUMBER_SPAN_RE.findall(hyp_norm)
    matched = sum(a == b for a,b in zip(spans,recognized))
    if len(recognized)>len(spans):
        matched=max(0,matched-(len(recognized)-len(spans)))
    return matched / len(spans), spans


def _estimate_f0_autocorr(
    samples_16k: np.ndarray,
    frame_len: int = 640,
    hop: int = 160,
    fmin: float = 75.0,
    fmax: float = 480.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Lightweight CPU autocorrelation pitch tracker returning (times_s, f0_hz, voicing_strength)."""
    n = len(samples_16k)
    if n < frame_len:
        return np.zeros(0), np.zeros(0), np.zeros(0)
    starts = np.arange(0, n - frame_len + 1, hop)
    lag_min = max(1, int(SAMPLE_RATE / fmax))
    lag_max = min(frame_len - 2, int(SAMPLE_RATE / fmin))
    times = (starts + 0.5 * frame_len) / SAMPLE_RATE
    f0 = np.zeros(len(starts), dtype=np.float32)
    voicing = np.zeros(len(starts), dtype=np.float32)
    win = np.hanning(frame_len).astype(np.float64)

    for idx, st in enumerate(starts):
        seg = samples_16k[st:st + frame_len].astype(np.float64)
        seg = seg - seg.mean()
        energy = float(np.dot(seg, seg))
        if energy < 1e-6:
            continue
        wseg = seg * win
        ac = np.correlate(wseg, wseg, mode="full")[frame_len - 1:]
        if ac[0] <= 1e-12:
            continue
        norm_ac = ac[lag_min:lag_max + 1] / ac[0]
        if norm_ac.size == 0:
            continue
        best_i = int(np.argmax(norm_ac))
        peak = float(norm_ac[best_i])
        voicing[idx] = max(0.0, min(1.0, peak))
        if peak >= 0.45:
            lag = lag_min + best_i
            f0[idx] = float(SAMPLE_RATE / lag)
    return times, f0, voicing


def detect_acoustic_defects(
    samples_16k: np.ndarray,
    speech: list[tuple[float, float]],
    edits: list[Edit],
    timings: list[TimeSpan | None],
    anomalous_silence: list[tuple[float, float]],
    *,
    timing_confidence: float = 0.35,
    hyp_norm: str = "",
) -> dict[str, Any]:
    """Detect reliably localizable acoustic defects without conflating Mandarin tones/stress.

    Detects:
    - Clipping / hard impulse pops
    - Sudden abnormal intra-speech volume discontinuities
    - Repetition spans (from edits + reliable timestamps)
    - Unexpected silence intervals
    - Extreme non-physiological F0/voicing glitches (tone- and stress-aware)
    - Abnormal syllable elongation (outside final phrase-lengthening tolerance)
    """
    duration = len(samples_16k) / SAMPLE_RATE if len(samples_16k) else 0.0
    events: list[dict[str, Any]] = []

    # 1. Clipping & impulse pops (20ms frames)
    win, hop = 320, 160
    abs_x = np.abs(samples_16k)
    diff_x = np.abs(np.diff(samples_16k, prepend=samples_16k[0])) if len(samples_16k) else np.zeros(0)
    clip_spans: list[tuple[float, float, float]] = []
    for st in range(0, max(0, len(samples_16k) - win + 1), hop):
        seg_a = abs_x[st:st + win]
        seg_d = diff_x[st:st + win]
        clip_frac = float((seg_a >= 0.985).mean())
        pop_max = float(seg_d.max()) if seg_d.size else 0.0
        if clip_frac >= 0.02 or pop_max >= 1.35:
            sev = min(1.0, max(clip_frac * 8.0, (pop_max - 1.1) / 0.9))
            clip_spans.append((st / SAMPLE_RATE, (st + win) / SAMPLE_RATE, sev))
    for s, e, sev in clip_spans:
        events.append({"type": "clipping", "start_s": s, "end_s": e, "severity": float(sev), "confidence": 0.95})

    # 2. Abnormal volume discontinuities strictly inside continuous speech segments
    rms_win, rms_hop = 400, 160  # 25ms win, 10ms hop
    for sp_s, sp_e in speech:
        if sp_e - sp_s < 0.20:
            continue
        i0 = int((sp_s + 0.05) * SAMPLE_RATE)
        i1 = int((sp_e - 0.05) * SAMPLE_RATE)
        if i1 - i0 < rms_win + 2 * rms_hop:
            continue
        segs = [samples_16k[k:k + rms_win] for k in range(i0, i1 - rms_win + 1, rms_hop)]
        db = np.array([20.0 * np.log10(max(float(np.sqrt(np.mean(s.astype(np.float64) ** 2))), 1e-6)) for s in segs])
        # Compare 3-frame rolling averages to avoid normal stop-consonant bursts.
        if len(db) >= 7:
            smooth = np.convolve(db, np.ones(3) / 3.0, mode="valid")
            step_db = np.abs(np.diff(smooth))
            for k in np.flatnonzero(step_db >= 14.0):
                t0 = (i0 + int(k) * rms_hop) / SAMPLE_RATE
                t1 = min(sp_e, t0 + 0.06)
                sev = min(1.0, float((step_db[k] - 12.0) / 16.0))
                events.append({
                    "type": "volume_jump", "start_s": float(t0), "end_s": float(t1),
                    "severity": sev, "confidence": 0.80, "delta_db": float(step_db[k]),
                })

    # 3. Abnormal repetition (localized via reliable CTC spans)
    rep_char_spans = find_repetition_spans(hyp_norm, edits) if hyp_norm else []
    for cs, ce in rep_char_spans:
        valid_ts = [timings[k] for k in range(cs, min(ce, len(timings))) if _reliable_span(timings[k], timing_confidence)]
        if valid_ts:
            events.append({
                "type": "repetition",
                "start_s": float(min(t.start_s for t in valid_ts)),
                "end_s": float(max(t.end_s for t in valid_ts)),
                "severity": 0.85,
                "confidence": float(min(t.confidence for t in valid_ts)),
            })

    # 4. Unexpected silence
    for s, e in anomalous_silence:
        sev = min(1.0, max(0.3, (e - s) / 1.5))
        events.append({"type": "unexpected_silence", "start_s": float(s), "end_s": float(e), "severity": sev, "confidence": 0.95})

    # 5. Tone- and stress-aware extreme F0 discontinuity detection
    # Mandarin tones routinely span 4-9 semitones across a syllable (~150-250ms); we ONLY flag
    # abrupt non-physiological jumps (>12 semitones within 20ms) accompanied by voicing instability
    # (filtering out octave halving/doubling artifacts via semitone check mod 12 proximity).
    times_f0, f0_hz, voicing = _estimate_f0_autocorr(samples_16k)
    if len(f0_hz) >= 3:
        voiced = (f0_hz > 0.0) & (voicing >= 0.55)
        for k in range(1, len(f0_hz) - 1):
            if voiced[k - 1] and voiced[k] and voiced[k + 1]:
                st_prev = abs(12.0 * np.log2(f0_hz[k] / f0_hz[k - 1]))
                st_next = abs(12.0 * np.log2(f0_hz[k + 1] / f0_hz[k]))
                # Ignore clean octave tracker flips (~12 +/- 1.2 semitones) if neighboring frames agree
                is_octave_err = abs(st_prev - 12.0) < 1.2 and abs(st_next - 12.0) < 1.2
                # Genuine glitch: sudden extreme spike (>13 semitones) NOT matching clean octave tracker flip
                if st_prev > 13.0 and not is_octave_err and min(voicing[k - 1], voicing[k]) < 0.85:
                    t0 = max(0.0, float(times_f0[k]) - 0.025)
                    t1 = min(duration, float(times_f0[k]) + 0.025)
                    sev = min(1.0, (st_prev - 13.0) / 10.0)
                    events.append({
                        "type": "pitch_glitch", "start_s": t0, "end_s": t1,
                        "severity": float(sev), "confidence": 0.65, "semitone_jump": float(st_prev),
                    })

    # 6. Abnormal syllable elongation (tolerant of natural phrase-final lengthening on last char)
    reliable_durs = [
        (idx, sp.end_s - sp.start_s, sp)
        for idx, sp in enumerate(timings)
        if _reliable_span(sp, timing_confidence)
    ]
    if len(reliable_durs) >= 3:
        med_dur = float(median(d for _, d, _ in reliable_durs))
        last_idx = reliable_durs[-1][0]
        for idx, dur_c, sp in reliable_durs:
            thresh = max(0.85, 3.5 * med_dur) if idx == last_idx else max(0.65, 2.8 * med_dur)
            if dur_c > thresh:
                sev = min(1.0, (dur_c - thresh) / max(0.35, thresh))
                events.append({
                    "type": "syllable_elongation",
                    "start_s": float(sp.start_s),
                    "end_s": float(sp.end_s),
                    "severity": float(sev),
                    "confidence": float(sp.confidence),
                    "char_duration_s": float(dur_c),
                    "median_char_duration_s": med_dur,
                })

    # Compute boundary onset/offset hard-clip indicators
    onset_clipped = bool(speech and len(samples_16k) >= 160 and abs(float(samples_16k[0])) > 0.25)
    offset_clipped = bool(speech and len(samples_16k) >= 160 and abs(float(samples_16k[-1])) > 0.25)

    # Aggregate defect-free acoustic quality score in [0, 1]
    weighted_pen = sum(ev["severity"] * ev["confidence"] * 0.25 for ev in events)
    defect_free_score = float(exp(-min(4.0, weighted_pen)))
    by_type = Counter(ev["type"] for ev in events)

    return {
        "events": events,
        "counts_by_type": dict(by_type),
        "defect_free_score": defect_free_score,
        "onset_clipped": onset_clipped,
        "offset_clipped": offset_clipped,
    }


def resolve_target_cpm_band(
    *,
    target_cpm: float | None = None,
    target_cpm_range: Sequence[float] | None = None,
    hsk_level: str | int | None = None,
    exam_type: str | None = None,
    default_target_cpm: float = 225.0,
) -> tuple[float, float, float]:
    """Resolve (cpm_min, cpm_target, cpm_max) from explicit metadata, HSK level, or task profile."""
    if target_cpm_range is not None and len(target_cpm_range) == 2:
        lo, hi = float(target_cpm_range[0]), float(target_cpm_range[1])
        mid = float(target_cpm) if target_cpm is not None else 0.5 * (lo + hi)
        return lo, mid, hi
    if target_cpm is not None:
        mid = float(target_cpm)
        return mid * 0.85, mid, mid * 1.15
    if hsk_level is not None:
        key = f"hsk{hsk_level}" if isinstance(hsk_level, int) else str(hsk_level).lower().strip()
        if key in HSK_TARGET_CPM_PROFILES:
            return HSK_TARGET_CPM_PROFILES[key]
    if exam_type is not None:
        key = str(exam_type).lower().strip()
        if key in HSK_TARGET_CPM_PROFILES:
            return HSK_TARGET_CPM_PROFILES[key]
    mid = float(default_target_cpm)
    return mid * 0.82, mid, mid * 1.18


def speaking_rate_measurements(
    edits: list[Edit],
    timings: list[TimeSpan | None],
    speech: list[tuple[float, float]],
    *,
    hyp_len: int,
    cpm_band: tuple[float, float, float],
    timing_confidence: float = 0.35,
    window_chars: int = 4,
    rate_centers: bool = False,
) -> dict[str, Any]:
    """Compute overall + active CPM, aligned-syllable local rate stability, elongation & rush scores."""
    cpm_min, cpm_tgt, cpm_max = cpm_band
    active_s = sum(b - a for a, b in speech)
    span_s = (speech[-1][1] - speech[0][0]) if speech else 0.0
    overall_cpm = (hyp_len * 60.0 / span_s) if span_s > 0 else 0.0
    active_cpm = (hyp_len * 60.0 / active_s) if active_s > 0 else 0.0

    # Aligned valid syllables (matched edits with reliable timestamps) prevent omission/repetition gaming.
    matched_spans: list[TimeSpan] = []
    positions = []
    for e in edits:
        if e.operation == "match" and e.hypothesis_index is not None and e.hypothesis_index < len(timings):
            sp = timings[e.hypothesis_index]
            if _reliable_span(sp, timing_confidence):
                matched_spans.append(sp)
                positions.append((e.reference_index,e.hypothesis_index))

    aligned_active_s = sum(max(1e-3, sp.end_s - sp.start_s) for sp in matched_spans)
    aligned_cpm = (len(matched_spans) * 60.0 / aligned_active_s) if aligned_active_s > 0.1 else None
    if rate_centers:
        # CTC timestamps often describe just the emission peak. Measure intervals instead.
        gaps = [((v.start_s+v.end_s)-(u.start_s+u.end_s))*.5
                if positions[k+1] == (positions[k][0]+1,positions[k][1]+1)
                and 0 <= v.start_s-u.end_s < .35 else None
                for k,(u,v) in enumerate(zip(matched_spans,matched_spans[1:]))]
        intervals = [x for x in gaps if x and x > 0]
        aligned_cpm = 60./fmean(intervals) if len(intervals)>=2 else None
    ref_cpm_for_score = aligned_cpm if aligned_cpm is not None else (active_cpm if active_cpm > 0 else overall_cpm)

    # Band-aware global rate score: inside [cpm_min, cpm_max] gets high score; outside decays smoothly.
    if ref_cpm_for_score <= 0:
        global_rate_score = 0.0
    elif cpm_min <= ref_cpm_for_score <= cpm_max:
        # Mild preference toward band center without penalizing natural range
        rel = abs(np.log(ref_cpm_for_score / cpm_tgt))
        global_rate_score = float(0.85 + 0.15 * exp(-0.5 * (rel / 0.12) ** 2))
    else:
        edge = cpm_min if ref_cpm_for_score < cpm_min else cpm_max
        rel_out = abs(np.log(ref_cpm_for_score / edge))
        global_rate_score = float(0.85 * exp(-0.5 * (rel_out / 0.22) ** 2))

    # Multi-syllable local rate stability, rush, and elongation
    win_cpms: list[float] = []
    rush_count = 0
    elong_count = 0
    if len(matched_spans) >= window_chars:
        for i in range(0, len(matched_spans) - window_chars + 1, max(1, window_chars // 2)):
            chunk = matched_spans[i:i + window_chars]
            # Only contiguous windows without big inter-char pause gaps (>0.35s)
            gaps_ok = all((chunk[k + 1].start_s - chunk[k].end_s) < 0.35 for k in range(len(chunk) - 1))
            if not gaps_ok:
                continue
            dur_w = sum(max(1e-3, s.end_s - s.start_s) for s in chunk)
            if dur_w <= 0.08:
                continue
            w_cpm = len(chunk) * 60.0 / dur_w
            if rate_centers:
                intervals = gaps[i:i+window_chars-1]
                if not intervals or not all(x and x>0 for x in intervals):
                    continue
                w_cpm = 60./fmean(intervals)
            win_cpms.append(w_cpm)
            if w_cpm > cpm_max * 1.35:
                rush_count += 1
            if w_cpm < cpm_min * 0.55:
                elong_count += 1

    if len(win_cpms) >= 2:
        cv = float(np.std(win_cpms) / max(1.0, float(np.mean(win_cpms))))
        stability_score = float(exp(-max(0.0, cv - 0.10) / 0.25))
    else:
        stability_score = 1.0 if aligned_cpm is not None else 0.0

    rush_score = float(exp(-0.45 * rush_count))
    elong_score = float(exp(-0.45 * elong_count))
    valid = bool(span_s > 0 and (aligned_cpm is not None or active_s > 0.2))

    # Preserve V1 scalar speaking_rate formula & provide V2 multi-factor score
    v1_rel = abs(np.log(overall_cpm / cpm_tgt)) if overall_cpm > 0 else float("inf")
    v1_speed = exp(-0.5 * (v1_rel / 0.25) ** 2) if isfinite(v1_rel) else 0.0
    v2_speed = (
        0.50 * global_rate_score
        + 0.20 * stability_score
        + 0.15 * rush_score
        + 0.15 * elong_score
    ) if valid else 0.0

    return {
        "speaking_rate_v1": float(v1_speed),
        "speaking_rate_v2": float(v2_speed),
        "speaking_rate_valid": valid,
        "overall_cpm": float(overall_cpm),
        "active_cpm": float(active_cpm),
        "aligned_cpm": float(aligned_cpm) if aligned_cpm is not None else None,
        "aligned_char_count": len(matched_spans),
        "target_cpm": float(cpm_tgt),
        "target_cpm_band": [float(cpm_min), float(cpm_max)],
        "local_rate_stability": float(stability_score),
        "rush_window_count": int(rush_count),
        "elongation_window_count": int(elong_count),
        "speech_span_s": float(span_s),
        "active_speech_s": float(active_s),
    }


def calibrate_speaker_similarity(
    raw_sim: float | None,
    *,
    active_speech_s: float,
    ref_rms_db: float | None = None,
    min_reliable_s: float = 0.8,
) -> dict[str, Any]:
    """Calibrate raw ERes2Net cosine similarity for short-utterance and reference-quality variance.

    Does NOT alter the rank ordering of equal-length good clips; down-weights reliability
    when active speech is too short (<0.8s) or reference audio RMS is abnormally weak.
    """
    if raw_sim is None or not isfinite(raw_sim):
        return {
            "speaker_raw": None,
            "speaker_calibrated": 0.0,
            "speaker_valid": False,
            "speaker_reliability": 0.0,
            "calibration_note": "embedding_unavailable",
        }
    sim = float(np.clip(raw_sim, -1.0, 1.0))
    if active_speech_s < 0.35:
        return {
            "speaker_raw": sim,
            "speaker_calibrated": max(0.0, sim),
            "speaker_valid": False,
            "speaker_reliability": 0.0,
            "calibration_note": "active_speech_too_short",
        }
    dur_rel = float(min(1.0, active_speech_s / max(min_reliable_s, 0.35)))
    ref_rel = 1.0
    if ref_rms_db is not None and ref_rms_db < -38.0:
        ref_rel = float(max(0.5, 1.0 + (ref_rms_db + 38.0) / 30.0))
    reliability = float(np.clip(dur_rel * ref_rel, 0.0, 1.0))
    # Gentle length shrinkage toward 0.5 baseline ONLY for sub-second clips to prevent short-clip noise spikes
    base = max(0.0, sim)
    calibrated = base if active_speech_s >= min_reliable_s else float(0.5 + reliability * (base - 0.5))
    return {
        "speaker_raw": sim,
        "speaker_calibrated": float(np.clip(calibrated, 0.0, 1.0)),
        "speaker_valid": True,
        "speaker_reliability": reliability,
        "calibration_note": "ok" if reliability >= 0.95 else "short_or_quiet_calibrated",
    }


def apply_critical_guard(score,cfg):
    """Re-evaluate only after acoustic annotation, retaining the original bounded guard."""
    result=evaluate_content_guard(score,cfg)
    score.update(content_guard_penalty=result.penalty,content_guard_triggered=result.triggered,
                 content_guard_breakdown=result.breakdown,content_guard_severe=result.is_severe)


def evaluate_content_guard(
    score_dict: Mapping[str, Any],
    cfg: ContentGuardConfig,
) -> ContentGuardResult:
    """Compute independent bounded content guard penalty (never drops negative RL candidates)."""
    if not cfg.enabled:
        return ContentGuardResult(penalty=0.0, triggered=[], breakdown={}, is_severe=False)

    flags = set(score_dict.get("severe_flags") or [])
    cer = float(score_dict.get("cer", 0.0))
    stopped = bool(score_dict.get("stopped", True))
    num_acc = score_dict.get("number_accuracy")

    breakdown: dict[str, float] = {}
    triggered: list[str] = []
    severe = False

    if cfg.severe_penalty and cer > cfg.severe_cer_threshold:
        scale = min(1.0, (cer - cfg.severe_cer_threshold) / max(1e-3, cfg.extreme_cer_threshold - cfg.severe_cer_threshold))
        pen = cfg.severe_cer_weight * (0.4 + 0.6 * scale)
        breakdown["severe_cer"] = -float(pen)
        triggered.append("severe_cer")
        severe = True

    if cfg.omission_penalty and "omission" in flags:
        breakdown["omission"] = -float(cfg.omission_weight)
        triggered.append("omission")
        severe = True

    if cfg.repetition_penalty and "repetition" in flags:
        breakdown["repetition"] = -float(cfg.repetition_weight)
        triggered.append("repetition")
        severe = True

    if cfg.boundary_missing_penalty and ("truncated_head" in flags or "truncated_tail" in flags):
        mult = int("truncated_head" in flags) + int("truncated_tail" in flags)
        breakdown["boundary_missing"] = -float(cfg.boundary_missing_weight * (0.5 * mult))
        triggered.append("boundary_missing")
        severe = True

    if cfg.number_error_penalty and num_acc is not None and float(num_acc) < 1.0:
        breakdown["number_error"] = -float(cfg.number_error_weight * (1.0 - float(num_acc)))
        triggered.append("number_error")
        if cfg.critical_content or float(num_acc) < 0.5:
            severe = True

    if cfg.critical_content and any(
            u["margin"] < 0 for u in score_dict.get("pronunciation_units",[]) if u["confidence"]>=.7):
        breakdown["pronunciation_error"]=-float(cfg.severe_cer_weight)
        triggered.append("pronunciation_error")
        severe=True

    if cfg.abnormal_stop_penalty and not stopped:
        breakdown["abnormal_stop"] = -float(cfg.abnormal_stop_weight)
        triggered.append("abnormal_stop")
        severe = True

    total = max(-float(cfg.max_total_penalty), sum(breakdown.values()))
    return ContentGuardResult(
        penalty=float(total),
        triggered=triggered,
        breakdown=breakdown,
        is_severe=severe,
    )


def calibrate_content_guard_thresholds(
    candidate_scores: Sequence[Mapping[str, Any]],
    *,
    cer_quantile: float = 0.90,
    min_severe_cer: float = 0.15,
    max_severe_cer: float = 0.40,
) -> dict[str, float]:
    """Calibrate content-guard thresholds from real pilot/candidate rollout statistics."""
    cers = sorted(float(s["cer"]) for s in candidate_scores if "cer" in s and isfinite(float(s["cer"])))
    if not cers:
        return {"severe_cer_threshold": 0.25, "extreme_cer_threshold": 0.50}
    nonzero = [c for c in cers if c > 0.0]
    if nonzero:
        q_val = float(np.quantile(nonzero, cer_quantile))
        severe_th = float(np.clip(q_val, min_severe_cer, max_severe_cer))
    else:
        severe_th = 0.20
    return {
        "severe_cer_threshold": round(severe_th, 4),
        "extreme_cer_threshold": round(max(severe_th + 0.15, min(0.60, severe_th * 2.0)), 4),
        "observed_nonzero_cer_rate": round(len(nonzero) / len(cers), 4),
    }


class SpeakerVerifier:
    """Wrapper for sherpa-onnx speaker embedding models (ERes2Net for training, CAM++ for eval)."""

    def __init__(self, model_path: Path, threads: int = 2):
        import sherpa_onnx

        self.model_path = Path(model_path).resolve()
        if not self.model_path.is_file():
            raise FileNotFoundError(f"Speaker model not found: {self.model_path}")
        self.extractor = sherpa_onnx.SpeakerEmbeddingExtractor(
            sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                model=str(self.model_path), num_threads=threads, provider="cpu"
            )
        )
        self._ref_cache: dict[str, np.ndarray] = {}
        self._ref_rms_db_cache: dict[str, float] = {}

    def embedding(self, samples_16k: np.ndarray) -> np.ndarray | None:
        stream = self.extractor.create_stream()
        stream.accept_waveform(SAMPLE_RATE, samples_16k)
        stream.input_finished()
        if not self.extractor.is_ready(stream):
            return None
        vec = np.asarray(self.extractor.compute(stream), dtype=np.float64)
        norm = float(np.linalg.norm(vec))
        if not np.isfinite(norm) or norm <= 1e-12:
            return None
        return vec / norm

    def reference_embedding(self, wav_path: str | Path) -> np.ndarray:
        key = str(Path(wav_path).resolve())
        if key not in self._ref_cache:
            sr, wav = wavfile.read(key)
            s16 = mono_16k(wav, sr)
            rms = float(np.sqrt(np.mean(s16.astype(np.float64) ** 2)))
            self._ref_rms_db_cache[key] = float(20.0 * np.log10(max(rms, 1e-6)))
            emb = self.embedding(s16)
            if emb is None:
                raise ValueError(f"Failed to embed reference speaker audio: {key}")
            self._ref_cache[key] = emb
        return self._ref_cache[key]

    def reference_rms_db(self, wav_path: str | Path) -> float | None:
        key = str(Path(wav_path).resolve())
        if key not in self._ref_rms_db_cache:
            self.reference_embedding(wav_path)
        return self._ref_rms_db_cache.get(key)

    def cosine(self, samples_16k: np.ndarray, ref_wav_path: str | Path) -> float | None:
        emb = self.embedding(samples_16k)
        if emb is None:
            return None
        ref = self.reference_embedding(ref_wav_path)
        return float(np.clip(float(ref @ emb), -1.0, 1.0))


def independent_defects(events):
    return [ev for ev in events if ev["type"] not in
            {"unexpected_silence", "syllable_elongation", "repetition"}]


class RewardScorer:
    """Unified CPU reward scorer for GROW, LoCA, Multi-Reward LoCA, DiffusionNFT, and HSK RL."""

    def __init__(
        self,
        *,
        root: str | Path | None = None,
        asr_dir: str | Path | None = None,
        speaker_model: str | Path | None = None,
        vad_model: str | Path | None = None,
        use_vad: bool = True,
        use_mos: bool = False,
        threads: int = 2,
        default_target_cpm: float = 225.0,
        timing_confidence: float = 0.35,
        reward_profile: str = "v1",
        content_guard: ContentGuardConfig | Mapping[str, Any] | None = None,
    ):
        self.rate_centers = False
        self.exclusive_defects = False
        self.root = Path(root) if root is not None else DEFAULT_ROOT
        eval_root = self.root / "model/evaluation-model"
        self.asr_dir = Path(asr_dir) if asr_dir else (eval_root / "CER" / ASR_DIR_NAME)
        self.speaker_model = (
            Path(speaker_model) if speaker_model else (eval_root / "音色评测模型/eres2net_base.onnx")
        )
        self.vad_model = (
            Path(vad_model)
            if vad_model
            else (self.root / "experiments/rl-ming/exam_models/silero_vad_v5.1.2.onnx")
        )
        self.threads = int(threads)
        self.default_target_cpm = float(default_target_cpm)
        self.timing_confidence = float(timing_confidence)
        self.use_vad = bool(use_vad)
        self.use_mos = bool(use_mos)
        self.reward_profile = str(reward_profile)
        self.content_guard_cfg = (
            content_guard if isinstance(content_guard, ContentGuardConfig)
            else ContentGuardConfig.from_dict(content_guard)
        )

        self.asr = SenseVoiceCTC(
            self.asr_dir / "model.int8.onnx", self.asr_dir / "tokens.txt", threads=self.threads
        )
        self.speaker = SpeakerVerifier(self.speaker_model, threads=self.threads)
        self.vad = SileroVAD(self.vad_model) if (self.use_vad and self.vad_model.is_file()) else None
        self._mos = None
        if self.use_mos:
            self._init_mos()

    def _init_mos(self):
        import torch
        from distillmos import ConvTransformerSQAModel
        from distillmos.sqa import DEFAULT_WEIGHTS_CHKPT

        with torch.random.fork_rng(devices=[]):
            model = ConvTransformerSQAModel(load_weights=False)
        state = torch.load(DEFAULT_WEIGHTS_CHKPT, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        model.cpu().eval()
        self._mos = model

    def _mos_score(self, samples_16k: np.ndarray) -> float | None:
        if self._mos is None:
            return None
        import torch

        with torch.inference_mode():
            val = float(self._mos(torch.from_numpy(samples_16k)[None]).item())
        return val if isfinite(val) else None

    def score(
        self,
        waveform: np.ndarray,
        sr: int,
        text: str,
        reference_wav: str | Path,
        *,
        stopped: bool = True,
        target_cpm: float | None = None,
        target_cpm_range: Sequence[float] | None = None,
        hsk_level: str | int | None = None,
        exam_type: str | None = None,
        pause_targets: list[dict] | None = None,
    ) -> dict[str, Any]:
        ref_norm = normalize_text(text)
        if not ref_norm:
            raise ValueError("Reference text contains no scorable characters")
        duration = float(len(waveform)) / float(sr) if len(waveform) else 0.0
        flags: list[str] = [] if stopped else ["generation_cap"]
        try:
            samples = mono_16k(waveform, sr)
        except ValueError:
            samples = None
            flags.append("all_silence")

        transcript, timings = "", []
        speech: list[tuple[float, float]] = []
        energy: list[tuple[float, float]] = []
        sim_val: float | None = None
        ref_rms_db: float | None = None
        mos: float | None = None

        if samples is not None:
            energy = energy_regions(samples)
            if not energy:
                flags.append("all_silence")
            else:
                if self.vad is not None:
                    vad_reg = self.vad.regions(samples)
                    buffered = [(max(0.0, a - 0.064), min(duration, b + 0.064)) for a, b in vad_reg]
                    inter = _intersect_regions(_merge_regions(buffered), energy)
                    for s, e in inter:
                        if speech and s - speech[-1][1] < 0.08:
                            speech[-1] = (speech[-1][0], e)
                        else:
                            speech.append((s, e))
                else:
                    speech = list(energy)
                if not speech:
                    flags.append("no_speech")
                transcript, timings = self.asr.transcribe(samples)
                sim_val = self.speaker.cosine(samples, reference_wav)
                ref_rms_db = self.speaker.reference_rms_db(reference_wav)
                if self._mos is not None and speech:
                    s0 = int(speech[0][0] * SAMPLE_RATE)
                    e0 = ceil(speech[-1][1] * SAMPLE_RATE)
                    mos = self._mos_score(samples[s0:e0])

        hyp_norm = normalize_text(transcript)
        edits = minimum_edits(ref_norm, hyp_norm)
        counts = Counter(e.operation for e in edits)
        cer = (counts["substitute"] + counts["delete"] + counts["insert"]) / len(ref_norm)
        content_score = max(0.0, 1.0 - cer)
        if cer > 0.50:
            flags.append("high_cer")
        del_runs = [len(list(g)) for op, g in groupby(edits, key=lambda e: e.operation) if op == "delete"]
        if max(del_runs, default=0) >= self.content_guard_cfg.min_omission_run:
            flags.append("omission")
        truncated_tail = len(edits) >= 2 and all(e.operation == "delete" for e in edits[-2:])
        truncated_head = len(edits) >= 2 and all(e.operation == "delete" for e in edits[:2])
        if truncated_tail:
            flags.append("truncated_tail")
        if truncated_head:
            flags.append("truncated_head")
        if _has_repetition(hyp_norm, edits):
            flags.append("repetition")

        leading, gaps, trailing = silence_regions(speech, duration)
        p_targets = _pause_targets(text, pause_targets or [], len(ref_norm), exam_type=exam_type)
        _, energy_gaps, energy_tail = silence_regions(energy, duration)

        # Preliminary pause pass to separate allowed pauses from confirmed anomalous silence
        prelim_pause = pause_measurements(
            p_targets, edits, timings, gaps, confidence=self.timing_confidence,
            leading_s=leading, trailing_s=trailing,
            truncated_head=truncated_head, truncated_tail=truncated_tail,
        )
        allowed = {
            r["gap_s"] for r in prelim_pause["pause_observations"]
            if r["gap_s"] is not None and r["duration_s"] <= r["max_s"] + 0.10
        }
        confirmed_gaps = _intersect_regions([g for g in gaps if g not in allowed], energy_gaps)
        anomalous_silence: list[tuple[float, float]] = [
            (a + 0.30, b - 0.30) for a, b in confirmed_gaps if (b - a) >= 1.50
        ]
        if anomalous_silence:
            flags.append("internal_silence")
        measured_tail = min(trailing, energy_tail)
        if measured_tail >= 1.20:
            flags.append("trailing_silence")
            anomalous_silence.append((duration - measured_tail + 0.30, duration))

        # Acoustic defect detection (independent of Distill-MOS)
        if samples is not None:
            defect_info = detect_acoustic_defects(
                samples, speech, edits, timings, anomalous_silence,
                timing_confidence=self.timing_confidence, hyp_norm=hyp_norm,
            )
        else:
            defect_info = {
                "events": [], "counts_by_type": {}, "defect_free_score": 0.0,
                "onset_clipped": False, "offset_clipped": False,
            }

        pause_info = pause_measurements(
            p_targets, edits, timings, gaps, confidence=self.timing_confidence,
            leading_s=leading, trailing_s=trailing,
            truncated_head=truncated_head, truncated_tail=truncated_tail,
            onset_clipped=defect_info["onset_clipped"],
            offset_clipped=defect_info["offset_clipped"],
        )

        # Speaking rate (overall + active + aligned multi-syllable stability)
        cpm_band = resolve_target_cpm_band(
            target_cpm=target_cpm, target_cpm_range=target_cpm_range,
            hsk_level=hsk_level, exam_type=exam_type,
            default_target_cpm=self.default_target_cpm,
        )
        rate_info = speaking_rate_measurements(
            edits, timings, speech, hyp_len=len(hyp_norm),
            cpm_band=cpm_band, timing_confidence=self.timing_confidence, rate_centers=self.rate_centers,
        )

        # Speaker calibration
        spk_cal = calibrate_speaker_similarity(
            sim_val, active_speech_s=rate_info["active_speech_s"], ref_rms_db=ref_rms_db,
        )
        sim = float(sim_val) if sim_val is not None else 0.0

        # Avoid counting the same explicit event in two different reward channels.
        # Keep complete events for auditing. MOS remains an independent proxy.
        natural_events = defect_info["events"]
        if self.exclusive_defects:
            natural_events = independent_defects(natural_events)
            if samples is not None:
                mass = sum(e["severity"]*e["confidence"]*.25 for e in natural_events)
                defect_info["defect_free_score"] = exp(-min(4., mass))

        # Global naturalness: Distill-MOS (machine proxy) + independent acoustic defect score
        mos_norm = float(np.clip((mos - 1.0) / 4.0, 0.0, 1.0)) if mos is not None else None
        if mos_norm is not None:
            naturalness_v2 = float(0.75 * mos_norm + 0.25 * defect_info["defect_free_score"])
            naturalness_valid = True
        elif samples is not None and speech:
            naturalness_v2 = float(defect_info["defect_free_score"])
            naturalness_valid = True
        else:
            naturalness_v2 = 0.0
            naturalness_valid = False

        num_acc, num_spans = _number_accuracy(text, transcript, ordered=self.content_guard_cfg.critical_content)
        use_v2 = self.reward_profile == "quality_first"

        result: dict[str, Any] = {
            "cer": float(cer),
            "cer_reward": float(content_score),
            "content": float(content_score),
            "speaker": float(spk_cal["speaker_calibrated"] if use_v2 else max(0.0, sim)),
            "speaker_raw": spk_cal["speaker_raw"],
            "speaker_calibrated": float(spk_cal["speaker_calibrated"]),
            "speaker_reliability": float(spk_cal["speaker_reliability"]),
            "sim": float(sim),
            "speaking_rate": float(rate_info["speaking_rate_v2"] if use_v2 else rate_info["speaking_rate_v1"]),
            "speaking_rate_v1": float(rate_info["speaking_rate_v1"]),
            "speaking_rate_v2": float(rate_info["speaking_rate_v2"]),
            "prosody": float(pause_info["prosody_v2"] if use_v2 else pause_info["pause"]),
            "prosody_v2": float(pause_info["prosody_v2"]),
            "pause": float(pause_info["pause"]),
            "naturalness": float(naturalness_v2 if use_v2 else (mos_norm if mos_norm is not None else 0.0)),
            "naturalness_v2": float(naturalness_v2),
            "mos": mos,
            "mos_is_machine_proxy": True,
            "acoustic_defect_free_score": float(defect_info["defect_free_score"]),
            "acoustic_defects": natural_events,
            "all_acoustic_events": defect_info["events"],
            "acoustic_defect_counts": defect_info["counts_by_type"],
            "number_accuracy": num_acc,
            "number_spans": num_spans,
            "number_reward": float(num_acc) if num_acc is not None else float(content_score),
            # Valid masks for robust normalization (missing/unreliable never treated as zero score).
            "reward_valid": {
                "cer": bool(samples is not None),
                "content": bool(samples is not None),
                "speaker": bool(spk_cal["speaker_valid"]),
                "prosody": bool(pause_info["prosody_valid"]),
                "naturalness": bool(naturalness_valid),
                "speaking_rate": bool(rate_info["speaking_rate_valid"]),
                "number": bool(num_acc is not None),
            },
            # Honest missingness: verified context G2P + acoustic phoneme verifier not installed.
            "polyphone_available": False,
            "polyphone_accuracy": None,
            "transcript": transcript,
            "normalized_transcript": hyp_norm,
            "reference_normalized": ref_norm,
            "substitutions": int(counts["substitute"]),
            "deletions": int(counts["delete"]),
            "insertions": int(counts["insert"]),
            "characters": len(ref_norm),
            "edits": [asdict(e) for e in edits],
            "character_timestamps": [asdict(s) if s is not None else None for s in timings],
            "speech_regions_s": speech,
            "energy_regions_s": energy,
            "anomalous_silence": anomalous_silence,
            "duration_s": duration,
            "speech_span_s": rate_info["speech_span_s"],
            "active_speech_s": rate_info["active_speech_s"],
            "overall_cpm": rate_info["overall_cpm"],
            "active_cpm": rate_info["active_cpm"],
            "aligned_cpm": rate_info["aligned_cpm"],
            "aligned_char_count": rate_info["aligned_char_count"],
            "target_cpm": rate_info["target_cpm"],
            "rate_centers": self.rate_centers,
            "target_cpm_band": rate_info["target_cpm_band"],
            "local_rate_stability": rate_info["local_rate_stability"],
            "leading_silence_s": leading,
            "trailing_silence_s": trailing,
            "internal_pause_intervals_s": gaps,
            "pause_observations": pause_info["pause_observations"],
            "unexpected_pause_intervals_s": pause_info["unexpected_pause_intervals_s"],
            "pause_coverage": pause_info["pause_coverage"],
            "expected_pause_hit_rate": pause_info["expected_pause_hit_rate"],
            "pause_duration_score": pause_info["pause_duration_score"],
            "unexpected_silence_score": pause_info["unexpected_silence_score"],
            "boundary_truncation_score": pause_info["boundary_truncation_score"],
            "exam_norm_score": pause_info["exam_norm_score"],
            "severe_flags": flags,
            "severe": bool(flags),
            "stopped": bool(stopped),
        }

        cg = evaluate_content_guard(result, self.content_guard_cfg)
        result["content_guard_penalty"] = cg.penalty
        result["content_guard_triggered"] = cg.triggered
        result["content_guard_breakdown"] = cg.breakdown
        result["content_guard_severe"] = cg.is_severe
        return result
