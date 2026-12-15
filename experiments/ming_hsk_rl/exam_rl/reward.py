"""CPU exam rewards and time-local feedback for continuous Ming rollouts."""

from collections import Counter
from dataclasses import asdict, dataclass
from functools import cached_property
from hashlib import file_digest
from itertools import groupby
from math import ceil, exp, floor, isfinite
from pathlib import Path
from statistics import fmean
from unicodedata import normalize

import numpy as np
from scipy.io import wavfile
from scipy.special import logsumexp

if __package__ and "." in __package__:
    from ..rewards import mono_16k, normalize_text
else:  # Support running exam_rl from the experiment directory.
    from rewards import mono_16k, normalize_text


SAMPLE_RATE = 16000
WEIGHTS = {"content": .40, "sim": .20, "speed": .20, "pause": .15, "naturalness": .05}
ASR_DIR = "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17"
VAD_MODEL = "silero_vad_v5.1.2.onnx"
PUNCTUATION_PAUSES = {
    "、": (.06, .32), ",": (.12, .50), ":": (.12, .55),
    ";": (.16, .60), "。": (.20, .80), ".": (.20, .80),
    "?": (.20, .80), "!": (.20, .80), "…": (.15, .65),
}


@dataclass(frozen=True)
class RewardConfig:
    minimum_timing_confidence: float = .35
    max_cer: float = .50
    omission_chars: int = 2
    trailing_silence_s: float = 1.20
    internal_silence_s: float = 1.50
    unexpected_pause_s: float = .24
    speed_log_tolerance: float = .25

    def __post_init__(self):
        if not 0 < self.minimum_timing_confidence <= 1 or not 0 <= self.max_cer <= 1:
            raise ValueError("Invalid confidence or CER threshold")
        if not isinstance(self.omission_chars, int) or self.omission_chars < 1:
            raise ValueError("omission_chars must be a positive integer")
        tolerances = (self.trailing_silence_s, self.internal_silence_s,
                      self.unexpected_pause_s, self.speed_log_tolerance)
        if any(not isfinite(value) or value <= 0 for value in tolerances):
            raise ValueError("Silence, pause, and speed thresholds must be positive")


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


def normalize_content(text):
    """Use the manifest's character index convention after width normalization."""
    return normalize_text(normalize("NFKC", text).casefold())


def minimum_edits(reference, hypothesis):
    """Character edit path with the existing CER counter's tie order."""
    m, n = len(reference), len(hypothesis)
    cost = np.zeros((m + 1, n + 1), dtype=np.int32)
    choices = np.zeros((m + 1, n + 1), dtype=np.uint8)
    cost[:, 0] = np.arange(m + 1)
    cost[0, :] = np.arange(n + 1)
    choices[1:, 0] = 1
    choices[0, 1:] = 2
    for i, expected in enumerate(reference, 1):
        for j, spoken in enumerate(hypothesis, 1):
            diagonal = cost[i - 1, j - 1] + (expected != spoken)
            deletion = cost[i - 1, j] + 1
            insertion = cost[i, j - 1] + 1
            if diagonal <= deletion and diagonal <= insertion:
                cost[i, j] = diagonal
            elif deletion <= insertion:
                cost[i, j], choices[i, j] = deletion, 1
            else:
                cost[i, j], choices[i, j] = insertion, 2

    edits = []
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
            operation = "match" if reference[i] == hypothesis[j] else "substitute"
            edits.append(Edit(operation, i, j))
    return edits[::-1]


def critical_text_measurements(critical_spans, reference, hypothesis, edits):
    """Audit scripted critical words and repeated phrases against the ASR edit path."""
    matches = {edit.reference_index: edit.hypothesis_index for edit in edits
               if edit.operation == "match"}
    observations = []
    for span in critical_spans:
        pattern = normalize_content(span["text"])
        if not pattern or pattern not in reference:
            raise ValueError(f"Critical span is missing from the spoken text: {span}")
        expected = span.get("count", reference.count(pattern))
        matched = 0
        cursor = reference.find(pattern)
        while cursor >= 0:
            stop = cursor + len(pattern)
            first = matches.get(cursor)
            if first is not None and all(matches.get(i) == first + i - cursor
                                         for i in range(cursor, stop)):
                matched += 1
            cursor = reference.find(pattern, stop)
        recognized = hypothesis.count(pattern)
        observations.append({**span, "expected_count": expected, "matched_count": matched,
                             "recognized_count": recognized,
                             "ok": matched == recognized == expected})
    return observations


def ctc_align(logits, token_ids, *, blank_id):
    """Viterbi forced alignment with CTC blank and repeated-token transitions."""
    frames = logits.shape[0]
    if not frames or not len(token_ids):
        return []
    states = np.full(2 * len(token_ids) + 1, blank_id, dtype=int)
    states[1::2] = token_ids
    skip = np.zeros(len(states), dtype=bool)
    skip[3::2] = states[3::2] != states[1:-2:2]
    backtrack = np.zeros((frames, len(states)), dtype=np.uint8)
    previous = np.full(len(states), -np.inf)
    previous[:2] = logits[0, states[:2]]
    for frame in range(1, frames):
        candidates = np.stack([
            previous, np.r_[-np.inf, previous[:-1]],
            np.where(skip, np.r_[-np.inf, -np.inf, previous[:-2]], -np.inf),
        ])
        backtrack[frame] = candidates.argmax(axis=0)
        previous = candidates.max(axis=0) + logits[frame, states]

    final = len(states) - 2 + int(previous[-1] > previous[-2])
    if not np.isfinite(previous[final]):
        return []
    path = np.zeros(frames, dtype=int)
    for frame in range(frames - 1, -1, -1):
        path[frame] = final
        final -= backtrack[frame, final]

    aligned = []
    for state in range(1, len(states), 2):
        indices = np.flatnonzero(path == state)
        start, end = int(indices[0]), int(indices[-1]) + 1
        block = logits[start:end]
        confidence = np.exp(block[:, states[state]] - logsumexp(block, axis=1)).mean()
        aligned.append((start, end, float(confidence)))
    return aligned


class _SenseVoice:
    def __init__(self, model, tokens, threads):
        import kaldi_native_fbank as fbank

        self.fbank = fbank
        self.session = _cpu_session(model, threads)
        metadata = self.session.get_modelmeta().custom_metadata_map
        if metadata.get("model_type") != "sense_voice_ctc":
            raise ValueError(f"Expected SenseVoiceSmall CTC ONNX metadata in {model}")
        self.blank = int(metadata.get("blank_id", 0))
        self.window = int(metadata["lfr_window_size"])
        self.shift = int(metadata["lfr_window_shift"])
        self.fft_scale = 1 if int(metadata["normalize_samples"]) else 32768
        self.language = np.array([metadata["lang_zh"]], dtype=np.int32)
        self.text_norm = np.array([metadata["without_itn"]], dtype=np.int32)
        self.negative_mean = np.fromstring(metadata["neg_mean"], sep=",", dtype=np.float32)
        self.inv_stddev = np.fromstring(metadata["inv_stddev"], sep=",", dtype=np.float32)
        self.tokens = {}
        for line in tokens.read_text(encoding="utf-8").splitlines():
            if line:
                symbol, index = line.rsplit(" ", 1)
                self.tokens[int(index)] = symbol
        self.fbank_options = fbank.FbankOptions()
        self.fbank_options.frame_opts.dither = 0
        self.fbank_options.frame_opts.window_type = "hamming"
        self.fbank_options.frame_opts.snip_edges = True
        self.fbank_options.mel_opts.num_bins = 80
        self.fbank_options.mel_opts.high_freq = 0

    def transcribe(self, samples):
        fbank = self.fbank.OnlineFbank(self.fbank_options)
        fbank.accept_waveform(SAMPLE_RATE, (samples * self.fft_scale).tolist())
        fbank.input_finished()
        if fbank.num_frames_ready == 0:
            return "", []
        features = np.array(
            [fbank.get_frame(i) for i in range(fbank.num_frames_ready)], dtype=np.float32,
        )
        # Match the published export: 7-frame context sampled every 6 fbank frames.
        centers = np.arange(0, len(features), self.shift)[:, None]
        offsets = np.arange(self.window) - (self.window - 1) // 2
        indices = np.clip(centers + offsets, 0, len(features) - 1)
        stacked = features[indices].reshape(len(centers), -1)
        stacked = (stacked + self.negative_mean) * self.inv_stddev
        outputs = self.session.run(None, {
            "x": stacked[None, :, :],
            "x_length": np.array([len(stacked)], dtype=np.int32),
            "language": self.language, "text_norm": self.text_norm,
        })
        # The four prepended language/emotion/event/ITN states carry no audio.
        logits = outputs[0][0, 4:]
        token_ids = [int(token) for token, _ in groupby(logits.argmax(axis=-1))
                     if token != self.blank]
        token_text = [self.tokens[token] for token in token_ids]
        symbols = ["" if token.startswith("<") and token.endswith(">") else token
                   for token in token_text]
        transcript = "".join(symbols).replace("▁", " ").strip()
        aligned = ctc_align(logits, token_ids, blank_id=self.blank)
        if not aligned:
            return transcript, [None] * len(normalize_content(transcript))

        frame_s = self.shift * .010
        duration = len(samples) / SAMPLE_RATE
        timings = []
        for symbol, (first, last, confidence) in zip(symbols, aligned, strict=True):
            count = len(normalize_content(symbol))
            if not count:
                continue
            # CTC frames are centered at 12.5 ms + 60 ms * frame index.
            start = max(0.0, .0125 + frame_s * (first - .5))
            end = min(duration, .0125 + frame_s * (last - .5))
            edges = np.linspace(start, end, num=count + 1)
            timings.extend(TimeSpan(float(a), float(b), confidence)
                           for a, b in zip(edges[:-1], edges[1:]))
        if len(timings) != len(normalize_content(transcript)):
            timings = [None] * len(normalize_content(transcript))
        return transcript, timings


def _cpu_session(path, threads):
    import onnxruntime

    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    return onnxruntime.InferenceSession(
        str(path), sess_options=options, providers=["CPUExecutionProvider"],
    )


class _SileroVAD:
    """Silero official v5.1.2 ONNX on 512-sample windows at 16 kHz."""

    def __init__(self, model):
        self.session = _cpu_session(model, 1)

    def regions(self, samples):
        chunk = 512
        state = np.zeros((2, 1, 128), dtype=np.float32)
        context = np.zeros((1, 64), dtype=np.float32)
        rate = np.array(SAMPLE_RATE, dtype=np.int64)
        padded = np.pad(samples, (0, -len(samples) % chunk)).reshape(-1, chunk)
        start = quiet = None
        regions = []
        for frame, window in enumerate(padded):
            inputs = np.concatenate((context, window[None, :]), axis=1)
            output, state = self.session.run(None, {"input": inputs, "state": state, "sr": rate})
            probability = output.item()
            context = inputs[:, -64:]
            if probability >= .50:
                quiet = None
                if start is None:
                    start = frame
            elif start is not None and probability < .35:
                if quiet is None:
                    quiet = frame
                if frame - quiet >= 3:
                    if quiet - start >= 3:
                        regions.append((start * chunk / SAMPLE_RATE, quiet * chunk / SAMPLE_RATE))
                    start = quiet = None
        if start is not None and len(samples) - start * chunk >= 3 * chunk:
            regions.append((start * chunk / SAMPLE_RATE, len(samples) / SAMPLE_RATE))
        return regions


def _energy_regions(samples):
    window, hop = 800, 320
    starts = np.arange(0, len(samples), hop)
    ends = np.minimum(starts + window, len(samples))
    power = np.r_[0, np.cumsum(samples.astype(np.float64) ** 2)]
    rms = np.sqrt(np.maximum(0, power[ends] - power[starts]) / (ends - starts))
    limit = np.clip(.15 * np.percentile(rms, 95), .0003, .003)
    active = rms > limit
    begin = np.flatnonzero(active & ~np.r_[False, active[:-1]])
    finish = np.flatnonzero(active & ~np.r_[active[1:], False])
    return _merge_regions([(starts[i] / SAMPLE_RATE, ends[j] / SAMPLE_RATE)
                           for i, j in zip(begin, finish, strict=True)])


def _merge_regions(regions):
    merged = []
    for start, end in sorted(regions):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        elif start < end:
            merged.append((start, end))
    return merged


def _intersect_regions(first, second):
    intersections = []
    i = j = 0
    while i < len(first) and j < len(second):
        a, b = first[i]
        c, d = second[j]
        if max(a, c) < min(b, d):
            intersections.append((max(a, c), min(b, d)))
        i += b <= d
        j += d <= b
    return intersections


def silence_regions(speech, duration_s):
    """Leading seconds, internal intervals and trailing seconds from speech spans."""
    if not speech:
        return duration_s, [], 0.0
    gaps = [(left[1], right[0]) for left, right in zip(speech, speech[1:])]
    return speech[0][0], gaps, max(0.0, duration_s - speech[-1][1])


def _generation_speech(energy, vad, duration):
    # Quiet-energy cuts correct Silero's hangover at boundaries. The neural VAD
    # filters non-speech energy. Merge offsets below 80 ms for CPM and pauses.
    buffered = [(max(0., a - .064), min(duration, b + .064)) for a, b in vad]
    speech = _intersect_regions(_merge_regions(buffered), energy)
    intervals = []
    for start, end in speech:
        if intervals and start - intervals[-1][1] < .08:
            intervals[-1] = (intervals[-1][0], end)
        else:
            intervals.append((start, end))
    return intervals


def _trim_speech(samples, speech):
    start = int(speech[0][0] * SAMPLE_RATE)
    end = ceil(speech[-1][1] * SAMPLE_RATE)
    return samples[start:end]


def _reliable(span, threshold):
    return (span is not None and 0 <= span.start_s < span.end_s
            and isfinite(span.end_s) and threshold <= span.confidence <= 1)


def _pause_targets(text, configured, characters):
    targets = {}
    after = 0
    normalized = normalize("NFKC", text).casefold()
    for index, symbol in enumerate(normalized):
        after += len(normalize_text(symbol))
        if symbol not in PUNCTUATION_PAUSES or not 0 < after < characters:
            continue
        if symbol in ".," and index and index + 1 < len(normalized):
            if normalized[index - 1].isdigit() and normalized[index + 1].isdigit():
                continue
        low, high = PUNCTUATION_PAUSES[symbol]
        old = targets.get(after, {})
        if high > old.get("max_s", 0):
            targets[after] = {"after_char": after, "min_s": low, "max_s": high,
                              "source": "punctuation"}
    for target in configured:
        after, low, high = target["after_char"], float(target["min_s"]), float(target["max_s"])
        if not isinstance(after, int) or not 0 < after < characters or not 0 <= low <= high < np.inf:
            raise ValueError(f"Invalid pause target: {target}")
        targets[after] = {"after_char": after, "min_s": low, "max_s": high,
                          "source": "manifest"}
    return [targets[after] for after in sorted(targets)]


def pause_measurements(targets, edits, timings, gaps, *, confidence=.35, unexpected_s=.24):
    """Measure only VAD gaps bracketed by reliable, aligned character neighbors."""
    reference_to_spoken = {edit.reference_index: edit.hypothesis_index for edit in edits
                           if edit.reference_index is not None and edit.hypothesis_index is not None}
    unused = set(range(len(gaps)))
    observations = []
    for target in targets:
        after = target["after_char"]
        i, j = reference_to_spoken.get(after - 1), reference_to_spoken.get(after)
        observed = None
        observed_gap = None
        if i is not None and j == i + 1:
            left, right = timings[i], timings[j]
            if _reliable(left, confidence) and _reliable(right, confidence):
                a = (left.start_s + left.end_s) / 2
                b = (right.start_s + right.end_s) / 2
                between = [k for k in sorted(unused) if a <= sum(gaps[k]) / 2 <= b]
                observed = 0.0
                if between:
                    selected = max(between, key=lambda k: gaps[k][1] - gaps[k][0])
                    unused.remove(selected)
                    observed_gap = gaps[selected]
                    observed = observed_gap[1] - observed_gap[0]
        if observed is None:
            quality = 0.0
        else:
            error = max(target["min_s"] - observed, observed - target["max_s"], 0.0)
            quality = exp(-error / .15)
        observations.append({**target, "duration_s": observed, "gap_s": observed_gap,
                             "score": quality})
    unexpected = [gaps[k] for k in sorted(unused) if gaps[k][1] - gaps[k][0] > unexpected_s]
    excess = max((b - a - unexpected_s for a, b in unexpected), default=0.0)
    expected_score = fmean(row["score"] for row in observations) if observations else 1.0
    measurable = any(_reliable(span, confidence) for span in timings)
    return {
        "pause": expected_score * exp(-excess / .4) if measurable else 0.0,
        "pause_observations": observations,
        "pause_coverage": (sum(row["duration_s"] is not None for row in observations) / len(targets)
                           if targets else float(measurable)),
        "unexpected_pause_intervals_s": unexpected,
    }


def _neighbor_span(left, right):
    """Locate a deletion boundary using LoCA's 80 ms fallback."""
    if left is not None and right is not None:
        if left.end_s < right.start_s:
            return TimeSpan(left.end_s, right.start_s, min(left.confidence, right.confidence))
        center = (left.end_s + right.start_s) / 2
        return TimeSpan(max(left.start_s, center - .04), min(right.end_s, center + .04),
                        min(left.confidence, right.confidence))
    if right is not None:
        return TimeSpan(right.start_s, min(right.end_s, right.start_s + .08), right.confidence)
    if left is not None:
        return TimeSpan(max(left.start_s, left.end_s - .08), left.end_s, left.confidence)
    return None


def build_patch_credit(edits, timings, *, duration_s, patch_count, confidence=.35,
                       anomalous_silence=(), use_asr=True):
    """Project measured spans from waveform seconds to generated latent patches.

    Confidence is zero where timing is unavailable. Measured recall is zero on
    local omissions; measured precision is zero on insertions or substitutions.
    Energy-confirmed anomalous silence overrides both with a measured error.
    """
    known = np.zeros(patch_count)
    error = np.zeros(patch_count)
    precision_error = np.zeros(patch_count, dtype=bool)
    recall_error = np.zeros(patch_count, dtype=bool)
    rate = patch_count / duration_s if duration_s > 0 else 0.0

    def mark(start, end, certainty, *, precision=False, recall=False, inside=False):
        a, b = max(0., start) * rate, min(duration_s, end) * rate
        first, last = (ceil(a - 1e-8), floor(b + 1e-8)) if inside else (
            floor(a + 1e-8), ceil(b - 1e-8),
        )
        if first >= last:
            return
        region = slice(first, last)
        known[region] = np.maximum(known[region], certainty)
        if precision or recall:
            error[region] = np.maximum(error[region], certainty)
        precision_error[region] |= precision
        recall_error[region] |= recall

    if use_asr:
        reliable = [t if _reliable(t, confidence) else None for t in timings]
        spoken = 0
        for operation, group in groupby(edits, key=lambda edit: edit.operation):
            if operation == "delete":
                left = reliable[spoken - 1] if spoken else None
                right = reliable[spoken] if spoken < len(reliable) else None
                span = _neighbor_span(left, right)
                if span is not None:
                    mark(span.start_s, span.end_s, span.confidence, recall=True)
                continue
            for edit in group:
                spoken = edit.hypothesis_index + 1
                span = reliable[edit.hypothesis_index]
                if span is not None:
                    mark(span.start_s, span.end_s, span.confidence, precision=operation != "match")

    for start, end in anomalous_silence:
        mark(start, end, 1.0, precision=True, recall=True, inside=True)

    measured = known > 0
    labels = np.where(measured, np.where(error > 0, 0, 1), -1)
    return {
        "patch_labels": labels.tolist(),
        "patch_confidence": np.where(error > 0, error, known).tolist(),
        "patch_precision": (measured & ~precision_error).astype(float).tolist(),
        "patch_recall": (measured & ~recall_error).astype(float).tolist(),
        "patch_coverage": float(measured.mean()) if patch_count else 0.0,
    }


def _repeat_insertions(hypothesis, edits):
    added = {edit.hypothesis_index for edit in edits if edit.operation == "insert"}
    if not added:
        return False
    # At least a two-character repeated expression or a threefold stutter.
    for middle in range(1, len(hypothesis)):
        max_size = min(middle, len(hypothesis) - middle)
        for size in range(2, max_size + 1):
            start, end = middle - size, middle + size
            if hypothesis[start:middle] == hypothesis[middle:end]:
                if sum(i in added for i in range(start, end)) >= size:
                    return True
        if middle + 1 < len(hypothesis) and hypothesis[middle - 1:middle + 2] == hypothesis[middle] * 3:
            if middle - 1 in added or middle in added or middle + 1 in added:
                return True
    return False


def _configured_files(asset_dir, runtime_dir, vad_model):
    def first(*paths):
        for path in paths:
            if path.is_file():
                return path
        searched = ", ".join(str(path) for path in paths)
        raise FileNotFoundError(f"Required reward asset not found. Looked in {searched}")

    asr_paths = [asset_dir / "CER" / ASR_DIR, asset_dir / "asr" / ASR_DIR, asset_dir / ASR_DIR]
    asr_paths.extend([asset_dir / "models" / "asr" / ASR_DIR, asset_dir])
    asr = first(*(path / "model.int8.onnx" for path in asr_paths))
    return {
        "sensevoice": asr, "sensevoice_tokens": first(asr.with_name("tokens.txt")),
        "campplus": first(asset_dir / "音色评测模型" / "campplus.onnx",
                          asset_dir / "speaker" / "campplus.onnx",
                          asset_dir / "models" / "speaker" / "campplus.onnx",
                          asset_dir / "campplus.onnx"),
        "silero_vad": first(vad_model or (runtime_dir / VAD_MODEL)),
    }


class _Models:
    def __init__(self, paths, mos_model, threads):
        import sherpa_onnx
        import torch
        from distillmos import ConvTransformerSQAModel
        from distillmos.sqa import DEFAULT_WEIGHTS_CHKPT

        self.torch = torch
        self.paths = {**paths, "distill_mos": mos_model or Path(DEFAULT_WEIGHTS_CHKPT)}
        self.asr = _SenseVoice(paths["sensevoice"], paths["sensevoice_tokens"], threads)
        self.vad = _SileroVAD(paths["silero_vad"])
        self.speaker = sherpa_onnx.SpeakerEmbeddingExtractor(
            sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                model=str(paths["campplus"]), num_threads=threads, provider="cpu",
            ),
        )
        with torch.random.fork_rng(devices=[]):
            self.mos = ConvTransformerSQAModel(load_weights=False)
        state = torch.load(self.paths["distill_mos"], map_location="cpu", weights_only=True)
        self.mos.load_state_dict(state["model"])
        self.mos.cpu().eval()

    def embedding(self, samples):
        stream = self.speaker.create_stream()
        stream.accept_waveform(SAMPLE_RATE, samples)
        stream.input_finished()
        if not self.speaker.is_ready(stream):
            return None
        vector = np.asarray(self.speaker.compute(stream), dtype=np.float64)
        length = np.linalg.norm(vector)
        if not np.isfinite(length) or length <= 1e-12:
            return None
        return vector / length

    def mos_score(self, samples):
        with self.torch.inference_mode():
            value = self.mos(self.torch.from_numpy(samples)[None]).item()
        if not isfinite(value):
            raise ValueError("Distill-MOS produced a nonfinite score")
        return value


class Rewards:
    def __init__(self, asset_dir: Path, reference_wavs: dict[str, Path], *,
                 runtime_dir: Path | None = None, vad_model: Path | None = None,
                 mos_model: Path | None = None, num_threads: int = 2,
                 config: RewardConfig | None = None):
        self.asset_dir = Path(asset_dir)
        self.runtime_dir = Path(runtime_dir) if runtime_dir is not None else self.asset_dir
        self.reference_wavs = {key: Path(path) for key, path in reference_wavs.items()}
        self.vad_model = Path(vad_model) if vad_model is not None else None
        self.mos_model = Path(mos_model) if mos_model is not None else None
        if not isinstance(num_threads, int) or num_threads < 1:
            raise ValueError("num_threads must be a positive integer")
        self.num_threads = num_threads
        self.config = config or RewardConfig()
        self._embeddings = {}

    @cached_property
    def _models(self):
        files = _configured_files(self.asset_dir, self.runtime_dir, self.vad_model)
        return _Models(files, self.mos_model, self.num_threads)

    @cached_property
    def model_info(self):
        assets = {}
        for key, path in self._models.paths.items():
            with path.open("rb") as artifact:
                assets[key] = {"path": str(path.resolve()), "sha256": file_digest(artifact, "sha256").hexdigest()}
        return {"assets": assets, "weights": WEIGHTS.copy(), "thresholds": asdict(self.config),
                "providers": "cpu", "num_threads": self.num_threads}

    def _reference_embedding(self, key):
        path = self.reference_wavs[key]
        if path not in self._embeddings:
            rate, samples = wavfile.read(path)
            if samples.ndim == 2:
                samples = samples[:, 0]
            samples = mono_16k(samples, rate)
            speech = _generation_speech(_energy_regions(samples), self._models.vad.regions(samples),
                                        len(samples) / SAMPLE_RATE)
            embedding = self._models.embedding(_trim_speech(samples, speech)) if speech else None
            if embedding is None:
                raise ValueError(f"CAM++ could not embed reference {key}: {path}")
            self._embeddings[path] = embedding
        return self._embeddings[path]

    def score(self, waveform, sr, case: dict, stopped: bool, patch_count: int):
        """Score mono float or PCM audio, retaining diagnostics for failed clips."""
        if not isinstance(sr, (int, np.integer)) or sr <= 0:
            raise ValueError("Audio sample rate must be a positive integer")
        if not isinstance(patch_count, (int, np.integer)) or patch_count < 0:
            raise ValueError("patch_count must be a nonnegative integer")
        text = case.get("spoken_text") or case["text"]
        reference = normalize_content(text)
        if not reference:
            raise ValueError("Reference text contains no scorable characters")
        pace = case.get("target_cpm")
        if pace is None:
            raise ValueError("target_cpm is missing from the case")
        target_cpm = float(pace)
        if not isfinite(target_cpm) or target_cpm <= 0:
            raise ValueError("target_cpm must be positive and finite")
        reference_id = next((case[field] for field in ("reference_id", "role", "speaker")
                             if case.get(field) in self.reference_wavs), None)
        if reference_id is None:
            raise ValueError(f"Speaker reference missing for case {case.get('id', text)}")
        targets = _pause_targets(text, case.get("pause_targets", []), len(reference))

        samples, duration, waveform_flags = _rollout_samples(waveform, sr)
        settings = self.config
        flags = waveform_flags + ([] if stopped else ["generation_cap"])
        speech, energy, transcript, timings = [], [], "", []
        cosine = mos = None
        if samples is not None:
            energy = _energy_regions(samples)
            if not energy:
                flags.append("all_silence")
            else:
                vad = self._models.vad.regions(samples)
                speech = _generation_speech(energy, vad, duration)
                if not speech:
                    flags.append("no_speech")
                transcript, timings = self._models.asr.transcribe(samples)
                if speech:
                    trimmed = _trim_speech(samples, speech)
                    vector = self._models.embedding(trimmed)
                    if vector is not None:
                        cosine = float(np.clip(vector @ self._reference_embedding(reference_id), -1.0, 1.0))
                    mos = self._models.mos_score(trimmed)

        hypothesis = normalize_content(transcript)
        edits = minimum_edits(reference, hypothesis)
        critical = critical_text_measurements(case.get("critical_spans", []), reference, hypothesis, edits)
        counts = Counter(edit.operation for edit in edits)
        cer = (counts["substitute"] + counts["delete"] + counts["insert"]) / len(reference)
        if cer > settings.max_cer:
            flags.append("high_cer")
        deletion_runs = [len(list(group)) for op, group in groupby(edits, key=lambda edit: edit.operation)
                         if op == "delete"]
        if max(deletion_runs, default=0) >= settings.omission_chars:
            flags.append("omission")
        if hypothesis and len(edits) >= settings.omission_chars and all(
            edit.operation == "delete" for edit in edits[-settings.omission_chars:]
        ):
            flags.append("truncated_text")
        if _repeat_insertions(hypothesis, edits):
            flags.append("repetition")
        if any(not span["ok"] for span in critical):
            flags.append("critical_content_error")

        leading, gaps, trailing = silence_regions(speech, duration)
        pause = pause_measurements(targets, edits, timings, gaps,
                                   confidence=settings.minimum_timing_confidence,
                                   unexpected_s=settings.unexpected_pause_s)
        _, energy_gaps, energy_tail = silence_regions(energy, duration)
        allowed = {row["gap_s"] for row in pause["pause_observations"]
                   if row["gap_s"] is not None and row["duration_s"] <= row["max_s"] + .10}
        confirmed = _intersect_regions([gap for gap in gaps if gap not in allowed], energy_gaps)
        anomalous = [(a + .30, b - .30) for a, b in confirmed
                     if b - a >= settings.internal_silence_s]
        if anomalous:
            flags.append("internal_silence")
        measured_tail = min(trailing, energy_tail)
        if measured_tail >= settings.trailing_silence_s:
            flags.append("trailing_silence")
            anomalous.append((duration - measured_tail + .30, duration))

        active_duration = sum(b - a for a, b in speech)
        span_duration = speech[-1][1] - speech[0][0] if speech else 0.0
        cpm = len(hypothesis) * 60 / span_duration if span_duration else 0.0
        active_cpm = len(hypothesis) * 60 / active_duration if active_duration else 0.0
        relative_error = abs(np.log(cpm / target_cpm)) if cpm > 0 else np.inf
        speed = exp(-.5 * (relative_error / settings.speed_log_tolerance) ** 2)
        content = max(0.0, 1.0 - cer)
        dimensions = {"content": content, "sim": max(0.0, cosine or 0.0),
                      "speed": speed, "pause": pause["pause"],
                      "naturalness": float(np.clip((mos - 1) / 4, 0., 1.)) if mos is not None else 0.0}
        weighted = min(1.0, sum(WEIGHTS[key] * value for key, value in dimensions.items()))
        coverage = (sum(_reliable(span, settings.minimum_timing_confidence) for span in timings)
                    / len(hypothesis) if hypothesis else 0.0)
        credit = build_patch_credit(
            edits, timings, duration_s=duration, patch_count=patch_count,
            confidence=settings.minimum_timing_confidence, anomalous_silence=anomalous,
            use_asr=bool(stopped and speech),
        )
        return {
            **dimensions, **pause, **credit,
            "severe": bool(flags), "severe_flags": flags, "stopped": bool(stopped),
            "reward": -1.0 if flags else weighted, "weighted_reward": weighted,
            "transcript": transcript, "normalized_transcript": hypothesis,
            "normalized_reference": reference, "cer": cer,
            "substitutions": counts["substitute"], "deletions": counts["delete"],
            "insertions": counts["insert"], "characters": len(reference),
            "edits": [asdict(edit) for edit in edits if edit.operation != "match"],
            "critical_text_observations": critical,
            "character_timestamps": [asdict(span) if span is not None else None for span in timings],
            "alignment_coverage": coverage, "reference_id": reference_id,
            "sim_cosine": cosine if cosine is not None else 0.0, "sim_available": cosine is not None,
            "mos": mos, "duration_s": duration, "speech_span_s": span_duration,
            "active_speech_s": active_duration, "leading_silence_s": leading,
            "trailing_silence_s": trailing, "internal_pause_intervals_s": gaps,
            "max_internal_pause_s": max((b - a for a, b in gaps), default=0.0),
            "cpm": cpm, "active_cpm": active_cpm, "target_cpm": target_cpm,
            "pace_basis": case.get("pace_basis"),
        }


def _rollout_samples(waveform, sr):
    if hasattr(waveform, "detach"):
        waveform = waveform.detach().cpu()
        if waveform.is_floating_point():
            waveform = waveform.float()
        waveform = waveform.numpy()
    samples = np.asarray(waveform)
    if samples.ndim != 1 or not samples.size or samples.dtype.kind not in "fiu":
        return None, 0.0, ["invalid_audio"]
    duration = samples.size / sr
    if not np.isfinite(samples).all():
        return None, duration, ["invalid_audio"]
    try:
        return mono_16k(samples, sr), duration, []
    except ValueError:
        return None, duration, ["all_silence"]
