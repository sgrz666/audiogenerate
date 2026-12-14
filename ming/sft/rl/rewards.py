"""Waveform rewards for Mandarin TTS, using the models in the hh2 handover."""

from math import gcd
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly


def normalize_text(text):
    return "".join(character for character in text if character.isalnum()).lower()


def character_errors(reference, hypothesis):
    """Return S/D/I for one minimum-edit alignment, preferring diagonal ties."""
    previous = [(index, 0, 0, index) for index in range(len(hypothesis) + 1)]
    for i, expected in enumerate(reference, start=1):
        current = [(i, 0, i, 0)]
        for j, recognized in enumerate(hypothesis, start=1):
            cost, sub, delete, insert = previous[j - 1]
            different = int(expected != recognized)
            diagonal = (cost + different, sub + different, delete, insert)
            cost, sub, delete, insert = previous[j]
            removal = (cost + 1, sub, delete + 1, insert)
            cost, sub, delete, insert = current[j - 1]
            addition = (cost + 1, sub, delete, insert + 1)
            current.append(min((diagonal, removal, addition), key=lambda item: item[0]))
        previous = current
    return previous[-1][1:]


def mono_16k(audio, sr):
    if not isinstance(sr, (int, np.integer)) or sr <= 0:
        raise ValueError("Audio sample rate must be a positive integer")
    if hasattr(audio, "detach"):
        audio = audio.detach().float().cpu().numpy()
    samples = np.asarray(audio)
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
    if sr != 16000:
        factor = gcd(int(sr), 16000)
        samples = resample_poly(samples, 16000 // factor, int(sr) // factor)
    if not np.isfinite(samples).all() or np.std(samples, dtype=np.float64) < 1e-7:
        raise ValueError("Waveform is silent or invalid after resampling")
    return np.ascontiguousarray(samples, dtype=np.float32)


class Rewards:
    def __init__(self, root: Path, reference: Path):
        import sherpa_onnx

        models = Path(root) / "models"
        asr_dir = models / "asr" / "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17"
        self.asr = sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=str(asr_dir / "model.int8.onnx"),
            tokens=str(asr_dir / "tokens.txt"),
            language="zh", use_itn=False, provider="cpu", num_threads=2,
        )
        self.speaker = sherpa_onnx.SpeakerEmbeddingExtractor(
            sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                model=str(models / "speaker" / "eres2net_base.onnx"),
                num_threads=2, provider="cpu",
            )
        )
        sr, samples = wavfile.read(reference)
        self.reference_embedding = self._embedding(mono_16k(samples, sr))

    def _embedding(self, samples):
        stream = self.speaker.create_stream()
        stream.accept_waveform(16000, samples)
        stream.input_finished()
        if not self.speaker.is_ready(stream):
            raise ValueError("Waveform is too short for speaker embedding extraction")
        vector = np.asarray(self.speaker.compute(stream), dtype=np.float64)
        length = np.linalg.norm(vector)
        if not np.isfinite(length) or length <= 1e-12:
            raise ValueError("Speaker encoder returned an invalid embedding")
        return vector / length

    def score(self, audio_1d, sr, text):
        reference = normalize_text(text)
        if not reference:
            raise ValueError("Reference text contains no scorable characters")
        samples = mono_16k(audio_1d, sr)
        stream = self.asr.create_stream()
        stream.accept_waveform(16000, samples)
        self.asr.decode_stream(stream)
        transcript = stream.result.text
        substitutions, deletions, insertions = character_errors(reference, normalize_text(transcript))
        similarity = np.dot(self.reference_embedding, self._embedding(samples))
        return {
            "transcript": transcript,
            "substitutions": substitutions,
            "deletions": deletions,
            "insertions": insertions,
            "characters": len(reference),
            "cer": (substitutions + deletions + insertions) / len(reference),
            "sim": float(np.clip(similarity, -1.0, 1.0)),
        }
