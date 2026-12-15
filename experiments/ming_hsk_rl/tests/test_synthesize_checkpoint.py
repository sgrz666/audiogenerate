import wave

import numpy as np
import pytest

from synthesize_checkpoint import publish_wav


def test_publish_wav_keeps_existing_recording(tmp_path):
    path = tmp_path / "sample.wav"
    samples = np.array([0.1, -0.1] * 64, dtype=np.float32)
    publish_wav(path, samples, 44100)
    before = path.read_bytes()
    with pytest.raises(FileExistsError):
        publish_wav(path, -samples, 44100)
    assert path.read_bytes() == before
    with wave.open(str(path), "rb") as audio:
        assert (audio.getframerate(), audio.getnchannels(), audio.getnframes()) == (44100, 1, 128)
    assert list(tmp_path.iterdir()) == [path]
