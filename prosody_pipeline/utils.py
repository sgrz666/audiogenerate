import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml
from scipy.signal import resample_poly

DEFAULT = Path(__file__).parent / "configs/default.yaml"


def config(path=DEFAULT):
    cfg = yaml.safe_load(DEFAULT.read_text())
    supplied = yaml.safe_load(Path(path).read_text(encoding="utf8"))
    if not isinstance(supplied, dict) or supplied.keys() - cfg.keys():
        raise ValueError("Expected a mapping of known prosody configuration keys")
    cfg.update(supplied)
    if not 0 <= cfg["keep"] <= cfg["stretch"] < 1 or not 0 <= cfg["max_cer"] <= 1:
        raise ValueError("Invalid tolerance")
    if (
        any(type(cfg[k]) is not int or cfg[k] < 1 for k in ("max_chars", "vad_gap_ms"))
        or type(cfg["retries"]) is not int
        or cfg["retries"] < 0
    ):
        raise ValueError("Invalid segment size, gap duration or retry count")
    return cfg


def save(path, data):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf8"
    )


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def digest(*args):
    return hashlib.sha256(
        json.dumps(args, sort_keys=True, default=str).encode()
    ).hexdigest()


def fingerprint(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def mono(x, sr):
    if x.ndim == 2:
        x = x.mean(axis=1)
    if sr != 16000:
        d = int(np.gcd(16000, sr))
        x = resample_poly(x, 16000 // d, sr // d)
    return np.ascontiguousarray(x, dtype=np.float32)


def audio(path):
    return mono(*sf.read(path, dtype="float32"))
