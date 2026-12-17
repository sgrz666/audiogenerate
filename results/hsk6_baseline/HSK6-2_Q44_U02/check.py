from prosody_pipeline.utils import audio
from prosody_pipeline.reference.rate_analyzer import regions
from pathlib import Path
import os
import sherpa_onnx

sv = next((Path(os.environ["EVAL"]) / "CER").glob("sherpa*"))
rec = sherpa_onnx.OfflineRecognizer.from_sense_voice(
    model=str(sv / "model.int8.onnx"),
    tokens=str(sv / "tokens.txt"),
    num_threads=2,
    language="zh",
    use_itn=False,
)


def asr(x):
    s = rec.create_stream()
    s.accept_waveform(16000, x)
    rec.decode_stream(s)
    return s.result.text


if __name__ == "__main__":
    for k in ("REF", "GT"):
        x = audio(os.environ[k])
        spans = regions(x, 280)
        print(k, spans)
        for a, b in spans:
            if k == "REF" and a > 13000:
                break
            print(a, b, asr(x[max(0, a - 100) * 16 : (b + 100) * 16]))
