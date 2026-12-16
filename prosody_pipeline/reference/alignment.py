from pathlib import Path
import os

from ..planner.schema import spoken


class Analyzer:
    def __init__(self):
        import onnxruntime as ort
        import sherpa_onnx
        from funasr import AutoModel
        from ..synthesis import ming_engine  # noqa: F401
        from spkemb_extractor import SpkembExtractor

        root = Path(os.environ["EVAL"])
        opts = dict(device="cpu", disable_update=True, disable_pbar=True, ncpu=2)
        self.asr = AutoModel(model=str(root / "CER/paraformer-zh"), **opts)
        self.fa = AutoModel(
            model=str(Path(os.getenv("FA_ZH", "fa-zh")).resolve()), **opts
        )
        sv = next((root / "CER").glob("sherpa*"))
        self.sense = sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=str(sv / "model.int8.onnx"),
            tokens=str(sv / "tokens.txt"),
            num_threads=2,
            language="zh",
            use_itn=False,
        )
        self.cam = SpkembExtractor(str(Path(os.environ["BASE"]) / "campplus.onnx"))
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = 2
        self.eres = ort.InferenceSession(
            str(next(root.glob("*/eres2net_base.onnx"))),
            opt,
            providers=["CPUExecutionProvider"],
        )

    def transcribe(self, x):
        return self.asr.generate(input=x)[0]["text"]

    def recognize(self, x):
        s = self.sense.create_stream()
        s.accept_waveform(16000, x)
        self.sense.decode_stream(s)
        return s.result.text

    def align(self, x, text):
        chars = spoken(text)
        if not chars:
            raise ValueError("Empty transcript")
        result = self.fa.generate(input=(x, chars), data_type=("sound", "text"))[0]
        stamps = result.get("timestamp", [])
        if len(stamps) != len(chars) or any(
            a < 0
            or a >= len(x) / 16
            or b <= a
            or b > len(x) / 16 + 40
            or (i and a < stamps[i - 1][1])
            for i, (a, b) in enumerate(stamps)
        ):
            raise ValueError("Invalid forced alignment")
        return [[int(a), int(b)] for a, b in stamps]
