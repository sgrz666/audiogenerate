from pathlib import Path
import json
import os
from funasr import AutoModel

model = AutoModel(
    model=os.environ["EVAL"] + "/CER/paraformer-zh",
    device="cpu",
    disable_update=True,
    disable_pbar=True,
    ncpu=2,
)
out = {}
for f in sorted(Path(".").glob("*/listen/HSK6*/*_00.wav")):
    t = model.generate(input=str(f))[0]["text"]
    print(str(f), t[:70])
    out[str(f)] = t
Path("metadata/second_asr.json").write_text(
    json.dumps(out, ensure_ascii=False, indent=2)
)
