"""Prepare a small official SFT regression batch from the existing HSK training split."""
import json
import os
from pathlib import Path
import yaml

root = Path(os.environ["ROOT"]).resolve()
data = root / "experiments/audit/experimental_adaptation_native"
rows = {r["sample_id"]: r for r in map(json.loads, (data/"manifest.jsonl").read_text().splitlines())}
with open("smoke.jsonl", "x") as f:
    for key in ("HSK1-1_Q06_U03", "HSK1-3_Q06_U03"):
        assert rows[key]["split"] == "train"
        print(json.dumps(dict(id=key, text=rows[key]["text"], language="Chinese",
                              audio=str(data/"audio"/(key+".wav")))), file=f)
cfg = dict(model_path=str(root/"model/audio-model-origin/Ming-3.0-tts-0.5b"),
           train_data="smoke.jsonl", output_dir="runs/original", mode="lora",
           train_heads=[], max_steps=1, warmup_steps=0)
Path("original.yaml").write_text(yaml.safe_dump(cfg))
