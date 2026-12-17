"""Submit all references and comparison clips to the unchanged offline reviewer."""

import os
from pathlib import Path

from blind_review import main as run_review
from prosody_pipeline.utils import read, save


def main():
    root = Path.cwd()
    manifest = read(root / "manifest.json")
    blind_input = root / ".blind"
    blind_input.mkdir(exist_ok=False)

    def absolute(row):
        return {**row, "audio": str((root / row["audio"]).resolve())}

    references = manifest["emotion_references"]
    save(blind_input / "manifest.json", {
        "reference": absolute(references["Neutral"]),
        "cases": [{"gt": {emotion: absolute(row) for emotion, row in case["gt"].items()}}
                  for case in manifest["cases"]],
        "outputs": [
            *[{**absolute(row), "status": "ok"} for emotion, row in references.items() if emotion != "Neutral"],
            *[absolute(row) for row in manifest["outputs"]],
        ],
    })
    os.chdir(blind_input)
    run_review(root / "blind_review_offline.json")


if __name__ == "__main__":
    main()
