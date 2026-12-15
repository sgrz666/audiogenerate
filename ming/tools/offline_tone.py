"""Run independent, offline-only acoustic competition over pending listening examples."""

import json
from pathlib import Path
import os
import soundfile as sf
from collections import Counter
from sft.rl.tone_ctc import ToneCTC


def main():
    root = Path(os.environ["JOB"])
    model = ToneCTC(root / "assets_v4/hanziflow")
    source = root / "v3-review-bounded"
    out = root / "runs/rl_v4/tone_predictions.jsonl"
    counts = Counter()
    with out.open("x", encoding="utf8") as stream:
        for line in (source / "pending.jsonl").read_text().splitlines():
            row = json.loads(line)
            x, rate = sf.read(source / row["clip"], dtype="float32")
            assert rate == 16000
            result = model.evidence(x, row["candidates"])
            counts[result["predicted"] if result else "unknown"] += 1
            print(
                json.dumps(
                    dict(
                        clip=row["clip"],
                        character=row["character"],
                        model=model.identity,
                        evidence=result,
                        human_reviewed=False,
                    ),
                    ensure_ascii=False,
                ),
                file=stream,
            )
    print(
        json.dumps(
            dict(offline_only=True, clips=sum(counts.values()), predictions=counts), ensure_ascii=False
        )
    )


if __name__ == "__main__":
    main()
