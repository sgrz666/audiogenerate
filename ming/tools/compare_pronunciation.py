"""Paired proxy comparisons. A wave change alone is not a reading switch."""

import json
from collections import defaultdict
from pathlib import Path
import sys
from statistics import fmean


def compare(rows):
    pairs = defaultdict(dict)
    for row in rows:
        key = (row["text"], row["index"], row["seed"])
        if row["requested"] in pairs[key]:
            raise ValueError("Duplicate probe")
        pairs[key][row["requested"]] = row
    result = []
    for (text, index, seed), group in pairs.items():
        if len(group) != 3 or None not in group:
            raise ValueError("Missing paired probe")
        base = group.pop(None)
        labels = list(group)
        same_base = labels[0][:-1] == labels[1][:-1]
        evidence = [r["uncalibrated_acoustics"] for r in group.values()]
        valid = all(ev is not None and ev["margin"] != 0 for ev in evidence)
        predictions = [ev["predicted"] for ev in evidence] if valid else []
        result.append(
            dict(
                text=text,
                index=index,
                seed=seed,
                choices=labels,
                predictions=predictions,
                switched=predictions[0] != predictions[1] if valid else None,
                both_followed=labels == predictions if valid else None,
                tone_only=same_base,
                non_target_asr_regressions=sum(
                    r["non_target_edits"] > base["non_target_edits"] for r in group.values()
                ),
                proxy_matches=sum(a == b for a, b in zip(labels, predictions)) if valid else None,
                margins=[ev["margin"] for ev in evidence] if valid else [],
                delta={
                    k: fmean(r[k] for r in group.values()) - base[k]
                    for k in ("cer", "sim", "prosody", "speaking_rate", "mos")
                },
            )
        )
    return result


if __name__ == "__main__":
    for folder in sys.argv[1:]:
        path = Path(folder)
        rows = list(map(json.loads, (path / "probes.jsonl").read_text().splitlines()))
        pairs = compare(rows)
        valid = [r for r in pairs if r["predictions"]]
        out = dict(
            total_pairs=len(pairs),
            measured_pairs=len(valid),
            proxy_matches=sum(r["proxy_matches"] for r in valid),
            switches=sum(r["switched"] for r in valid),
            both_followed=sum(r["both_followed"] for r in valid),
            non_target_asr_regressions=sum(r["non_target_asr_regressions"] for r in pairs),
            human_calibrated=False,
            pairs=pairs,
        )
        print(json.dumps({k: v for k, v in out.items() if k != "pairs"}))
        with (path / "paired.json").open("x", encoding="utf8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2, allow_nan=False)
