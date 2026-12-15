"""Negative control using real synthesized audio and held-out numeric text mutations."""

import os
import json
from pathlib import Path
import soundfile as sf
from sft.rl.rewards import RewardScorer, ContentGuardConfig
from sft.rl.advantages import compute_group_advantages


def main():
    folder = Path(os.environ["JOB"]) / "runs/rl_v4/sparse_on"
    cfg = ContentGuardConfig(enabled=True, critical_content=True)
    scorer = RewardScorer(use_mos=False, content_guard=cfg)
    prompts = {r["id"]: r for r in map(json.loads, Path("calibration/eval.jsonl").read_text().splitlines())}
    report = []
    for row in map(json.loads, (folder / "eval_after.jsonl").read_text().splitlines()):
        if not row["sample_id"].startswith("hard-date"):
            continue
        wav, sr = sf.read(folder / row["wav"], dtype="float32")
        orig = row["text"]
        new = orig.replace("九月", "六月", 1).replace("三月", "五月", 1)
        assert orig != new
        pair = [
            scorer.score(wav, sr, text, prompts[row["sample_id"]]["prompt_wav"]) for text in [orig, new]
        ]
        result = compute_group_advantages(
            {"speaker": [0.0, 1.0]},
            {"speaker": 1.0},
            group_size=2,
            content_guard_penalties=[x["content_guard_penalty"] for x in pair],
            content_guard_severe=[x["content_guard_severe"] for x in pair],
            severe_advantage_cap=0.0,
        )
        assert not pair[0]["content_guard_severe"] and pair[1]["content_guard_severe"]
        assert result["flat_advantages"][1] <= 0
        report.append(
            dict(
                id=row["sample_id"],
                seed=row["seed"],
                original=orig,
                mutated=new,
                transcript=pair[1]["transcript"],
                reasons=pair[1]["content_guard_triggered"],
                capped=float(result["flat_advantages"][1]),
            )
        )
    assert len(report) == 4
    print(
        json.dumps(
            dict(controlled_reference_mutations=report, simulated_competing_reward=True), ensure_ascii=False
        )
    )


if __name__ == "__main__":
    main()
