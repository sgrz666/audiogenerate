"""Stage-5 Quality Hard-Sample Mining Pipeline (strictly on training split).

Mines 5 quality-driven hard-sample pools + 1 normal anchor pool using multi-seed
sampling from the current policy (e.g., SFT `A_best`), strictly verifying zero
overlap against held-out eval/test manifests:
  1. `content_error`: nonzero CER / omission / repetition / number errors
  2. `speaker_unstable`: low mean or high within-group variance in ERes2Net sim / local drift
  3. `pause_unreasonable`: low pause/prosody score or high pause variance / unexpected pauses
  4. `low_naturalness`: low Distill-MOS or localized acoustic defects
  5. `speaking_rate_deviation`: large target CPM deviation or unstable local speaking rate
  6. `normal_anchor`: clean high-quality normal prompts retained to prevent overfitting hard corpora

Guarantees:
- Never alters or corrupts generated candidate audio to fake policy outputs.
- Refuses to mine if any prompt overlaps held-out eval/test texts or IDs.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
from statistics import fmean, pstdev
from typing import Any, Mapping, Sequence

import numpy as np
import soundfile as sf
import torch

from sft.model import load_network
from sft.rl.local_rewards import MultiLocalRewardEngine
from sft.rl.policy import apply_sft_checkpoint
from sft.rl.rewards import ContentGuardConfig, DEFAULT_ROOT, RewardScorer, normalize_text
from sft.rl.rollout import PromptCache, rollout_utterance
from sft.rl.trainer import load_rl_cases


HARD_POOL_NAMES: tuple[str, ...] = (
    "content_error",
    "speaker_unstable",
    "pause_unreasonable",
    "low_naturalness",
    "speaking_rate_deviation",
    "normal_anchor",
)


@dataclass(frozen=True)
class MiningThresholds:
    content_cer_min: float = 0.03
    speaker_mean_max: float = 0.78
    speaker_std_min: float = 0.025
    pause_mean_max: float = 0.85
    pause_std_min: float = 0.05
    naturalness_mean_max: float = 0.80
    naturalness_std_min: float = 0.04
    rate_mean_max: float = 0.82
    rate_std_min: float = 0.05
    min_confidence: float = 0.40


def verify_no_eval_leakage(
    train_cases: Sequence[Mapping[str, Any]],
    heldout_paths: Sequence[Path],
) -> None:
    """Abort if any candidate training prompt overlaps held-out eval/test IDs or normalized texts."""
    if not heldout_paths:
        return
    held_ids: set[str] = set()
    held_texts: set[str] = set()
    for p in heldout_paths:
        if not p.is_file():
            raise FileNotFoundError(f"Held-out manifest not found for leakage check: {p}")
        for line in p.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            sid = str(row.get("id") or row.get("sample_id") or "")
            if sid:
                held_ids.add(sid)
            nt = normalize_text(str(row.get("text") or ""))
            if nt:
                held_texts.add(nt)

    for c in train_cases:
        cid = str(c.get("id") or c.get("sample_id") or "")
        nt = normalize_text(str(c.get("text") or ""))
        if cid in held_ids:
            raise ValueError(f"Data leakage detected: training sample id {cid!r} appears in held-out eval manifest")
        if nt and nt in held_texts:
            raise ValueError(f"Data leakage detected: training text for {cid!r} appears in held-out eval manifest")


def classify_mined_sample(
    candidate_scores: Sequence[Mapping[str, Any]],
    local_events_per_seed: Sequence[Sequence[dict[str, Any]]],
    *,
    thresholds: MiningThresholds = MiningThresholds(),
) -> dict[str, Any]:
    """Classify a multi-seed prompt into one or more hard pools or `normal_anchor`."""
    if not candidate_scores:
        raise ValueError("Need at least one scored candidate")

    def _stats(key: str) -> tuple[float, float]:
        vals = [float(s.get(key, 0.0)) for s in candidate_scores]
        return float(fmean(vals)), float(pstdev(vals)) if len(vals) >= 2 else 0.0

    cer_m, cer_s = _stats("cer")
    spk_m, spk_s = _stats("speaker")
    pro_m, pro_s = _stats("prosody")
    nat_m, nat_s = _stats("naturalness")
    rat_m, rat_s = _stats("speaking_rate")

    valid_rates = {
        k: float(fmean(float((s.get("reward_valid") or {}).get(k, True)) for s in candidate_scores))
        for k in ("cer", "speaker", "prosody", "naturalness", "speaking_rate")
    }
    mean_pause_cov = float(fmean(float(s.get("pause_coverage", 0.0)) for s in candidate_scores))
    all_events = [ev for evs in local_events_per_seed for ev in evs]
    mean_conf = (
        float(fmean(float(ev.get("confidence", 0.0)) for ev in all_events))
        if all_events
        else max(valid_rates.values())
    )

    pools: list[str] = []
    if cer_m >= thresholds.content_cer_min or any(bool(s.get("severe")) for s in candidate_scores):
        pools.append("content_error")
    if (spk_m <= thresholds.speaker_mean_max or spk_s >= thresholds.speaker_std_min) and valid_rates["speaker"] >= 0.5:
        pools.append("speaker_unstable")
    if (pro_m <= thresholds.pause_mean_max or pro_s >= thresholds.pause_std_min) and valid_rates["prosody"] >= 0.5:
        pools.append("pause_unreasonable")
    if (
        nat_m <= thresholds.naturalness_mean_max
        or nat_s >= thresholds.naturalness_std_min
        or any(bool(s.get("acoustic_defects")) for s in candidate_scores)
    ) and valid_rates["naturalness"] >= 0.5:
        pools.append("low_naturalness")
    if (rat_m <= thresholds.rate_mean_max or rat_s >= thresholds.rate_std_min) and valid_rates["speaking_rate"] >= 0.5:
        pools.append("speaking_rate_deviation")

    if not pools:
        pools.append("normal_anchor")

    # Contrast / repeatability priority score: favors reliable, repeatable quality variance across seeds.
    contrast = (
        2.0 * spk_s + 1.5 * pro_s + 1.5 * nat_s + 1.2 * rat_s + 1.0 * cer_s
        + 0.3 * float(len(all_events) > 0)
    )
    reliable = mean_conf >= thresholds.min_confidence or max(valid_rates.values()) >= 0.75
    priority = float(contrast * (1.0 if reliable else 0.25))

    return {
        "pools": pools,
        "is_normal_anchor": pools == ["normal_anchor"],
        "priority_score": round(priority, 5),
        "mean_confidence": round(mean_conf, 4),
        "pause_coverage": round(mean_pause_cov, 4),
        "group_means": {
            "cer": round(cer_m, 4), "speaker": round(spk_m, 4), "prosody": round(pro_m, 4),
            "naturalness": round(nat_m, 4), "speaking_rate": round(rat_m, 4),
        },
        "group_stds": {
            "cer": round(cer_s, 5), "speaker": round(spk_s, 5), "prosody": round(pro_s, 5),
            "naturalness": round(nat_s, 5), "speaking_rate": round(rat_s, 5),
        },
        "valid_rates": valid_rates,
        "local_event_count": len(all_events),
    }


def build_balanced_manifest(
    mined_records: Sequence[Mapping[str, Any]],
    *,
    normal_ratio: float = 0.25,
    max_total: int | None = None,
) -> list[dict[str, Any]]:
    """Assemble balanced RL training prompts mixing all 5 hard pools + normal anchor samples."""
    if not (0.0 <= normal_ratio < 1.0):
        raise ValueError(f"normal_ratio must be in [0, 1), got {normal_ratio}")
    hard = sorted(
        [dict(r) for r in mined_records if not r["classification"]["is_normal_anchor"]],
        key=lambda r: r["classification"]["priority_score"],
        reverse=True,
    )
    normal = sorted(
        [dict(r) for r in mined_records if r["classification"]["is_normal_anchor"]],
        key=lambda r: r["classification"]["priority_score"],
        reverse=True,
    )
    if max_total is None:
        n_hard = len(hard)
        n_norm = min(len(normal), max(1, int(round(n_hard * normal_ratio / max(1e-6, 1.0 - normal_ratio))))) if normal else 0
    else:
        n_norm = min(len(normal), int(round(max_total * normal_ratio)))
        n_hard = min(len(hard), max_total - n_norm)

    # Round-robin pick across the 5 hard pools to maintain category diversity
    selected: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    hard_pools = [p for p in HARD_POOL_NAMES if p != "normal_anchor"]
    by_pool = {
        p: [r for r in hard if p in r["classification"]["pools"]]
        for p in hard_pools
    }
    cursors = {p: 0 for p in hard_pools}
    while len(selected) < n_hard:
        progressed = False
        for p in hard_pools:
            arr = by_pool[p]
            while cursors[p] < len(arr) and arr[cursors[p]]["id"] in seen_ids:
                cursors[p] += 1
            if cursors[p] < len(arr) and len(selected) < n_hard:
                item = arr[cursors[p]]
                cursors[p] += 1
                seen_ids.add(item["id"])
                selected.append(item)
                progressed = True
        if not progressed:
            break
    for item in normal[:n_norm]:
        if item["id"] not in seen_ids:
            seen_ids.add(item["id"])
            selected.append(item)
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-data", type=Path, required=True)
    parser.add_argument("--heldout-eval", type=Path, nargs="*", default=[])
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-path", type=str, default=os.environ.get("BASE"))
    parser.add_argument("--adapter-path", type=str, default=os.environ.get("ADAPTER"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 23, 37, 53])
    parser.add_argument("--limit", type=int, default=0, help="0 means all train prompts")
    parser.add_argument("--normal-ratio", type=float, default=0.25)
    parser.add_argument("--use-mos", action="store_true")
    args = parser.parse_args()

    if not args.model_path:
        raise ValueError("Pass --model-path or set BASE env var")
    if not torch.cuda.is_available():
        raise RuntimeError("Hard-sample rollout mining requires a CUDA GPU")

    train_cases, _ = load_rl_cases([str(args.train_data)], {})
    verify_no_eval_leakage(train_cases, list(args.heldout_eval))
    if args.limit > 0:
        train_cases = train_cases[:args.limit]

    out_dir = args.output_dir.resolve()
    audio_dir = out_dir / "candidates"
    audio_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda", 0)
    network, model_dir = load_network(args.model_path, device)
    if args.adapter_path:
        apply_sft_checkpoint(network, args.adapter_path)
    network.eval()

    prompt_cache = PromptCache(network, model_dir, prompt_seed=17)
    scorer = RewardScorer(
        root=DEFAULT_ROOT,
        use_vad=True,
        use_mos=args.use_mos,
        reward_profile="quality_first",
        content_guard=ContentGuardConfig(enabled=True),
    )
    local_engine = MultiLocalRewardEngine(speaker_verifier=scorer.speaker)
    patch_size = int(network.patch_size)

    mined_records: list[dict[str, Any]] = []
    for idx, case in enumerate(train_cases, 1):
        cand_scores = []
        cand_wavs = []
        local_events_all = []
        for s in args.seeds:
            r = rollout_utterance(network, prompt_cache, case, int(s), policy_version=0)
            wav_path = audio_dir / f"{case['id']}_seed{s}.wav"
            sf.write(wav_path, r.waveform, r.sample_rate, subtype="FLOAT")
            sc = scorer.score(
                r.waveform, r.sample_rate, case["text"], case["prompt_wav"],
                stopped=r.stopped,
                target_cpm=case.get("target_cpm"),
                target_cpm_range=case.get("target_cpm_range"),
                hsk_level=case.get("hsk_level"),
                exam_type=case.get("exam_type"),
                pause_targets=case.get("pause_targets"),
            )
            vf = int(r.gen_latent.size(0))
            loc = local_engine.extract_utterance(
                sc, valid_frames=vf, patch_size=patch_size,
                waveform=r.waveform, sample_rate=r.sample_rate,
                reference_wav=case["prompt_wav"], text=case["text"], stopped=r.stopped,
            )
            evs = [ev.to_dict() for res in loc.values() for ev in res.events]
            cand_scores.append(sc)
            cand_wavs.append(str(wav_path.relative_to(out_dir)))
            local_events_all.append(evs)

        cls = classify_mined_sample(cand_scores, local_events_all)
        rec = {
            **case,
            "candidate_wavs": cand_wavs,
            "candidate_seeds": list(args.seeds),
            "classification": cls,
            "local_events": local_events_all,
        }
        mined_records.append(rec)
        if idx % 10 == 0 or idx == len(train_cases):
            print(f"[mine] {idx}/{len(train_cases)} pools={cls['pools']} prio={cls['priority_score']}", flush=True)

    # Save full report + per-pool JSONLs + balanced manifest
    (out_dir / "mined_all.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in mined_records) + "\n", encoding="utf-8"
    )
    pool_counts: dict[str, int] = {}
    for p in HARD_POOL_NAMES:
        subset = [r for r in mined_records if p in r["classification"]["pools"]]
        pool_counts[p] = len(subset)
        (out_dir / f"pool_{p}.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in subset) + "\n", encoding="utf-8"
        )
    balanced = build_balanced_manifest(mined_records, normal_ratio=args.normal_ratio)
    (out_dir / "balanced_rl_train.jsonl").write_text(
        "\n".join(json.dumps({k: v for k, v in r.items() if k not in {"local_events"}}, ensure_ascii=False)
                  for r in balanced) + "\n",
        encoding="utf-8",
    )
    summary = {
        "total_mined": len(mined_records),
        "balanced_selected": len(balanced),
        "pool_counts": pool_counts,
        "normal_ratio": args.normal_ratio,
        "thresholds": asdict(MiningThresholds()),
    }
    (out_dir / "mining_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
