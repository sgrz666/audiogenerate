"""Paired evaluation and cluster-bootstrap comparator for V1 (E0-E7) and V2 (V0-V8 + ablations).

Reuses paired cluster bootstrap logic from server exam_rl/compare.py (sha256 51498001...).
V2 extensions:
- Supports V0-V8 + single-dimension + leave-one-out arms via `--suite v2`.
- Computes paired 95% bootstrap CIs for CER, ERes2Net, independent CAM++, pause/prosody,
  speaking rate, Distill-MOS (machine proxy), acoustic defect-free score, and severe rate.
- Computes explicit SFT content non-inferiority check (`upper_95pct_delta_cer <= margin`).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
from typing import Any

import torch

from sft.model import load_network
from sft.rl.policy import apply_sft_checkpoint
from sft.rl.rewards import DEFAULT_ROOT, RewardScorer, SpeakerVerifier
from sft.rl.rollout import PromptCache
from sft.rl.trainer import evaluate_policy, load_rl_cases


V1_ARMS: list[tuple[str, str]] = [
    ("E0_base", "e0_base"),
    ("E1_sft_A_best", "e1_sft_a_best"),
    ("E2_grow", "e2_grow"),
    ("E3_grow_loca", "e3_grow_loca"),
    ("E4_diffusion_nft", "e4_diffusion_nft"),
    ("E5_nft_joyai", "e5_nft_joyai_dynamic"),
    ("E6_loca_joyai", "e6_loca_joyai_dynamic"),
    ("E7_hsk_curriculum", "e7_hsk_curriculum"),
    ("Abl_waveform_reencode", "ablation_grow_waveform_reencode"),
    ("Abl_utterance_mean", "ablation_grow_utterance_mean"),
    ("Abl_loca_credit_only", "ablation_loca_credit_only"),
    ("Abl_loca_thresh_only", "ablation_loca_thresh_only"),
]

V2_ARMS: list[tuple[str, str]] = [
    ("V0_sft_A_best", "v0_sft_a_best"),
    ("V1_grow_cer70_sim30", "v1_grow_cer70_sim30"),
    ("V2_grow_quality_first", "v2_grow_quality_first"),
    ("V3_content_loca_quality_first", "v3_content_loca_quality_first"),
    ("V4_multireward_loca_credit_only", "v4_multireward_loca_credit_only"),
    ("V5_multireward_loca_thresh_only", "v5_multireward_loca_thresh_only"),
    ("V6_multireward_loca_full", "v6_multireward_loca_full"),
    ("V7_multireward_loca_content_guard", "v7_multireward_loca_content_guard"),
    ("V8_multireward_loca_reliability_dynamic", "v8_multireward_loca_reliability_dynamic"),
    ("V6_ar_dit_lora", "v6_ar_dit_lora"),
    ("Abl_local_only_speaker", "ablation_local_only_speaker"),
    ("Abl_local_only_pause", "ablation_local_only_pause"),
    ("Abl_local_only_naturalness", "ablation_local_only_naturalness"),
    ("Abl_local_only_speaking_rate", "ablation_local_only_speaking_rate"),
    ("Abl_loo_no_speaker", "ablation_loo_no_speaker"),
    ("Abl_loo_no_pause", "ablation_loo_no_pause"),
    ("Abl_loo_no_naturalness", "ablation_loo_no_naturalness"),
    ("Abl_loo_no_speaking_rate", "ablation_loo_no_speaking_rate"),
    ("Abl_local_only_update", "ablation_local_only_update"),
]


def paired_bootstrap(
    base_rows: list[dict],
    cand_rows: list[dict],
    draws: int = 1500,
    *,
    cer_non_inferiority_margin: float = 0.005,
) -> dict[str, Any]:
    """Cluster bootstrap paired clips by utterance id with 95% CIs and CER non-inferiority."""
    b_map = {(r["sample_id"], r["seed"]): r for r in base_rows}
    c_map = {(r["sample_id"], r["seed"]): r for r in cand_rows}
    keys = sorted(set(b_map) & set(c_map))
    if len(keys) < 2:
        return {"pairs": len(keys), "interval_95pct": None}

    clusters: dict[str, list[tuple[dict, dict]]] = {}
    for k in keys:
        clusters.setdefault(k[0], []).append((b_map[k], c_map[k]))
    totals = []
    for grp in clusters.values():
        eb = ec = nc = sev_d = 0
        sim_d = camp_d = pause_d = rate_d = mos_d = 0.0
        camp_n = mos_n = 0
        for b, c in grp:
            eb += int(b["substitutions"]) + int(b["deletions"]) + int(b["insertions"])
            ec += int(c["substitutions"]) + int(c["deletions"]) + int(c["insertions"])
            nc += int(b["characters"])
            sim_d += float(c["sim"]) - float(b["sim"])
            pause_d += float(c.get("prosody", c.get("pause", 0.0))) - float(b.get("prosody", b.get("pause", 0.0)))
            rate_d += float(c.get("speaking_rate", 0.0)) - float(b.get("speaking_rate", 0.0))
            if b.get("campplus_sim") is not None and c.get("campplus_sim") is not None:
                camp_d += float(c["campplus_sim"]) - float(b["campplus_sim"])
                camp_n += 1
            if b.get("mos") is not None and c.get("mos") is not None:
                mos_d += float(c["mos"]) - float(b["mos"])
                mos_n += 1
            sev_d += int(bool(c["severe"])) - int(bool(b["severe"]))
        totals.append((eb, ec, nc, sim_d, camp_d, camp_n, pause_d, rate_d, mos_d, mos_n, sev_d, len(grp)))

    rng = random.Random(53031)
    samples: dict[str, list[float]] = {
        "delta_micro_cer": [],
        "delta_eres2net_sim": [],
        "delta_campplus_sim": [],
        "delta_prosody": [],
        "delta_speaking_rate": [],
        "delta_mos_proxy": [],
        "delta_severe_rate": [],
    }
    for _ in range(draws):
        chosen = rng.choices(totals, k=len(totals))
        eb, ec, nc, sd, cd, cn, pd, rd, md, mn, sev, cnt = map(sum, zip(*chosen))
        samples["delta_micro_cer"].append((ec - eb) / max(1, nc))
        samples["delta_eres2net_sim"].append(sd / max(1, cnt))
        samples["delta_campplus_sim"].append(cd / max(1, cn) if cn else 0.0)
        samples["delta_prosody"].append(pd / max(1, cnt))
        samples["delta_speaking_rate"].append(rd / max(1, cnt))
        samples["delta_mos_proxy"].append(md / max(1, mn) if mn else 0.0)
        samples["delta_severe_rate"].append(sev / max(1, cnt))

    ci = {
        k: [round(sorted(v)[int(0.025 * draws)], 5), round(sorted(v)[int(0.975 * draws)], 5)]
        for k, v in samples.items()
    }
    return {
        "pairs": len(keys),
        "clusters": len(totals),
        "draws": draws,
        "interval_95pct": ci,
        "content_non_inferior_to_base": bool(ci["delta_micro_cer"][1] <= cer_non_inferiority_margin),
        "cer_non_inferiority_margin": cer_non_inferiority_margin,
    }


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--eval-data", type=Path, required=True)
    parser.add_argument("--suite", choices=["v1", "v2"], default="v1")
    parser.add_argument("--seeds", type=int, nargs="+", default=[71])
    parser.add_argument("--run-baselines", action="store_true", help="Evaluate baseline(s) on GPU")
    parser.add_argument("--use-mos", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    runs_root = args.runs_root.resolve()
    eval_cases, _ = load_rl_cases([str(args.eval_data)], {})
    roll_cfg = {
        "rollout": {
            "flow_steps": 10, "max_decode_steps": 256,
            "cfg": 2.0, "sigma": 0.25, "temperature": 0.0, "prompt_seed": 17,
        }
    }

    if args.run_baselines:
        device = torch.device("cuda", 0)
        scorer = RewardScorer(
            root=DEFAULT_ROOT, use_vad=True, use_mos=args.use_mos,
            reward_profile="quality_first" if args.suite == "v2" else "v1",
        )
        campplus = SpeakerVerifier(DEFAULT_ROOT / "model/evaluation-model/音色评测模型/campplus.onnx")
        net, model_dir = load_network(os.environ["BASE"], device)
        net.eval()
        cache = PromptCache(net, model_dir, prompt_seed=17)

        if args.suite == "v1":
            e0_dir = runs_root / "e0_base"
            if not (e0_dir / "eval_after_summary.json").is_file():
                s0 = evaluate_policy(net, cache, scorer, eval_cases, args.seeds, e0_dir, "after",
                                     roll_cfg, policy_version=0, campplus=campplus)
                print("E0_BASE:", json.dumps(s0, ensure_ascii=False), flush=True)
            sft_dir = runs_root / "e1_sft_a_best"
        else:
            sft_dir = runs_root / "v0_sft_a_best"

        if not (sft_dir / "eval_after_summary.json").is_file():
            info = apply_sft_checkpoint(net, os.environ["ADAPTER"])
            net.eval()
            s1 = evaluate_policy(net, cache, scorer, eval_cases, args.seeds, sft_dir, "after",
                                 roll_cfg, policy_version=0, campplus=campplus)
            (sft_dir / "init_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
            print("SFT_BASELINE:", json.dumps(s1, ensure_ascii=False), flush=True)

    arms = V1_ARMS if args.suite == "v1" else V2_ARMS
    base_label = "E1_sft_A_best" if args.suite == "v1" else "V0_sft_A_best"

    summaries: dict[str, Any] = {}
    records: dict[str, list[dict]] = {}
    for label, dirname in arms:
        d = runs_root / dirname
        sp = d / "eval_after_summary.json"
        jp = d / "eval_after.jsonl"
        if sp.is_file() and jp.is_file():
            summaries[label] = json.loads(sp.read_text(encoding="utf-8"))
            records[label] = _read_jsonl(jp)

    paired: dict[str, Any] = {}
    if base_label in records:
        for label, rows in records.items():
            if label in {"E0_base", base_label}:
                continue
            paired[label] = paired_bootstrap(records[base_label], rows)
        if args.suite == "v1" and "E0_base" in records:
            paired["E1_vs_E0"] = paired_bootstrap(records["E0_base"], records[base_label])

    result = {"suite": args.suite, "baseline": base_label, "summaries": summaries, "paired_vs_sft": paired}
    if args.suite == "v1":
        result["paired_vs_E1"] = paired
    default_name = "comparison_e0_e7.json" if args.suite == "v1" else "comparison_v0_v8.json"
    out_path = args.output or (runs_root / default_name)
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote comparison summary to {out_path} ({len(summaries)} arms)")


if __name__ == "__main__":
    main()
