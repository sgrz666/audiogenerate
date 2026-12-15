"""Run or verify the Ming 0.5B HSK comparison on the reorganized sg checkout."""

import argparse
from collections import Counter
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import random
from statistics import fmean
import sys
import time
import unicodedata

from .objectives import RewardWeights, advantages, coefficients, velocity_loss


PROJECT = Path("/data/shangguanrz/projectsss/speakgenerate/wyr~sgrz")
METHODS = {"E3": "grow", "E4": "grow", "E5": "loca", "E6": "nft"}
VOICE_IDS = {"A": "HSK4-1_Q01_U03", "B": "HSK5-3_Q13_U02", "C": "HSK6-3_Q16_U01"}
VOICE_TRANSCRIPTS = {
    "A": "不好意思,房间有点乱,我昨天刚搬过来,还没来得及收拾。",
    "B": "这个演员把小说里的人物演活了简直跟我心目中的女主角一模一样。",
    "C": "第二部分第十六到三十题请选出正确答案现在开始第十六到二十题。",
}
MASK_FIELDS = {"patch_labels", "patch_confidence", "patch_precision", "patch_recall"}


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8")
    temporary.replace(path)


def atomic_jsonl(path, rows):
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("w", encoding="utf8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def rows_from(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"Empty manifest or duplicate case IDs in {path}")
    for row in rows:
        if row["role"] not in VOICE_IDS or not row["text"].strip():
            raise ValueError(f"Invalid text or role for {row['id']}")
        if not Path(row["reference_wav"]).is_file() or not row["reference_text"].strip():
            raise ValueError(f"Incomplete reference for {row['id']}")
    return rows


@contextmanager
def locked_output(path, protocol):
    import fcntl
    path.mkdir(parents=True, exist_ok=True)
    with (path / ".worker.lock").open("a", encoding="ascii") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config = path / "config.json"
        if config.exists():
            if json.loads(config.read_text(encoding="utf8")) != protocol:
                raise ValueError(f"Configuration differs from the existing run at {path}")
        else:
            atomic_json(config, protocol)
        yield


def setup_cuda(memory_gib):
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expose one physical GPU using CUDA_VISIBLE_DEVICES")
    total = torch.cuda.get_device_properties(0).total_memory
    cap = int(memory_gib * (1024 ** 3))
    if cap <= 0:
        raise ValueError("GPU memory cap must be positive")
    torch.cuda.set_per_process_memory_fraction(min(1.0, cap / total), 0)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    return {"gpu": torch.cuda.get_device_name(0), "device_capacity_bytes": total,
            "allocator_limit_bytes": min(total, cap), "torch_version": str(torch.__version__)}


def memory_peaks():
    import torch
    return {"peak_tensor_bytes": torch.cuda.max_memory_allocated(0),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(0)}


def adapter_paths(root, exp, rejection_checkpoint):
    if exp == "E2":
        if rejection_checkpoint is None or not rejection_checkpoint.is_file():
            raise FileNotFoundError("Use --rejection-checkpoint with the completed official E2 SFT checkpoint")
        return {role: rejection_checkpoint for role in VOICE_IDS}
    if exp in {"E1", "E4", "E5", "E6"}:
        return {role: root / "experiments/ming_0.5b_sft" / (role + "_best.pt") for role in VOICE_IDS}
    return {}


def policy_assets(args):
    assets = args.project / "model" / "audio-model-origin" / "Ming-3.0-tts-0.5b"
    upstream = args.project / "tools" / "Ming-3.0-tts"
    adapters = adapter_paths(args.project, args.experiment, getattr(args, "rejection_checkpoint", None))
    return assets, upstream, adapters


def make_policy(args):
    import torch
    from .policy import Policy
    assets, upstream, adapters = policy_assets(args)
    bank = args.project / "experiments/audit/experimental_adaptation_native/audio"
    references = {role: (bank / (sid + ".wav"), VOICE_TRANSCRIPTS[role]) for role, sid in VOICE_IDS.items()}
    torch.manual_seed(args.seed)
    return Policy(assets, upstream, adapters or None, references, device="cuda:0",
                  rank=args.rank, nfe=10, max_patches=args.max_patches)


def make_reward(args, cases):
    from .reward import Rewards
    references = {}
    for row in cases:
        key, path = row["reference_id"], Path(row["reference_wav"]).resolve()
        if key in references and references[key] != path:
            raise ValueError(f"Reference ID maps to multiple audio files: {key}")
        references[key] = path
    model = Rewards(args.project / "model/evaluation-model", references, runtime_dir=args.reward_runtime)
    receipt = {"model": model.model_info, "reference_sha256": {key: file_hash(path) for key, path in references.items()}}
    path = args.run / "reward_assets.json"
    if path.exists() and receipt != json.loads(path.read_text(encoding="utf8")):
        raise ValueError(f"Reward assets or references changed under {args.run}")
    atomic_json(path, receipt)
    return model


def protocol_for(args, mode, hardware, fields):
    assets, upstream, adapters = policy_assets(args)
    reference_paths = {role: str(path) for role, path in adapters.items()}
    fingerprint = {str(path): file_hash(path) for path in set(adapters.values())}
    scripts = [Path(__file__), Path(__file__).with_name("objectives.py"), Path(__file__).with_name("policy.py"),
               Path(__file__).with_name("reward.py")]
    return {
        "experiment": args.experiment, "mode": mode, "seed": args.seed, "rank": args.rank, "nfe": 10,
        "generation_patch_cap": args.max_patches,
        "cases": str(args.cases), "cases_sha256": file_hash(args.cases),
        "base_path": str(assets), "base_weights_sha256": file_hash(assets / "model.safetensors"),
        "source": str(upstream), "upstream_sha256": {
            name: file_hash(upstream / name) for name in ("modeling_bailingmm.py", "fm/CFM.py", "sft/model.py")},
        "adapters": reference_paths, "adapter_hashes": fingerprint,
        "script_sha256": {path.name: file_hash(path) for path in scripts},
        "hardware": hardware,
    } | fields


def score_candidate(policy, reward, case, seed):
    from .policy import GenerationError

    started = time.perf_counter()
    metadata = {"id": case["id"], "text": case["text"], "role": case["role"],
                "split": case["split"], "reference_id": case["reference_id"], "seed": seed}
    target = case.get("spoken_text") or case["text"]
    try:
        rollout = policy.rollout(case | {"text": target}, seed)
    except GenerationError as error:
        characters = sum(c.isalnum() for c in unicodedata.normalize("NFKC", target).casefold())
        score = dict.fromkeys(RewardWeights.defaults, 0.0) | {
            "severe": True, "severe_flags": ["generation_error"], "sim_cosine": 0.0,
            "cer": 1.0, "substitutions": 0, "deletions": characters, "insertions": 0,
            "characters": characters, "transcript": "", "error": str(error),
        }
        return None, metadata | {"stopped": False, "seconds": 0.0, "patch_count": 0,
                                 "inference_seconds": time.perf_counter() - started, "score": score}
    synth_seconds = time.perf_counter() - started
    score = reward.score(rollout.audio, rollout.sample_rate, case | {"text": target},
                         rollout.stopped, rollout.patch_count)
    record = metadata | {"stopped": rollout.stopped, "patch_count": rollout.patch_count,
              "seconds": len(rollout.audio) / rollout.sample_rate, "inference_seconds": synth_seconds,
              "score": score}
    return rollout, record


def compact(record):
    return record | {"score": {k: v for k, v in record["score"].items() if k not in MASK_FIELDS}}


def write_audio(path, candidate):
    import soundfile
    temporary = path.with_suffix(".partial.wav")
    soundfile.write(temporary, candidate.audio, candidate.sample_rate, subtype="FLOAT")
    temporary.replace(path)


def save_state(path, obj):
    import torch
    temporary = path.with_suffix(".partial.pt")
    torch.save(obj, temporary)
    temporary.replace(path)


def draw_seed(seed, group_index, slot):
    return (seed * 1_000_003 + group_index * 31 + slot) % 2_147_483_647


def parameters_to_cpu(policy):
    return {key: value.detach().cpu().clone() for key, value in policy.state_dict().items()}


def load_lora(path, policy, protocol, *, expected_experiment=None):
    import torch
    state = torch.load(path, weights_only=True, map_location="cpu")
    for key in ("base_weights_sha256", "adapter_hashes", "rank", "nfe"):
        if state["identity"][key] != protocol[key]:
            raise ValueError(f"Checkpoint input mismatch: {key}")
    if expected_experiment and state["identity"]["experiment"] != expected_experiment:
        raise ValueError("Checkpoint experiment does not match evaluation")
    policy.load_state_dict(state["lora"])
    return state


def run_online(args, cases, hardware):
    import torch
    if any(case["split"] != "train" for case in cases):
        raise ValueError("Online training requires a train-only manifest")
    if len(cases) < args.steps * args.accumulate:
        raise ValueError("Supply enough unique train prompts for the requested optimizer updates")
    weights = RewardWeights(json.loads(args.reward_weights) if args.reward_weights else None)
    method = METHODS[args.experiment]
    protocol = protocol_for(args, "online", hardware, {
        "method": method, "updates_requested": args.steps, "group_size": args.group_size,
        "groups_per_update": args.accumulate, "lr": args.lr, "anchor_beta": args.beta,
        "reward_weights": weights.values, "reward_std_floor": weights.std_floor,
        "local_alpha": args.local_alpha, "nft_old_decay": args.nft_old_decay,
        "reward_runtime": str(args.reward_runtime),
    })
    with locked_output(args.run, protocol):
        if (args.run / "training_report.json").is_file():
            print("Training already completed", flush=True)
            return
        metrics_dir = args.run / "steps"
        metrics_dir.mkdir(exist_ok=True)
        print(f"{args.experiment} loading {method} policy and reward models", flush=True)
        reward, policy = make_reward(args, cases), make_policy(args)
        parameters = list(policy.parameters())
        initial = parameters_to_cpu(policy)
        optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=0)
        ema = initial if method == "nft" else {}
        checkpoint = args.run / "latest.pt"
        cursor = steps = 0
        if checkpoint.exists():
            saved = load_lora(checkpoint, policy, protocol, expected_experiment=args.experiment)
            cursor, steps, ema = saved["cursor"], saved["updates"], saved["ema"]
            optimizer.load_state_dict(saved["optimizer"])
            print(f"Resuming after {steps} steps and {cursor} groups", flush=True)
        shuffled = list(cases)
        random.Random(args.seed).shuffle(shuffled)
        identity = {key: protocol[key] for key in ("experiment", "base_weights_sha256", "adapter_hashes", "rank", "nfe")}
        while steps < args.steps and cursor < len(shuffled):
            optimizer.zero_grad(set_to_none=True)
            groups = []
            updated_on = 0
            for _ in range(min(args.accumulate, len(shuffled) - cursor)):
                case = shuffled[cursor]
                group_index = cursor
                cursor += 1
                if ema:
                    live = parameters_to_cpu(policy)
                    policy.load_state_dict(ema)
                try:
                    candidates = [score_candidate(policy, reward, case, draw_seed(args.seed, group_index, k))
                                  for k in range(args.group_size)]
                    if not (args.run / "native_replay_check.json").exists():
                        first = next((wave for wave, _ in candidates if wave is not None), None)
                        if first is not None:
                            replay_check = policy.replay_condition_error(first)
                            if not math.isfinite(replay_check["relative_rms"]) or replay_check["relative_rms"] > 0.1:
                                raise RuntimeError(f"Native and training replay diverged: {replay_check}")
                            atomic_json(args.run / "native_replay_check.json", replay_check)
                finally:
                    if ema:
                        policy.load_state_dict(live)
                group = [record["score"] for _, record in candidates]
                signal, deviations = advantages(group, weights)
                traces = []
                for index, (candidate, record) in enumerate(candidates):
                    if candidate is None:
                        traces.append(None)
                        continue
                    score = record["score"]
                    labels = score.get("patch_labels", [])
                    if candidate.patch_count < 1:
                        raise RuntimeError(f"{case['id']} yielded zero replayable patches")
                    if method == "loca" and len(labels) != candidate.patch_count:
                        raise ValueError("LoCA requires a local label for each generated patch")
                    has_local = method == "loca" and 0 in labels and 1 in labels
                    if abs(signal[index]) <= 1e-8 and not has_local:
                        traces.append(None)
                        continue
                    batch = policy.prepare(candidate, draw_seed(args.seed + 1, group_index, index))
                    with torch.no_grad():
                        ref, _ = policy.velocities(batch, variant="reference")
                        old = policy.velocities(batch, variant="old")[0] if ema else None
                    current, target = policy.velocities(batch, variant="train")
                    credit = torch.full((len(current),), signal[index], device=current.device)
                    if method == "loca":
                        credit = coefficients(signal[index], torch.as_tensor(labels, device=current.device), args.local_alpha)
                    loss, diagnostics = velocity_loss(method, current, target, ref, credit, args.beta, old=old,
                                                      time=batch.time if ema else None)
                    (loss / args.group_size / args.accumulate).backward()
                    traces.append({k: v.item() for k, v in diagnostics.items()})
                    del batch, ref, current, target, old, loss
                updated_on += bool(any(trace is not None for trace in traces))
                groups.append({"case": case["id"], "group_index": group_index, "advantage": signal,
                               "reward_std": deviations, "candidates": [compact(r) for _, r in candidates],
                               "known_error_patches": [r["score"].get("patch_labels", []).count(0) for _, r in candidates],
                               "known_correct_patches": [r["score"].get("patch_labels", []).count(1) for _, r in candidates],
                               "losses": traces})
            norm = 0.0
            if updated_on:
                norm = torch.nn.utils.clip_grad_norm_(parameters, 0.5, error_if_nonfinite=True).item()
                if norm > 0:
                    optimizer.step()
                    steps += 1
                    if ema:
                        new = parameters_to_cpu(policy)
                        ema = {key: value.lerp(new[key], 1 - args.nft_old_decay) for key, value in ema.items()}
            log = {"updates": steps, "groups_consumed": cursor, "grad_norm": norm,
                   "groups_with_signal": updated_on, "groups": groups, "gpu": memory_peaks()}
            atomic_json(metrics_dir / f"{cursor:06d}.json", log)
            save_state(checkpoint, {"identity": identity, "cursor": cursor, "updates": steps, "ema": ema,
                                    "lora": parameters_to_cpu(policy), "optimizer": optimizer.state_dict()})
            print(f"{args.experiment} update={steps}/{args.steps} prompts={cursor} grad={norm:.4g}", flush=True)
        if steps != args.steps:
            raise RuntimeError(f"Exhausted {cursor} train prompts after {steps} optimizer updates")
        final = parameters_to_cpu(policy)
        delta = math.sqrt(sum((val.float() - initial[key].float()).square().sum().item() for key, val in final.items()))
        if not math.isfinite(delta) or delta <= 0:
            raise RuntimeError("No verified change to trainable parameters")
        candidate_path = args.run / "candidate.pt"
        save_state(candidate_path, {"identity": identity, "cursor": cursor, "updates": steps, "lora": final})
        load_lora(candidate_path, policy, protocol, expected_experiment=args.experiment)
        step_logs = [json.loads(file.read_text(encoding="utf8")) for file in sorted(metrics_dir.glob("*.json"))]
        report = {"updates": steps, "groups": cursor, "rollouts": cursor * args.group_size,
                  "groups_with_content_signal": sum(g["reward_std"]["content"] > 1e-8
                                                    for step_log in step_logs for g in step_log["groups"]),
                  "lora_parameters": sum(p.numel() for p in parameters), "lora_delta_l2": delta,
                  "checkpoint_sha256": file_hash(candidate_path), "checkpoint_reloaded": True, "gpu": memory_peaks()}
        atomic_json(args.run / "training_report.json", report)
        print(json.dumps(report), flush=True)


def summarize(records):
    if not records:
        raise ValueError("Cannot summarize an empty comparison")
    aggregate = Counter()
    flags = Counter()
    components = {key: [] for key in RewardWeights.defaults}
    for record in records:
        score = record["score"]
        for key in ("substitutions", "deletions", "insertions", "characters"):
            aggregate[key] += score[key]
        flags.update(score["severe_flags"])
        for key in components:
            components[key].append(score[key])
    errors = sum(aggregate[key] for key in ("substitutions", "deletions", "insertions"))
    scores = [r["score"] for r in records]
    cosine = [s["sim_cosine"] for s in scores if s.get("sim_available", s["sim_cosine"] is not None)]
    mos = [s["mos"] for s in scores if s.get("mos") is not None]
    cpm_errors = [abs(s["cpm"] - s["target_cpm"]) for s in scores if s.get("cpm", 0) > 0]
    return {
        "count": len(records), "edits": dict(aggregate),
        "micro_cer": errors / aggregate["characters"],
        "mean_cer": fmean(r["score"]["cer"] for r in records),
        "camplus_cosine": fmean(s["sim_cosine"] or 0.0 for s in scores),
        "camplus_cosine_measured": fmean(cosine) if cosine else None, "camplus_scored": len(cosine),
        "mos_measured": fmean(mos) if mos else None, "mos_scored": len(mos),
        "mean_absolute_cpm_error": fmean(cpm_errors) if cpm_errors else None,
        "pause_alignment_coverage": fmean(s.get("pause_coverage", 0.0) for s in scores),
        "mean_rewards": {key: fmean(values) for key, values in components.items()},
        "severe": sum(r["score"]["severe"] for r in records), "severe_flags": dict(flags),
        "mean_seconds": fmean(r["seconds"] for r in records),
    }


def run_eval(args, cases, hardware):
    if args.experiment in METHODS and not args.checkpoint:
        raise ValueError("Supply --checkpoint for a trained online arm")
    protocol = protocol_for(args, "eval", hardware, {
        "seeds": args.eval_seeds, "rl_checkpoint": str(args.checkpoint) if args.checkpoint else None,
        "rl_checksum": file_hash(args.checkpoint) if args.checkpoint else None,
        "reward_runtime": str(args.reward_runtime),
    })
    with locked_output(args.run, protocol):
        wav_dir = args.run / "wav"
        wav_dir.mkdir(exist_ok=True)
        journal = args.run / "rows"
        journal.mkdir(exist_ok=True)
        policy, reward = make_policy(args), make_reward(args, cases)
        if args.checkpoint:
            load_lora(args.checkpoint, policy, protocol, expected_experiment=args.experiment)
        output = []
        for num, (case, seed) in enumerate(((c, s) for c in cases for s in args.eval_seeds), 1):
            path = journal / f"{num:05d}.json"
            if path.exists():
                record = json.loads(path.read_text(encoding="utf8"))
                if (record["id"], record["seed"]) != (case["id"], seed):
                    raise ValueError(f"Resume identity mismatch at {path}")
                if record["wav"] and not (args.run / record["wav"]).is_file():
                    raise FileNotFoundError(record["wav"])
            else:
                candidate, full = score_candidate(policy, reward, case, seed)
                name = None
                if candidate is not None:
                    name = f"wav/{num:05d}.wav"
                    write_audio(args.run / name, candidate)
                record = compact(full) | {"wav": name}
                atomic_json(path, record)
                if num == 1 or num % 10 == 0:
                    print(f"{args.experiment} evaluated {num}/{len(cases)*len(args.eval_seeds)}", flush=True)
            output.append(record)
        atomic_jsonl(args.run / "utterances.jsonl", output)
        summary = summarize(output) | {"gpu": memory_peaks(), "by_role": {
            role: summarize(group) for role in VOICE_IDS if (group := [r for r in output if r["role"] == role])
        }}
        atomic_json(args.run / "report.json", summary)
        print(json.dumps(summary, ensure_ascii=False), flush=True)


def run_collect(args, cases, hardware):
    if any(case["split"] != "train" for case in cases) or args.prompts > len(cases):
        raise ValueError("RFT requires the requested number of train prompts")
    weights = RewardWeights()
    cases = random.Random(args.seed).sample(cases, args.prompts)
    protocol = protocol_for(args, "collect", hardware, {
        "prompts": args.prompts, "tries": 2, "reward_runtime": str(args.reward_runtime),
        "selection": {"require_zero_cer": True, "minimum_speed_reward": 0.5,
                      "minimum_seconds": 1.0, "maximum_seconds": 30.0, "max_clipped_fraction": 0.0},
    })
    with locked_output(args.run, protocol):
        wav_dir = args.run / "accepted"
        wav_dir.mkdir(exist_ok=True)
        journal = args.run / "rows"
        journal.mkdir(exist_ok=True)
        reward, policy = make_reward(args, cases), make_policy(args)
        selected = []
        corpus = []
        for index, case in enumerate(cases):
            path = journal / f"{index:05d}.json"
            if path.exists():
                record = json.loads(path.read_text(encoding="utf8"))
                if record["id"] != case["id"]:
                    raise ValueError(f"RFT resume identity mismatch at {path}")
            else:
                candidates = [score_candidate(policy, reward, case, draw_seed(args.seed, index, slot)) for slot in (0, 1)]
                keep = []
                for slot, (candidate, sample) in enumerate(candidates):
                    score = sample["score"]
                    clipped = candidate is None or bool((abs(candidate.audio) >= 1.0).any())
                    rules = {
                        "content": score["cer"] == 0, "severe": not score["severe"],
                        "speed": score["speed"] >= 0.5, "clipping": not clipped,
                        "duration": 1 <= sample["seconds"] <= 30,
                    }
                    sample["gate"] = rules
                    if all(rules.values()):
                        keep.append(slot)
                sft_row = None
                if keep:
                    best = max(keep, key=lambda slot: weights.composite(candidates[slot][1]["score"]))
                    candidate, _ = candidates[best]
                    destination = (wav_dir / f"{index:05d}-{best}.wav").resolve()
                    write_audio(destination, candidate)
                    sft_row = {"audio": str(destination), "text": case.get("spoken_text") or case["text"],
                               "language": "Chinese", "task": "TTS", "speaker_condition": "reference",
                               "prompt_wav": case["reference_wav"], "prompt_text": case["reference_text"]}
                record = {"id": case["id"], "candidates": [compact(rec) for _, rec in candidates], "accepted": sft_row}
                atomic_json(path, record)
            if record["accepted"]:
                if not Path(record["accepted"]["audio"]).is_file():
                    raise FileNotFoundError(record["accepted"]["audio"])
                selected.append(record["accepted"])
            corpus.append(record)
            if index == 0 or (index + 1) % 10 == 0:
                print(f"E2 RFT accepted {len(selected)} of {index+1}/{len(cases)} prompts", flush=True)
        atomic_jsonl(args.run / "retained.jsonl", selected)
        atomic_jsonl(args.run / "selection.jsonl", corpus)
        if not selected:
            raise RuntimeError("The RFT quality gate accepted no training audio")
        atomic_json(args.run / "collection_report.json", {"prompts": len(cases), "candidates": 2 * len(cases),
                    "retained": len(selected), "retained_sha256": file_hash(args.run / "retained.jsonl")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "eval", "collect"))
    parser.add_argument("--project", type=Path, default=PROJECT)
    parser.add_argument("--reward-runtime", type=Path)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--experiment", choices=[f"E{k}" for k in range(7)], required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--rejection-checkpoint", type=Path)
    parser.add_argument("--max-gpu-gib", type=float, default=23.0)
    parser.add_argument("--rank", type=int, choices=(8, 16), default=8)
    parser.add_argument("--max-patches", type=int, default=384)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=250)
    parser.add_argument("--accumulate", type=int, default=4)
    parser.add_argument("--group-size", type=int, choices=(4, 8), default=4)
    parser.add_argument("--lr", type=float, default=2e-6)
    parser.add_argument("--beta", type=float, default=0.025)
    parser.add_argument("--local-alpha", type=float, default=0.2)
    parser.add_argument("--nft-old-decay", type=float, default=0.9)
    parser.add_argument("--reward-weights", help="JSON mapping of the five reward weights")
    parser.add_argument("--eval-seeds", type=int, nargs="+", default=[17])
    parser.add_argument("--prompts", type=int, default=1050)
    args = parser.parse_args()
    if args.mode == "train" and args.experiment not in METHODS:
        parser.error("Online train mode applies to E3 through E6")
    if args.mode == "collect" and args.experiment != "E0":
        parser.error("Rejection sampling draws from the frozen base E0")
    if (args.steps < 1 or args.accumulate < 1 or args.prompts < 1 or args.max_patches < 20
            or len(set(args.eval_seeds)) != len(args.eval_seeds)):
        parser.error("Invalid step, accumulation, prompt or evaluation-seed count")
    if not (0 < args.lr <= 1e-3 and 0 < args.beta <= 10 and 0 <= args.local_alpha <= 1
            and 0 <= args.nft_old_decay < 1 and 0 < args.max_gpu_gib <= 24):
        parser.error("Invalid optimizer or GPU memory settings")
    args.project, args.run, args.cases = args.project.resolve(), args.run.resolve(), args.cases.resolve()
    args.reward_runtime = (args.reward_runtime or args.project / "experiments/rl-ming/exam_models").resolve()
    if (args.reward_runtime / "python").is_dir():
        sys.path.insert(0, str(args.reward_runtime / "python"))
    cases = rows_from(args.cases)
    hardware = setup_cuda(args.max_gpu_gib)
    action = {"train": run_online, "eval": run_eval, "collect": run_collect}[args.mode]
    action(args, cases, hardware)


if __name__ == "__main__":
    main()
