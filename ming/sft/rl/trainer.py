"""Unified online RL trainer integrated into the official Ming 0.5B SFT framework (V1 + V2).

Supports:
- V1: GROW, original LoCA (4-way credit/threshold ablations), NVIDIA DiffusionNFT,
  JoyAI dynamic weighting, HSK 3-stage curriculum, all 6 parameter scopes, both replay
  routes (`latent_replay`, `waveform_reencode`), both reductions (`frame_mean`, `utterance_mean`).
- V2: Quality-First multi-reward suite, ContentGuard bounded penalties, `robust_quality`
  valid-mask normalization, `reliability_dynamic` scheduler, 5-dimension `MultiLocalRewardEngine`,
  `multireward_loca` credit assignment, optional `allow_local_only_update` (CER=0 local learning),
  and Stage-4 `gradient_attribution` debug mode.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
from statistics import fmean
import time
from typing import Any

import numpy as np
import soundfile as sf
import torch

from sft.checkpoint import (
    FORMAT_VERSION,
    restore_parameters,
    restore_rng,
    rng_state,
    save_checkpoint,
)
from sft.model import load_network
from sft.rl.advantages import DEFAULT_QUALITY_STD_FLOORS, compute_group_advantages
from sft.rl.ema import EMAModuleWrapper
from sft.rl.gradient_attribution import run_gradient_attribution
from sft.rl.local_alignment import align_errors_to_frames
from sft.rl.local_credit import (
    DEFAULT_MULTIREWARD_LOCAL_CREDIT,
    compute_multireward_local_advantages,
)
from sft.rl.local_rewards import MultiLocalRewardEngine
from sft.rl.losses.diffusion_nft import compute_diffusion_nft_loss
from sft.rl.losses.grow import compute_grow_loss
from sft.rl.losses.loca import compute_loca_loss
from sft.rl.policy import PolicyManager, VALID_RL_MODES
from sft.rl.replay import (
    build_replay_rows,
    replay_forward_models,
    verify_rollout_replay_consistency,
)
from sft.rl.reward_scheduler import QUALITY_FIRST_DEFAULT_WEIGHTS, RewardScheduler
from sft.rl.rewards import (
    ContentGuardConfig,
    DEFAULT_ROOT,
    RewardScorer,
    SpeakerVerifier,
    mono_16k,
)
from sft.rl.rollout import PromptCache, rollout_utterance


RL_ALGORITHMS = ("grow", "loca", "diffusion_nft")
CREDIT_MODES = ("sentence", "local", "multireward_loca")
SCHEDULER_MODES = ("static", "quality_first", "joyai_paper", "hsk_curriculum", "reliability_dynamic")
REPLAY_MODES = ("latent_replay", "waveform_reencode")
REDUCTION_MODES = ("frame_mean", "utterance_mean")
STD_MODES = ("grow_official", "legacy_floor", "joyai_global_batch", "robust_quality")
RM_METHODS = ("grpo", "exp", "exp_softmax")
REWARD_PROFILES = ("v1", "quality_first")
WEIGHT_MODES = ("fixed", "reliability_adaptive")

RL_DEFAULTS: dict[str, Any] = {
    "training_mode": "rl",
    "rl_algorithm": "grow",
    "credit_assignment": "sentence",
    "reward_scheduler": "static",
    "reward_profile": "v1",
    "weight_mode": "fixed",
    "replay_mode": "latent_replay",
    "loss_reduction": "frame_mean",
    "std_mode": "grow_official",
    "rm_method": "grpo",
    "rm_alpha": 0.1,
    "adv_clip_max": None,
    "init_adapter_path": None,
    "eval_data": None,
    "eval_seeds": [71, 101],
    "default_prompt_wav": None,
    "default_prompt_text": None,
    "default_reference_id": None,
    "prompts_per_step": 1,
    "seed": 42,
    "epochs": 1,
    "max_steps": None,
    "learning_rate": 1e-5,
    "min_learning_rate": 1e-6,
    "warmup_steps": 0,
    "weight_decay": 0.0,
    "gradient_clip": 1.0,
    "gradient_checkpointing": False,
    "save_every_steps": 10,
    "keep_last_checkpoints": 0,
    "log_every_steps": 1,
    "save_rollout_audio": True,
    "save_local_traces": False,
    "use_vad": True,
    "use_mos": False,
    "skip_eval": False,
    "run_eval_before": True,
    "eval_with_campplus": True,
    "verify_step0_equivalence": True,
    "verify_replay_consistency": True,
    "reward_root": None,
    "default_target_cpm": 225.0,
}

RL_TOP_KEYS = set(RL_DEFAULTS) | {
    "model_path", "train_data", "output_dir", "rollout", "trainable",
    "reward", "std_floors", "grow", "loca", "nft", "scheduler",
    "mpa", "sparse_events", "profile", "exclusive_defects", "quality_adapter", "rate_centers", "pronunciation_adapter", "device", "group_relative", "temporal", "pronunciation",
    "content_guard", "local_credit", "local_reward_options", "gradient_attribution",
}


def validate_rl_config(raw: dict[str, Any]) -> dict[str, Any]:
    """Validate and resolve a unified V1/V2 RL YAML config; reject unknown keys or invalid modes."""
    unknown = set(raw) - RL_TOP_KEYS
    if unknown:
        raise ValueError(f"Unknown RL training options: {sorted(unknown)}")
    cfg = dict(RL_DEFAULTS)
    cfg.update(raw)

    for key in ("model_path", "train_data", "output_dir"):
        if not cfg.get(key):
            raise ValueError(f"Missing required RL option: {key}")
    if isinstance(cfg["train_data"], str):
        cfg["train_data"] = [cfg["train_data"]]
    if cfg["rl_algorithm"] not in RL_ALGORITHMS:
        raise ValueError(f"Unknown rl_algorithm: {cfg['rl_algorithm']!r}; expected {RL_ALGORITHMS}")
    if cfg["credit_assignment"] not in CREDIT_MODES:
        raise ValueError(f"Unknown credit_assignment: {cfg['credit_assignment']!r}")
    if cfg["reward_scheduler"] not in SCHEDULER_MODES:
        raise ValueError(f"Unknown reward_scheduler: {cfg['reward_scheduler']!r}")
    if cfg["reward_profile"] not in REWARD_PROFILES:
        raise ValueError(f"Unknown reward_profile: {cfg['reward_profile']!r}")
    if cfg["weight_mode"] not in WEIGHT_MODES:
        raise ValueError(f"Unknown weight_mode: {cfg['weight_mode']!r}")
    if cfg["replay_mode"] not in REPLAY_MODES:
        raise ValueError(f"Unknown replay_mode: {cfg['replay_mode']!r}")
    if cfg["loss_reduction"] not in REDUCTION_MODES:
        raise ValueError(f"Unknown loss_reduction: {cfg['loss_reduction']!r}")
    if cfg["std_mode"] not in STD_MODES:
        raise ValueError(f"Unknown std_mode: {cfg['std_mode']!r}")
    if cfg["rm_method"] not in RM_METHODS:
        raise ValueError(f"Unknown rm_method: {cfg['rm_method']!r}")
    if cfg["adv_clip_max"] is not None and float(cfg["adv_clip_max"]) <= 0.0:
        raise ValueError("adv_clip_max must be null or positive")

    rollout_defaults = {
        "group_size": 4, "flow_steps": 10, "max_decode_steps": 256,
        "cfg": 2.0, "sigma": 0.25, "temperature": 0.0, "prompt_seed": 17,
    }
    cfg["rollout"] = {**rollout_defaults, **(raw.get("rollout") or {})}
    if int(cfg["rollout"]["group_size"]) < 2:
        raise ValueError("rollout.group_size must be >= 2")

    trainable_defaults = {
        "mode": "dit_lora", "lora_rank": 8, "lora_alpha": 16,
        "ar_target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
        "freeze_unused_heads": False,
    }
    cfg["trainable"] = {**trainable_defaults, **(raw.get("trainable") or {})}
    if cfg["trainable"]["mode"] not in VALID_RL_MODES:
        raise ValueError(f"Invalid trainable.mode: {cfg['trainable']['mode']!r}")

    if cfg["reward_profile"] == "quality_first" or cfg["reward_scheduler"] in {"quality_first", "reliability_dynamic"}:
        reward_defaults = {
            **QUALITY_FIRST_DEFAULT_WEIGHTS,
            "phoneme": 0.0,
            "number": 0.0,
        }
    else:
        reward_defaults = {
            "cer": 0.7, "speaker": 0.3, "speaking_rate": 0.0,
            "phoneme": 0.0, "prosody": 0.0, "naturalness": 0.0, "number": 0.0,
        }
    cfg["reward"] = {**reward_defaults, **(raw.get("reward") or {})}
    pron = cfg.get("pronunciation") or {}
    if float(cfg["reward"].get("phoneme", 0.0)) > 0 or pron.get("local"):
        if pron.get("backend","torchscript") not in {"torchscript","hanziflow"}:
            raise ValueError("Unknown pronunciation backend")
        required = ("model","labels") if pron.get("backend")=="hanziflow" else ("model","vocab","labels")
        if not all(pron.get(key) for key in required):
            raise ValueError("phoneme/polyphone reward requires a calibrated acoustic model, vocab and human labels")
        if cfg["std_mode"] != "robust_quality" or cfg["reward_scheduler"] not in ("static","quality_first"):
            raise ValueError("Pronunciation needs masked robust_quality and fixed reward scheduling")
        if pron.get("local") and not (cfg.get("group_relative") or {}).get("enabled"):
            raise ValueError("Pronunciation-LoCA needs group_relative")
        if (pron.get("min_clips",30) < 2 or not 0 < pron.get("min_accuracy",.9) <= 1
                or not 0 < pron.get("min_coverage",.8) <= 1):
            raise ValueError("Invalid pronunciation calibration thresholds")
    elif pron:
        raise ValueError("Set reward.phoneme or pronunciation.local")

    default_floors = DEFAULT_QUALITY_STD_FLOORS if cfg["std_mode"] == "robust_quality" else {"cer": 0.05, "speaker": 0.02}
    cfg["std_floors"] = {**default_floors, **dict(raw.get("std_floors") or {})}
    cfg["grow"] = {"beta": 0.025, **(raw.get("grow") or {})}

    is_multireward = cfg["credit_assignment"] == "multireward_loca"
    cfg["loca"] = {
        "alpha": 0.2, "m_plus": 0.1, "m_minus": 0.1, "rho": 0.5, "beta": 0.025,
        "use_local_credit": (
            cfg["credit_assignment"] in {"local", "multireward_loca"}
            or cfg["rl_algorithm"] == "loca"
        ),
        "use_thresholds": cfg["rl_algorithm"] == "loca",
        "timing_confidence": 0.35,
        "delta_clip": None,
        "allow_local_only_update": False,
        **(raw.get("loca") or {}),
    }

    # Resolve V2 multi-reward local_credit configuration
    raw_lc = raw.get("local_credit") or {}
    resolved_lc: dict[str, dict[str, Any]] = {}
    for dim, dflt in DEFAULT_MULTIREWARD_LOCAL_CREDIT.items():
        user_dim = raw_lc.get(dim) or {}
        resolved_lc[dim] = {
            "enabled": bool(user_dim.get("enabled", dflt["enabled"])),
            "alpha": float(user_dim.get("alpha", dflt["alpha"])),
            "lambda_weight": float(user_dim.get("lambda_weight", dflt["lambda_weight"])),
        }
    unknown_lc = set(raw_lc) - set(DEFAULT_MULTIREWARD_LOCAL_CREDIT)
    if unknown_lc:
        raise ValueError(f"Unknown local_credit dimensions: {sorted(unknown_lc)}")
    cfg["local_credit"] = resolved_lc

    cfg["local_reward_options"] = {
        "speaker_window_s": 2.4,
        "speaker_hop_s": 0.5,
        "speaker_min_active_s": 1.2,
        **(raw.get("local_reward_options") or {}),
    }

    relative = cfg["group_relative"] = {
        "enabled": False, "phrase_size": 4, "floors": {}, "regenerate_every": 0,
        **(raw.get("group_relative") or {}),
    }
    if relative["enabled"]:
        if not is_multireward or not cfg["loca"]["use_local_credit"]:
            raise ValueError("Group comparison requires active Multi-Reward LoCA")
        if relative["phrase_size"] < 2 or relative["regenerate_every"] < 0:
            raise ValueError("Invalid group comparison options")
        if any(not math.isfinite(v) or v <= 0 for v in relative["floors"].values()):
            raise ValueError("Invalid local standard deviation floor")
    aux = cfg["temporal"] = {"enabled": False, "duration": .05, "stop": .01,
                             "boundary": .02, **(raw.get("temporal") or {})}
    if aux["enabled"]:
        if cfg["trainable"]["mode"] not in ("ar_lora","ar_dit_lora","full"):
            raise ValueError("Temporal supervision needs a trainable AR backbone")
        if any(not math.isfinite(aux[k]) or aux[k] < 0 for k in ("duration","stop","boundary")) or not aux["duration"]:
            raise ValueError("Invalid temporal coefficients")
    if cfg.get("device","cuda") not in ("cpu","cuda"):
        raise ValueError("Use cpu or cuda")

    if pron.get("local"):
        relative["local_pronunciation"] = True
        cfg["local_credit"]["phoneme"] = dict(enabled=True,alpha=float(pron.get("alpha",.2)),lambda_weight=1.)
    profile = cfg.get("profile","formal" if cfg.get("sparse_events") or cfg.get("mpa") else "legacy")
    if profile not in ("legacy","formal","ablation"):
        raise ValueError("Unknown training profile")
    if profile == "formal" and pron.get("local") and "phoneme" not in (cfg.get("sparse_events") or {}).get("dimensions",{}):
        raise ValueError("Formal local pronunciation requires sparse phoneme credit")
    if profile == "formal":
        guard = {"enabled":True,"critical_content":True,"severe_advantage_cap":0.,
                 **(raw.get("content_guard") or {})}
        if (not all(guard[k] for k in ("enabled","critical_content")) or guard["severe_advantage_cap"]!=0
                or not guard.get("number_error_penalty",True)
                or any(not math.isfinite(float(guard.get(k,1))) or float(guard.get(k,1))<=0
                       for k in ("number_error_weight","max_total_penalty","severe_cer_weight"))):
            raise ValueError("Formal training requires Content Guard and zero severe advantage cap")
        cfg["content_guard"]=guard
    sparse = cfg.get("sparse_events")
    if sparse:
        dims = sparse["dimensions"]
        if not relative["enabled"] or not cfg["loca"]["use_thresholds"] or not dims:
            raise ValueError("Sparse events require group-relative LoCA with thresholds")
        if set(dims)-{"content","pause","phoneme"} or any(
            not cfg["local_credit"].get(k,{}).get("enabled") for k in dims):
            raise ValueError("Invalid or unverified sparse channel")
        if not all(math.isfinite(v) and v>0 for v in [sparse["weight"],*dims.values()]):
            raise ValueError("Expected positive finite event weights")
        cfg["loca"]["allow_local_only_update"]=True

    if "profile" in raw or sparse or cfg.get("mpa"):
        cfg["profile"] = profile

    # Resolve ContentGuard config
    cg_obj = ContentGuardConfig.from_dict(cfg.get("content_guard"))
    cfg["content_guard"] = {
        k: getattr(cg_obj, k) for k in ContentGuardConfig.__dataclass_fields__
    }

    cfg["gradient_attribution"] = {
        "enabled": False,
        "every_n_steps": 0,
        "save_frame_maps": True,
        "modes": [
            "no_local_credit",
            "full_multireward_loca",
            "speaker_only",
            "pause_only",
            "naturalness_only",
            "speaking_rate_only",
        ],
        **(raw.get("gradient_attribution") or {}),
    }

    cfg["nft"] = {
        "nft_beta": 0.5, "kl_beta": 0.001, "adv_clip_max": 5.0,
        "adv_mode": "all", "decay_type": 1, "weight_eps": 1e-5,
        "use_ema": False, "ema_decay": 0.995,
        **(raw.get("nft") or {}),
    }
    cfg["scheduler"] = {
        "joyai_switch_step": 200,
        "joyai_normalize": True,
        "hsk_stage_steps": None,
        "reliability_window": 8,
        "min_weight_ratio": 0.25,
        **(raw.get("scheduler") or {}),
    }
    if float(cfg["reward"].get("naturalness", 0.0)) > 0.0:
        cfg["use_mos"] = True
    if is_multireward and cfg["rl_algorithm"] != "loca":
        raise ValueError("credit_assignment='multireward_loca' requires rl_algorithm='loca'")
    return cfg


def load_rl_cases(paths: list[str], config: dict[str, Any]) -> tuple[list[dict[str, Any]], str]:
    """Load RL prompt JSONL files and compute deterministic SHA-256 fingerprint."""
    cases: list[dict[str, Any]] = []
    digest = hashlib.sha256()
    for p_str in paths:
        path = Path(p_str).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"RL manifest not found: {path}")
        raw_bytes = path.read_bytes()
        digest.update(str(path).encode("utf-8"))
        digest.update(raw_bytes)
        for line_no, line in enumerate(raw_bytes.decode("utf-8-sig").splitlines(), 1):
            if not line.strip():
                continue
            row = json.loads(line)
            item = dict(row)
            item["id"] = str(row.get("id") or row.get("sample_id") or f"{path.stem}:{line_no}")
            item["language"] = str(row.get("language") or row.get("language_id") or "Chinese")
            pw = row.get("prompt_wav") or row.get("reference_wav") or config.get("default_prompt_wav")
            pt = row.get("prompt_text") or row.get("reference_text") or config.get("default_prompt_text")
            if pw:
                pw_path = Path(pw)
                if not pw_path.is_absolute():
                    pw_path = (path.parent / pw_path).resolve()
                item["prompt_wav"] = str(pw_path)
            if pt:
                item["prompt_text"] = str(pt)
            item["reference_id"] = row.get("reference_id") or config.get("default_reference_id")
            cases.append(item)
    if not cases:
        raise ValueError("No RL cases loaded from train_data")
    if config.get("quality_adapter"):
        digest.update(Path(config["quality_adapter"]).resolve().read_bytes())
    if config.get("pronunciation_adapter"):
        digest.update(Path(config["pronunciation_adapter"]).resolve().read_bytes())
    if config.get("init_adapter_path"):
        digest.update(Path(config["init_adapter_path"]).resolve().read_bytes())
    return cases, digest.hexdigest()


def _extract_reward_components(scores: list[dict[str, Any]]) -> dict[str, list[float]]:
    return {
        "cer": [s["cer_reward"] for s in scores],
        "content": [s["content"] for s in scores],
        "speaker": [s["speaker"] for s in scores],
        "speaking_rate": [s["speaking_rate"] for s in scores],
        "prosody": [s["prosody"] for s in scores],
        "naturalness": [s["naturalness"] for s in scores],
        "number": [s["number_reward"] for s in scores],
        "phoneme": [s.get("phoneme") for s in scores],
    }


def _extract_reward_valid_masks(scores: list[dict[str, Any]]) -> dict[str, list[bool]]:
    keys = ("cer", "content", "speaker", "speaking_rate", "prosody", "naturalness", "number", "phoneme")
    return {
        k: [bool((s.get("reward_valid") or {}).get(k, True)) for s in scores]
        for k in keys
    }


def _aggregate_eval(records: list[dict[str, Any]]) -> dict[str, Any]:
    counts = Counter()
    for r in records:
        for k in ("substitutions", "deletions", "insertions", "characters"):
            counts[k] += int(r[k])
    errs = counts["substitutions"] + counts["deletions"] + counts["insertions"]
    num_accs = [r["number_accuracy"] for r in records if r.get("number_accuracy") is not None]
    camp_vals = [r["campplus_sim"] for r in records if r.get("campplus_sim") is not None]
    mos_vals = [r["mos"] for r in records if r.get("mos") is not None]
    defect_vals = [r["acoustic_defect_free_score"] for r in records if r.get("acoustic_defect_free_score") is not None]
    pros_v2_vals = [r["prosody_v2"] for r in records if r.get("prosody_v2") is not None]
    rate_v2_vals = [r["speaking_rate_v2"] for r in records if r.get("speaking_rate_v2") is not None]
    readings = [u for r in records for u in r.get("pronunciation_units", [])]
    requested = sum(r.get("pronunciation_requested",0) for r in records)
    return {
        "clips": len(records),
        "micro_cer": errs / max(1, counts["characters"]),
        "macro_cer": fmean(r["cer"] for r in records),
        "eres2net_sim": fmean(r["sim"] for r in records),
        "campplus_sim": fmean(camp_vals) if camp_vals else None,
        "campplus_coupling_note": (
            "CAM++ is held out from training rewards, but Ming-3.0-TTS base uses campplus.onnx "
            "as its internal reference-speaker condition encoder."
        ),
        "overall_cpm": fmean(r["overall_cpm"] for r in records),
        "active_cpm": fmean(r["active_cpm"] for r in records),
        "pause_score": fmean(r["pause"] for r in records),
        "prosody_v2_score": fmean(pros_v2_vals) if pros_v2_vals else None,
        "speaking_rate_v2_score": fmean(rate_v2_vals) if rate_v2_vals else None,
        "naturalness_mos": fmean(mos_vals) if mos_vals else None,
        "naturalness_mos_is_machine_proxy": True,
        "acoustic_defect_free_score": fmean(defect_vals) if defect_vals else None,
        "number_accuracy": fmean(num_accs) if num_accs else None,
        "number_cases": len(num_accs),
        "polyphone_missing_rate": 1-len(readings)/requested if requested else None,
        "polyphone_accuracy": fmean(u["margin"]>0 for u in readings) if readings else None,
        "polyphone_requested": requested,
        "polyphone_covered": len(readings),
        "stop_rate": fmean(float(r["stopped"]) for r in records),
        "severe_rate": fmean(float(r["severe"]) for r in records),
        "mean_duration_s": fmean(r["duration_s"] for r in records),
        "mean_rtf": fmean(r["rtf"] for r in records),
        "substitutions": counts["substitutions"],
        "deletions": counts["deletions"],
        "insertions": counts["insertions"],
        "characters": counts["characters"],
    }


def evaluate_policy(
    network: torch.nn.Module,
    prompt_cache: PromptCache,
    scorer: RewardScorer,
    cases: list[dict[str, Any]],
    seeds: list[int],
    output_dir: Path,
    stage: str,
    config: dict[str, Any],
    *,
    policy_version: int,
    campplus: SpeakerVerifier | None = None,
    backend=None,
) -> dict[str, Any]:
    """Run paired deterministic evaluation, saving WAVs and detailed JSONL."""
    audio_dir = output_dir / f"eval_{stage}"
    audio_dir.mkdir(parents=True, exist_ok=True)
    rcfg = config["rollout"]
    records: list[dict[str, Any]] = []
    jsonl_path = output_dir / f"eval_{stage}.jsonl"
    if jsonl_path.exists():
        jsonl_path.unlink()

    skip_fields = {"edits", "character_timestamps", "speech_regions_s", "energy_regions_s", "pause_observations"}
    for case in cases:
        for seed in seeds:
            r = rollout_utterance(
                network, prompt_cache, case, int(seed),
                policy_version=policy_version,
                cfg=float(rcfg["cfg"]),
                sigma=float(rcfg["sigma"]),
                temperature=float(rcfg["temperature"]),
                flow_steps=rcfg["flow_steps"],
                max_decode_steps=int(rcfg["max_decode_steps"]),
            )
            wav_name = f"{case['id']}_seed{seed}.wav"
            wav_path = audio_dir / wav_name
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
            if backend is not None:
                from sft.rl.pronunciation import annotate
                annotate(backend,case,sc,r,config["loca"]["timing_confidence"])
            if config.get("content_guard",{}).get("critical_content",False):
                from sft.rl.rewards import apply_critical_guard
                apply_critical_guard(sc,scorer.content_guard_cfg)
            camp_sim = None
            if campplus is not None:
                try:
                    camp_sim = campplus.cosine(mono_16k(r.waveform, r.sample_rate), case["prompt_wav"])
                except ValueError:
                    camp_sim = None
            dur = len(r.waveform) / r.sample_rate
            rec = {
                "stage": stage,
                "sample_id": case["id"],
                "seed": int(seed),
                "policy_version": int(policy_version),
                "text": case["text"],
                "reference_id": case.get("reference_id"),
                "hsk_level": case.get("hsk_level"),
                "exam_type": case.get("exam_type"),
                "wav": str(wav_path.relative_to(output_dir)),
                "pronunciation": r.pronunciation,
                "patch_count": r.patch_count,
                "elapsed_s": r.elapsed_s,
                "rtf": r.elapsed_s / max(dur, 1e-6),
                "campplus_sim": camp_sim,
                **{k: v for k, v in sc.items() if k not in skip_fields},
            }
            records.append(rec)
            with jsonl_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    summary = _aggregate_eval(records)
    (output_dir / f"eval_{stage}_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


def run_rl_training(config: dict[str, Any], *, resume: str | None = None) -> dict[str, Any]:
    """Execute online training on CUDA or explicitly selected CPU."""
    if config.get("device","cuda") == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("RL training requires a CUDA GPU")
    device = torch.device("cpu" if config.get("device") == "cpu" else "cuda:0")
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)
    relative = config["group_relative"]

    seed = int(config["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    output = Path(config["output_dir"]).resolve()
    if not resume and (output / "resolved_config.json").exists():
        raise ValueError(f"Output directory already has a run: {output}; use --resume or a new output_dir")
    output.mkdir(parents=True, exist_ok=True)

    train_cases, dataset_fp = load_rl_cases(config["train_data"], config)
    eval_cases: list[dict[str, Any]] = []
    if config.get("eval_data") and not config.get("skip_eval", False):
        eval_paths = [config["eval_data"]] if isinstance(config["eval_data"], str) else list(config["eval_data"])
        eval_cases, _ = load_rl_cases(eval_paths, config)

    backend = None
    if config.get("pronunciation"):
        from sft.rl.pronunciation import verified_backend, annotate
        from sft.rl.reading_data import audit_splits
        audit_splits(train_cases+eval_cases)
        if any(c["split"] != "train" for c in train_cases) or any(c["split"] == "train" for c in eval_cases):
            raise ValueError("Invalid pronunciation split")
        if not any(c.get("readings") for c in train_cases[:int(config.get("max_steps") or len(train_cases))*config["prompts_per_step"]]):
            raise ValueError("Training set lacks reviewed competing readings")
        backend, calibration = verified_backend(config["pronunciation"], train_cases+eval_cases)
        dataset_fp = hashlib.sha256((dataset_fp+json.dumps(calibration,sort_keys=True)).encode()).hexdigest()
        (output/"calibration.json").write_text(json.dumps(calibration,indent=2),encoding="utf8")
    network, model_dir = load_network(config["model_path"], device)
    config["model_path"] = model_dir

    alg = config["rl_algorithm"]
    credit_mode = config["credit_assignment"]
    pm = PolicyManager(network, model_dir, config, need_old_policy=(alg == "diffusion_nft"))
    if config.get("mpa"):
        config["mpa"]={**config["mpa"],**pm.current_network.pronunciation_adapter.options}
    param_summary = pm.parameter_summary()

    prompts_per_step = int(config["prompts_per_step"])
    steps_per_epoch = math.ceil(len(train_cases) / prompts_per_step)
    target_steps = int(config["max_steps"]) if config["max_steps"] is not None else int(config["epochs"]) * steps_per_epoch

    named_trainable = [(n, p) for n, p in pm.current_network.named_parameters() if p.requires_grad]
    trainable_params = [p for _, p in named_trainable]
    optimizer = torch.optim.AdamW(
        trainable_params, lr=float(config["learning_rate"]), weight_decay=float(config["weight_decay"])
    )

    def lr_factor(step_idx: int) -> float:
        warmup = int(config["warmup_steps"])
        if step_idx < warmup:
            return (step_idx + 1) / max(warmup, 1)
        ratio = float(config["min_learning_rate"]) / float(config["learning_rate"])
        progress = min(1.0, (step_idx - warmup) / max(1, target_steps - warmup))
        return ratio + (1.0 - ratio) * (1.0 + math.cos(math.pi * progress)) / 2.0

    lr_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)

    ema = None
    if alg == "diffusion_nft" and config["nft"].get("use_ema", False):
        ema = EMAModuleWrapper(trainable_params, decay=float(config["nft"].get("ema_decay", 0.995)), device=device)

    step = 0
    updates_applied = 0
    if resume:
        ckpt_path = Path(resume)
        if resume == "latest":
            d = output / "checkpoints"
            ckpt_path = d / (d / "latest.txt").read_text(encoding="utf-8").strip()
        saved = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if saved.get("format_version") != FORMAT_VERSION:
            raise ValueError("Unsupported RL checkpoint format")
        if saved["config"] != config or saved["dataset_fingerprint"] != dataset_fp:
            raise ValueError("Resume requires identical resolved config and dataset_fingerprint")
        rl_state = saved.get("rl_state") or {}
        if rl_state.get("reference_digest") != pm.initial_reference_digest:
            raise ValueError("Reference policy digest mismatch on resume")
        restore_parameters(pm.current_network, saved["trainable"])
        optimizer.load_state_dict(saved["optimizer"])
        lr_scheduler.load_state_dict(saved["scheduler"])
        if rl_state.get("old_state") is not None and pm.old_network is not None:
            pm.load_old_state_dict(rl_state["old_state"])
        if rl_state.get("ema_state") is not None and ema is not None:
            ema.load_state_dict(rl_state["ema_state"])
        pm.policy_version = int(rl_state.get("policy_version", 0))
        pm.old_policy_version = int(rl_state.get("old_policy_version", 0))
        step = int(saved["progress"]["step"])
        updates_applied = int(saved["progress"].get("updates_applied", 0))
        restore_rng(saved["rng_states"][0])
        del saved

    (output / "resolved_config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    (output / "policy_summary.json").write_text(
        json.dumps(
            {**param_summary, "dataset_fingerprint": dataset_fp, "train_cases": len(train_cases),
             "eval_cases": len(eval_cases), "target_steps": target_steps, "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None},
            indent=2, ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(json.dumps({
        "event": "init", "mode": pm.mode, "algorithm": alg, "credit_assignment": credit_mode,
        "reward_profile": config["reward_profile"], "std_mode": config["std_mode"],
        "trainable": param_summary["total_trainable"], "by_component": param_summary["by_component"],
        "target_steps": target_steps, "resumed_from_step": step,
    }, ensure_ascii=False), flush=True)

    prompt_cache = PromptCache(pm.current_network, model_dir, prompt_seed=int(config["rollout"]["prompt_seed"]))
    reward_root = Path(config["reward_root"]) if config.get("reward_root") else DEFAULT_ROOT
    cg_cfg = ContentGuardConfig.from_dict(config.get("content_guard"))
    scorer = RewardScorer(
        root=reward_root,
        use_vad=bool(config["use_vad"]),
        use_mos=bool(config["use_mos"]),
        default_target_cpm=float(config["default_target_cpm"]),
        timing_confidence=float(config["loca"]["timing_confidence"]),
        reward_profile=config["reward_profile"],
        content_guard=cg_cfg,
    )

    scorer.exclusive_defects = bool(config.get("exclusive_defects",False))
    scorer.rate_centers = bool(config.get("rate_centers",False))
    local_engine = None
    if credit_mode == "multireward_loca":
        lopt = config["local_reward_options"]
        local_engine = MultiLocalRewardEngine(
            speaker_verifier=scorer.speaker,
            local_credit_cfg=config["local_credit"],
            timing_confidence=float(config["loca"]["timing_confidence"]),
            default_target_cpm=float(config["default_target_cpm"]),
            speaker_window_s=float(lopt["speaker_window_s"]),
            speaker_hop_s=float(lopt["speaker_hop_s"]),
            speaker_min_active_s=float(lopt["speaker_min_active_s"]),
        )

    campplus = None
    if eval_cases and config.get("eval_with_campplus", True):
        camp_path = reward_root / "model/evaluation-model/音色评测模型/campplus.onnx"
        if camp_path.is_file():
            campplus = SpeakerVerifier(camp_path)

    sched_cfg = config["scheduler"]
    reward_scheduler = RewardScheduler(
        config["reward_scheduler"],
        config["reward"],
        total_steps=target_steps,
        joyai_switch_step=int(sched_cfg["joyai_switch_step"]),
        joyai_normalize=bool(sched_cfg["joyai_normalize"]),
        hsk_stage_steps=tuple(sched_cfg["hsk_stage_steps"]) if sched_cfg.get("hsk_stage_steps") else None,
        reliability_window=int(sched_cfg.get("reliability_window", 8)),
        min_weight_ratio=float(sched_cfg.get("min_weight_ratio", 0.25)),
    )

    eval_before = None
    if eval_cases and step == 0 and config.get("run_eval_before", True):
        eval_before = evaluate_policy(
            pm.current_network, prompt_cache, scorer, eval_cases, list(config["eval_seeds"]),
            output, "before", config, policy_version=pm.policy_version, campplus=campplus, backend=backend,
        )
        print(json.dumps({"event": "eval_before", **eval_before}, ensure_ascii=False), flush=True)

    rcfg = config["rollout"]
    group_size = int(rcfg["group_size"])
    step0_checked = step > 0
    replay_checked = step > 0
    rollout_dir = output / "rollouts"
    if config["save_rollout_audio"]:
        rollout_dir.mkdir(parents=True, exist_ok=True)
    trace_dir = output / "local_traces"
    if config.get("save_local_traces", False):
        trace_dir.mkdir(parents=True, exist_ok=True)

    while step < target_steps:
        step += 1
        t_step = time.perf_counter()
        batch_cases = [
            train_cases[((step - 1) * prompts_per_step + p_i) % len(train_cases)]
            for p_i in range(prompts_per_step)
        ]

        t_roll = time.perf_counter()
        r_ver = pm.rollout_version

        def collect(prefix):
            rollouts = []
            scores = []
            for p_i, case in enumerate(batch_cases):
                for g_i in range(group_size):
                    r_seed = seed + step * 1000 + p_i * 100 + g_i
                    r = rollout_utterance(
                        pm.rollout_network, prompt_cache, case, r_seed,
                        policy_version=pm.rollout_version,
                        cfg=float(rcfg["cfg"]),
                        sigma=float(rcfg["sigma"]),
                        temperature=float(rcfg["temperature"]),
                        flow_steps=rcfg["flow_steps"],
                        max_decode_steps=int(rcfg["max_decode_steps"]),
                    )
                    if config["save_rollout_audio"]:
                        sf.write(
                            rollout_dir / f"{prefix}step{step:04d}_p{p_i}_g{g_i}_{case['id']}_s{r_seed}.wav",
                            r.waveform, r.sample_rate, subtype="FLOAT",
                        )
                    sc = scorer.score(
                        r.waveform, r.sample_rate, case["text"], case["prompt_wav"],
                        stopped=r.stopped,
                        target_cpm=case.get("target_cpm"),
                        target_cpm_range=case.get("target_cpm_range"),
                        hsk_level=case.get("hsk_level"),
                        exam_type=case.get("exam_type"),
                        pause_targets=case.get("pause_targets"),
                    )
                    if backend is not None:
                        annotate(backend,case,sc,r,config["loca"]["timing_confidence"])
                    if cg_cfg.enabled and cg_cfg.critical_content:
                        from sft.rl.rewards import apply_critical_guard
                        apply_critical_guard(sc,cg_cfg)
                    if case.get("phrases"):
                        spans = case["phrases"]
                        if any(not 0 <= a < b <= len(sc["reference_normalized"]) or
                               (i and a < spans[i-1][1]) for i,(a,b) in enumerate(spans)):
                            raise ValueError("Expected sorted non-overlapping normalized phrase spans")
                        sc["phrase_spans"] = dict(spans)
                    sc["reference_wav"] = case["prompt_wav"]
                    rollouts.append(r)
                    scores.append(sc)
            return rollouts, scores

        rollouts, scores = collect("")
        rollout_s = time.perf_counter() - t_roll

        replay_consistency = None
        if not replay_checked and config.get("verify_replay_consistency", True):
            replay_consistency = verify_rollout_replay_consistency(rollouts[0], pm.current)
            replay_checked = True

        sched_dec = reward_scheduler.get_weights(step)
        valid_masks = _extract_reward_valid_masks(scores) if config["std_mode"] == "robust_quality" else None
        adv_info = compute_group_advantages(
            _extract_reward_components(scores),
            sched_dec.weights,
            group_size=group_size,
            rm_method=config["rm_method"],
            alpha=float(config["rm_alpha"]),
            std_mode=config["std_mode"],
            std_floors=config["std_floors"],
            valid_masks=valid_masks,
            weight_mode=config["weight_mode"],
            content_guard_penalties=[s["content_guard_penalty"] for s in scores] if cg_cfg.enabled else None,
            content_guard_severe=[s["content_guard_severe"] for s in scores] if cg_cfg.enabled else None,
            severe_advantage_cap=cg_cfg.severe_advantage_cap if cg_cfg.enabled else None,
            adv_clip_max=config["adv_clip_max"],
            cer_values=[s["cer"] for s in scores],
            device=device,
        )
        reward_scheduler.observe_step(adv_info["per_reward_valid_ratio"], adv_info["per_reward_has_signal"])

        # Prepare local rewards early if Multi-Reward LoCA is enabled (needed for local-only update check too)
        rows = None
        local_bundle = None
        multireward_diag = None
        unit_trace = None
        events = []
        sparse = config.get("sparse_events")
        update_trigger = "global"
        skip_reason = None
        should_update = not adv_info["skip_update"]

        if credit_mode == "multireward_loca" and local_engine is not None and (
            should_update or bool(config["loca"].get("allow_local_only_update", False))
        ):
            rows = build_replay_rows(rollouts, pm.current, replay_mode=config["replay_mode"])
            patch_size = int(pm.current_network.patch_size)
            vf_list = [int(r_obj["_valid_frames"]) for r_obj in rows]
            local_bundle = local_engine.extract_batch(rollouts, scores, vf_list, patch_size=patch_size)
            if relative["enabled"]:
                from sft.rl.group_credit import apply_group_credit
                credit_inputs, unit_trace, defects = apply_group_credit(
                    local_bundle, scores, vf_list, group_size, relative, config["loca"]["timing_confidence"])
                credit_inputs = {k: {name: val.to(device) for name,val in item.items()}
                                 for k,item in credit_inputs.items()}
            else:
                credit_inputs = local_bundle.to(device).as_credit_inputs()
            if sparse:
                from sft.rl.losses.events import split_credit, event_loss
                credit_inputs,events=split_credit(credit_inputs,unit_trace,sparse["dimensions"],group_size,
                    [s["content_guard_severe"] for s in scores] if cg_cfg.enabled else None)
            # Check whether local credit itself has nonzero reliable variance
            if not should_update and bool(config["loca"].get("allow_local_only_update", False)):
                pad_masks = []
                for r_obj in rows:
                    vf = int(r_obj["_valid_frames"])
                    tot = int(r_obj["_steps"]) * patch_size
                    pm_t = torch.zeros(tot, dtype=torch.bool, device=device)
                    pm_t[:vf] = True
                    pad_masks.append(pm_t.view(int(r_obj["_steps"]), patch_size))
                tmp_mask = torch.cat(pad_masks, dim=0)
                _, _, _, probe_diag = compute_multireward_local_advantages(
                    adv_info["flat_advantages"],
                    credit_inputs,
                    tmp_mask,
                    dim_configs=config["local_credit"],
                    counts=[int(r_obj["_steps"]) for r_obj in rows],
                    delta_clip=config["loca"].get("delta_clip"),
                )
                if events or probe_diag["has_local_signal"]:
                    should_update = True
                    update_trigger = "sparse_only" if events and not probe_diag["has_local_signal"] else "local_only"
                else:
                    skip_reason = "zero_global_and_local_signal"
                    multireward_diag = probe_diag
        elif not should_update:
            skip_reason = "zero_variance"

        updated = False
        loss_diag: dict[str, Any] = {}
        grad_norms: dict[str, float] = {}
        param_deltas: dict[str, float] = {}
        old_sync_info = None
        step0_diff = None
        loca_align_stats = None
        grad_attr_summary = None
        t_upd = time.perf_counter()

        if should_update:
            if rows is None:
                rows = build_replay_rows(rollouts, pm.current, replay_mode=config["replay_mode"])
            flow_seed = seed + step * 9973
            fwd = replay_forward_models(
                pm.current, pm.reference, rows,
                old=pm.old if alg == "diffusion_nft" else None,
                seed=flow_seed, use_bf16=True,
            )

            if not step0_checked and config.get("verify_step0_equivalence", True):
                step0_diff = float(
                    (fwd["current"]["prediction"].detach().float()
                     - fwd["reference"]["prediction"].detach().float()).abs().max().item()
                )
                if step0_diff > 1e-4:
                    raise RuntimeError(f"Step-0 current vs reference velocity mismatch: {step0_diff}")
                step0_checked = True

            cur_pred = fwd["current"]["prediction"]
            ref_pred = fwd["reference"]["prediction"]
            target_v = fwd["current"]["target_velocity"]
            valid_mask = fwd["valid_mask"]
            counts = fwd["counts"]
            flat_adv = adv_info["flat_advantages"]

            # Optional Stage-4 Gradient Attribution Debug pass (same rollout, model, noise, time)
            ga_cfg = config["gradient_attribution"]
            run_ga = (
                bool(ga_cfg.get("enabled", False))
                and credit_mode == "multireward_loca"
                and local_bundle is not None
                and (step == 1 or (int(ga_cfg.get("every_n_steps", 0)) > 0 and step % int(ga_cfg["every_n_steps"]) == 0))
            )
            if run_ga:
                fixed_noise, fixed_time = fwd["noise"], fwd["time"]

                def _ga_forward():
                    r_fwd = replay_forward_models(
                        pm.current, pm.reference, rows,
                        noise=fixed_noise, time=fixed_time, use_bf16=True,
                    )
                    return {
                        "prediction": r_fwd["current"]["prediction"],
                        "ref_prediction": r_fwd["reference"]["prediction"],
                        "target_velocity": r_fwd["current"]["target_velocity"],
                        "valid_mask": r_fwd["valid_mask"],
                    }

                ga_res = run_gradient_attribution(
                    _ga_forward,
                    named_trainable,
                    flat_adv,
                    credit_inputs,
                    config["local_credit"],
                    counts=counts,
                    m_plus=float(config["loca"]["m_plus"]),
                    m_minus=float(config["loca"]["m_minus"]),
                    rho=float(config["loca"]["rho"]),
                    beta=float(config["loca"]["beta"]),
                    use_thresholds=bool(config["loca"]["use_thresholds"]),
                    reduction=config["loss_reduction"],
                    delta_clip=config["loca"].get("delta_clip"),
                    modes=list(ga_cfg.get("modes") or []),
                    return_frame_maps=bool(ga_cfg.get("save_frame_maps", True)),
                    events=events, event_weight=sparse["weight"] if sparse else 0.,
                    severe=[s["content_guard_severe"] for s in scores] if cg_cfg.critical_content else None,
                )
                (output / f"grad_attr_step{step:04d}.json").write_text(
                    json.dumps(ga_res, indent=2, ensure_ascii=False), encoding="utf-8"
                )
                grad_attr_summary = ga_res["modes"]
                # Recompute clean forward graph for the actual training backward pass
                fwd = replay_forward_models(
                    pm.current, pm.reference, rows,
                    old=pm.old if alg == "diffusion_nft" else None,
                    noise=fixed_noise, time=fixed_time, use_bf16=True,
                )
                cur_pred = fwd["current"]["prediction"]
                ref_pred = fwd["reference"]["prediction"]
                target_v = fwd["current"]["target_velocity"]
                valid_mask = fwd["valid_mask"]
                counts = fwd["counts"]

            if alg == "grow":
                loss, ldiag = compute_grow_loss(
                    cur_pred, ref_pred, target_v, valid_mask, flat_adv,
                    beta=float(config["grow"]["beta"]),
                    counts=counts, reduction=config["loss_reduction"],
                )
            elif alg == "loca":
                loca_cfg = config["loca"]
                if credit_mode == "multireward_loca":
                    assert local_bundle is not None
                    a_frame, delta_frame, per_dim_deltas, multireward_diag = compute_multireward_local_advantages(
                        flat_adv,
                        credit_inputs,
                        valid_mask,
                        dim_configs=config["local_credit"],
                        counts=counts,
                        delta_clip=loca_cfg.get("delta_clip"),
                    )
                    if cg_cfg.enabled and cg_cfg.critical_content:
                        severe=torch.tensor([s["content_guard_severe"] for s in scores],device=device)
                        capped=torch.repeat_interleave(severe,torch.as_tensor(counts,device=device))[:,None]
                        a_frame=torch.where(capped,a_frame.clamp_max(0.),a_frame)
                    loss, ldiag = compute_loca_loss(
                        cur_pred, ref_pred, target_v, valid_mask, flat_adv,
                        frame_advantages=a_frame if loca_cfg["use_local_credit"] else None,
                        frame_deltas=delta_frame if loca_cfg["use_local_credit"] else None,
                        counts=counts,
                        m_plus=float(loca_cfg["m_plus"]),
                        m_minus=float(loca_cfg["m_minus"]),
                        rho=float(loca_cfg["rho"]),
                        beta=float(loca_cfg["beta"]),
                        use_local_credit=bool(loca_cfg["use_local_credit"]),
                        use_thresholds=bool(loca_cfg["use_thresholds"]),
                        reduction=config["loss_reduction"],
                    )
                    if sparse:
                        extra, info = event_loss(cur_pred,ref_pred,target_v,valid_mask,counts,events,loca_cfg)
                        base_loss=loss
                        loss = loss + sparse["weight"]*extra
                        ldiag.update(centered_loss=base_loss.detach(),event_loss=extra.detach(),
                                     loss=loss.detach(),sparse=info)
                        multireward_diag["has_local_signal"] |= bool(info["active_events"])
                        if events:
                            ge, = torch.autograd.grad(extra,cur_pred,retain_graph=True)
                            multireward_diag["event_gradient_norm"]=float(ge.float().norm())
                    if relative["enabled"]:
                        from sft.rl.group_credit import gradient_diagnostics
                        multireward_diag.update(gradient_diagnostics(
                            loss, cur_pred, ref_pred, target_v, valid_mask, flat_adv, counts,
                            a_frame, delta_frame, defects.to(device), loca_cfg, config["loss_reduction"]))
                    if config.get("save_local_traces", False):
                        trace = {
                            "step": step,
                            "sample_ids": [c["id"] for c in batch_cases],
                            "counts": [int(c) for c in counts],
                            "sentence_advantages": [float(x) for x in flat_adv.detach().cpu().tolist()],
                            "units": unit_trace,
                            "event_weight": sparse["weight"] if sparse else 0.,
                            "events": events,
                            "pronunciation": [r.pronunciation for r in rollouts],
                            "seeds": [r.seed for r in rollouts],
                            "a_frame": a_frame.detach().cpu().tolist(),
                            "total_delta": delta_frame.detach().cpu().tolist(),
                            "per_dim_delta": {k: v.detach().cpu().tolist() for k, v in per_dim_deltas.items()},
                            "per_dim_quality": {k: v.quality.detach().cpu().tolist() for k, v in local_bundle.per_dim.items()},
                            "effective_quality": {k:v["quality"].cpu().tolist() for k,v in credit_inputs.items()},
                            "per_dim_valid": {k:v["valid_mask"].cpu().tolist() for k,v in credit_inputs.items()},
                            "per_dim_confidence": {k:v["confidence"].cpu().tolist() for k,v in credit_inputs.items()},
                        }
                        (trace_dir / f"step{step:04d}.json").write_text(
                            json.dumps(trace, ensure_ascii=False), encoding="utf-8"
                        )
                else:
                    frame_labels = None
                    if loca_cfg["use_local_credit"]:
                        patch_size = int(pm.current_network.patch_size)
                        lbl_chunks = []
                        known_ratios, err_ratios = [], []
                        for r_obj, sc_obj, row_obj in zip(rollouts, scores, rows):
                            al = align_errors_to_frames(
                                sc_obj["edits"], sc_obj["character_timestamps"],
                                duration_s=sc_obj["duration_s"],
                                valid_frames=int(row_obj["_valid_frames"]),
                                patch_size=patch_size,
                                timing_confidence=float(loca_cfg["timing_confidence"]),
                                anomalous_silence=sc_obj["anomalous_silence"],
                                use_asr=bool(r_obj.stopped and sc_obj["speech_span_s"] > 0),
                            )
                            lbl_chunks.append(al["patch_labels"])
                            known_ratios.append(al["known_ratio"])
                            err_ratios.append(al["error_ratio"])
                        frame_labels = torch.cat(lbl_chunks, dim=0).to(device=device)
                        loca_align_stats = {
                            "mean_known_ratio": fmean(known_ratios),
                            "mean_error_ratio": fmean(err_ratios),
                        }
                    loss, ldiag = compute_loca_loss(
                        cur_pred, ref_pred, target_v, valid_mask, flat_adv,
                        frame_labels=frame_labels, counts=counts,
                        alpha=float(loca_cfg["alpha"]),
                        m_plus=float(loca_cfg["m_plus"]),
                        m_minus=float(loca_cfg["m_minus"]),
                        rho=float(loca_cfg["rho"]),
                        beta=float(loca_cfg["beta"]),
                        use_local_credit=bool(loca_cfg["use_local_credit"]),
                        use_thresholds=bool(loca_cfg["use_thresholds"]),
                        reduction=config["loss_reduction"],
                    )
            elif alg == "diffusion_nft":
                nft_cfg = config["nft"]
                loss, ldiag = compute_diffusion_nft_loss(
                    cur_pred, fwd["old"]["prediction"], ref_pred,
                    fwd["current"]["x_t"], fwd["current"]["target"], fwd["time"],
                    valid_mask, flat_adv, counts=counts,
                    nft_beta=float(nft_cfg["nft_beta"]),
                    kl_beta=float(nft_cfg["kl_beta"]),
                    adv_clip_max=float(nft_cfg["adv_clip_max"]),
                    adv_mode=str(nft_cfg["adv_mode"]),
                    weight_eps=float(nft_cfg["weight_eps"]),
                )
            else:
                raise ValueError(f"Unknown rl_algorithm: {alg}")

            if config["temporal"]["enabled"]:
                from sft.rl.temporal import recording_auxiliary
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    extra, aux_diag = recording_auxiliary(pm.current, batch_cases, rows, group_size, config["temporal"])
                loss = loss + extra
                ldiag.update(aux_diag, flow_rl_loss=ldiag["loss"], loss=loss.detach())
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite RL loss at step {step}: {loss}")

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norms = pm.component_grad_norms()
            torch.nn.utils.clip_grad_norm_(trainable_params, float(config["gradient_clip"]), error_if_nonfinite=True)
            optimizer.step()
            lr_scheduler.step()
            pm.policy_version += 1
            updates_applied += 1
            updated = True

            pm.verify_invariants()
            param_deltas = pm.component_param_deltas()
            loss_diag = {
                k: float(v.item()) if torch.is_tensor(v) else v
                for k, v in ldiag.items()
                if k != "frame_tensors"
            }

            if alg == "diffusion_nft":
                old_sync_info = pm.sync_old_policy(updates_applied - 1, int(config["nft"]["decay_type"]))
            if ema is not None:
                ema.step(trainable_params, updates_applied - 1)

        update_s = time.perf_counter() - t_upd
        if updated and unit_trace is not None and relative["regenerate_every"] and step % relative["regenerate_every"] == 0:
            from sft.rl.group_credit import paired_improvement
            post, measurements = collect("after_")
            if [(r.sample_id,r.seed) for r in post] != [(r.sample_id,r.seed) for r in rollouts]:
                raise RuntimeError("Regeneration mismatch")
            lengths = [r["_valid_frames"] for r in build_replay_rows(post, pm.current, replay_mode=config["replay_mode"])]
            bundle = local_engine.extract_batch(post, measurements, lengths, patch_size=patch_size)
            _, after_units, _ = apply_group_credit(
                bundle, measurements, lengths, group_size, relative, config["loca"]["timing_confidence"],
                before=unit_trace,
            )
            multireward_diag["post_update_local_improvement"] = paired_improvement(unit_trace, after_units)
            multireward_diag["post_stop_count"] = sum(int(r.stopped) for r in post)
            if config["save_local_traces"]:
                (trace_dir/f"after_{step:04d}.json").write_text(json.dumps(after_units), encoding="utf-8")
        record = {
            "step": step,
            "updated": updated,
            "update_trigger": update_trigger if updated else None,
            "skip_reason": None if updated else skip_reason,
            "algorithm": alg,
            "credit_assignment": credit_mode,
            "reward_profile": config["reward_profile"],
            "std_mode": config["std_mode"],
            "weight_mode": config["weight_mode"],
            "mode": pm.mode,
            "replay_mode": config["replay_mode"],
            "loss_reduction": config["loss_reduction"],
            "policy_version": pm.policy_version,
            "rollout_version": r_ver,
            "old_policy_version": pm.old_policy_version,
            "sample_ids": [c["id"] for c in batch_cases],
            "stopped_count": sum(int(r.stopped) for r in rollouts),
            "rollout_count": len(rollouts),
            "pronunciation_units": [s.get("pronunciation_units",[]) for s in scores],
            "mean_cer": fmean(s["cer"] for s in scores),
            "mean_sim": fmean(s["sim"] for s in scores),
            "mean_cpm": fmean(s["overall_cpm"] for s in scores),
            "mean_active_cpm": fmean(s["active_cpm"] for s in scores),
            "mean_pause": fmean(s["pause"] for s in scores),
            "mean_prosody": fmean(s["prosody"] for s in scores),
            "mean_naturalness": fmean(s["naturalness"] for s in scores),
            "mean_speaking_rate": fmean(s["speaking_rate"] for s in scores),
            "cer_all_zero": adv_info["cer_all_zero"],
            "content_has_signal": adv_info["content_has_signal"],
            "schedule_stage": sched_dec.stage,
            "nominal_weights": adv_info["nominal_weights"],
            "actual_weights": adv_info["actual_weights"],
            "active_weights": adv_info["actual_weights"],
            "per_reward_raw": adv_info["per_reward_raw"],
            "per_reward_norm": adv_info["per_reward_norm"],
            "per_reward_std": adv_info["per_reward_std"],
            "per_reward_valid_ratio": adv_info["per_reward_valid_ratio"],
            "per_reward_adv_contribution": adv_info["per_reward_adv_contribution"],
            "content_guard_applied": adv_info["content_guard_applied"],
            "content_guard_penalties": [float(s["content_guard_penalty"]) for s in scores],
            "content_guard_triggered": [s["content_guard_triggered"] for s in scores],
            "content_guard_severe": [s["content_guard_severe"] for s in scores],
            "advantages": [float(x) for x in adv_info["flat_advantages"].detach().cpu().tolist()],
            "loss": loss_diag,
            "grad_norms": grad_norms,
            "param_deltas": param_deltas,
            "old_sync": old_sync_info,
            "loca_align": loca_align_stats,
            "multireward_credit": multireward_diag,
            "event_count": len(events),
            "gradient_attribution": grad_attr_summary,
            "step0_ref_diff": step0_diff,
            "replay_consistency": replay_consistency,
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
            "rollout_s": rollout_s,
            "update_s": update_s,
            "step_s": time.perf_counter() - t_step,
            "peak_gpu_gb": round(torch.cuda.max_memory_allocated(device) / 1e9, 3) if device.type == "cuda" else None,
        }
        with (output / "train.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        if step % int(config["log_every_steps"]) == 0 or step == 1 or step == target_steps:
            print(json.dumps({
                "step": step, "updated": updated, "trigger": record["update_trigger"],
                "cer": round(record["mean_cer"], 4), "sim": round(record["mean_sim"], 4),
                "prosody": round(record["mean_prosody"], 4), "nat": round(record["mean_naturalness"], 4),
                "loss": round(float(loss_diag.get("loss", 0.0)), 5),
                "delta_abs": round(float(loss_diag.get("delta_abs_mean", 0.0)), 5),
                "grad_total": round(grad_norms.get("total", 0.0), 5),
                "delta_total": round(param_deltas.get("total", 0.0), 6),
                "rollout_s": round(rollout_s, 2), "update_s": round(update_s, 2),
                "peak_gb": record["peak_gpu_gb"],
            }, ensure_ascii=False), flush=True)

        if step == target_steps or (int(config["save_every_steps"]) > 0 and step % int(config["save_every_steps"]) == 0):
            rl_extra = {
                "policy_version": pm.policy_version,
                "old_policy_version": pm.old_policy_version,
                "reference_digest": pm.initial_reference_digest,
                "old_state": pm.old_state_dict(),
                "ema_state": ema.state_dict() if ema is not None else None,
            }
            ckpt_path = save_checkpoint(
                output / "checkpoints",
                pm.current_network,
                optimizer,
                lr_scheduler,
                config,
                {"step": step, "epoch": (step - 1) // max(1, steps_per_epoch),
                 "next_batch": step % max(1, steps_per_epoch), "world_size": 1,
                 "target_steps": target_steps, "updates_applied": updates_applied},
                [rng_state()],
                dataset_fp,
                extra=rl_extra,
            )
            print(f"Saved {ckpt_path}", flush=True)

    eval_after = None
    if eval_cases:
        eval_after = evaluate_policy(
            pm.current_network, prompt_cache, scorer, eval_cases, list(config["eval_seeds"]),
            output, "after", config, policy_version=pm.policy_version, campplus=campplus, backend=backend,
        )
        print(json.dumps({"event": "eval_after", **eval_after}, ensure_ascii=False), flush=True)

    report = {
        "algorithm": alg,
        "credit_assignment": credit_mode,
        "reward_profile": config["reward_profile"],
        "std_mode": config["std_mode"],
        "mode": pm.mode,
        "replay_mode": config["replay_mode"],
        "loss_reduction": config["loss_reduction"],
        "reward_scheduler": config["reward_scheduler"],
        "steps": step,
        "updates_applied": updates_applied,
        "policy_version": pm.policy_version,
        "old_policy_version": pm.old_policy_version,
        "param_deltas": pm.component_param_deltas(),
        "invariants": pm.verify_invariants(),
        "peak_gpu_gb": round(torch.cuda.max_memory_allocated(device) / 1e9, 3) if device.type == "cuda" else None,
        "eval_before": eval_before,
        "eval_after": eval_after,
    }
    (output / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report
