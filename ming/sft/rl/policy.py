"""Policy configuration, SFT checkpoint merging, and frozen reference/old policy management.

References:
- inclusionAI/Ming-3.0-tts (c88c023ea6ccc08fd1e7a1d289cb6246c21deff1, MIT):
  sft/model.py, sft/export.py
- NVlabs/DiffusionNFT (cbb14f84b8312b620390dfcbe2fab69c1383b104, Apache-2.0):
  scripts/train_nft_sd3.py (return_decay, lines 169-190; old policy EMA update, lines 1034-1040)
- Server SFT adapter merge pattern: scripts/app/ming_segment.py (apply_adapter)
"""

from __future__ import annotations

import copy
import hashlib
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from sft.checkpoint import FORMAT_VERSION
from sft.model import DenseSFT


VALID_RL_MODES = ("head_only", "dit_lora", "ar_lora", "ar_dit_lora", "dit_full", "full")

# Modules that have no gradient path under pure flow-matching RL (no stop loss, no text LM loss).
FLOW_RL_UNUSED_HEADS = ("stop_head", "model.lm_head")


def return_decay(step: int, decay_type: int) -> float:
    """Old-policy EMA decay schedule migrated verbatim from NVlabs/DiffusionNFT.

    Upstream: scripts/train_nft_sd3.py lines 169-190 (Apache-2.0).
    """
    if decay_type == 0:
        flat, uprate, uphold = 0, 0.0, 0.0
    elif decay_type == 1:
        flat, uprate, uphold = 0, 0.001, 0.5
    elif decay_type == 2:
        flat, uprate, uphold = 75, 0.0075, 0.999
    else:
        raise ValueError(f"Unsupported decay_type: {decay_type!r} (expected 0, 1, or 2)")
    if step < flat:
        return 0.0
    return min((step - flat) * uprate, uphold)


@torch.no_grad()
def _tensor_fingerprint(t: torch.Tensor) -> bytes:
    flat = t.detach().reshape(-1)
    n = flat.numel()
    if n == 0:
        return b"0"
    f = flat.float()
    s1 = float(f.sum(dtype=torch.float64).item())
    s2 = float((f * f).sum(dtype=torch.float64).item())
    first = float(f[0].item())
    last = float(f[-1].item())
    return f"{n}:{s1:.12e}:{s2:.12e}:{first:.8e}:{last:.8e}".encode("ascii")


@torch.no_grad()
def parameter_digest(network: nn.Module, *, only_trainable: bool = False) -> str:
    """Fast deterministic SHA-256 fingerprint over sorted parameter tensors (GPU-resident reductions)."""
    h = hashlib.sha256()
    for name, p in sorted(network.named_parameters()):
        if only_trainable and not p.requires_grad:
            continue
        h.update(name.encode("utf-8"))
        h.update(_tensor_fingerprint(p))
    return h.hexdigest()


def apply_sft_checkpoint(network: nn.Module, checkpoint_path: str | Path) -> dict[str, Any]:
    """Merge an official Ming SFT checkpoint (e.g. A_best.pt) into `network` in place.

    Handles both LoRA checkpoints (merging `lora_B @ lora_A * (lora_alpha / r)` into
    base weights and copying trained acoustic heads) and full checkpoints.
    Verifies 100% key coverage so no trained head or LoRA projection is silently dropped.
    """
    path = Path(checkpoint_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"SFT init checkpoint not found: {path}")
    saved = torch.load(path, map_location="cpu", weights_only=False)
    if saved.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"Unsupported SFT checkpoint format in {path}: {saved.get('format_version')}")
    params = saved.get("trainable")
    if not isinstance(params, dict) or not params:
        raise ValueError(f"Empty trainable parameters in SFT checkpoint: {path}")

    origin = saved.get("config") or {}
    lora_cfg = origin.get("lora") or origin.get("trainable") or {}
    if any(k.startswith("pronunciation_adapter.") for k in params):
        from pronunciation_adapter import attach
        attach(network,origin["mpa"])
    weights = dict(network.named_parameters())
    consumed: set[str] = set()
    merged_lora = 0
    copied_direct = 0

    with torch.no_grad():
        for key, value in params.items():
            if ".lora_B." in key:
                continue
            if ".lora_A." in key:
                b_key = key.replace(".lora_A.", ".lora_B.", 1)
                if b_key not in params:
                    raise ValueError(f"Missing matching lora_B for {key} in {path}")
                rank = int(lora_cfg.get("r", value.shape[0]))
                alpha = float(lora_cfg.get("lora_alpha", 2 * rank))
                scale = alpha / rank
                target = key.split(".lora_A.", 1)[0]
                if target.startswith("model.base_model.model."):
                    target = target.replace("model.base_model.model.", "model.", 1)
                elif target.startswith("flowloss.cfm.model.base_model.model."):
                    target = target.replace("flowloss.cfm.model.base_model.model.", "flowloss.cfm.model.", 1)
                target_weight = target + ".weight"
                if target_weight not in weights:
                    raise KeyError(f"Target base weight {target_weight!r} not found for {key}")
                w = weights[target_weight]
                a = value.to(device=w.device, dtype=torch.float32)
                b = params[b_key].to(device=w.device, dtype=torch.float32)
                delta = (b @ a) * scale
                if delta.shape != w.shape:
                    raise ValueError(f"Shape mismatch merging {key}: delta={delta.shape}, weight={w.shape}")
                w.copy_((w.float() + delta).to(dtype=w.dtype))
                consumed.add(key)
                consumed.add(b_key)
                merged_lora += 1
            else:
                if key not in weights:
                    raise KeyError(f"Target parameter {key!r} not found in network")
                w = weights[key]
                if tuple(value.shape) != tuple(w.shape):
                    raise ValueError(f"Shape mismatch copying {key}: ckpt={value.shape}, model={w.shape}")
                w.copy_(value.to(device=w.device, dtype=w.dtype))
                consumed.add(key)
                copied_direct += 1

    unconsumed = set(params.keys()) - consumed
    if unconsumed:
        raise ValueError(f"Unconsumed keys in SFT checkpoint {path}: {sorted(unconsumed)[:10]}")

    file_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    return {
        "checkpoint_path": str(path),
        "checkpoint_sha256": file_hash,
        "merged_lora_layers": merged_lora,
        "copied_direct_tensors": copied_direct,
        "total_keys": len(consumed),
        "total_elements": sum(v.numel() for v in params.values()),
        "sft_progress": saved.get("progress"),
    }


def discover_dit_lora_targets(dit: nn.Module) -> list[str]:
    """Dynamically collect attention Linear projection names from the live DiT module."""
    targets = [
        name for name, layer in dit.named_modules()
        if isinstance(layer, nn.Linear) and ".attn." in name
    ]
    if not targets:
        raise ValueError("No DiT attention Linear projections found via named_modules()")
    return targets


def configure_policy(network: nn.Module, config: dict[str, Any]) -> str:
    """Select live Ming submodules for RL optimization before constructing the optimizer."""
    options = config["trainable"]
    mode = options["mode"]
    if mode not in VALID_RL_MODES:
        raise ValueError(f"Invalid RL trainable mode {mode!r}; expected one of {VALID_RL_MODES}")
    network.requires_grad_(False)
    dit = network.flowloss.cfm.model
    if mode == "full":
        network.requires_grad_(True)
        network.audio.requires_grad_(False)
        if options.get("freeze_unused_heads", False):
            network.stop_head.requires_grad_(False)
            if hasattr(network.model, "lm_head"):
                network.model.lm_head.requires_grad_(False)
    elif mode == "head_only":
        dit.final_layer.linear.requires_grad_(True)
    elif mode == "dit_full":
        dit.requires_grad_(True)
    else:
        from peft import LoraConfig, get_peft_model

        rank = int(options.get("lora_rank", 8))
        alpha = int(options.get("lora_alpha", 16))
        kwargs = dict(r=rank, lora_alpha=alpha, lora_dropout=0.0, bias="none")
        if mode in {"ar_lora", "ar_dit_lora"}:
            ar_targets = list(options.get("ar_target_modules", ["q_proj", "k_proj", "v_proj", "o_proj"]))
            network.model = get_peft_model(
                network.model,
                LoraConfig(task_type="CAUSAL_LM", target_modules=ar_targets, **kwargs),
            )
        if mode in {"dit_lora", "ar_dit_lora"}:
            dit_targets = discover_dit_lora_targets(dit)
            network.flowloss.cfm.model = get_peft_model(
                dit,
                LoraConfig(target_modules=dit_targets, **kwargs),
            )

    if config.get("gradient_checkpointing", False) and mode in {"ar_lora", "ar_dit_lora", "full"}:
        ar = network.model.get_base_model() if hasattr(network.model, "get_base_model") else network.model
        if hasattr(ar, "gradient_checkpointing_enable"):
            ar.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    aux = config.get("temporal") or {}
    if aux.get("enabled"):
        device = next(network.parameters()).device
        size = network.stop_head.in_features
        network.duration_head = nn.Sequential(nn.LayerNorm(size,elementwise_affine=False),
                                              nn.Linear(size, 1, device=device))
        nn.init.zeros_(network.duration_head[-1].weight)
        nn.init.constant_(network.duration_head[-1].bias, float(aux.get("log_patch_prior", 4.0)))
        if aux["boundary"]:
            network.boundary_head = nn.Sequential(nn.LayerNorm(size,elementwise_affine=False),
                                                  nn.Linear(size, 1, device=device))
        network.stop_head.requires_grad_(bool(aux["stop"]))
    from pronunciation_adapter import attach
    attach(network, config.get("mpa"))
    network.eval()
    return mode


def clone_frozen_network(network: nn.Module) -> nn.Module:
    """Clone a Ming network while sharing the frozen AudioVAE (`network.audio`) to save VRAM."""
    memo: dict[int, Any] = {id(network.audio): network.audio}
    tok = getattr(network, "tokenizer", None)
    if tok is not None:
        memo[id(tok)] = tok
    cloned = copy.deepcopy(network, memo)
    cloned.requires_grad_(False)
    cloned.eval()
    return cloned


def classify_parameter(name: str) -> str:
    """Bucket a Ming parameter name into ar / dit / head / audio / other."""
    if name.startswith(("duration_head.", "boundary_head.", "stop_head.")):
        return name.split(".")[0]
    if name.startswith("pronunciation_adapter."):
        return "mpa"
    if name.startswith("audio."):
        return "audio"
    if name.startswith("model."):
        return "ar"
    if "flowloss.cfm.model.final_layer.linear" in name:
        return "head"
    if name.startswith("flowloss."):
        return "dit"
    if name.startswith(("linear_proj_audio.", "stop_head.", "spk_head.")):
        return "other_head"
    return "other"


class PolicyManager:
    """Manages current trainable policy, frozen post-SFT reference, and optional NFT old policy."""

    def __init__(
        self,
        network: nn.Module,
        model_dir: str,
        config: dict[str, Any],
        *,
        need_old_policy: bool = False,
    ):
        self.model_dir = model_dir
        self.config = config
        self.init_info: dict[str, Any] | None = None

        init_ckpt = config.get("init_adapter_path")
        if init_ckpt:
            self.init_info = apply_sft_checkpoint(network, init_ckpt)

        if config.get("pronunciation_adapter"):
            self.init_info = {"base": self.init_info, "pronunciation": apply_sft_checkpoint(
                network, config["pronunciation_adapter"])}
        if config.get("quality_adapter"):
            self.init_info = {"previous": self.init_info, "quality": apply_sft_checkpoint(
                network, config["quality_adapter"])}
        from pronunciation_adapter import attach
        attach(network, config.get("mpa"))
        self.reference_network = clone_frozen_network(network)
        self.initial_reference_digest = parameter_digest(self.reference_network)

        self.mode = configure_policy(network, config)
        self.current_network = network

        self.old_network = clone_frozen_network(self.current_network) if need_old_policy else None

        self.current = DenseSFT(self.current_network, model_dir, speaker_dropout=0.0).eval()
        self.reference = DenseSFT(self.reference_network, model_dir, speaker_dropout=0.0).eval()
        self.old = (
            DenseSFT(self.old_network, model_dir, speaker_dropout=0.0).eval()
            if self.old_network is not None
            else None
        )

        self.policy_version: int = 0
        self.old_policy_version: int = 0

        self._init_trainable: dict[str, torch.Tensor] = {
            name: p.detach().to(device="cpu", dtype=torch.float32).clone()
            for name, p in self.current_network.named_parameters()
            if p.requires_grad
        }
        self._frozen_digest: str = self._compute_frozen_digest()

    @torch.no_grad()
    def _compute_frozen_digest(self) -> str:
        h = hashlib.sha256()
        for name, p in sorted(self.current_network.named_parameters()):
            if p.requires_grad:
                continue
            h.update(name.encode("utf-8"))
            h.update(_tensor_fingerprint(p))
        return h.hexdigest()

    @property
    def rollout_network(self) -> nn.Module:
        return self.old_network if self.old_network is not None else self.current_network

    @property
    def rollout_version(self) -> int:
        return self.old_policy_version if self.old_network is not None else self.policy_version

    def parameter_summary(self) -> dict[str, Any]:
        counts: dict[str, int] = {"mpa": 0, "ar": 0, "dit": 0, "head": 0, "duration_head": 0, "boundary_head": 0, "stop_head": 0, "other_head": 0, "audio": 0, "other": 0}
        trainable_names: list[str] = []
        for name, p in self.current_network.named_parameters():
            if p.requires_grad:
                counts[classify_parameter(name)] += p.numel()
                trainable_names.append(name)
        unused_in_flow_rl = [
            name for name in trainable_names
            if any(name.startswith(prefix) for prefix in FLOW_RL_UNUSED_HEADS)
        ]
        return {
            "mode": self.mode,
            "total_trainable": sum(counts.values()),
            "by_component": counts,
            "trainable_tensor_count": len(trainable_names),
            "unused_heads_under_flow_rl": unused_in_flow_rl,
            "reference_digest": self.initial_reference_digest,
            "init_adapter": self.init_info,
        }

    def component_grad_norms(self) -> dict[str, float]:
        sq: dict[str, float] = {"mpa": 0., "ar": 0.0, "dit": 0.0, "head": 0.0, "duration_head": 0., "boundary_head": 0., "stop_head": 0., "other_head": 0.0, "other": 0.0, "total": 0.0}
        for name, p in self.current_network.named_parameters():
            if p.requires_grad and p.grad is not None:
                val = float(p.grad.detach().float().pow(2).sum().item())
                bucket = classify_parameter(name)
                if bucket in sq:
                    sq[bucket] += val
                sq["total"] += val
        return {k: v ** 0.5 for k, v in sq.items()}

    def component_param_deltas(self) -> dict[str, float]:
        sq: dict[str, float] = {"mpa": 0., "ar": 0.0, "dit": 0.0, "head": 0.0, "duration_head": 0., "boundary_head": 0., "stop_head": 0., "other_head": 0.0, "other": 0.0, "total": 0.0}
        for name, p in self.current_network.named_parameters():
            if name in self._init_trainable:
                diff = p.detach().to(device="cpu", dtype=torch.float32) - self._init_trainable[name]
                val = float(diff.pow(2).sum().item())
                bucket = classify_parameter(name)
                if bucket in sq:
                    sq[bucket] += val
                sq["total"] += val
        return {k: v ** 0.5 for k, v in sq.items()}

    def verify_invariants(self) -> dict[str, bool]:
        ref_unchanged = parameter_digest(self.reference_network) == self.initial_reference_digest
        frozen_unchanged = self._compute_frozen_digest() == self._frozen_digest
        ref_no_grad = all(p.grad is None and not p.requires_grad for p in self.reference_network.parameters())
        if not ref_unchanged:
            raise RuntimeError("Frozen reference network parameters mutated during RL training!")
        if not frozen_unchanged:
            raise RuntimeError("Frozen parameters on current network mutated during RL training!")
        if not ref_no_grad:
            raise RuntimeError("Reference network has requires_grad or non-None grad!")
        return {
            "reference_unchanged": ref_unchanged,
            "frozen_unchanged": frozen_unchanged,
            "reference_no_grad": ref_no_grad,
        }

    @torch.no_grad()
    def sync_old_policy(self, step: int, decay_type: int) -> dict[str, Any]:
        if self.old_network is None:
            raise RuntimeError("sync_old_policy called without an old_network")
        decay = return_decay(step, decay_type)
        cur_params = dict(self.current_network.named_parameters())
        old_params = dict(self.old_network.named_parameters())
        updated = 0
        for name, p_cur in cur_params.items():
            if not p_cur.requires_grad:
                continue
            p_old = old_params[name]
            p_old.data.copy_(p_old.detach().data * decay + p_cur.detach().data * (1.0 - decay))
            updated += 1
        self.old_policy_version += 1
        return {
            "decay_type": decay_type,
            "step": step,
            "decay": decay,
            "updated_tensors": updated,
            "old_policy_version": self.old_policy_version,
        }

    def old_state_dict(self) -> dict[str, torch.Tensor] | None:
        if self.old_network is None:
            return None
        trainable_keys = {name for name, p in self.current_network.named_parameters() if p.requires_grad}
        return {
            name: p.detach().cpu()
            for name, p in self.old_network.named_parameters()
            if name in trainable_keys
        }

    @torch.no_grad()
    def load_old_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        if self.old_network is None:
            raise RuntimeError("Cannot load old_state_dict when old_network is disabled")
        old_params = dict(self.old_network.named_parameters())
        for name, tensor in state.items():
            if name not in old_params:
                raise KeyError(f"Old policy parameter {name!r} not found")
            old_params[name].copy_(tensor.to(device=old_params[name].device, dtype=old_params[name].dtype))
