"""Validation tests across all V1 (`configs/rl`) and V2 (`configs/rl_v2`) YAML configs."""

from __future__ import annotations

from pathlib import Path
import pytest
import yaml

from sft.train import read_config


MING_ROOT = Path(__file__).resolve().parents[1]


def test_all_v1_configs_still_validate_cleanly():
    v1_dir = MING_ROOT / "configs" / "rl"
    yamls = sorted(v1_dir.glob("*.yaml"))
    assert len(yamls) >= 17
    for p in yamls:
        cfg = read_config(p)
        assert cfg["training_mode"] == "rl"


def test_all_v2_configs_validate_and_v1_to_v8_share_equal_budget():
    v2_dir = MING_ROOT / "configs" / "rl_v2"
    yamls = sorted(v2_dir.glob("*.yaml"))
    assert len(yamls) >= 19

    resolved = {}
    for p in yamls:
        cfg = read_config(p)
        assert cfg["training_mode"] == "rl"
        resolved[p.stem] = cfg

    # Verify strict equal-budget alignment across V1..V8
    main_arms = [
        "v1_grow_cer70_sim30",
        "v2_grow_quality_first",
        "v3_content_loca_quality_first",
        "v4_multireward_loca_credit_only",
        "v5_multireward_loca_thresh_only",
        "v6_multireward_loca_full",
        "v7_multireward_loca_content_guard",
        "v8_multireward_loca_reliability_dynamic",
    ]
    ref = resolved[main_arms[0]]
    for arm in main_arms[1:]:
        c = resolved[arm]
        assert c["init_adapter_path"] == ref["init_adapter_path"]
        assert c["train_data"] == ref["train_data"]
        assert c["eval_data"] == ref["eval_data"]
        assert c["seed"] == ref["seed"]
        assert c["max_steps"] == ref["max_steps"]
        assert c["rollout"] == ref["rollout"]
        assert c["trainable"] == ref["trainable"]

    # Check V4/V5/V6/V7/V8 toggle fidelity
    assert resolved["v4_multireward_loca_credit_only"]["loca"]["use_local_credit"] is True
    assert resolved["v4_multireward_loca_credit_only"]["loca"]["use_thresholds"] is False
    assert resolved["v5_multireward_loca_thresh_only"]["loca"]["use_local_credit"] is False
    assert resolved["v5_multireward_loca_thresh_only"]["loca"]["use_thresholds"] is True
    assert resolved["v6_multireward_loca_full"]["content_guard"]["enabled"] is False
    assert resolved["v7_multireward_loca_content_guard"]["content_guard"]["enabled"] is True
    assert resolved["v8_multireward_loca_reliability_dynamic"]["reward_scheduler"] == "reliability_dynamic"
    assert resolved["v8_multireward_loca_reliability_dynamic"]["weight_mode"] == "reliability_adaptive"


def test_v2_config_rejects_unknown_local_credit_dim_and_bad_algorithm_combo(tmp_path):
    p = tmp_path / "bad_dim.yaml"
    p.write_text(yaml.safe_dump({
        "training_mode": "rl", "rl_algorithm": "loca", "credit_assignment": "multireward_loca",
        "model_path": "/tmp/m", "train_data": "/tmp/d.jsonl", "output_dir": "/tmp/o",
        "local_credit": {"fake_dim": {"enabled": True, "alpha": 0.2}},
    }))
    with pytest.raises(ValueError, match="Unknown local_credit dimensions"):
        read_config(p)

    p2 = tmp_path / "bad_combo.yaml"
    p2.write_text(yaml.safe_dump({
        "training_mode": "rl", "rl_algorithm": "grow", "credit_assignment": "multireward_loca",
        "model_path": "/tmp/m", "train_data": "/tmp/d.jsonl", "output_dir": "/tmp/o",
    }))
    with pytest.raises(ValueError, match="requires rl_algorithm='loca'"):
        read_config(p2)
