"""Unit tests verifying official SFT config backward compatibility and RL config validation."""

from __future__ import annotations

import pytest
import yaml

from sft.train import read_config


def test_sft_config_still_rejects_unknown_keys(tmp_path):
    p = tmp_path / "bad_sft.yaml"
    p.write_text(yaml.safe_dump({
        "model_path": "/tmp/m", "train_data": "/tmp/d.jsonl", "output_dir": "/tmp/o",
        "unknown_field": 123,
    }))
    with pytest.raises(ValueError, match="Unknown training options"):
        read_config(p)


def test_rl_config_rejects_unknown_algorithm_and_unverified_phoneme(tmp_path):
    p = tmp_path / "bad_alg.yaml"
    p.write_text(yaml.safe_dump({
        "training_mode": "rl", "rl_algorithm": "fake_alg",
        "model_path": "/tmp/m", "train_data": "/tmp/d.jsonl", "output_dir": "/tmp/o",
    }))
    with pytest.raises(ValueError, match="Unknown rl_algorithm"):
        read_config(p)

    p2 = tmp_path / "bad_ph.yaml"
    p2.write_text(yaml.safe_dump({
        "training_mode": "rl", "rl_algorithm": "grow",
        "model_path": "/tmp/m", "train_data": "/tmp/d.jsonl", "output_dir": "/tmp/o",
        "reward": {"cer": 0.5, "speaker": 0.3, "phoneme": 0.2},
    }))
    with pytest.raises(ValueError, match="phoneme/polyphone"):
        read_config(p2)


def test_rl_config_valid_defaults(tmp_path):
    p = tmp_path / "ok.yaml"
    p.write_text(yaml.safe_dump({
        "training_mode": "rl", "rl_algorithm": "loca",
        "model_path": "/tmp/m", "train_data": "/tmp/d.jsonl", "output_dir": "/tmp/o",
        "trainable": {"mode": "ar_dit_lora", "lora_rank": 8, "lora_alpha": 16},
    }))
    cfg = read_config(p)
    assert cfg["rl_algorithm"] == "loca"
    assert cfg["trainable"]["mode"] == "ar_dit_lora"
    assert cfg["loca"]["use_local_credit"] is True
    assert cfg["loca"]["use_thresholds"] is True
