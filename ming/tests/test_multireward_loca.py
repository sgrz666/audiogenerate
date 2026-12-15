"""Unit tests for Stage-3 Multi-Reward LoCA, Stage-4 Gradient Attribution, Stage-5 Mining & Visualization."""

from __future__ import annotations

import json
import pytest
import torch

from sft.rl.gradient_attribution import run_gradient_attribution
from sft.rl.local_credit import (
    DEFAULT_MULTIREWARD_LOCAL_CREDIT,
    compute_multireward_local_advantages,
)
from sft.rl.losses.loca import compute_loca_loss
from sft.rl.mine_hard_samples import (
    build_balanced_manifest,
    classify_mined_sample,
    verify_no_eval_leakage,
)
from sft.rl.visualize_v2 import (
    plot_global_reward_curves,
    plot_gradient_attribution_heatmap,
    plot_local_reward_and_advantage_heatmaps,
)


def _sample_local_inputs(n_patches: int = 12, patch_size: int = 1):
    # Two packed utterances: utt 0 (6 patches), utt 1 (6 patches)
    q_pause = torch.tensor([0.9, 0.9, 0.1, 0.1, 0.9, 0.9, 0.8, 0.8, 0.8, 0.8, 0.0, 0.0]).view(n_patches, patch_size)
    m_pause = torch.tensor([True, True, True, True, True, True, True, True, True, True, False, False]).view(n_patches, patch_size)
    c_pause = torch.where(m_pause, torch.full_like(q_pause, 0.85), torch.zeros_like(q_pause))

    q_spk = torch.tensor([0.85, 0.85, 0.85, 0.55, 0.55, 0.55, 0.80, 0.80, 0.80, 0.60, 0.60, 0.0]).view(n_patches, patch_size)
    m_spk = torch.tensor([True, True, True, True, True, True, True, True, True, True, True, False]).view(n_patches, patch_size)
    c_spk = torch.where(m_spk, torch.full_like(q_spk, 0.70), torch.zeros_like(q_spk))

    # Constant local quality for content (CER=0 everywhere!) -> must produce strictly ZERO delta for content!
    q_cnt = torch.ones(n_patches, patch_size)
    m_cnt = torch.ones(n_patches, patch_size, dtype=torch.bool)
    m_cnt[11, 0] = False
    c_cnt = torch.where(m_cnt, torch.full_like(q_cnt, 0.90), torch.zeros_like(q_cnt))

    q_nat = torch.tensor([1.0, 1.0, 1.0, 1.0, 0.1, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0]).view(n_patches, patch_size)
    m_nat = torch.ones(n_patches, patch_size, dtype=torch.bool)
    m_nat[11, 0] = False
    c_nat = torch.where(m_nat, torch.full_like(q_nat, 0.80), torch.zeros_like(q_nat))

    q_rate = torch.tensor([0.9, 0.9, 0.3, 0.3, 0.9, 0.9, 0.9, 0.9, 0.4, 0.4, 0.9, 0.0]).view(n_patches, patch_size)
    m_rate = torch.ones(n_patches, patch_size, dtype=torch.bool)
    m_rate[11, 0] = False
    c_rate = torch.where(m_rate, torch.full_like(q_rate, 0.75), torch.zeros_like(q_rate))

    return {
        "content": {"quality": q_cnt, "valid_mask": m_cnt, "confidence": c_cnt},
        "speaker": {"quality": q_spk, "valid_mask": m_spk, "confidence": c_spk},
        "pause": {"quality": q_pause, "valid_mask": m_pause, "confidence": c_pause},
        "naturalness": {"quality": q_nat, "valid_mask": m_nat, "confidence": c_nat},
        "speaking_rate": {"quality": q_rate, "valid_mask": m_rate, "confidence": c_rate},
    }


def test_multireward_loca_zero_mean_unknown_padding_and_cer0_signal():
    counts = [6, 6]
    pad_mask = torch.ones(12, 1, dtype=torch.bool)
    pad_mask[11, 0] = False  # Padding frame on utt 1
    sent_adv = torch.tensor([0.35, -0.35])
    local_inputs = _sample_local_inputs()

    a, total_delta, per_dim, diag = compute_multireward_local_advantages(
        sent_adv, local_inputs, pad_mask, dim_configs=DEFAULT_MULTIREWARD_LOCAL_CREDIT, counts=counts
    )
    # 1. Padding frame strictly 0
    assert a[11, 0].item() == 0.0
    assert total_delta[11, 0].item() == 0.0
    # 2. Unknown frame (pause frame 10 on utt 1) has zero pause delta
    assert per_dim["pause"][10, 0].item() == 0.0
    # 3. CER=0 constant content quality has strictly zero content delta (never forced!)
    assert torch.allclose(per_dim["content"], torch.zeros_like(per_dim["content"]))
    assert diag["per_dim"]["content"]["has_signal"] is False
    # 4. Yet overall Multi-Reward LoCA STILL produces reliable nonzero local signal from pause/speaker/nat/rate!
    assert diag["has_local_signal"] is True
    assert diag["per_dim"]["pause"]["has_signal"] is True
    assert diag["per_dim"]["speaker"]["has_signal"] is True
    # 5. Per-dimension zero-mean conservation AND utterance mean conservation
    for d, dt in per_dim.items():
        assert abs(float(dt[:6].sum().item())) < 1e-6, f"utt0 zero-sum failed for {d}"
        assert abs(float(dt[6:11].sum().item())) < 1e-6, f"utt1 zero-sum failed for {d}"
    assert abs(float(a[:6].mean().item()) - 0.35) < 1e-6
    assert abs(float(a[6:11].mean().item()) - (-0.35)) < 1e-6
    assert diag["max_mean_conservation_err"] < 1e-6


def test_multireward_loca_clipping_preserves_zero_mean_and_local_only_zero_global():
    counts = [6, 6]
    pad_mask = torch.ones(12, 1, dtype=torch.bool)
    pad_mask[11, 0] = False
    # Identical global rewards -> A_i = 0 everywhere (local-only update scenario!)
    sent_adv = torch.zeros(2)
    local_inputs = _sample_local_inputs()

    a, total_delta, per_dim, diag = compute_multireward_local_advantages(
        sent_adv, local_inputs, pad_mask, dim_configs=DEFAULT_MULTIREWARD_LOCAL_CREDIT,
        counts=counts, delta_clip=0.02,
    )
    assert diag["has_local_signal"] is True
    assert abs(float(a[:6].mean().item())) < 1e-6
    assert abs(float(a[6:11].mean().item())) < 1e-6
    for d, dt in per_dim.items():
        assert float(dt.abs().max().item()) <= 0.02 + 1e-5
        assert abs(float(dt[:6].sum().item())) < 1e-5


def test_multireward_loca_loss_with_two_sided_thresholds_is_differentiable():
    torch.manual_seed(7)
    pred = torch.randn(12, 1, 16, requires_grad=True)
    ref = pred.detach() + 0.05 * torch.randn_like(pred)
    tgt = torch.randn(12, 1, 16)
    pad_mask = torch.ones(12, 1, dtype=torch.bool)
    pad_mask[11, 0] = False
    sent_adv = torch.tensor([0.2, -0.2])

    loss, diag = compute_loca_loss(
        pred, ref, tgt, pad_mask, sent_adv,
        local_inputs=_sample_local_inputs(),
        local_credit_cfg=DEFAULT_MULTIREWARD_LOCAL_CREDIT,
        counts=[6, 6], use_local_credit=True, use_thresholds=True, beta=0.025,
    )
    assert torch.isfinite(loss)
    loss.backward()
    assert pred.grad is not None and torch.isfinite(pred.grad).all()
    assert float(pred.grad[11].abs().max().item()) == 0.0, "Padding frame must have zero gradient"
    assert diag["delta_abs_mean"].item() > 0.0


def test_stage4_gradient_attribution_proves_real_velocity_and_param_grad_shifts():
    """Verify Stage-4 gradient attribution detects real dL/dv_pred & parameter grad changes across all 6 modes."""
    torch.manual_seed(11)
    dit_layer = torch.nn.Linear(16, 16)
    x_in = torch.randn(12, 1, 16)
    with torch.no_grad():
        ref_pred = dit_layer(x_in).detach() + 0.1 * torch.randn(12, 1, 16)
    target_v = torch.randn(12, 1, 16)
    pad_mask = torch.ones(12, 1, dtype=torch.bool)
    pad_mask[11, 0] = False
    sent_adv = torch.tensor([0.05, -0.05])
    local_inputs = _sample_local_inputs()

    def forward_fn():
        return {
            "prediction": dit_layer(x_in),
            "ref_prediction": ref_pred,
            "target_velocity": target_v,
            "valid_mask": pad_mask,
        }

    named = [(f"dit.{n}", p) for n, p in dit_layer.named_parameters()]
    report = run_gradient_attribution(
        forward_fn, named, sent_adv, local_inputs, DEFAULT_MULTIREWARD_LOCAL_CREDIT,
        counts=[6, 6], use_thresholds=True, beta=0.025, return_frame_maps=True,
    )
    modes = report["modes"]
    assert modes["no_local_credit"]["param_grad_diff_l2"] == pytest.approx(0.0, abs=1e-7)
    for m in ("full_multireward_loca", "speaker_only", "pause_only", "naturalness_only", "speaking_rate_only"):
        assert modes[m]["affects_v_grad"] is True, f"{m} did not change dL/dv_pred"
        assert modes[m]["affects_param_grad"] is True, f"{m} did not change DiT parameter gradients"
        assert modes[m]["dL_dv_diff_on_nonzero_delta_frames"] > modes[m]["dL_dv_diff_on_zero_delta_frames"]
        assert "dit" in modes[m]["component_grad_diff"]
    assert "shared" in report["shared_parameter_caveat"].lower()


def test_stage5_mining_leakage_guard_classification_and_visualizer(tmp_path):
    eval_path = tmp_path / "eval.jsonl"
    eval_path.write_text(json.dumps({"id": "e1", "text": "今天天气很好。"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Data leakage"):
        verify_no_eval_leakage([{"id": "t1", "text": "今天天气很好！"}], [eval_path])
    # Disjoint train text passes
    verify_no_eval_leakage([{"id": "t2", "text": "明天我们去图书馆看书。"}], [eval_path])

    cls_hard = classify_mined_sample(
        [
            {"cer": 0.0, "speaker": 0.72, "prosody": 0.70, "naturalness": 0.90, "speaking_rate": 0.90, "severe": False, "acoustic_defects": []},
            {"cer": 0.0, "speaker": 0.85, "prosody": 0.92, "naturalness": 0.88, "speaking_rate": 0.89, "severe": False, "acoustic_defects": []},
        ],
        [[], []],
    )
    assert "speaker_unstable" in cls_hard["pools"] and "pause_unreasonable" in cls_hard["pools"]

    cls_norm = classify_mined_sample(
        [
            {"cer": 0.0, "speaker": 0.86, "prosody": 0.95, "naturalness": 0.92, "speaking_rate": 0.94, "severe": False, "acoustic_defects": []},
            {"cer": 0.0, "speaker": 0.85, "prosody": 0.94, "naturalness": 0.91, "speaking_rate": 0.93, "severe": False, "acoustic_defects": []},
        ],
        [[], []],
    )
    assert cls_norm["is_normal_anchor"] is True
    bal = build_balanced_manifest(
        [{"id": "h1", "classification": cls_hard}, {"id": "n1", "classification": cls_norm}],
        normal_ratio=0.5,
    )
    assert {r["id"] for r in bal} == {"h1", "n1"}

    # Smoke-test visualization functions produce non-empty PNG files
    tlog = tmp_path / "train.jsonl"
    tlog.write_text(
        "\n".join(json.dumps({"step": s, "mean_sim": 0.8 + 0.01 * s, "mean_prosody": 0.9, "mean_naturalness": 0.85,
                              "mean_speaking_rate": 0.88, "mean_cer": 0.01, "loss": {"delta_abs_mean": 0.01},
                              "grad_norms": {"total": 0.05}}) for s in (1, 2, 3)) + "\n",
        encoding="utf-8",
    )
    p_curve = plot_global_reward_curves(tlog, tmp_path / "curves.png")
    assert p_curve.is_file() and p_curve.stat().st_size > 1000

    trace = tmp_path / "trace.json"
    trace.write_text(json.dumps({
        "step": 1, "counts": [6], "a_frame": [[0.1], [0.2], [-0.1], [-0.2], [0.1], [0.0]],
        "total_delta": [[0.05], [0.05], [-0.05], [-0.05], [0.0], [0.0]],
        "per_dim_delta": {"pause": [[0.05], [0.05], [-0.05], [-0.05], [0.0], [0.0]]},
        "per_dim_quality": {"pause": [[0.9], [0.9], [0.1], [0.1], [0.8], [0.0]]},
        "per_dim_valid": {"pause": [[True], [True], [True], [True], [True], [False]]},
    }), encoding="utf-8")
    p_loc, p_adv = plot_local_reward_and_advantage_heatmaps(trace, tmp_path)
    assert p_loc.is_file() and p_adv.is_file()

    ga = tmp_path / "ga.json"
    ga.write_text(json.dumps({
        "frame_maps": {
            "no_local_credit": {"dL_dv_diff_l2": [[0.0], [0.0], [0.0]]},
            "pause_only": {"dL_dv_diff_l2": [[0.01], [0.08], [0.02]]},
        }
    }), encoding="utf-8")
    p_ga = plot_gradient_attribution_heatmap(ga, tmp_path / "ga.png")
    assert p_ga.is_file() and p_ga.stat().st_size > 1000
