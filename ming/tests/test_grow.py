"""Unit tests verifying exact parity with upstream GROW and required RL invariants."""

from __future__ import annotations

import pytest
import torch

from sft.rl.advantages import compute_group_advantages, grpo_normalize
from sft.rl.losses.grow import compute_grow_loss


def _upstream_grow_orw_loss(pred, ref_pred, target, mask, weights, beta):
    """Verbatim formula from upstream/GROW/src/DiTAR/model/ditar/dit_ar_orw.py lines 428-438."""
    pred_mse = ((pred.float() - target.float()) ** 2).mean(dim=-1)
    weighted_loss = (pred_mse * weights.unsqueeze(-1)).masked_select(mask).mean()
    kl_loss = ((pred.float() - ref_pred.float()) ** 2).mean(dim=-1).masked_select(mask).mean()
    return beta * kl_loss + weighted_loss, kl_loss, pred_mse.masked_select(mask).mean()


def test_grpo_normalize_matches_upstream_grow():
    scores = [0.95, 0.80, 0.65, 1.00]
    norm, std = grpo_normalize(scores)
    w = torch.tensor(scores, dtype=torch.float32).view(1, -1)
    expected = (w - w.mean(dim=1, keepdim=True)) / (w.std(dim=1, keepdim=True) + 1e-8)
    assert torch.allclose(norm, expected, atol=1e-7)
    assert torch.allclose(std, w.std(dim=1, keepdim=True), atol=1e-7)


def test_grow_loss_exact_numerical_and_gradient_parity_with_upstream():
    torch.manual_seed(7)
    B, T, D = 4, 9, 64
    pred_a = torch.randn(B, T, D, requires_grad=True)
    pred_b = pred_a.detach().clone().requires_grad_(True)
    ref = torch.randn(B, T, D)
    target = torch.randn(B, T, D)
    mask = torch.ones(B, T, dtype=torch.bool)
    mask[0, 6:] = False
    mask[2, 4:] = False
    weights = torch.tensor([1.2, -0.8, 0.3, -0.7])
    beta = 0.025

    loss_ours, diag = compute_grow_loss(pred_a, ref, target, mask, weights, beta=beta, reduction="frame_mean")
    loss_ref, kl_ref, mse_ref = _upstream_grow_orw_loss(pred_b, ref, target, mask, weights, beta)

    assert torch.allclose(loss_ours, loss_ref, atol=1e-7)
    assert torch.allclose(diag["kl_loss"], kl_ref, atol=1e-7)
    assert torch.allclose(diag["pred_mse"], mse_ref, atol=1e-7)

    loss_ours.backward()
    loss_ref.backward()
    assert torch.allclose(pred_a.grad, pred_b.grad, atol=1e-7)


def test_signed_advantage_direction_and_frozen_ref():
    torch.manual_seed(11)
    target = torch.zeros(2, 4, 8)
    ref_param = torch.ones(2, 4, 8, requires_grad=True)
    pred_param = torch.full((2, 4, 8), 2.0, requires_grad=True)
    mask = torch.ones(2, 4, dtype=torch.bool)
    # Sample 0 has +1 advantage (should move toward target=0), sample 1 has -1 (should move away from 0).
    adv = torch.tensor([1.0, -1.0])

    loss, _ = compute_grow_loss(pred_param, ref_param, target, mask, adv, beta=0.0, reduction="utterance_mean")
    loss.backward()

    # Frozen reference must receive NO gradient.
    assert ref_param.grad is None
    # One gradient descent step: pred_new = pred - lr * grad.
    updated = pred_param.detach() - 0.1 * pred_param.grad
    err_before = ((pred_param.detach() - target) ** 2).mean(dim=(1, 2))
    err_after = ((updated - target) ** 2).mean(dim=(1, 2))
    assert err_after[0] < err_before[0], "Positive advantage must decrease FM error"
    assert err_after[1] > err_before[1], "Negative advantage must increase FM error"


def test_padding_ignored_even_with_extreme_values():
    torch.manual_seed(19)
    pred = torch.randn(3, 4, 8, requires_grad=True)
    ref = torch.randn(3, 4, 8)
    target = torch.randn(3, 4, 8)
    mask = torch.tensor([[True, True, False, False], [True, True, True, True], [True, False, False, False]])
    adv = torch.tensor([0.5, -0.5])
    counts = [1, 2]

    pred_clean = pred.detach().clone().requires_grad_(True)
    loss_clean, _ = compute_grow_loss(pred_clean, ref, target, mask, adv, counts=counts, beta=0.025, reduction="utterance_mean")
    loss_clean.backward()

    target_dirty = target.clone()
    ref_dirty = ref.clone()
    pred_dirty = pred.detach().clone()
    target_dirty[~mask] = 1e6
    ref_dirty[~mask] = -1e6
    pred_dirty[~mask] = 5e5
    pred_dirty.requires_grad_(True)

    loss_dirty, _ = compute_grow_loss(pred_dirty, ref_dirty, target_dirty, mask, adv, counts=counts, beta=0.025, reduction="utterance_mean")
    loss_dirty.backward()

    assert torch.allclose(loss_clean, loss_dirty, atol=1e-6)
    assert torch.allclose(pred_clean.grad[mask], pred_dirty.grad[mask], atol=1e-6)
    assert (pred_dirty.grad[~mask] == 0).all()


def test_utterance_mean_gives_equal_weight_to_short_and_long_utterances():
    # Utterance 0 has 1 patch (err=4.0), utterance 1 has 9 patches (err=1.0).
    counts = [1, 9]
    pred = torch.zeros(10, 1, 4)
    target = torch.zeros(10, 1, 4)
    target[0] = 2.0   # sq err = 4.0
    target[1:] = 1.0  # sq err = 1.0
    ref = pred.clone()
    mask = torch.ones(10, 1, dtype=torch.bool)
    adv = torch.tensor([1.0, 1.0])

    loss_utt, _ = compute_grow_loss(pred, ref, target, mask, adv, counts=counts, beta=0.0, reduction="utterance_mean")
    loss_frm, _ = compute_grow_loss(pred, ref, target, mask, adv, counts=counts, beta=0.0, reduction="frame_mean")
    assert torch.isclose(loss_utt, torch.tensor(2.5), atol=1e-6)
    assert torch.isclose(loss_frm, torch.tensor(1.3), atol=1e-6)


def test_zero_variance_cer_all_zero_and_nonfinite_rejection():
    res = compute_group_advantages(
        {"cer": [1.0, 1.0, 1.0, 1.0], "speaker": [0.8, 0.8, 0.8, 0.8]},
        {"cer": 0.7, "speaker": 0.3},
        cer_values=[0.0, 0.0, 0.0, 0.0],
    )
    assert res["cer_all_zero"] is True
    assert res["content_has_signal"] is False
    assert res["skip_update"] is True
    assert (res["flat_advantages"] == 0).all()

    res_spk_only = compute_group_advantages(
        {"cer": [1.0, 1.0, 1.0, 1.0], "speaker": [0.7, 0.8, 0.9, 0.6]},
        {"cer": 0.7, "speaker": 0.3},
        cer_values=[0.0, 0.0, 0.0, 0.0],
    )
    assert res_spk_only["cer_all_zero"] is True
    assert res_spk_only["content_has_signal"] is False
    assert res_spk_only["skip_update"] is False

    with pytest.raises(ValueError, match="Nonfinite"):
        compute_group_advantages({"cer": [1.0, float("nan")]}, {"cer": 1.0})


def test_joyai_global_batch_std_differs_from_per_group_std():
    # Two groups with different variances: group 0 has small spread, group 1 has large spread.
    scores = [0.80, 0.82, 0.20, 1.00]
    per_group = compute_group_advantages({"cer": scores}, {"cer": 1.0}, group_size=2, std_mode="grow_official")
    global_batch = compute_group_advantages({"cer": scores}, {"cer": 1.0}, group_size=2, std_mode="joyai_global_batch")
    # In per-group normalization, group 0 and group 1 get identical magnitude advantages.
    assert torch.allclose(per_group["advantages"][0].abs(), per_group["advantages"][1].abs(), atol=1e-5)
    # In JoyAI global batch std, group 1 (larger spread) has strictly larger advantage magnitude than group 0.
    assert global_batch["advantages"][1].abs().mean() > global_batch["advantages"][0].abs().mean() * 10
