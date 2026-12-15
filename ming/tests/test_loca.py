"""Unit tests for LoCA local alignment, zero-mean local credit, and two-sided thresholds."""

from __future__ import annotations

import pytest
import torch

from sft.rl.local_alignment import align_errors_to_frames
from sft.rl.local_credit import compute_local_advantages
from sft.rl.losses.grow import compute_grow_loss
from sft.rl.losses.loca import compute_loca_loss
from sft.rl.rewards import Edit, TimeSpan, minimum_edits


def test_loca_figure1_worked_example():
    """Exact reproduction of LoCA paper Figure 1 (12 frames: 6 unflagged, 4 error, 2 unknown)."""
    # 6 unflagged (1), 4 error (0), 2 unknown (-1), alpha=0.20, A=0.05
    q = torch.tensor([[1, 1, 1, 1, 0, 0, 0, 0, 1, 1, -1, -1]], dtype=torch.long)
    mask = torch.ones_like(q, dtype=torch.bool)
    a, delta = compute_local_advantages(torch.tensor([0.05]), q, mask, alpha=0.20)

    # Measured mean = 6 / 10 = 0.60 -> unflagged delta=+0.08 (a=0.13), error delta=-0.12 (a=-0.07), unknown delta=0 (a=0.05)
    assert torch.allclose(delta[0, :4], torch.full((4,), 0.08), atol=1e-6)
    assert torch.allclose(delta[0, 4:8], torch.full((4,), -0.12), atol=1e-6)
    assert torch.allclose(delta[0, 8:10], torch.full((2,), 0.08), atol=1e-6)
    assert torch.allclose(delta[0, 10:], torch.zeros(2), atol=1e-6)
    assert torch.allclose(a[0, :4], torch.full((4,), 0.13), atol=1e-6)
    assert torch.allclose(a[0, 4:8], torch.full((4,), -0.07), atol=1e-6)
    assert torch.allclose(a[0, 10:], torch.full((2,), 0.05), atol=1e-6)
    # Zero-mean conservation: sum(delta) == 0, mean(a) == A
    assert abs(float(delta.sum().item())) < 1e-6
    assert abs(float(a.mean().item()) - 0.05) < 1e-6


def test_loca_zero_mean_unknown_and_padding_invariants():
    # Two packed utterances: utt0 has 2 patches (1 padded frame), utt1 has 2 patches (all unknown).
    counts = [2, 2]
    q = torch.tensor([[1, 0], [1, -1], [-1, -1], [-1, -1]], dtype=torch.long)
    mask = torch.tensor([[True, True], [True, False], [True, True], [True, True]], dtype=torch.bool)
    sent = torch.tensor([0.4, -0.3])

    a, delta = compute_local_advantages(sent, q, mask, counts=counts, alpha=0.2)
    # Padding frame must have delta=0 and a=0
    assert delta[1, 1].item() == 0.0
    assert a[1, 1].item() == 0.0
    # Utterance 0 valid frames: q=[1, 0, 1] -> sum(delta[valid]) == 0
    assert abs(float(delta[:2][mask[:2]].sum().item())) < 1e-6
    assert abs(float(a[:2][mask[:2]].mean().item()) - 0.4) < 1e-6
    # Utterance 1 all unknown -> delta == 0, a == -0.3 on all valid frames
    assert torch.allclose(delta[2:], torch.zeros_like(delta[2:]))
    assert torch.allclose(a[2:], torch.full_like(a[2:], -0.3))


def test_loca_two_sided_thresholds_four_quadrants_and_boundaries():
    """Verify all 4 quadrants + exact boundary saturation, and that reference anchor keeps gradient."""
    # Setup 6 frames with E_ref = 1.0 -> with m+=0.1, m-=0.1, rho=0.5: lower=0.9, upper=1.1.
    target = torch.zeros(1, 6, 4)
    ref = torch.ones(1, 6, 4)  # E_ref = 1.0 everywhere
    # Choose pred values so E = pred^2:
    # 0: a=+1, E=1.44 (>0.9 active fit)
    # 1: a=+1, E=0.81 (<0.9 saturated fit)
    # 2: a=+1, E=0.90 (==0.9 boundary saturated fit)
    # 3: a=-1, E=0.64 (<1.1 active repel)
    # 4: a=-1, E=1.44 (>1.1 saturated repel)
    # 5: a=-1, E=1.10 (==1.1 boundary saturated repel)
    vals = torch.tensor([1.0, 0.25, 0.5, 1.0, 2.0, 1.5])
    pred_no_anchor = vals[None, :, None].expand(1, 6, 4).clone().requires_grad_(True)
    mask = torch.ones(1, 6, dtype=torch.bool)
    # Use frame_labels + use_local_credit=False? No, supply 6 single-frame utterances so each has its own sign!
    pred6 = vals[:, None, None].expand(6, 1, 4).clone().requires_grad_(True)
    ref6 = torch.ones(6, 1, 4)
    tgt6 = torch.zeros(6, 1, 4)
    mask6 = torch.ones(6, 1, dtype=torch.bool)
    adv6 = torch.tensor([1.0, 1.0, 1.0, -1.0, -1.0, -1.0])

    # With beta=0: regression gradient ONLY on frames 0 (pos active) and 3 (neg active).
    loss0, _ = compute_loca_loss(
        pred6, ref6, tgt6, mask6, adv6,
        use_local_credit=False, use_thresholds=True,
        m_plus=0.75, m_minus=1.25, rho=1.0, beta=0.0, reduction="frame_mean",
    )
    loss0.backward()
    g = pred6.grad.squeeze(1).mean(dim=-1)
    assert g[0] > 0, "Positive active must push pred toward 0 (positive grad when pred>0)"
    assert g[1] == 0, "Positive saturated below lower must have zero regression grad"
    assert g[2] == 0, "Positive boundary E==lower must have zero regression grad"
    assert g[3] < 0, "Negative active must push pred away from 0 (negative grad when pred>0)"
    assert g[4] == 0, "Negative saturated above upper must have zero regression grad"
    assert g[5] == 0, "Negative boundary E==upper must have zero regression grad"

    # With beta=0.025: saturated frames with pred != ref MUST still receive reference anchor gradient!
    pred6_b = vals[:, None, None].expand(6, 1, 4).clone().requires_grad_(True)
    loss_b, _ = compute_loca_loss(
        pred6_b, ref6, tgt6, mask6, adv6,
        use_local_credit=False, use_thresholds=True,
        m_plus=0.75, m_minus=1.25, rho=1.0, beta=0.025, reduction="frame_mean",
    )
    loss_b.backward()
    gb = pred6_b.grad.squeeze(1).mean(dim=-1)
    assert gb[1] != 0 and gb[4] != 0, "Anchor term must remain active even on saturated frames"


def test_loca_ablation_off_matches_grow_exactly():
    torch.manual_seed(3)
    pred_a = torch.randn(5, 2, 16, requires_grad=True)
    pred_b = pred_a.detach().clone().requires_grad_(True)
    ref = torch.randn(5, 2, 16)
    tgt = torch.randn(5, 2, 16)
    mask = torch.ones(5, 2, dtype=torch.bool)
    mask[4, 1] = False
    adv = torch.tensor([0.8, -0.8])
    counts = [2, 3]

    l_grow, _ = compute_grow_loss(pred_a, ref, tgt, mask, adv, counts=counts, beta=0.025, reduction="frame_mean")
    l_loca, _ = compute_loca_loss(
        pred_b, ref, tgt, mask, adv, counts=counts, beta=0.025,
        use_local_credit=False, use_thresholds=False, reduction="frame_mean",
    )
    assert torch.allclose(l_grow, l_loca, atol=1e-7)
    l_grow.backward()
    l_loca.backward()
    assert torch.allclose(pred_a.grad, pred_b.grad, atol=1e-7)


def test_local_alignment_sub_ins_del_tail_phonetic_and_silence():
    # Reference: "我坐出租车去学校" (8 chars)
    # Hypothesis: "我坐出车去去学笑" (8 chars: '租' deleted, '去' inserted, '校'->'笑' phonetic sub)
    ref = "我坐出租车去学校"
    hyp = "我坐出车去去学笑"
    edits = minimum_edits(ref, hyp)
    # 8 spoken chars spanning 0.0 to 1.6s, total audio duration 2.4s (so [1.6, 2.4) is unmeasured tail!)
    timings = [TimeSpan(i * 0.2, (i + 1) * 0.2, 0.9) for i in range(len(hyp))]
    # Phonetic sequences where '校' and '笑' both map to 'xiao4'
    ref_ph = ["wo3", "zuo4", "chu1", "zu1", "che1", "qu4", "xue2", "xiao4"]
    hyp_ph = ["wo3", "zuo4", "chu1", "che1", "qu4", "qu4", "xue2", "xiao4"]
    # Confirmed anomalous silence inside [1.9, 2.3] (after 0.3s grace)
    res = align_errors_to_frames(
        edits, timings, duration_s=2.4, valid_frames=30, patch_size=1,
        anomalous_silence=[(1.9, 2.3)], reference_phonemes=ref_ph, hypothesis_phonemes=hyp_ph,
    )
    q = res["frame_labels"]
    assert len(q) == 30
    assert res["patch_labels"].shape == (30, 1)
    # Early matched frames should be 1
    assert q[0] == 1 and q[1] == 1
    # Deletion boundary between char 2 (0.4-0.6) and char 3 (0.6-0.8) -> 80ms window around 0.6s -> frames around 7
    assert 0 in q[6:9], f"Expected deletion error around frame 7, got {q[5:10]}"
    # Phonetic-neutralized '校'->'笑' at [1.4, 1.6] -> frames [17, 20) should be -1 (unknown)
    assert all(v == -1 for v in q[18:20]), f"Expected phonetic neutralization to -1, got {q[17:21]}"
    # Unmeasured tail [1.6, 1.9) -> unknown (-1)
    assert q[21] == -1 and q[22] == -1
    # Anomalous silence [1.9, 2.3] -> frames fully inside [ceil(1.9*30/2.4)=24, floor(2.3*30/2.4)=28) marked 0
    assert all(v == 0 for v in q[24:28]), f"Expected anomalous silence frames marked 0, got {q[23:30]}"
