from pathlib import Path
from types import SimpleNamespace
import pytest
import torch
from torch import nn

from sft.rl.group_credit import (
    Unit,
    apply_group_credit,
    compare_units,
    gradient_diagnostics,
    paired_improvement,
    units_for,
)
from sft.rl.local_credit import compute_multireward_local_advantages
from sft.rl.losses.loca import compute_loca_loss
from sft.rl.pronunciation import competition, focused_flow, annotate
from sft.rl.temporal import temporal_objective
from sft.train import read_config


def scored(n, error=False):
    return dict(
        reference_normalized="银行",
        duration_s=n,
        stopped=True,
        edits=[
            dict(
                reference_index=i,
                hypothesis_index=i,
                operation="substitute" if error and i == 1 else "match",
            )
            for i in range(2)
        ],
        character_timestamps=[
            dict(start_s=n * i / 2, end_s=n * (i + 1) / 2, confidence=0.8) for i in range(2)
        ],
    )


def test_packed_different_lengths_and_missing():
    fields = SimpleNamespace(
        quality=torch.zeros(5, 2),
        valid_mask=torch.ones(5, 2, dtype=torch.bool),
        confidence=torch.ones(5, 2),
    )
    bundle = SimpleNamespace(per_dim={"content": fields}, counts=[2, 3])
    inputs, traces, defects = apply_group_credit(bundle, [scored(4), scored(6, True)], [4, 5], 2, {}, 0.35)
    quality = inputs["content"]["quality"].flatten()
    assert quality.tolist() == [0, 0, 1, 1, 0, 0, -0.5, -1, -1, 0]
    assert not defects[-1, -1] and traces[1][-1]["support"] == 2
    mask = torch.ones(5, 2, dtype=torch.bool)
    mask[-1, -1] = False
    adv, delta, _, diag = compute_multireward_local_advantages(
        torch.tensor([0.4, -0.2]), inputs, mask, counts=[2, 3]
    )
    assert not delta[-1, -1] and diag["max_mean_conservation_err"] < 1e-6
    assert adv[0, 0] < adv[1, 0]
    scores = [scored(4), scored(6, True)]
    scores[1]["character_timestamps"][1] = None
    data, _, _ = apply_group_credit(bundle, scores, [4, 5], 2, {}, 0.35)
    assert not data["content"]["valid_mask"][1].any()
    scores[1]["reference_normalized"] = "行业"
    with pytest.raises(ValueError, match="Cross-prompt"):
        apply_group_credit(bundle, scores, [4, 5], 2, {}, 0.35)


def test_floor_singleton_and_group_isolation():
    def u(q):
        return Unit("pause", 1, 1, 0, 1, q, 1.0)

    groups = compare_units([[u(0.5)], [u(0.52)], [u(1)], []], 2, {"pause": 0.1})
    assert groups[0][0][1] == pytest.approx(-0.1)
    assert groups[2] == []
    assert compare_units([[u(0.5)], [u(0.5)]], 2, {})[0][0][1] == 0
    sc = scored(2)
    sc["stopped"] = False
    assert units_for(sc, 10, {}, 0.35) == []
    with pytest.raises(ValueError):
        compare_units([[u(0.5), u(0.3)], [u(0.5)]], 2, {})


def test_real_derivative_and_no_forced_sign_flip():
    p = torch.ones(1, 2, 1, requires_grad=True)
    target = torch.zeros_like(p)
    mask = torch.ones(1, 2, dtype=torch.bool)
    adv = torch.tensor([0.4])
    delta = torch.tensor([[-0.15, 0.15]])
    frame = adv + delta
    cfg = dict(beta=0.025, m_plus=0.1, m_minus=0.1, rho=0.5, use_thresholds=True)
    loss, _ = compute_loca_loss(p, p.detach(), target, mask, adv, frame_advantages=frame, **cfg)
    d = gradient_diagnostics(
        loss,
        p,
        p.detach(),
        target,
        mask,
        adv,
        [1],
        frame,
        delta,
        torch.tensor([[True, False]]),
        cfg,
        "frame_mean",
    )
    assert d["advantage_sign_flip_rate"] == 0 and d["local_activation_rate"] == 1
    assert d["local_gradient_difference"] == pytest.approx(0.15)
    assert d["error_region_gradient_ratio"] == pytest.approx(0.25 / 0.8)
    loss.backward()
    assert p.grad.flatten().tolist() == pytest.approx([0.25, 0.55])


def test_raw_paired_missing_not_wins():
    x = dict(dimension="pause", start=1, end=1, quality=0.2, defect=True)
    d = paired_improvement([[x], [x]], [[dict(x, quality=0.8)], []])["pause"]
    assert d["paired_defects"] == d["improved_defects"] == d["missing"] == 1
    assert d["defect_change"] == pytest.approx(0.6)


def test_ctc_alternative_and_repeated_syllables():
    logits = torch.tensor([[0.0, -5.0, 5.0], [5.0, -5.0, -5.0], [0.0, -5.0, 5.0]])
    vocab = {"hang2": 1, "xing2": 2}
    margin, winner = competition(logits, ["hang2 hang2", "xing2 xing2"], vocab)
    assert margin < 0 and winner == "xing2 xing2"
    assert competition(logits[:1], ["hang2 hang2", "xing2 xing2"], vocab) is None
    with pytest.raises(ValueError):
        competition(logits, ["hang2", "hang2"], vocab)


def test_cer_zero_cannot_override_competition():
    sc = scored(2)
    sc["reward_valid"] = {}
    sc["cer"] = 0
    r = SimpleNamespace(stopped=True, waveform=torch.linspace(-0.5, 0.5, 32000), sample_rate=16000)
    case = dict(
        readings=[dict(start=1, end=2, reviewed=True, text="行", target="hang2", alternatives=["xing2"])]
    )
    backend = SimpleNamespace(predict=lambda samples, choices: (-3.0, "xing2"))
    annotate(backend, case, sc, r, 0.35)
    assert sc["polyphone_accuracy"] == 0 and sc["phoneme"] == -3
    sc["character_timestamps"][1] = None
    annotate(backend, case, sc, r, 0.35)
    assert sc["phoneme"] is None and not sc["reward_valid"]["phoneme"]


def test_duration_grad_and_masked_focus():
    net = SimpleNamespace(
        duration_head=nn.Linear(3, 1), boundary_head=nn.Linear(3, 1), stop_head=nn.Linear(3, 2)
    )
    hidden = torch.randn(1, 9, 3, requires_grad=True)
    loss, _ = temporal_objective(
        net, hidden, [2], [6], [[0, 1, 0, 0, 1, 0]], dict(duration=0.1, stop=0.1, boundary=0.1)
    )
    loss.backward()
    assert all(m.weight.grad.norm() > 0 for m in vars(net).values())
    assert hidden.grad[0, 1].norm() > 0 and not hidden.grad[0, 8].any()
    rows = [dict(_waveform=torch.ones(30), _focus=([dict(start_s=1.0, end_s=2.0)], 2.0, 10))]
    details = dict(
        frame_error=torch.tensor([[1.0, 2.0], [3.0, 999.0]]),
        valid_mask=torch.tensor([[1, 1], [1, 0]], dtype=torch.bool),
    )
    assert focused_flow(rows, [2], details) == (8, 4)


def test_v3_arms():
    configs = {f.stem: read_config(f) for f in (Path(__file__).parents[1] / "configs/rl_v3").glob("*.yaml")}
    assert configs["a0_sft"]["max_steps"] == 0
    assert not configs["a2_multireward"]["group_relative"]["enabled"]
    assert configs["a3_group"]["group_relative"]["enabled"]
    assert not configs["a4_pron_global"]["pronunciation"]["local"]
    assert configs["a5_pron_local"]["local_credit"]["phoneme"]["enabled"]
    assert configs["a6_pron_sft"]["pronunciation_adapter"]
    assert configs["a3_temporal"]["temporal"]["enabled"]


def test_interval_rate_uses_inter_peak_spacing():
    from sft.rl.rewards import speaking_rate_measurements, Edit, TimeSpan, independent_defects

    edits = [Edit("match", i, i) for i in range(5)]
    t = [TimeSpan(i * 0.3, i * 0.3 + 0.06, 0.9) for i in range(5)]
    r = speaking_rate_measurements(
        edits, t, [(0.0, 1.5)], hyp_len=5, cpm_band=(170, 200, 230), rate_centers=True
    )
    assert r["aligned_cpm"] == pytest.approx(200)
    assert r["speaking_rate_v2"] > 0.95
    assert independent_defects(
        [{"type": "repetition"}, {"type": "unexpected_silence"}, {"type": "pitch_glitch"}]
    ) == [{"type": "pitch_glitch"}]


def test_hsk_split_and_ambiguous_occurrences():
    import json
    from sft.rl.reading_data import audit_splits

    data = Path(__file__).parents[1] / "configs/rl_v3/hsk_polyphone_candidates.jsonl"
    rows = [json.loads(x) for x in data.read_text(encoding="utf8").splitlines()]
    assert len(rows) == 8
    for row in rows:
        text = "".join(c for c in row["text"] if c.isalnum())
        for u in row["readings"]:
            assert text[u["start"] : u["end"]] == u["text"] and not u["reviewed"]
    r = dict(text="甲", template="A", speaker="S", sense="foo", exam_key="1", split="train")
    for key in ("sense", "template", "speaker", "exam_key", "text"):
        other = {k: "b" for k in r}
        other.update(split="test")
        other[key] = r[key]
        with pytest.raises(ValueError, match="overlap"):
            audit_splits([r, other])


def test_reject_unverified_backend_and_leakage(monkeypatch):
    from sft.rl import pronunciation as p

    monkeypatch.setattr(p, "AcousticCTC", lambda cfg: object())

    def report(*args):
        return dict(covered=45, accuracy=0.75, coverage=0.9, distinct=2), {"银行"}

    monkeypatch.setattr(p, "calibrate", report)
    with pytest.raises(ValueError, match="overlap"):
        p.verified_backend({"labels": "fixture"}, [{"text": "银，行！"}])
    with pytest.raises(ValueError, match="Insufficient"):
        p.verified_backend({"labels": "fixture"}, [{"text": "行业"}])


def test_blind_review_clip_and_ctc_target_are_bounded():
    from sft.rl.pronunciation import excerpt

    a, b = excerpt({0: (0.1, 0.16), 1: (0.26, 0.32), 2: (0.5, 0.56)}, 1, 2, 0.6)
    assert (a, b) == pytest.approx((0.21, 0.41))


def test_gated_arm_budgets_and_equivalent_manifests():
    root = Path(__file__).parents[1] / "configs/rl_v3"
    configs = [read_config(f) for f in sorted(root.glob("a*.yaml"))]
    for c in configs[1:]:
        assert c["max_steps"] == 16 and c["rollout"] == configs[0]["rollout"]
        assert c["train_data"] == configs[0]["train_data"] and c["eval_data"] == configs[0]["eval_data"]
        assert c["exclusive_defects"] and c["rate_centers"]
    assert read_config(root / "stage3_group.yaml")["quality_adapter"]


def test_repeated_target_competition_reaches_credit():
    fields = SimpleNamespace(
        quality=torch.zeros(4, 2),
        valid_mask=torch.ones(4, 2, dtype=torch.bool),
        confidence=torch.ones(4, 2),
    )
    batch = SimpleNamespace(per_dim={"content": fields}, counts=[2, 2])
    scores = [scored(4), scored(4)]
    for sign, sc in zip((1, -1), scores):
        sc["pronunciation_units"] = [
            dict(start=i, end=i + 1, a=i * 2, b=(i + 1) * 2, confidence=0.9, margin=sign * (1 - 2 * i))
            for i in range(2)
        ]
    data, _, _ = apply_group_credit(batch, scores, [4, 4], 2, {"local_pronunciation": True}, 0.35)
    _, delta, _, _ = compute_multireward_local_advantages(
        torch.zeros(2), data, fields.valid_mask, dim_configs={"phoneme": {"alpha": 0.2}}, counts=[2, 2]
    )
    assert delta[:, 0].tolist() == pytest.approx([0.18, -0.18, -0.18, 0.18])
    assert delta.sum() == 0


def test_low_confidence_and_stop_cap_produce_unknown():
    sc = scored(2)
    sc["character_timestamps"][0]["confidence"] = 0.01
    assert all(x.start == 1 for x in units_for(sc, 12, {}, 0.35))
    sc["stopped"] = False
    assert not units_for(sc, 12, {}, 0.35)


def test_temporal_uses_prompt_only_for_duration():
    net = SimpleNamespace(
        duration_head=nn.Linear(3, 1), boundary_head=nn.Linear(3, 1), stop_head=nn.Linear(3, 2)
    )
    hidden = torch.randn(1, 9, 3, requires_grad=True)
    loss, _ = temporal_objective(net, hidden, [2], [6], [None], dict(duration=0.1, stop=0, boundary=0))
    (grad,) = torch.autograd.grad(loss, hidden)
    assert grad[0, 1].norm() > 0 and grad[0, 2:].count_nonzero() == 0


def test_prepare_reviewed_focus_rejects_wrong_audio(tmp_path):
    import json
    from sft.rl.pronunciation import attach_focus

    labels = tmp_path / "labels"
    audio = tmp_path / "audio"
    audio.write_bytes(b"audio")
    labels.write_text(
        json.dumps(
            {"id": "x", "text": "行", "split": "train", "reviewer": "unit", "sha256": "bad", "spans": []}
        )
    )
    with pytest.raises(ValueError, match="Unverified"):
        attach_focus(
            SimpleNamespace(rows=[dict(_id="x", text="行", audio=audio)]),
            {"weight": 2.0, "annotations": labels},
        )


def test_group_edit_boundaries():
    from dataclasses import asdict
    from sft.rl.rewards import minimum_edits
    from sft.rl.group_credit import insertion_slots

    def score(hyp):
        return dict(
            reference_normalized="甲乙丙",
            duration_s=4.0,
            stopped=True,
            character_timestamps=[
                dict(start_s=i + 0.1, end_s=i + 0.9, confidence=0.9) for i in range(len(hyp))
            ],
            edits=[asdict(e) for e in minimum_edits("甲乙丙", hyp)],
        )

    omitted = score("甲丙")
    deletion = [u for u in units_for(omitted, 40, {}, 0.35) if u.defect]
    assert len(deletion) == 1 and deletion[0].key == ("content", 1, 2)
    assert (deletion[0].first, deletion[0].last) == (9, 11)
    omitted["character_timestamps"][1] = None
    assert not any(u.defect for u in units_for(omitted, 40, {}, 0.35))
    repeated = score("甲乙乙丙")
    slots = set(insertion_slots(repeated))
    batch = [units_for(sc, 40, {}, 0.35, insertion_boundaries=slots) for sc in (score("甲乙丙"), repeated)]
    z = compare_units(batch, 2, {})
    assert [[v for u, v, _ in group if u.dimension == "content" and u.start == u.end] for group in z] == [
        [1.0],
        [-1.0],
    ]
    repeated["character_timestamps"][next(iter(insertion_slots(repeated).values()))[0]] = None
    assert not any(u.defect for u in units_for(repeated, 40, {}, 0.35, insertion_boundaries=slots))


def test_paired_insertions_still_count_after_all_candidates_corrected():
    raw = SimpleNamespace(
        quality=torch.zeros(4, 2),
        valid_mask=torch.ones(4, 2, dtype=torch.bool),
        confidence=torch.ones(4, 2),
    )
    bundle = SimpleNamespace(per_dim={"content": raw}, counts=[2, 2])
    before = [[dict(dimension="content", start=1, end=1, quality=0.0, defect=True)], []]
    _, traces, _ = apply_group_credit(bundle, [scored(4), scored(4)], [4, 4], 2, {}, 0.35, before=before)
    change = paired_improvement(before, traces)["content"]
    assert change["improved_defects"] == 1 and change["missing"] == 0


def test_pilot_pairing_requires_same_transcript_seed_and_reference():
    from sft.rl.eval_v3 import require_pairs, local_summary

    item = dict(sample_id="x", text="你好", reference_id="A", seed=101)
    manifest = [dict(id="x", text="你好", reference_id="A")]
    require_pairs([item], manifest, [101])
    for rows in (
        [item, item],
        [],
        [dict(item, text="再见")],
        [dict(item, seed=91)],
        [dict(item, reference_id="B")],
    ):
        with pytest.raises(ValueError, match="mismatched"):
            require_pairs(rows, manifest, [101])
    assert local_summary([])["mean_over_steps"]["error_region_gradient_ratio"]["mean"] is None
