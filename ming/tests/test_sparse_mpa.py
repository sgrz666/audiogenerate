import torch
import pytest
from pronunciation_adapter import PronunciationAdapter, align_controls, split_syllable
from sft.rl.losses.events import event_loss, split_credit
from sft.rl.local_credit import compute_multireward_local_advantages
from sft.rl.group_credit import paired_improvement, apply_group_credit
from sft.rl.rewards import ContentGuardConfig, evaluate_content_guard
from sft.rl.trainer import validate_rl_config
from sft.rl.losses.loca import compute_loca_loss
from types import SimpleNamespace

CFG = dict(rho=0.5, m_plus=0.1, m_minus=0.1)


def test_single_reading_keeps_direction():
    shape = (4, 2)
    raw = SimpleNamespace(
        quality=torch.ones(shape),
        valid_mask=torch.ones(shape, dtype=torch.bool),
        confidence=torch.ones(shape),
    )
    batch = SimpleNamespace(per_dim={"content": raw}, counts=[2, 2])

    def score(margin):
        return dict(
            stopped=True,
            reference_normalized="银行",
            duration_s=1.0,
            edits=[],
            character_timestamps=[],
            pronunciation_units=[dict(start=1, end=2, a=0.5, b=0.75, confidence=0.9, margin=margin)],
        )

    inputs, traces, _ = apply_group_credit(
        batch, [score(3), score(-2)], [4, 4], 2, dict(local_pronunciation=True), 0.35
    )
    _, old, _, _ = compute_multireward_local_advantages(
        torch.zeros(2), inputs, raw.valid_mask, counts=[2, 2], dim_configs={"phoneme": {"alpha": 0.2}}
    )
    assert not old.any()
    dense, events = split_credit(inputs, traces, {"phoneme": 1.0}, 2)
    assert "phoneme" not in dense and len(events) == 2
    v = torch.ones(4, 2, 1, requires_grad=True)
    ref = v.clone().detach().requires_grad_()
    loss, d = event_loss(v, ref, torch.zeros_like(v), raw.valid_mask, [2, 2], events, CFG)
    loss.backward()
    assert ref.grad is None
    assert d["active_events"] == 2 and d["event_frames"] == 2
    assert v.grad[1, 0] < 0.91 and v.grad[1, 0] > 0 and v.grad[3, 0] < 0
    assert v.grad.count_nonzero() == 2


@pytest.mark.parametrize("credit,v,expected", [(1, 1, 1), (1, 0.8, 0), (-1, 1, -1), (-1, 1.2, 0)])
def test_events_hinge_anchor_once(credit, v, expected):
    pred = torch.tensor([[[float(v)], [42.0]]], requires_grad=True)
    ref = torch.ones_like(pred)
    valid = torch.tensor([[True, False]])
    zero = torch.zeros_like(pred)
    event = dict(dimension="pause", first=0, last=2, candidate=0, credit=credit)
    extra, _ = event_loss(pred, ref, zero, valid, [1], [event], CFG)
    (g,) = torch.autograd.grad(extra, pred, retain_graph=True)
    assert g[0, 0].sign() == expected and g[0, 1] == 0
    base, _ = compute_loca_loss(pred, ref, zero, valid, torch.zeros(1), use_local_credit=False, beta=0.1)
    (total,) = torch.autograd.grad(base + extra, pred)
    torch.testing.assert_close(total[0, 0] - g[0, 0], torch.tensor([0.2 * (v - 1)]))


def test_no_sparse_evidence_or_padding():
    inputs = {"pause": {}}
    _, events = split_credit(
        inputs, [[dict(dimension="pause", start=1, end=1, defect=False, support=2)], []], {"pause": 1}, 2
    )
    assert not events
    pred = torch.ones(1, 1, 1, requires_grad=True)
    loss, _ = event_loss(pred, pred, pred, torch.ones(1, 1, dtype=torch.bool), [1], events, CFG)
    loss.backward()
    assert not pred.grad.any()


def test_guard_and_repair():
    cfg = ContentGuardConfig(enabled=True, critical_content=True)
    assert evaluate_content_guard(dict(number_accuracy=0.9), cfg).is_severe
    assert evaluate_content_guard(
        dict(pronunciation_units=[dict(confidence=0.9, margin=-2.0)]), cfg
    ).is_severe
    assert not evaluate_content_guard(
        dict(pronunciation_units=[dict(confidence=0.1, margin=-2.0)]), cfg
    ).is_severe

    def item(i, b):
        return dict(dimension="content", start=i, end=i + 1, defect=b, quality=float(not b))

    d = paired_improvement(
        [[item(0, True), item(1, False), item(2, True)]], [[item(0, False), item(1, True)]]
    )["content"]
    assert d["missing"] == 1 and d["repaired"] == d["degraded"] == 1
    assert d["repair_rate"] == d["degradation_rate"] == 1
    with pytest.raises(ValueError, match="Guard"):
        validate_rl_config(
            dict(
                model_path="m",
                train_data="d",
                output_dir="o",
                profile="formal",
                content_guard={"enabled": False},
            )
        )


def test_bpe_and_adapter():
    def tok(text, **kw):
        return dict(input_ids=[11], offset_mapping=[(0, 2)])

    def data(p):
        return [dict(start=0, end=2, text="银行", pinyin=p)]

    a, b = [align_controls("银行", tok, [11], 3, data(p)) for p in ["yin2 hang2", "hang2 yin2"]]
    assert [u[1] for u in a] == [0, 1]
    x = torch.randn(6, 9)
    model = PronunciationAdapter(9, {})
    torch.testing.assert_close(model(x, a), x, rtol=0, atol=0)
    model(x, a).sum().backward()
    assert model.up.weight.grad.norm() > 0
    with torch.no_grad():
        model.up.weight.normal_()
    assert not torch.equal(model(x, a), model(x, b))
    assert torch.equal(model(x, a)[:3], x[:3]) and torch.equal(model(x, a)[4:], x[4:])
    assert torch.equal(model(x, []), x)
    with pytest.raises(ValueError, match="fragmented"):
        align_controls(
            "银行",
            lambda *a, **k: dict(input_ids=[1, 2], offset_mapping=[(0, 1), (0, 2)]),
            [1, 2],
            0,
            data("yin2 hang2"),
        )


@pytest.mark.parametrize(
    "syllable,expected",
    [
        ("xing2", ("x", "ing", "T2")),
        ("yue4", ("ZERO", "ve", "T4")),
        ("zhi1", ("zh", "ii", "T1")),
        ("zi5", ("z", "iii", "T5")),
        ("lü4", ("l", "v", "T4")),
        ("qun2", ("q", "vn", "T2")),
    ],
)
def test_pinyin(syllable, expected):
    assert split_syllable(syllable) == expected


def test_mpa_explicit_priority_and_zero_gate():
    controls = [
        dict(start=0, end=1, text="行", pinyin="hang2", source="auto"),
        dict(start=0, end=1, text="行", pinyin="xing2", strength=0.0),
    ]

    def tok(*a, **k):
        return dict(input_ids=[9], offset_mapping=[(0, 1)])

    alignment = align_controls("行", tok, [9], 0, controls)
    assert alignment == align_controls("行", tok, [9], 0, controls[1:])
    model = PronunciationAdapter(8, {}).to(torch.bfloat16)
    with torch.no_grad():
        model.up.weight.normal_()
    x = torch.zeros(1, 8, dtype=torch.bfloat16)
    torch.testing.assert_close(model(x, alignment), x, rtol=0, atol=0)
    assert model(x, [(0, 0, alignment[0][2], 1.0)]).dtype == x.dtype


def test_config_rejects_unverified_sparse_phoneme():
    from sft.train import read_config
    from pathlib import Path
    import yaml

    folder = Path(__file__).parents[1] / "configs/rl_v4"
    for file in folder.glob("*.yaml"):
        read_config(file)
    cfg = yaml.safe_load((folder / "sparse_on.yaml").read_text())
    cfg["sparse_events"]["dimensions"]["phoneme"] = 1.0
    with pytest.raises(ValueError, match="unverified"):
        validate_rl_config(cfg)


def test_critical_numeric_order_and_counts():
    from sft.rl.rewards import _number_accuracy

    assert _number_accuracy("三月九日", "九月三日", ordered=True)[0] == 0.0
    assert _number_accuracy("三月三日", "三月", ordered=True)[0] == 0.5
    assert _number_accuracy("三月九日", "三月九日", ordered=True)[0] == 1.0


def test_sparse_channels_separate_and_severe_cap():
    unit = dict(
        dimension="pause",
        start=1,
        end=1,
        first=2,
        last=3,
        quality=0.1,
        confidence=0.9,
        support=2,
        defect=True,
        z=-1.0,
    )
    traces = [[unit], [dict(unit, z=1.0, defect=False)]]
    dense, events = split_credit({"pause": {}, "speaker": {}}, traces, {"pause": 1.0}, 2, [False, True])
    assert list(dense) == ["speaker"] and len(events) == 1 and events[0]["credit"] < 0
    assert split_credit({}, traces, {"pause": 1.0}, 2)[1][1]["credit"] > 0


def test_hanziflow_gate_prevents_missing_labels(tmp_path):
    from sft.rl.pronunciation import verified_backend

    with pytest.raises(ValueError, match="human calibration"):
        verified_backend(dict(backend="hanziflow", labels=str(tmp_path / "absent")), [])


def test_event_gradient_attribution_includes_single_pronunciation():
    from sft.rl.gradient_attribution import run_gradient_attribution

    p = torch.nn.Parameter(torch.ones(1, 3, 1))

    def forward():
        return dict(
            prediction=p * 1.0,
            ref_prediction=p.detach(),
            target_velocity=torch.zeros_like(p),
            valid_mask=torch.ones(1, 3, dtype=torch.bool),
        )

    e = dict(first=1, last=2, credit=-1.0, dimension="phoneme", candidate=0)
    result = run_gradient_attribution(
        forward,
        [("pronunciation_adapter.up.weight", p)],
        torch.zeros(1),
        {},
        {"phoneme": dict(enabled=True)},
        counts=[1],
        events=[e],
        event_weight=0.2,
        modes=["full_multireward_loca", "phoneme_only", "pause_only"],
        return_frame_maps=True,
    )
    assert result["modes"]["full_multireward_loca"]["affects_param_grad"]
    assert result["modes"]["phoneme_only"]["event_loss"] > 0
    assert not result["modes"]["pause_only"]["affects_param_grad"]
    assert result["frame_maps"]["phoneme_only"]["dL_dv_diff_l2"][0] == pytest.approx([0.0, 0.4, 0.0])


def test_unfocused_rows_do_not_inherit_weights():
    from sft.rl.pronunciation import focused_flow

    rows = [{}, {"_focus": ([dict(start_s=0.0, end_s=1.0)], 2.0, 1), "_waveform": torch.ones(1)}]
    values = dict(frame_error=torch.tensor([[2.0], [3.0]]), valid_mask=torch.ones(2, 1, dtype=torch.bool))
    assert focused_flow(rows, [1, 1], values) == (8, 3)


def test_public_focus_rejects_test_or_mismatched_text(tmp_path):
    import json
    from sft.rl.pronunciation import attach_focus, digest

    recording = tmp_path / "audio.wav"
    recording.write_bytes(b"unit-test")
    labels = tmp_path / "reviewed.jsonl"
    labels.write_text(
        json.dumps(
            dict(
                id="SSB00090138",
                text="example",
                sha256=digest(recording),
                annotation_source="AISHELL-3/train/content.txt",
                split="train",
                spans=[dict(target="zhe5", actual="zhe5")],
            )
        ),
        "utf8",
    )
    dataset = SimpleNamespace(
        rows=[dict(_id="SSB00090138", text="example", audio=recording)], fingerprint="a"
    )
    with pytest.raises(ValueError, match="Unverified"):
        attach_focus(
            dataset, dict(annotations=labels, weight=2, public_source="AISHELL-3/train/content.txt")
        )


def test_ordered_multichar_no_leak_into_prompt():
    from prompt_contract import build_input_ids

    class Tokenizer:
        def encode(self, s, add_special_tokens=False):
            return [6] if s == "银行" else [8, 9]

        def convert_tokens_to_ids(self, x):
            return 10

    layout = {}
    args = (Tokenizer(), "dense", "prompt", "银行")
    kw = dict(prompt_text="银行", prompt_latent_steps=2)
    base = build_input_ids(*args, **kw)
    result = build_input_ids(*args, **kw, target_layout=layout)
    assert base == result
    assert layout["ids"] == [6] and layout["start"] == base[0].index(6) + 1
    assert layout["start"] < base[2]


def test_surface_tones_opt_in():
    from pronunciation_adapter import surface_sequence

    assert surface_sequence("你好", ["ni3", "hao3"]) == ["ni2", "hao3"]
    assert surface_sequence("不对", ["bu4", "dui4"]) == ["bu2", "dui4"]
    assert surface_sequence("一共", ["yi1", "gong4"]) == ["yi2", "gong4"]
    assert surface_sequence("东西", ["dong1", "xi5"]) == ["dong1", "xi5"]


def test_pronunciation_only_preserves_relative_positive_margins():
    from sft.rl.local_rewards.aggregator import MultiLocalRewardBundle

    bundle = MultiLocalRewardBundle({}, [2, 2], diagnostics={"patch_size": 2})
    scores = [
        dict(
            stopped=True,
            reference_normalized="行",
            duration_s=1.0,
            edits=[],
            character_timestamps=[],
            pronunciation_units=[dict(start=0, end=1, a=0.25, b=0.75, margin=q, confidence=1.0)],
        )
        for q in (2.0, 1.0)
    ]
    inputs, traces, _ = apply_group_credit(bundle, scores, [4, 4], 2, {"local_pronunciation": True}, 0.35)
    dense, events = split_credit(inputs, traces, {"phoneme": 1}, 2)
    assert not dense and [e["credit"] for e in events] == [1.0, -1.0]
