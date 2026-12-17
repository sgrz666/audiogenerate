import pytest
import torch
from mda.adapter import MDA
from mda.quality import choose_take

layout = dict(text="北京。", ids=[1, 2], start=2)


def tokenizer(text, **kwargs):
    return dict(input_ids=[1, 2], offset_mapping=[(0, 2), (2, 3)])


@pytest.mark.parametrize("arm", ["B1", "B2", "C"])
def test_order_and_identity(arm):
    torch.manual_seed(1217)
    m = MDA(12, arm)
    x = torch.randn(5, 12)
    y = m(x, tokenizer, layout, [450, 200])
    assert torch.equal(x, y)
    y.sum().backward()
    assert m.up.weight.grad.abs().sum() > 0
    assert m.table.weight.requires_grad == (arm == "B2")
    with torch.no_grad():
        m.up.weight.normal_()
    left = m(x, tokenizer, layout, [450, 200])
    right = m(x, tokenizer, layout, [200, 450])
    assert not torch.equal(left[2], right[2])
    assert torch.equal(left[[0, 1, 3, 4]], x[[0, 1, 3, 4]])
    assert torch.equal(left, m(x, tokenizer, layout, [451, 201]))


@pytest.mark.parametrize("durations", [[0, 1], [200], [100, 1911], [100, float("nan")]])
def test_invalid(durations):
    with pytest.raises(ValueError):
        MDA(12)(torch.zeros(5, 12), tokenizer, layout, durations)


def test_limit_after_pooling():
    m = MDA(12, max_ratio=0.05)
    with torch.no_grad():
        m.up.weight.normal_()
    x = torch.randn(5, 12)
    y = m(x, tokenizer, layout, [450, 200])
    assert (y - x).norm(dim=-1)[2].item() == pytest.approx(
        0.05 * x[2].norm().item(), rel=1e-5
    )
    assert torch.equal(y[[0, 1, 3, 4]], x[[0, 1, 3, 4]])
    m.max_ratio = 0
    assert torch.equal(x, m(x, tokenizer, layout, [450, 200]))
    m.max_ratio = -1
    with pytest.raises(ValueError):
        m(x, tokenizer, layout, [450, 200])


def test_guard():
    a = dict(asr="北京", cer=0, ms=[200, 200], ref_sim=0.8, hf=0.01, clip=0, peak=0.6)
    b = dict(a, ms=[300, 300])
    assert choose_take(a, b, [300, 300])[0]
    assert not choose_take(a, dict(b, reached_decode_limit=True), [300, 300])[0]
    for change in [
        dict(asr="背景", cer=0.5),
        dict(ms=[]),
        dict(ref_sim=0.7),
        dict(peak=1.1),
        dict(ms=[200, 200]),
        dict(hf=float("nan")),
        dict(asr=""),
    ]:
        assert not choose_take(a, dict(b, **change), [300, 300])[0]
