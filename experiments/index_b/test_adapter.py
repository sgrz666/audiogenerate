"""Fast CPU tests for freezing, reversible attachment and checkpoint loading."""

import torch
import pytest
from torch import nn
from adapter import attach, params, load, Branch


class Conv1D(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(5, 13))

    def forward(self, x):
        return x @ self.weight


@pytest.mark.parametrize("base", [nn.Linear(5, 13), Conv1D()])
def test_initial_delta_and_bypass(base):
    x = torch.randn(2, 4, 5)
    before = base(x).detach()
    branch = Branch(base)
    assert torch.equal(branch(x), before)
    branch(x).square().sum().backward()
    assert branch.b.grad.norm() > 0
    with torch.no_grad():
        branch.b.add_(0.01)
    assert not torch.equal(branch(x), before)
    branch.enabled = False
    assert torch.equal(branch(x), before)


@pytest.mark.parametrize("kind", ["gpt", "cfm"])
def test_attach_and_roundtrip(kind, tmp_path):
    model = nn.Module()
    block = nn.Module()
    if kind == "gpt":
        model.gpt = nn.Module()
        model.gpt.h = nn.ModuleList([block])
        block.attn = nn.Module()
        block.attn.c_attn = Conv1D()
        block.attn.c_proj = Conv1D()
    else:
        model.estimator = nn.Module()
        model.estimator.transformer = nn.Module()
        model.estimator.transformer.layers = nn.ModuleList([block])
        block.attention = nn.Module()
        block.attention.wqkv = nn.Linear(5, 13)
        block.attention.wo = nn.Linear(5, 13)
    layers = attach(model, kind)
    assert len(layers) == 2
    assert set(p for p in model.parameters() if p.requires_grad) == set(
        params(layers).values()
    )
    state = {name: torch.randn_like(t) for name, t in params(layers).items()}
    f = tmp_path / "a.pt"
    torch.save(state, f)
    load(layers, f)
    assert all(torch.equal(p, state[k]) for k, p in params(layers).items())
    state.pop(next(iter(state)))
    torch.save(state, f)
    with pytest.raises(AssertionError):
        load(layers, f)
