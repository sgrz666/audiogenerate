"""Small reversible LoRA branches for the stock IndexTTS 2.5 attention projections."""

import torch
from torch import nn
from torch.nn import functional as F


class Branch(nn.Module):
    def __init__(self, base, rank=8, alpha=16):
        super().__init__()
        self.base = base
        self.enabled = True
        self.scale = alpha / rank
        n, m = base.weight.shape
        if isinstance(base, nn.Linear):
            n, m = m, n
        else:
            assert base.__class__.__name__ == "Conv1D"
        self.a = nn.Parameter(torch.empty(rank, n, device=base.weight.device))
        self.b = nn.Parameter(torch.zeros(m, rank, device=base.weight.device))
        nn.init.kaiming_uniform_(self.a, a=5**0.5)

    def forward(self, x):
        y = self.base(x)
        if not self.enabled:
            return y
        with torch.autocast(x.device.type, enabled=False):
            residual = F.linear(F.linear(x.float(), self.a), self.b) * self.scale
        return y + residual.to(y.dtype)


def attach(model, kind):
    model.requires_grad_(False)
    ends = (
        (".attn.c_attn", ".attn.c_proj")
        if kind == "gpt"
        else (".attention.wqkv", ".attention.wo")
    )
    layers = {}
    for key, mod in list(model.named_modules()):
        if key.endswith(ends):
            parent, name = key.rsplit(".", 1)
            layers[key] = Branch(mod)
            setattr(model.get_submodule(parent), name, layers[key])
    expected = 2 * (
        len(model.gpt.h) if kind == "gpt" else len(model.estimator.transformer.layers)
    )
    assert len(layers) == expected and expected > 0, list(layers)
    return layers


def params(layers):
    return {
        k + "." + letter: getattr(layer, letter)
        for k, layer in layers.items()
        for letter in ("a", "b")
    }


def load(layers, file):
    state = torch.load(file, map_location="cpu", weights_only=True)
    tensors = params(layers)
    assert tensors.keys() == state.keys()
    with torch.no_grad():
        for k, w in tensors.items():
            assert w.shape == state[k].shape and torch.isfinite(state[k]).all()
            w.copy_(state[k])
