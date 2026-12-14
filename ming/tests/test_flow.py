import importlib.util
from pathlib import Path
import torch
from fm.CFM import CFM


class Field(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.tensor(0.4))

    def forward(self, x, t, c, **kw):
        return self.w * x + c + t[:, None, None]


def test_official():
    path = Path(__file__).resolve().parents[2]/"upstream/Ming-3.0-tts/fm/CFM.py"
    spec = importlib.util.spec_from_file_location("original", path)
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    field = Field()
    args = (torch.ones(2,1,3), torch.arange(12.).view(2,2,3), None,
            torch.tensor([[1,1],[1,0]]), 2)

    def run(cls, reduction):
        torch.manual_seed(42)
        return cls(field)(*args, reduction=reduction)
    for mode in ("mean", "sum_and_count"):
        torch.testing.assert_close(run(CFM, mode), run(original.CFM, mode), rtol=0, atol=0)
    d = run(CFM, "details")
    replay = CFM(field)(*args, noise=d["noise"], time=d["time"])
    torch.testing.assert_close(replay, d["frame_error"][d["valid_mask"]].mean())
    assert torch.autograd.grad(replay, field.w)[0].abs() > 0
