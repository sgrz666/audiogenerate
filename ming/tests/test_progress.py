import pytest
import torch
from mda.progress import ARControl, Progress


@torch.no_grad()
def test_zero_and_bounded():
    torch.manual_seed(10)
    net = Progress(12)
    z = torch.randn(1, 1, 12)
    ctl = ARControl(net, 20, 4)
    r, b = ctl(z, 1)
    assert torch.equal(r, z) and b == 0
    with torch.no_grad():
        net.delta.weight.normal_()
        net.stop.bias.fill_(10)
    r, b = ctl(z, 1)
    assert (r - z).norm() / z.norm() == pytest.approx(0.08, abs=1e-6)
    assert b == 2
    assert not torch.equal(r, ctl(z, 18)[0])
    assert torch.equal(ARControl(net, 20, 4, max_ratio=0)(z, 1)[0], z)
    assert torch.equal(ARControl(net, 20, 4, strength=0)(z, 1)[0], z)


@pytest.mark.parametrize("n,c,s", [(4, 1, 1), (25, 0, 1), (20, 4, float("nan"))])
def test_limits(n, c, s):
    with pytest.raises(ValueError):
        ARControl(Progress(), n, c, s)
