"""Parity-paired spin Gaunt kernels and the single-range FF4 trunk."""

import math

import pytest
import torch

from apnet_pt.ff2.spin_trunk import SpinTrunk, spin_gaunt
from apnet_pt.ff2.trunk import real_sph


@pytest.mark.parametrize("degree", [2, 3, 4])
def test_gaunt_scalar_identity_and_spin_one_cross_product(degree):
    g = spin_gaunt(degree)
    n = (degree + 1) ** 2
    torch.testing.assert_close(
        g[0], torch.eye(2 * n - 1, dtype=torch.double) / math.sqrt(4 * math.pi)
    )
    # Input x, edge y -> axial z, in the real [y,z,x] basis.
    assert g[1, n + 1, 3].item() == pytest.approx(math.sqrt(3 / (4 * math.pi)) / 2)
    assert g[3, n + 1, 1].item() == pytest.approx(-g[1, n + 1, 3].item())
    assert not g[1:4, 1:4, 1:4].any()


@pytest.mark.parametrize("degree", [2, 3, 4])
def test_precontracted_vs_direct(degree):
    torch.manual_seed(1)
    m = SpinTrunk(degree).double()
    y = torch.randn(4, m.n, dtype=torch.double, requires_grad=True)
    h = torch.randn(4, m.width, 3, dtype=torch.double, requires_grad=True)

    def derivatives(out):
        grad = torch.autograd.grad(out.square().sum(), (y, h), create_graph=True)
        second = torch.autograd.grad(sum(x.square().sum() for x in grad), (y, h))
        return out, grad, second

    direct = torch.einsum(
        "ekic,koi->eoc", y[:, :, None, None] * h[:, None], spin_gaunt(degree)
    )
    torch.testing.assert_close(derivatives(m.kernel(y) @ h), derivatives(direct))


@pytest.mark.parametrize(
    "degree,attention", [(2, False), (3, False), (3, True), (4, False)]
)
def test_spin_rotation_reflection_and_cutoff(degree, attention):
    torch.manual_seed(91)
    m = SpinTrunk(degree, attention=attention).double()
    z = torch.tensor([1, 6, 8, 7])
    pos = torch.randn(4, 3, dtype=torch.double)
    i, j = torch.triu_indices(4, 4, 1)
    x, ev, _ = m.forward_undirected(z, pos, i, j)
    u = torch.nn.functional.normalize(torch.randn(50, 3, dtype=torch.double))
    q = torch.linalg.qr(torch.randn(3, 3, dtype=torch.double))[0]
    for rot in (q, -q):
        y, ey, _ = m.forward_undirected(z, pos @ rot + 2, i, j)
        torch.testing.assert_close(x, y)
        torch.testing.assert_close(ev @ real_sph(u).T, ey @ real_sph(u @ rot).T)
    pair = torch.tensor([[0, 1], [1, 0]])
    empty = m(z[:2], pos[:2], pair[:, :0])
    for d in (3.8, 4.5, 4.6):
        r = pos.new_tensor([[0, 0, 0], [d, 0, 0]], requires_grad=True)
        x, ev, _ = m(z[:2], r, pair)
        grad = torch.autograd.grad(x.sum() + ev.sum(), r, create_graph=True)[0]
        if d < 4.5:
            assert ev.abs().sum() > 0 and grad.abs().sum() > 0
        else:
            torch.testing.assert_close(x, empty[0])
            assert not ev.any() and not grad.any()
            assert not torch.autograd.grad(grad.sum(), r)[0].any()


def test_attention_gate_and_compile():
    torch.manual_seed(42)
    plain = SpinTrunk(3)
    torch.manual_seed(42)
    att = SpinTrunk(3, attention=True)
    z, r = torch.tensor([1, 6, 7]), torch.randn(3, 3)
    edges = torch.triu_indices(3, 3, 1)
    for name, p in plain.named_parameters():
        torch.testing.assert_close(p, att.get_parameter(name))
    assert not torch.allclose(plain(z, r, edges)[0], att(z, r, edges)[0])
    compiled = torch.compile(att, backend="eager", fullgraph=True)
    torch.testing.assert_close(compiled(z, r, edges), att(z, r, edges))
