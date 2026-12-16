"""Local invariants of the persistent undirected graph."""

import math

import torch

from apnet_pt.ff2.double_helix_trunk import DoubleHelixTrunk, _angles
from apnet_pt.ff2.trunk import real_sph


def test_angular_factorization_excludes_self():
    # A star has just one common endpoint for each distinct bond pair.
    d = torch.tensor(
        [[1.0, 1.0, 2.0], [1.0, 2.0, 0.0], [-1.0, 0.0, 1.0]], dtype=torch.double
    )
    unit = d / d.norm(dim=-1, keepdim=True)
    i = torch.zeros(3, dtype=torch.long)
    j = torch.arange(1, 4)
    w = torch.randn(3, 8, dtype=d.dtype)
    angles = _angles(4, i, j, real_sph(unit)[:, :8], real_sph(-unit)[:, :8], w)
    c = unit @ unit.T
    p1, p2 = c, (3 * c.square() - 1) / 2
    expected = torch.cat(
        [k * p.fill_diagonal_(0) @ w for k, p in [(3, p1), (5, p2)]], 1
    )
    torch.testing.assert_close(angles, expected / (4 * math.pi))


def test_bond_reversal_and_cutoff():
    torch.manual_seed(42)
    trunk = DoubleHelixTrunk(unified=True).double()
    assert 200_000 <= sum(p.numel() for p in trunk.parameters()) <= 1_000_000
    z = torch.tensor([8, 1, 6, 7])
    r = torch.tensor(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 1.0, 0.0], [4.5, 0.0, 0.0]],
        dtype=torch.double,
        requires_grad=True,
    )
    i, j = torch.tensor([[0, 1, 2, 0], [1, 2, 0, 3]])
    out = trunk.forward_undirected(z, r, i, j)
    flip = torch.tensor([True, False, True, False])
    rev = trunk.forward_undirected(
        z, r, torch.where(flip, j, i), torch.where(flip, i, j)
    )
    torch.testing.assert_close(out, rev, atol=1e-13, rtol=1e-13)
    smaller = trunk.forward_undirected(z, r, i[:-1], j[:-1])
    torch.testing.assert_close((*out[:3], out[3][:-1]), smaller)
    assert not out[3][-1].count_nonzero()
    (dr,) = torch.autograd.grad(sum(t.sum() for t in out), r, create_graph=True)
    (ddr,) = torch.autograd.grad(dr[-1].sum(), r)
    assert not dr[-1].count_nonzero() and not ddr.count_nonzero()
