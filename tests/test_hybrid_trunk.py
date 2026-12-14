"""PEANUT-style FF4 backbone checks, without any imported model weights."""

import pytest
import torch

from apnet_pt.ff2.hybrid_trunk import HybridTrunk, hybrid_cutoff
from apnet_pt.ff2.so3lr_backbone import ev_cartesian
from apnet_pt.total_energy import FF4FullEnergy


@pytest.mark.parametrize("radius", [3.0, 4.5])
def test_switch_c2(radius):
    r = torch.tensor(
        [0.8 * radius, radius, radius + 0.01], dtype=torch.double, requires_grad=True
    )
    c = hybrid_cutoff(r, radius, 4.5)
    dc = torch.autograd.grad(c.sum(), r, create_graph=True)[0]
    ddc = torch.autograd.grad(dc.sum(), r)[0]
    torch.testing.assert_close(c, r.new_tensor([1 - 0.8 * radius / 9, 0, 0]))
    torch.testing.assert_close(dc, r.new_tensor([-1 / 9, 0, 0]))
    torch.testing.assert_close(ddc, torch.zeros_like(r))


@pytest.mark.parametrize("depthwise", [False, True])
def test_two_ranges_and_empty_graph(depthwise):
    torch.manual_seed(42)
    trunk = HybridTrunk(depthwise=depthwise).double()
    z = torch.tensor([6, 8])
    i, j = torch.tensor([0]), torch.tensor([1])

    def pair(d):
        r = torch.tensor([[0.0, 0.0, 0.0], [d, 0.0, 0.0]], dtype=torch.double)
        r.requires_grad_()
        x, ev, _ = trunk.forward_undirected(z, r, i, j)
        return x, ev, torch.autograd.grad(x.sum() + ev.sum(), r)[0]

    empty = trunk(z, torch.zeros(2, 3).double(), torch.empty(2, 0).long())
    x, ev, g = pair(3.7)
    assert not ev.any() and g.abs().sum() > 0
    assert not torch.allclose(x, empty[0])
    assert pair(2.8)[1].abs().sum() > 0
    for d in (4.5, 4.6):
        x, ev, g = pair(d)
        torch.testing.assert_close(x, empty[0])
        assert not ev.any() and not g.any()


@pytest.mark.parametrize("depthwise", [False, True])
def test_directed_parity_and_cartesian_covariance(depthwise):
    torch.manual_seed(8)
    m = HybridTrunk(depthwise=depthwise).double()
    z = torch.tensor([1, 6, 7, 8])
    pos = torch.randn(4, 3, dtype=torch.double)
    i, j = torch.triu_indices(4, 4, 1)
    x, ev, _ = m.forward_undirected(z, pos, i, j)
    u, t = ev_cartesian(ev, m.degrees)
    rot = -torch.linalg.qr(torch.randn(3, 3, dtype=torch.double))[0]
    edges = torch.stack((torch.cat((i, j)), torch.cat((j, i))))
    y, ey, _ = m(z, pos @ rot.T + 2, edges)
    v, w = ev_cartesian(ey, m.degrees)
    torch.testing.assert_close(x, y)
    torch.testing.assert_close(rot @ u, v)
    torch.testing.assert_close(rot @ t[..., 0] @ rot.T, w[..., 0])


@pytest.mark.parametrize("depthwise", [False, True])
def test_compiled_dense_and_eager_pruned_gradients(depthwise):
    torch.manual_seed(42)
    m = HybridTrunk(depthwise=depthwise).double()
    z = torch.tensor([1, 6, 8])
    r = torch.tensor(
        [[0.0, 0.0, 0.0], [1.0, 0.2, 0.0], [3.8, 0.0, 0.1]],
        dtype=torch.double,
        requires_grad=True,
    )
    edges = torch.tensor([[0, 1, 0, 2], [1, 0, 2, 0]])

    def derivatives(trunk):
        x, ev, _ = trunk(z, r, edges)
        (grad,) = torch.autograd.grad(x.sum() + ev.sum(), r, create_graph=True)
        return x, ev, grad, torch.autograd.grad(grad.square().sum(), r)[0]

    compiled = torch.compile(m, backend="eager", fullgraph=True)
    torch.testing.assert_close(derivatives(compiled), derivatives(m))


@pytest.mark.parametrize("size", [1, 4, 8])
def test_grouped_matches_dense_blocks(size):
    """Compare grouped paths to dense mixing with block-diagonal filters."""
    torch.manual_seed(27)
    diagonal = HybridTrunk(group_size=size).double()
    dense = HybridTrunk().double()
    assert diagonal.radial[-1].out_features == 4 * 32 * size
    with torch.no_grad():
        for name, parameter in diagonal.named_parameters():
            target = dense.get_parameter(name)
            if name == "radial.4.weight":
                # Dense fan-in is 32/size times larger.
                target.zero_()
                groups = 32 // size
                target.view(4, groups, size, groups, size, 64).diagonal(
                    dim1=1, dim2=3
                ).copy_(
                    parameter.view(4, groups, size, size, 64).movedim(1, -1)
                    * groups**0.5
                )
            else:
                target.copy_(parameter)
    z = torch.tensor([6, 8, 1])
    r = torch.randn(3, 3, dtype=torch.double, requires_grad=True) * 0.5
    edges = torch.triu_indices(3, 3, 1)

    def evaluate(trunk):
        x, ev, _ = trunk.forward_undirected(z, r, *edges)
        (grad,) = torch.autograd.grad(x.square().sum() + ev.sum(), r, create_graph=True)
        return x, ev, grad, torch.autograd.grad(grad.square().sum(), r)[0]

    torch.testing.assert_close(evaluate(diagonal), evaluate(dense))


@pytest.mark.parametrize("size", [0, 3, 64, -2])
def test_invalid_group_size(size):
    with pytest.raises(ValueError, match="group_size"):
        HybridTrunk(group_size=size)


@pytest.mark.parametrize("size", [4, 8])
def test_grouped_compiles(size):
    torch.manual_seed(19)
    m = HybridTrunk(group_size=size).double()
    z = torch.tensor([6, 8, 1])
    r = torch.randn(3, 3, dtype=torch.double)
    edges = torch.triu_indices(3, 3, 1)
    compiled = torch.compile(m, backend="eager", fullgraph=True)
    torch.testing.assert_close(compiled(z, r, edges), m(z, r, edges))
    empty = edges[:, :0]
    assert torch.isfinite(m(z, r, empty)[0]).all()


@pytest.mark.parametrize("backbone", ["hybrid", "hybrid_depthwise", "so3krates"])
def test_scratch_reproducible_and_seed_sensitive(backbone):
    def build(seed):
        torch.manual_seed(seed)
        return FF4FullEnergy.from_scratch(
            backbone, qeq_prior="topo_bond_flow", use_charge_embed=False
        )

    a, b, c = build(17), build(17), build(18)
    assert all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters()))
    assert not torch.equal(
        a.so3lr_trunk.atom_embed.weight, c.so3lr_trunk.atom_embed.weight
    )
    assert not torch.equal(a.adapter.h_map.weight, c.adapter.h_map.weight)
    assert all(p.requires_grad for p in a.so3lr_trunk.parameters())
