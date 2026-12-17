"""Check the node expansion against the unfactorized Cartesian edge product."""

import pytest
import torch
from apnet_pt.ff2.e2former_trunk import E2FormerTrunk
from apnet_pt.ff2.trunk import real_sph


def test_racah_translation_and_double_backward():
    torch.manual_seed(42)
    model = E2FormerTrunk().double()
    r, h, alpha = [
        torch.randn(*shape, dtype=torch.double, requires_grad=True)
        for shape in [(7, 3), (7, 9, 8), (21, 4)]
    ]
    i, j = torch.triu_indices(7, 7, 1)
    d = r[j] - r[i]
    s, v, t = h[j].split((1, 3, 5), 1)
    dot = (d[:, :, None] * v).sum(1, keepdim=True)
    quad = d[:, :, None] * dot - d.square().sum(1)[:, None, None] * v / 3
    cg = model.stf
    dv = torch.einsum("kab,ea,ebc->ekc", cg, d, v)
    dd = torch.einsum("kab,ea,eb->ek", cg, d, d)
    td = torch.einsum("kab,ekc,eb->eac", cg, t, d)
    direct = torch.cat(
        (s + dot, v + d[:, :, None] * s + td + quad, t + dv + dd[:, :, None] * s),
        1,
    )
    direct = torch.zeros_like(h).index_add(
        0, i, direct * alpha.repeat_interleave(2, 1)[:, None]
    )
    actual = model.aggregate(h, i, j, alpha, model.operators(r))

    def derivatives(y):
        inputs = (r, h, alpha)
        first = torch.autograd.grad(y.square().sum(), inputs, create_graph=True)
        second = torch.autograd.grad(sum(x.square().sum() for x in first), inputs)
        return y, first, second

    torch.testing.assert_close(derivatives(actual), derivatives(direct))


@pytest.mark.parametrize("role", [False, True])
def test_o3_gate_and_cutoff(role):
    torch.manual_seed(3)
    model = E2FormerTrunk(role=role).double()
    z = torch.tensor([1, 6, 7, 8])
    i, j = torch.triu_indices(4, 4, 1)
    r = torch.randn(4, 3, dtype=torch.double)
    gate = torch.rand(6, dtype=r.dtype)
    x, ev, q = model.forward_undirected(z, r, i, j, edge_gate=gate)
    assert x.shape == (4, 128) and ev.shape == (4, 24) and not q.any()
    u = torch.nn.functional.normalize(torch.randn(24, 3, dtype=r.dtype))
    rotation = torch.linalg.qr(u[:3])[0]
    for rot in (rotation, -rotation):
        y, ey, _ = model.forward_undirected(z, r @ rot + 8, i, j, edge_gate=gate)
        torch.testing.assert_close(x, y)
        torch.testing.assert_close(ev @ real_sph(u).T, ey @ real_sph(u @ rot).T)
    empty = model.forward_undirected(z, r, i[:0], j[:0])
    torch.testing.assert_close(
        empty, model.forward_undirected(z, r, i, j, edge_gate=0 * gate)
    )
    for d in (4.5, 4.6):
        p = r.new_tensor([[0, 0, 0], [d, 0, 0]], requires_grad=True)
        y, ey, _ = model.forward_undirected(z[:2], p, i[:1], j[:1])
        torch.testing.assert_close(y, empty[0][:2])
        loss = y.sum() + ey.sum()
        for _ in range(3):
            loss = torch.autograd.grad(loss, p, create_graph=True)[0][1, 0]
            assert loss == 0


def test_role_routing_is_local_and_differentiable():
    torch.manual_seed(42)
    model = E2FormerTrunk(role=True).double()
    z = torch.tensor([6, 6, 1, 8])
    r = torch.tensor(
        [[0.0, 0, 0], [6.0, 0, 0], [1.0, 0, 0], [7.0, 0, 0]], dtype=torch.double
    )
    i = torch.tensor([0, 1])
    j = torch.tensor([2, 3])

    def scalar(pos):
        return model.forward_undirected(z, pos, i, j)[0].square().sum()

    forces = torch.compile(torch.func.grad(scalar), backend="eager", fullgraph=True)(r)
    forces.square().sum().backward()
    for p in model.router.parameters():
        assert torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
    features = model.init_node_features(z)
    weights = r.new_ones((2, 32))
    routed = model.router(features, z, i, j, weights)
    assert not torch.allclose(routed[0], routed[1])
    torch.testing.assert_close(
        routed[0], model.router(features, z, i[:1], j[:1], weights[:1])[0]
    )
