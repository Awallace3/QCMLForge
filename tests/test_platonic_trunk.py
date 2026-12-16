"""Finite-group covariance, SH convention and differentiable local attention."""

import pytest
import torch
from apnet_pt.ff2.platonic_trunk import PlatonicTrunk
from apnet_pt.ff2.so3lr_backbone import l1_to_cartesian, l2_to_cartesian
from apnet_pt.ff2.trunk import real_sph
from apnet_pt.total_energy.ff5 import FF5FullEnergy


def test_force_vjp_dynamic_atom_count():
    """A new atom/edge count must not specialize the fullgraph force VJP."""
    from apnet_pt.total_energy import compile_ff4
    from torch._dynamo.testing import CompileCounter
    from torch.fx.experimental import _config as fx_config

    torch.manual_seed(42)
    model = FF5FullEnergy(backbone="platonic_o24").te
    counter = CompileCounter()
    vjp = compile_ff4(model, backend=counter)._get_vjp_blocks()["trunk_undir_vjp"]
    with (
        fx_config.patch(use_duck_shape=False),
        torch._dynamo.config.patch(specialize_float=True),
    ):
        for n in (37, 43, 51):
            z = torch.randint(1, 9, (n,))
            pos = torch.randn(n, 3)
            i, j = torch.randint(n, (2, 3 * n + 1))
            x0 = model.so3lr_trunk.init_node_features(z)
            force = vjp(
                z,
                pos,
                i,
                j,
                z * 0,
                pos.new_zeros(2),
                x0,
                torch.randn(n, 128),
                torch.randn(n, 24),
                torch.zeros(n),
            )
            assert torch.isfinite(force).all()
    assert counter.frame_count == 1


@pytest.mark.parametrize("group", ["t12", "o24", "i60"])
@pytest.mark.parametrize("dtype,tol", [(torch.float32, 1e-5), (torch.float64, 1e-10)])
@torch.no_grad()
def test_group(group, dtype, tol):
    torch.manual_seed(42)
    m = PlatonicTrunk(group).to(dtype)
    g = m.frames
    n = int(group[1:])
    assert g.shape == (n, 3, 3)
    assert len(g.flatten(1).unique(dim=0)) == n
    torch.testing.assert_close(g.det(), g.new_ones(n))
    torch.testing.assert_close(
        g[:, None] @ g[m.relative], g[None].expand(n, -1, -1, -1)
    )
    z = torch.tensor([1, 6, 7, 8])
    r = torch.randn(4, 3, dtype=dtype)
    edges = torch.where(~torch.eye(4, dtype=torch.bool))
    x, e, q = m(z, r, torch.stack(edges))
    assert x.shape == (4, 128) and e.shape == (4, 24) and not q.any()
    assert all(t.norm() > 1e-6 for t in e.split([3, 5, 7, 9], -1))
    # Evaluate all group elements as disconnected graphs.
    ij = torch.stack(edges)[:, None] + 4 * torch.arange(n)[None, :, None]
    y, f, _ = m(z.repeat(n), (r @ g.mT + 0.5).flatten(0, 1), ij.flatten(1))
    f = f.view(n, 4, 24)
    u = torch.nn.functional.normalize(torch.randn(32, 3, dtype=dtype))
    errors = [
        y.view(n, 4, 128) - x,
        l1_to_cartesian(f[..., :3]) - l1_to_cartesian(e[:, :3]) @ g.mT,
        l2_to_cartesian(f[..., 3:8])
        - g[:, None] @ l2_to_cartesian(e[:, 3:8]) @ g.mT[:, None],
        f @ real_sph(u @ g.mT).mT - e @ real_sph(u).T,
    ]
    assert max(d.abs().max().item() for d in errors) < tol


def test_smooth_gate_and_fullgraph():
    torch.manual_seed(42)
    m = FF5FullEnergy(backbone="platonic_o24").te.so3lr_trunk.double()
    assert 300_000 <= sum(p.numel() for p in m.parameters()) <= 1_500_000
    z = torch.tensor([1, 6])
    i, j = torch.tensor([0]), torch.tensor([1])
    empty = m(
        z, torch.zeros(2, 3, dtype=torch.double), torch.empty(2, 0, dtype=torch.long)
    )
    compiled = torch.compile(m.forward_undirected, backend="eager", fullgraph=True)
    for distance, gate in [(1.4, 0.7), (1.4, 0.0), (4.5, 1.0), (5.0, 1.0)]:
        r = torch.tensor(
            [[0, 0, 0], [distance, 0, 0]], dtype=torch.double, requires_grad=True
        )
        out = compiled(z, r, i, j, edge_gate=r.new_tensor([gate]))
        grad = torch.autograd.grad(
            sum(v.square().sum() for v in out), r, create_graph=True
        )[0]
        mixed = torch.autograd.grad(grad.square().sum(), m.blocks[0].frequency)[0]
        if distance < 4.5 and gate:
            assert mixed.norm() > 0
        else:
            torch.testing.assert_close(out, empty)
            assert not grad.any() and not mixed.any()
