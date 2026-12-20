"""A shared local correction must reach both SAPT and conservative forces."""

import pytest
import torch

from apnet_pt.total_energy import AtomicATM, FF5FullEnergy, SiteATM, continuous_dimer_batch
from apnet_pt.total_energy.ff4 import EV_PER_KCAL, compile_ff4


def model(enabled=True, dh_atm=False, angular=False):
    torch.manual_seed(42)
    return FF5FullEnergy(
        groups=["toy"],
        head_seed=43,
        kernel_mode="exact",
        trunk_dtype=torch.double,
        physics_dtype=torch.double,
        pair_residual=enabled,
        pair_angular=angular,
        backbone="dh_trunk" if dh_atm else "spin2_attn",
        many_body=SiteATM(AtomicATM(beta=1.2, cutoff=10.0)) if dh_atm else None,
    )


def batch():
    coords = torch.tensor(
        [[0, 0, 0], [1, 0, 0], [3.1, 0.2, 0], [4.1, 0, 0]],
        dtype=torch.double,
    )
    b, mask, _ = continuous_dimer_batch(
        torch.tensor([8, 1, 8, 1] * 2),
        torch.cat([coords, coords * 1.6]).requires_grad_(),
        torch.tensor([[2, 2], [2, 2]]),
        torch.zeros(2, 2),
    )
    b["group_idx"] = torch.zeros(2, dtype=torch.long)
    return b, mask


@pytest.mark.parametrize("dh_atm", [False, True])
def test_shared_pairs_and_private_phi(dh_atm):
    m, ref = model(True, dh_atm), model(False, dh_atm)
    b, mask = batch()
    base = ref(b)
    _, original = ref.forward_sapt(b, mask)
    if dh_atm:
        ref.te.many_body = None
        torch.testing.assert_close(ref.forward_sapt(b, mask)[1]["pred"], original["pred"])
        torch.testing.assert_close(base["energy"] - ref(b)["energy"], base["energy_mbd"])
    assert torch.equal(base["energy"], m(b)["energy"])
    assert torch.equal(original["pred"], m.forward_sapt(b, mask)[1]["pred"])
    with torch.no_grad():
        m.te.pair_residual.net[-1].bias.copy_(torch.arange(1, 5))
    te = m(b)
    _, sapt = m.forward_sapt(b, mask)
    idx = b["pair_near_idx"]
    cross = mask[b["ai"][idx]] != mask[b["aj"][idx]]
    delta = te["pair_residual_kcal"]
    assert delta.shape == (idx.numel(), 4)
    assert (delta > 0).all()
    total = delta.new_zeros(2, 4).index_add(0, b["pair_dimer"][idx], delta)
    ab = delta.new_zeros(2, 4).index_add(
        0, b["pair_dimer"][idx], delta * cross[:, None]
    )
    torch.testing.assert_close(
        te["energy"] - base["energy"], total.sum(1) * EV_PER_KCAL
    )
    torch.testing.assert_close(te["energy_phi"], base["energy_phi"])
    torch.testing.assert_close(te["components_kcal"] - base["components_kcal"], total)
    torch.testing.assert_close(sapt["pred"] - original["pred"], ab)
    torch.testing.assert_close(sapt["total"], sapt["pred"].sum(1))
    for i, name in enumerate(("elst", "exch", "ind", "disp")):
        torch.testing.assert_close(sapt[name], sapt["pred"][:, i])
    for name in ("pol", "ct", "q_a"):
        torch.testing.assert_close(sapt[name], original[name])
    m.start_joint_epoch(25, torch.optim.AdamW(m.parameters()))
    with torch.no_grad():
        m.sapt_rows.bias.add_(0.1)
    _, forked = m.forward_sapt(b, mask)
    torch.testing.assert_close(forked["pair_residual_components_kcal"], ab)
    # The polarization solver requires contiguous A-then-B layout.
    perm = torch.tensor([2, 3, 0, 1, 6, 7, 4, 5])
    swapped, new_mask, _ = continuous_dimer_batch(
        b["z"][perm], b["R"][perm], torch.tensor([[2, 2], [2, 2]]), torch.zeros(2, 2)
    )
    _, reversed_sapt = m.forward_sapt(swapped, new_mask)
    torch.testing.assert_close(reversed_sapt["pred"], forked["pred"])
    forked["total"].sum().backward()
    assert m.te.pair_residual.net[-1].weight.grad.abs().sum() > 0


def test_transverse_pair_resolves_relative_twist():
    with pytest.raises(ValueError, match="pair_residual"):
        model(False, angular=True)
    head = model(angular=True).te.pair_residual
    base = model().te.pair_residual
    pos = torch.tensor([[0., 0., 0.], [3., 0., 0.]], dtype=torch.double)
    h, q = torch.randn(2, 128).double(), torch.zeros(2).double()
    mu = torch.tensor([[0., 1., 0.], [0., 1., 0.]], dtype=torch.double)
    th = torch.zeros(2, 3, 3, dtype=torch.double)
    i, j = torch.tensor([0]), torch.tensor([1])
    with torch.no_grad():
        base.net[-1].weight.normal_()
        head.load_state_dict(base.state_dict(), strict=False)
        ref = base(pos, h, q, mu, th, i, j)
        assert torch.equal(head(pos, h, q, mu, th, i, j), ref)
        head.angular.bias[0] = 1
        parallel = head(pos, h, q, mu, th, i, j)
        mu[1] = mu.new_tensor([0., 0., 1.])
        assert torch.equal(base(pos, h, q, mu, th, i, j), ref)
        assert torch.equal(head(pos, h, q, mu, th, i, j), ref)
        assert parallel[0, 0] > ref[0, 0]


def test_angular_inner_switch_leaves_axial_path_and_two_derivatives_intact():
    from apnet_pt.total_energy.pair_residual import PairResidual

    for inner in [(-1, 1), (3, 2), (2, 4), (2, 2)]:
        with pytest.raises(ValueError, match="inner"):
            PairResidual(5, angular=True, inner=inner)
    with pytest.raises(ValueError, match="angular"):
        PairResidual(5, inner=(2, 2.8))
    head = PairResidual(5, angular=True, inner=(2., 2.8)).double()
    with torch.no_grad():
        head.net[-1].bias.fill_(2)
        head.angular.bias[0] = 1
    r = torch.tensor([1., 2., 2.4, 2.8, 3.], dtype=torch.double, requires_grad=True)
    pos = torch.cat([r.new_zeros(1, 3), r[:, None] * r.new_tensor([1, 0, 0])])
    mu = r.new_tensor([0, 1, 0]).expand(6, -1)
    y = head(pos, r.new_zeros(6, 5), r.new_zeros(6), mu, r.new_zeros(6, 3, 3),
             torch.zeros(5, dtype=torch.long), torch.arange(1, 6))
    torch.testing.assert_close(
        y[:, 0], 2 + r.new_tensor([0, 0, 0.5, 1, 1]) * r.new_tensor(1.).tanh()
    )
    torch.testing.assert_close(y[:, 1:], torch.full_like(y[:, 1:], 2))
    dy = torch.autograd.grad(y.sum(), r, create_graph=True)[0]
    ddy = torch.autograd.grad(dy.sum(), r)[0]
    assert dy[2] > 0
    assert dy[[1, 3]].abs().max() < 1e-10
    assert ddy[[1, 3]].abs().max() < 1e-10


@pytest.mark.parametrize("angular", [False, True])
def test_pair_invariants_and_smooth_cutoff(angular):
    head = model(angular=angular).te.pair_residual
    with torch.no_grad():
        head.net[-1].weight.normal_(std=0.1)
        if angular:
            head.angular.weight.normal_(std=0.1)
    r = torch.tensor([3.0, 4.49999, 4.5, 5.0], dtype=torch.double, requires_grad=True)
    pos = torch.cat([r.new_zeros(1, 3), r[:, None] * r.new_tensor([1, 0, 0])])
    h, q, mu, th = (
        torch.randn(5, *s, dtype=r.dtype) for s in ((128,), (), (3,), (3, 3))
    )
    th = (th + th.mT) / 2
    i, j = torch.zeros(4, dtype=torch.long), torch.arange(1, 5)
    y = head(pos, h, q, mu, th, i, j)
    u = -torch.linalg.qr(torch.randn(3, 3, dtype=r.dtype))[0]
    other = head(pos @ u + 1, h, q, mu @ u, u.T @ th @ u, j, i)
    torch.testing.assert_close(y, other)
    assert y[0].abs().sum() > 0
    assert not y[2:].any()
    dy = torch.autograd.grad(y.sum(), r, create_graph=True)[0]
    ddy = torch.autograd.grad(dy.sum(), r)[0]
    assert dy[1:].abs().max() < 1e-7 and ddy[1:].abs().max() < 0.01
    assert head(pos, h, q, mu, th, i[:0], j[:0]).shape == (0, 4)


@pytest.mark.parametrize("dh_atm", [False, True])
def test_pair_force_and_modular_vjp(dh_atm):
    m = model(dh_atm=dh_atm).te
    b, _ = batch()
    with torch.no_grad():
        m.pair_residual.net[-1].weight.normal_(std=0.1)
    e = m(b)["energy"]
    force = -torch.autograd.grad(e.sum(), b["R"], create_graph=True)[0]
    dx = torch.zeros_like(b["R"])
    dx[1, 0] = 1e-5
    with torch.no_grad():
        plus, minus = [m({**b, "R": b["R"] + d})["energy"] for d in (dx, -dx)]
    torch.testing.assert_close(
        force[1, 0], (minus - plus)[0] / 2e-5, atol=1e-5, rtol=1e-5
    )
    compiled = compile_ff4(
        m, backend="aot_eager" if dh_atm else "eager", min_structs=1, min_atoms=1,
        fullgraph=True,
    )
    assert compiled._can_compile_te_2nd(b, False)
    result = compiled.forward_te_and_forces(b)
    torch.testing.assert_close(result["energy"], e)
    torch.testing.assert_close(result["forces"], force)
    if dh_atm:
        for key in ("energy_mbd", "energy_pair_residual"):
            assert result[key].abs().sum() > 0
            torch.testing.assert_close(result[key], m(b)[key])
        trunk_weight = m.so3lr_trunk.layers[0].bond[0].weight
    else:
        trunk_weight = m.so3lr_trunk.attention[0].weight
    params = (m.pair_residual.net[-1].weight, trunk_weight)
    for f in (force, result["forces"]):
        grads = torch.autograd.grad(f.square().mean(), params)
        assert all(torch.isfinite(g).all() and g.abs().sum() > 0 for g in grads)
        if f is force:
            expected = grads
        else:
            torch.testing.assert_close(grads, expected)


def test_reject_truncated_neighbor_list():
    with pytest.raises(ValueError, match="4.5"):
        FF5FullEnergy(pair_residual=True, r_cut_topo=3.5)
