"""Spin-conditioned, conservative double-helix potentials."""

import pytest
import torch

from apnet_pt.total_energy import FF7, compile_ff4, continuous_dimer_batch


def model(arm):
    torch.manual_seed(43)
    return FF7(
        ["omol"],
        variant=arm[0],
        extension=arm[1:],
        head_seed=44,
        kernel_mode="exact",
        trunk_dtype=torch.double,
        physics_dtype=torch.double,
    )


def batch():
    z = torch.tensor([8, 1, 1, 8, 1, 1]).repeat(2)
    r = torch.tensor(
        [
            [0, 0, 0],
            [0.96, 0, 0],
            [-0.2, 0.93, 0],
            [3, 0.1, 0],
            [3.96, 0.1, 0.1],
            [2.8, 1.03, 0],
        ],
        dtype=torch.double,
    ).repeat(2, 1)
    b, mask, _ = continuous_dimer_batch(
        z, r, torch.tensor([[3, 3], [3, 3]]), torch.zeros(2, 2).double(), r_cut=4.5
    )
    b["num_unpaired_electrons"] = torch.tensor([0, 2])
    b["group_idx"] = torch.zeros(2, dtype=torch.long)
    b["R"].requires_grad_()
    return b, mask


@pytest.mark.parametrize("arm", ["A", "B", "C", "D", "DI", "E", "CF", "CG", "CH", "CI", "CJ"])
def test_spin_force_and_symmetry(arm):
    m = model(arm)
    assert sum(p.numel() for p in m.parameters()) < 1_500_000
    b, _ = batch()
    out = m(b)
    e = out["energy"]
    assert e[0] != e[1]
    if arm != "A":
        torch.testing.assert_close(out["spin"].view(2, 6).sum(1), e.new_tensor([0, 2]))
        torch.testing.assert_close(
            out["latent_charge"].view(2, 6).sum(1), e.new_zeros(2)
        )
    terms = ["energy_physics", "energy_phi", "energy_shift", "energy_pair_residual"]
    if arm.startswith("D"):
        assert out["energy_spin"].abs().sum() > 0
        terms.append("energy_spin")
    torch.testing.assert_close(e, sum(out[k] for k in terms))
    force = -torch.autograd.grad(e.sum(), b["R"], create_graph=True)[0]
    force.square().sum().backward()
    assert all(
        torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None
    )
    mat = -torch.linalg.qr(torch.randn(3, 3, dtype=e.dtype))[0]
    r = b["R"] @ mat + 1
    other = m({**b, "R": r})
    torch.testing.assert_close(e, other["energy"])
    torch.testing.assert_close(
        force @ mat, -torch.autograd.grad(other["energy"].sum(), r)[0]
    )


def test_ff7_route_and_missing_spin():
    b, mask = batch()
    m = model("C")
    assert torch.isfinite(m.forward_sapt(b, mask)[1]["pred"]).all()
    runner = compile_ff4(m.te, backend="eager")
    del b["num_unpaired_electrons"]
    with pytest.raises(ValueError, match="num_unpaired"):
        m(b)
    with pytest.raises(ValueError, match="num_unpaired"):
        runner.forward_te_and_forces(b)
    with pytest.raises(ValueError, match="incompatible"):
        model("B").load_state_dict(m.state_dict())


@pytest.mark.parametrize("arm", ["DI", "EH"])
def test_compiled_ff7_spin_forces_and_gradients(arm):
    m = model(arm).te
    b, mask = batch()
    b["monomer_charge"] = torch.tensor([1.0, -1.0], dtype=torch.double)
    b["charge"] = b["monomer_charge"].clone()
    b["num_unpaired_electrons"] = torch.tensor([1, 3])
    runner = compile_ff4(m, backend="eager")
    assert runner._can_compile_te_2nd(b, False)
    ref = m(b, exact_2nd_order=True)
    ref["forces"] = -torch.autograd.grad(
        ref["energy"].sum(), b["R"], create_graph=True
    )[0]
    out = runner.forward_te_and_forces(b)
    for key in ("energy", "forces", "spin", "latent_charge", "q"):
        torch.testing.assert_close(out[key], ref[key])
    if arm == "DI":
        torch.testing.assert_close(out["energy_spin"], ref["energy_spin"])
    else:
        assert "energy_spin" not in out

    def gradients(result):
        loss = result["energy"].mean() + result["forces"].square().mean()
        return torch.autograd.grad(loss, tuple(m.parameters()), allow_unused=True)

    torch.testing.assert_close(gradients(out), gradients(ref))
    static = runner({**b, "R": b["R"].detach()})
    torch.testing.assert_close(static["energy"], ref["energy"])
    sapt = runner.forward_sapt(b, mask)
    phys = m.forward_physics(b, exact_2nd_order=False)
    expected = m.sapt_readout_q9a(phys, b, mask)
    torch.testing.assert_close(sapt["pred"], expected["pred"])


def test_ff7_separated_units_and_long_cutoff():
    trunk = model("EG").te.so3lr_trunk
    z = torch.tensor([8, 1, 7, 1])
    unit, q, spin = (
        torch.tensor([0, 0, 1, 1]),
        torch.tensor([-1, 1]),
        torch.tensor([1, 2]),
    )
    i, j = torch.tensor([0, 2]), torch.tensor([1, 3])
    ai, aj = torch.triu_indices(4, 4, 1)

    def run(distance):
        r = torch.tensor(
            [[0, 0, 0], [0, 1, 0], [distance, 0, 0], [distance, 1, 0]],
            dtype=torch.double,
            requires_grad=True,
        )
        x, _, state = trunk(z, r, i, j, unit, q, spin, ai, aj)
        for key, expected in (("spin", spin), ("latent_charge", q)):
            torch.testing.assert_close(state[key].view(2, 2).sum(1), expected.double())
        return x, torch.autograd.grad(x.sum(), r)[0]

    torch.testing.assert_close(run(11.0), run(50.0))
    torch.testing.assert_close(run(11.0 - 1e-6), run(50.0))
    assert not torch.allclose(run(8.0)[0], run(50.0)[0])


def test_matched_initialization_and_learnable_extensions():
    b, _ = batch()
    c = model("C")
    for arm, base, path in [
        ("CG", "CF", "long_range.radius"),
        ("CH", "CF", "long_range.bias.weight"),
        ("CJ", "C", "angular.weight"),
    ]:
        m = model(arm)
        for key, p in c.named_parameters():
            torch.testing.assert_close(p, m.get_parameter(key))
        # Put a bond in the differentiable part of the 11 Å envelope.
        r = b["R"].detach().clone()
        r.view(2, 6, 3)[:, 3:, 0] += 7
        ref = model(base).te.so3lr_trunk
        i, j = b["ai"], b["aj"]
        near = (r[i] - r[j]).norm(dim=-1) < 4.5
        args = (
            b["z"],
            r,
            i[near],
            j[near],
            b["monomer"],
            b["monomer_charge"],
            b["num_unpaired_electrons"],
            i,
            j,
        )
        trunk = m.te.so3lr_trunk
        x = trunk(*args)[0]
        torch.testing.assert_close(x, ref(*args)[0])
        x.square().mean().backward()
        assert trunk.get_parameter(path).grad.abs().sum() > 0


def test_coupled_solution_and_signed_spin():
    eq = model("E").te.so3lr_trunk.eq
    x = torch.randn(5, 64, dtype=torch.double)
    unit = torch.zeros(5, dtype=torch.long)
    totals = x.new_tensor([[1, 0]])
    _, q, m = eq(x, unit, totals)
    assert m.min() < 0 < m.max()
    from apnet_pt.ff2.so3lr_trunk import rms_norm

    q0, m0, a, b = eq.prior(rms_norm(x)).unbind(-1)
    a, b = (torch.nn.functional.softplus(t) + 0.05 for t in (a, b))
    c = 0.8 * eq.cross(rms_norm(x))[:, 0].tanh() * (a * b).sqrt()
    w = torch.stack((a, c, c, b), -1).view(-1, 2, 2)
    prior = torch.stack((q0, m0), -1)
    multiplier = torch.linalg.solve(w.sum(0), totals[0] - prior.sum(0))
    torch.testing.assert_close(torch.stack((q, m), -1), prior + w @ multiplier)


@pytest.mark.parametrize("arm", ["D", "DI", "EH"])
def test_ff7_force_finite_difference_and_atom_order(arm):
    m = model(arm)
    b, _ = batch()
    xyz = b["R"]
    out = m(b)
    grad = torch.autograd.grad(out["energy"].sum(), xyz)[0]
    direction = torch.randn_like(xyz)
    step = 1e-5
    with torch.no_grad():
        plus = m({**b, "R": xyz + step * direction})["energy"]
        minus = m({**b, "R": xyz - step * direction})["energy"]
    torch.testing.assert_close(
        (plus - minus).sum() / (2 * step),
        (grad * direction).sum(),
        rtol=1e-5,
        atol=1e-6,
    )
    perm = torch.arange(len(xyz)).reshape(-1, 6).flip(1).flatten()
    r = xyz[perm]
    other = m({**b, "z": b["z"][perm], "R": r})
    torch.testing.assert_close(other["energy"], out["energy"])
    torch.testing.assert_close(other["spin"], out["spin"][perm])
    torch.testing.assert_close(
        torch.autograd.grad(other["energy"].sum(), r)[0], grad[perm]
    )
