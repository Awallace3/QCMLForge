"""Periodic ATM: winding, primitive-cell multiplicity and live forces."""

import pytest
import torch
from apnet_pt.ff1.model import H2KCAL
from apnet_pt.ff1.trunk import ANG2BOHR
from apnet_pt.ff2.batching import dimer_layout
from apnet_pt.total_energy import AtomicATM, BlochATM, OpenMMATM, PeriodicATM, SiteATM


def data(values):
    return torch.tensor(values, dtype=torch.double)


def system():
    x = data([[0, 0, 0], [3.1, 0.1, 0], [1.2, 3.2, 0.4]]) * ANG2BOHR
    box = data([[7, 0, 0], [1.5, 8, 0], [-0.4, 1.2, 9]]) * ANG2BOHR
    return x, box, data([8, 10, 6]), data([0.3, 0.5, 0.4])


def radii():
    return dict(
        z=torch.tensor([6, 7, 8]),
        r42=torch.linspace(1, 3, 9, dtype=torch.double),
        alpha_free=torch.linspace(4, 16, 9, dtype=torch.double),
        a1=data(0.42),
        a2=data(3.5),
    )


def evaluate(model, *args, **kwargs):
    args = tuple(t.detach().requires_grad_() for t in args)
    e = model(*args, **kwargs)
    return e, *torch.autograd.grad(e, args)


@pytest.mark.parametrize("method", ["sparse", "fft"])
def test_boundary_triangle_and_winding(method):
    x, box, a, eta = system()
    box = 5 * box
    model = PeriodicATM(SiteATM(), method=method)
    g = torch.zeros(3, dtype=torch.long)
    batch = dimer_layout(g, 1)
    params = radii()
    batch.update(atom_dimer=g, ai=batch["pol_k"], aj=batch["pol_l"], z=params.pop("z"))
    ref = SiteATM()(x, a, eta, batch, **params)[0]
    wrapped = x + data([[0, 0, 0], [2, -1, 0], [-1, 1, 1]]) @ box
    torch.testing.assert_close(
        model(wrapped, box, a, eta, **radii()), ref, atol=1e-16, rtol=1e-11
    )
    # Every MIC edge is 8 Å, but one circuit winds once around the box.
    ring = data([[0, 0, 0], [8, 0, 0], [16, 0, 0]]) * ANG2BOHR
    cell = torch.eye(3, dtype=x.dtype) * (24 * ANG2BOHR)
    assert abs(model(ring, cell, a, eta, **radii()).item()) < 1e-18


@pytest.mark.parametrize("n", [1, 2, 3])
def test_image_multiplicity_and_derivatives(n):
    x, box, a, eta = system()
    box = box * 0.68
    args = x[:n], box, a[:n], eta[:n]
    params = radii()
    params["z"] = params["z"][:n]
    sparse = PeriodicATM(SiteATM())
    result = evaluate(sparse, *args, **params)
    ref = evaluate(PeriodicATM(SiteATM(), method="fft"), *args, **params)
    assert abs(ref[0].item()) > 1e-10
    torch.testing.assert_close(result, ref, atol=2e-15, rtol=1e-10)
    assert result[1].sum(0).norm() < 1e-15
    # Replication along one lattice vector must double energy, not change it
    # through a different assignment of identical images to basis indices.
    replica = box.clone()
    replica[0] *= 2
    y = torch.cat([x[:n], x[:n] + box[0]])
    params["z"] = params["z"].repeat(2)
    e = sparse(y, replica, a[:n].repeat(2), eta[:n].repeat(2), **params)
    torch.testing.assert_close(e, 2 * ref[0], atol=1e-15, rtol=1e-10)


def test_skin_strain_and_site_response():
    x, box, a, eta = system()
    model = PeriodicATM(SiteATM(), skin=1)
    params = radii()
    params["a1"].requires_grad_()
    params["a2"].requires_grad_()

    def energy(x, strain, a, eta, a1, a2):
        return model(x @ strain, box @ strain, a, eta, **dict(params, a1=a1, a2=a2))

    inputs = (x, torch.eye(3, dtype=x.dtype), a, eta, params["a1"], params["a2"])
    assert torch.autograd.gradcheck(
        energy, tuple(t.requires_grad_() for t in inputs), atol=2e-11, rtol=2e-5
    )
    assert model.neighbors.n_rebuilds == 1
    contracted = (x * 0.78, box * 0.78, a, eta)
    actual = model(*contracted, **params)
    assert model.neighbors.n_rebuilds == 2
    ref = PeriodicATM(SiteATM(), method="fft")(*contracted, **params)
    torch.testing.assert_close(actual, ref, atol=1e-15, rtol=1e-10)


def test_linked_cells_and_empty_edges():
    # Trigger the large-box linked-cell path, including oppositely ordered
    # pairs across seams and multiple threads in the periodic contraction.
    box = data([[36, 0, 0], [-2, 37, 0], [1, 2, 38]]) * ANG2BOHR
    rng = torch.Generator().manual_seed(817)
    x = (torch.rand(64, 3, generator=rng, dtype=box.dtype) - 0.2) @ box
    a = torch.linspace(3, 11, len(x), dtype=box.dtype)
    args = x, box, a, a * 0.06
    model = PeriodicATM(AtomicATM())
    result = evaluate(model, *args)
    ref = evaluate(PeriodicATM(AtomicATM(), method="fft"), *args)
    assert abs(ref[0]) > 1e-10
    torch.testing.assert_close(result, ref, atol=2e-15, rtol=1e-10)
    for value in evaluate(model, x[:1], box, a[:1], a[:1] * 0.06):
        assert torch.count_nonzero(value) == 0


def test_openmm_live_forces_and_box():
    mm = pytest.importorskip("openmm", minversion="8.5")
    x, box, a, eta = system()
    nm = 10 * ANG2BOHR

    def sites(pos, cell):
        d = pos[1] - pos[0]
        d = d - (d @ cell.inverse()).round() @ cell
        return a + 0.02 * d.norm(), eta, radii()

    model = OpenMMATM(PeriodicATM(SiteATM()), sites)
    system_mm = mm.System()
    for _ in range(3):
        system_mm.addParticle(12.0)
    system_mm.setDefaultPeriodicBoxVectors(*(box / nm).numpy())
    system_mm.addForce(model.as_force(force_group=4))
    ctx = mm.Context(
        system_mm,
        mm.VerletIntegrator(0.001),
        mm.Platform.getPlatformByName("Reference"),
    )
    ctx.setPositions((x / nm).numpy())
    for cell in (box, box * 1.15):
        ctx.setPeriodicBoxVectors(*(cell / nm).numpy())
        state = ctx.getState(getEnergy=True, getForces=True, groups={4})
        pos = x.clone().requires_grad_()
        al, et, kw = sites(pos, cell)
        ref = PeriodicATM(SiteATM(), method="fft")(pos, cell, al, et, **kw)
        unit = mm.unit.kilojoule_per_mole
        ref = ref * (4.184 * H2KCAL)
        force = -torch.autograd.grad(ref, pos)[0] * nm
        assert state.getPotentialEnergy().value_in_unit(unit) == pytest.approx(
            ref.item(), abs=1e-11
        )
        actual = state.getForces(asNumpy=True).value_in_unit(unit / mm.unit.nanometer)
        torch.testing.assert_close(
            torch.from_numpy(actual), force, atol=1e-11, rtol=1e-9
        )


@pytest.mark.parametrize("adaptive", [False, True])
def test_bloch_ewald_splitting_and_particle_mesh(adaptive):
    x, box, a, eta = system()
    damping = SiteATM(AtomicATM(1.2, None)) if adaptive else AtomicATM(1.5, None)
    params = radii() if adaptive else {}

    def calc(split, mesh=None, pos=x):
        ref = BlochATM(
            damping, split=split, bz=2, real_shell=3, reciprocal_shell=5, mesh=mesh
        )
        return evaluate(ref, pos, box, a, eta, **params)

    exact = calc(0.19)
    torch.testing.assert_close(exact, calc(0.23), atol=2e-13, rtol=1e-7)
    torch.testing.assert_close(exact, calc(0.19, 32), atol=1e-11, rtol=1e-5)
    shifted = calc(0.19, pos=x + data([[2, -1, 0], [0, 0, 0], [0, 1, 1]]) @ box)
    torch.testing.assert_close(exact[:2], shifted[:2], atol=1e-14, rtol=1e-9)
    assert exact[1].sum(0).norm() < 1e-16
    with pytest.raises(ValueError, match="cutoff"):
        BlochATM(AtomicATM())


def test_long_range_vs_explicit_image_shells():
    args = system()
    ref = BlochATM(
        AtomicATM(1.5, None), split=0.19, bz=8, real_shell=3, reciprocal_shell=4
    )
    with torch.no_grad():
        full = ref(*args)
        short = PeriodicATM(AtomicATM(1.5, 10))(*args)
        long = PeriodicATM(AtomicATM(1.5, 32), method="fft")(*args)
    assert abs(full - long) < 0.05 * abs(full - short)
