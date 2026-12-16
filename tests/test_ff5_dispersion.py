"""Atomic nonadditive dispersion: analytic limits and FF5 energy routing."""

import math
from itertools import combinations

import pytest
import torch

from apnet_pt.ff1.trunk import ANG2BOHR
from apnet_pt.ff2.batching import dimer_layout
from apnet_pt.total_energy import FF5FullEnergy, compile_ff4, continuous_dimer_batch
from apnet_pt.total_energy.dispersion import (
    AngularDispersion,
    AtomicATM,
    SiteATM,
    oscillator_energy,
)
from apnet_pt.total_energy.ff4 import EV_PER_KCAL, H2KCAL, _point_pair_mask


def test_masked_point_split_counts_only_real_pairs():
    idx = torch.arange(32_800)
    real = idx < 32_768
    for count in (0, 1, 2, 32_766, 32_767, 32_768):
        far = (idx < count) | ~real
        expected = (idx < count) if count in (2, 32_766, 32_768) else idx < 0
        assert torch.equal(_point_pair_mask(far, real), expected)
        assert not _point_pair_mask(far, idx < 32_767).any()


@pytest.mark.parametrize("screen", ["topo", "none"])
def test_masked_point_force_pullback(screen):
    """Both pair types contribute to the same atoms, including mixed derivatives."""
    torch.manual_seed(54)
    model = FF5FullEnergy(
        head_seed=43, kernel_mode="exact", physics_dtype=torch.double,
        elst_screen=screen, sr_shell=False,
    ).te.double()
    vjp = compile_ff4(model, backend="eager")._get_vjp_blocks()["elst_masked_vjp"]
    z = torch.tensor([6, 7, 8, 1])
    i, j = torch.triu_indices(4, 4, 1)
    point = torch.tensor([True, False, True, False, True, False])
    far, near = point.nonzero().flatten(), (~point).nonzero().flatten()

    def rand(*shape):
        return torch.rand(shape, dtype=torch.double, requires_grad=True)

    r, rh, se = rand(6) + 4, rand(6, 3), rand(6)
    props = (rand(4), rand(4) + 1, rand(4), rand(4, 2, 3), rand(4, 2, 3, 3),
             rand(4, 2) + 1, rand(4, 3), rand(4, 3, 3))
    actual = vjp(r, rh, z, z.double(), i, j, se, *props, point)
    damped = model._block_elst(
        r[near], rh[near], z, z.double(), i[near], j[near],
        se[near] if screen == "topo" else None, *props[:6],
    )
    exact = model._block_elst_point(
        r[far], rh[far], i[far], j[far], props[2], *props[-2:]
    )
    energy = torch.zeros_like(r).scatter(0, near, damped).scatter(0, far, exact)
    inputs = (r, rh, se, *props)
    grads = torch.autograd.grad(
        energy.sum() * (H2KCAL * EV_PER_KCAL), inputs,
        create_graph=True, materialize_grads=True,
    )
    expected = (energy, *grads)
    torch.testing.assert_close(actual, expected)
    weights = [torch.randn_like(t) for t in expected]

    def backward(values):
        loss = sum((a * b).sum() for a, b in zip(values, weights))
        return torch.autograd.grad(loss, inputs, materialize_grads=True)

    torch.testing.assert_close(backward(actual), backward(expected))


@pytest.mark.parametrize("screen", ["topo", "none"])
def test_compiled_screening_pullback(screen):
    """Geometry cotangents remain live for the outer force-loss backward."""
    torch.manual_seed(316)
    model = FF5FullEnergy(
        head_seed=43,
        physics_dtype=torch.double,
        elst_screen=screen,
    ).te.double()
    runner = compile_ff4(model, backend="eager")
    forward = runner.compiled_blocks["geometry"]
    backward = runner._get_vjp_blocks()["geometry"]
    for size in (5, 7):
        i, j = torch.triu_indices(size, size, offset=1)
        xyz = (torch.randn(size, 3, dtype=torch.double) * 3).requires_grad_()
        near = torch.arange(1, len(i), 2)
        probs = (
            torch.randn(len(near), 4, dtype=torch.double).softmax(-1).requires_grad_()
        )

        def reference(x, p):
            from apnet_pt.ff2.kernels import safe_unit
            from apnet_pt.total_energy.ff4 import BOHR2ANG, smooth_switch

            r, unit = safe_unit(x[j] - x[i])
            ang = r * BOHR2ANG
            fsw = smooth_switch(ang[near], model.r_on_topo, model.r_cut_topo)

            def apply(logits, kind):
                return model._apply_screen(
                    near, fsw, p, logits, len(i), r.dtype, kind=kind
                )

            return (
                r,
                unit,
                ang,
                apply(model.screen_elst_logits, "elst")
                if screen == "topo"
                else torch.ones_like(r),
                apply(model.screen_exch_logits, "exch"),
                apply(model.screen_ct_logits, "ct"),
                apply(model.screen_pol_logits, "pol_field"),
            )

        expected, vjp = torch.func.vjp(reference, xyz, probs)
        cot = tuple(torch.randn_like(t, requires_grad=True) for t in expected)
        args = xyz, probs, i, j, near
        actual = forward(*args)
        torch.testing.assert_close(actual, expected)
        ref_grad, grad = vjp(cot), backward(*args, *cot)
        torch.testing.assert_close(grad, ref_grad)
        inputs = (xyz, probs, model.screen_pol_logits, model.screen_ct_logits, *cot)

        def pull(values):
            loss = sum(x.square().sum() for x in values)
            return torch.autograd.grad(loss, inputs, allow_unused=True)
        torch.testing.assert_close(pull(grad), pull(ref_grad))


@pytest.mark.parametrize("site", [False, True])
def test_compiled_atm_block_pullback(site):
    """Check a nonsymmetric loss through the force graph and live radii."""
    torch.manual_seed(137)
    kernel = AtomicATM(beta=1.2)
    model = FF5FullEnergy(
        head_seed=43,
        kernel_mode="exact",
        physics_dtype=torch.double,
        many_body=SiteATM(kernel, learn_beta=True) if site else kernel,
    ).te.double()
    runner = compile_ff4(model, backend="eager")
    forward = runner.compiled_blocks["atm"]
    vjp = runner._get_vjp_blocks()["atm"]
    for sizes in ([3, 1, 2, 5], [6, 4]):
        batch = layout(sizes)
        order = torch.randperm(batch["ai"].numel())
        batch["ai"], batch["aj"] = batch["aj"][order], batch["ai"][order]
        n = sum(sizes)
        batch["z"] = torch.randint(1, 10, (n,))
        args = (
            torch.randn(n, 3, dtype=torch.double) * 5,
            torch.rand(n, dtype=torch.double) * 3 + 1,
            torch.rand(n, dtype=torch.double) + 0.1,
        )
        args = tuple(x.requires_grad_() for x in args)
        indices = tuple(
            batch[k] for k in ("z", "ai", "aj", "atom_dimer", "atom_local", "slots")
        )
        energy = model._many_body_ev(batch, *args)
        expected = (energy, *torch.autograd.grad(energy.sum(), args, create_graph=True))
        torch.testing.assert_close(forward(*args, *indices), energy)
        actual = vjp(*args, *indices)
        torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-13)
        weights = [torch.randn_like(x) for x in expected]

        def backward(outputs):
            loss = sum((x * y).sum() for x, y in zip(outputs, weights))
            inputs = args + ((model.disp_raw, model.many_body.raw_beta) if site else ())
            return torch.autograd.grad(loss, inputs)

        weights[0].zero_()  # Response alone must train the damping.
        if site:
            grad = torch.autograd.grad(
                actual[1].square().mean(), model.many_body.raw_beta, retain_graph=True
            )[0]
            assert torch.isfinite(grad) and grad.abs() > 0
        torch.testing.assert_close(
            backward(actual), backward(expected), rtol=1e-9, atol=1e-13
        )


def test_learned_atm_checkpoint_and_bounds():
    from apnet_pt.total_energy import SparseATM

    fixed = SiteATM()
    model = SiteATM(learn_beta=True).double()
    assert model.reference_beta().item() == fixed.reference_beta() == 1.2
    assert "raw_beta" not in fixed.state_dict()
    with torch.no_grad():
        for raw, expected in ((-100, 0.9), (100, 1.5), (0.5, 1.2 + 0.3 * math.tanh(0.5))):
            model.raw_beta.fill_(raw)
            assert model.reference_beta().item() == pytest.approx(expected)
    sparse = SiteATM(SparseATM(beta=1.2), learn_beta=True).double()
    sparse.load_state_dict(model.state_dict())
    torch.testing.assert_close(model.reference_beta(), sparse.reference_beta())
    with pytest.raises(RuntimeError, match="raw_beta"):
        fixed.load_state_dict(model.state_dict())


def layout(sizes):
    group = torch.repeat_interleave(torch.arange(len(sizes)), torch.tensor(sizes))
    packed = dimer_layout(group, len(sizes))
    return dict(packed, atom_dimer=group, ai=packed["pol_k"], aj=packed["pol_l"])


def triangle(linear=False):
    tip = [12, 0, 0] if linear else [3, math.sqrt(27), 0]
    xyz = torch.tensor([[0, 0, 0], [6, 0, 0], tip], dtype=torch.double)
    alpha = torch.tensor([4, 6, 8], dtype=torch.double)
    eta = torch.tensor([0.3, 0.4, 0.5], dtype=torch.double)
    return xyz, alpha, eta


def test_atm_exact_sign_damping_and_padding():
    xyz, alpha, eta = triangle()
    w = 4 * eta / 3
    c9 = 1.5 * alpha.prod() * w.prod() * w.sum()
    c9 /= math.prod(w[i] + w[j] for i, j in combinations(range(3), 2))

    def damp(r):
        x = 1.5 * r
        return 1 - math.exp(-x) * sum(x**k / math.factorial(k) for k in range(7))

    expected = torch.stack(
        [
            c9 * 1.375 * (damp(6) / 6**3) ** 3,
            c9 * -2 * (damp(6) / 6**3) ** 2 * damp(12) / 12**3,
            c9 * 0,
        ]
    )
    model = AtomicATM(beta=1.5, cutoff=10)
    actual = model(
        torch.cat([xyz, triangle(True)[0], xyz[:2]]),
        alpha.repeat(3)[:8],
        eta.repeat(3)[:8],
        layout([3, 3, 2]),
    )
    torch.testing.assert_close(actual, expected, rtol=1e-11, atol=1e-16)


@pytest.mark.parametrize("kind", [AtomicATM, AngularDispersion])
def test_atomic_invariants_and_gradients(kind):
    model = kind().double()
    if isinstance(model, AngularDispersion):
        with torch.no_grad():
            model.weight.fill_(0.01)
    xyz, alpha, eta = triangle()
    xyz[1, 1] = 0.7
    args = tuple(t.requires_grad_() for t in (xyz, alpha, eta))
    batch = layout([3])

    def fn(*values):
        return model(*values, batch)

    assert torch.autograd.gradcheck(fn, args, atol=1e-10)
    assert torch.autograd.gradgradcheck(fn, args, atol=1e-9)
    ref = fn(*args)
    assert ref.abs().item() > 1e-10
    perm = [1, 2, 0]
    torch.testing.assert_close(
        fn(xyz[perm].roll(1, 1) + 2, alpha[perm], eta[perm]), ref
    )
    for n in [1, 2]:
        val = model(xyz[:n], alpha[:n], eta[:n], layout([n]))
        torch.testing.assert_close(val, torch.zeros_like(val), atol=1e-15, rtol=0)
    far = xyz.detach().clone()
    far[2] += 20 * ANG2BOHR
    assert fn(far, alpha, eta).abs().item() < 1e-15


def test_pair_subtracted_oscillator_limit():
    xyz, a, eta = triangle()

    def shift(t):
        return oscillator_energy(xyz, a, eta, coupling=t)

    def cubic(t):
        return (shift(t) - shift(-t)) / (2 * t**3)

    expected = AtomicATM()(xyz, a, eta, layout([3]))[0]
    torch.testing.assert_close(
        (4 * cubic(0.2) - cubic(0.4)) / 3, expected, rtol=2e-5, atol=1e-12
    )
    torch.testing.assert_close(
        oscillator_energy(xyz[:2], a[:2], eta[:2]),
        eta.new_zeros(()),
        atol=1e-14,
        rtol=0,
    )
    assert torch.autograd.gradcheck(
        oscillator_energy, tuple(x.requires_grad_() for x in (xyz, a, eta)), atol=2e-9
    )
    with pytest.raises(ValueError, match="unstable"):
        oscillator_energy(xyz, a * 1000, eta)


@pytest.mark.parametrize("kind", [AtomicATM, AngularDispersion, SiteATM])
@pytest.mark.parametrize(
    "device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
)
def test_ff5_total_only_and_force_pullback(kind, device):
    torch.manual_seed(42)
    model = FF5FullEnergy(
        head_seed=43,
        kernel_mode="exact",
        physics_dtype=torch.double,
        trunk_dtype=torch.double,
    ).to(device)
    z = torch.tensor([8, 1, 1, 8, 1, 1]).repeat(2)
    r = (
        torch.tensor(
            [
                [0, 0, 0],
                [0.96, 0, 0],
                [-0.24, 0.93, 0],
                [2.9, 0.1, 0],
                [3.86, 0.1, 0],
                [2.66, 1.03, 0],
            ],
            dtype=torch.double,
        )
        .repeat(2, 1)
        .requires_grad_()
    )
    batch, mask, _ = continuous_dimer_batch(
        z, r, torch.full((2, 2), 3), torch.zeros((2, 2))
    )
    batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
    mask = mask.to(device)
    r = batch["R"]
    before = model(batch)
    sap = model.forward_sapt(batch, mask)[1]["pred"]
    model.te.many_body = kind().double().to(device)
    if kind is AngularDispersion:
        with torch.no_grad():
            model.te.many_body.weight.fill_(0.05)
    out = model(batch, exact_2nd_order=True)
    assert out["energy_mbd"].abs().min() > 0
    torch.testing.assert_close(out["energy"] - before["energy"], out["energy_mbd"])
    torch.testing.assert_close(model.forward_sapt(batch, mask)[1]["pred"], sap)
    force = -torch.autograd.grad(out["energy"].sum(), r, create_graph=True)[0]
    runner = compile_ff4(model.te, backend="eager")
    assert runner._can_compile_te_2nd(batch, False)
    actual = runner.forward_te_and_forces(batch)
    torch.testing.assert_close(actual["energy"], out["energy"])
    torch.testing.assert_close(actual["forces"], force)
    if kind is SiteATM:
        raw = model.te.disp_raw
        response = torch.autograd.grad(out["energy_mbd"].sum(), raw, retain_graph=True)[
            0
        ]
        assert response[:2].abs().min() > 0 and response[2] == 0
        torch.testing.assert_close(
            torch.autograd.grad(
                actual["forces"].square().sum(), raw, retain_graph=True
            )[0],
            torch.autograd.grad(force.square().sum(), raw, retain_graph=True)[0],
        )
    bias = model.te.prop_head[-1].bias
    torch.testing.assert_close(
        torch.autograd.grad(actual["forces"].square().sum(), bias)[0],
        torch.autograd.grad(force.square().sum(), bias)[0],
    )


def test_dense_matches_independent_atomic_triples():
    # Multiple triangles sharing edges, including a partially switched edge.
    xyz, alpha, eta = triangle()
    xyz = torch.cat([xyz, torch.tensor([[4, 3, 16], [2, -1, 3]], dtype=xyz.dtype)])
    alpha, eta = alpha.repeat(2)[:5], eta.repeat(2)[:5]
    model = AtomicATM()
    total = model(xyz, alpha, eta, layout([5]))
    expected = sum(
        model(xyz[idx], alpha[idx], eta[idx], layout([3]))
        for idx in map(list, combinations(range(5), 3))
    )
    torch.testing.assert_close(total, expected, rtol=1e-11, atol=1e-16)
    restored = AtomicATM(beta=1.2, cutoff=None)
    restored.load_state_dict(model.state_dict())
    torch.testing.assert_close(restored(xyz, alpha, eta, layout([5])), total)


def test_angular_matches_explicit_neighbor_sum():
    xyz, alpha, eta = triangle()
    xyz[0, 0] += 0.6
    model = AngularDispersion().double()
    actual = model.features(xyz, alpha, eta, layout([3]))[0]
    expected = torch.zeros_like(actual)
    for i, j, k in [(0, 1, 2), (1, 2, 0), (2, 0, 1)]:
        v, u = xyz[j] - xyz[i], xyz[k] - xyz[i]
        cos = v @ u / (v.norm() * u.norm())
        legendre = torch.stack([cos.new_ones(()), cos, (3 * cos**2 - 1) / 2])
        scale = alpha.prod() * eta[i] / 3
        for r in (v.norm(), u.norm()):
            radial = torch.special.gammainc(r.new_tensor(7), model.beta * r) / r**3
            scale = (
                scale
                * radial
                * torch.exp(-0.5 * ((r / ANG2BOHR - model.centers) / 1.5) ** 2)
            )
        expected += scale[:, None] * legendre
    torch.testing.assert_close(actual, expected, atol=1e-16, rtol=1e-11)


def test_bound_interactions_and_molecular_trimer_subtraction():
    """With site responses fixed, two-partner and three-partner terms differ."""
    model = AtomicATM()
    xyz, alpha, eta = triangle()
    xyz = torch.cat((xyz, xyz + torch.tensor([0.0, 0.0, 2.0])))
    alpha, eta = alpha.repeat(2), eta.repeat(2)
    a, b, c = [0, 3], [1, 4], [2, 5]

    def energy(ids):
        return model(xyz[ids], alpha[ids], eta[ids], layout([len(ids)]))[0]

    ab = energy(a + b) - energy(a) - energy(b)
    assert abs(ab.item()) > 1e-10
    abc = (
        energy(a + b + c)
        - energy(a + b)
        - energy(a + c)
        - energy(b + c)
        + energy(a)
        + energy(b)
        + energy(c)
    )
    cross = sum(energy([i, j, k]) for i in a for j in b for k in c)
    assert abs(cross.item()) > 1e-10
    torch.testing.assert_close(abc, cross, rtol=1e-11, atol=1e-16)
