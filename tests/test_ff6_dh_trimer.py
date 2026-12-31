"""Fixed-site three-body readout on synthetic geometries, without downloads."""

import os
from itertools import combinations, permutations

import pytest
import torch

from apnet_pt.ff6_dh import FF6DH, pack
from apnet_pt.ff6_dh.trimer import fixed_site_3b

# Atomic numbers, Å coordinates and formal charge.
WATER = ([8, 1, 1], [[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]], 0)
AMMONIA = (
    [7, 1, 1, 1],
    [[0, 0, 0], [0.94, 0, 0.38], [-0.47, 0.81, 0.38], [-0.47, -0.81, 0.38]],
    0,
)
HELIUM = ([2], [[0, 0, 0]], 0)
SODIUM, CHLORIDE = ([11], [[0, 0, 0]], 1), ([17], [[0, 0, 0]], -1)


def place(*parts):
    return [
        (z, torch.tensor(xyz, dtype=torch.float64) + torch.tensor(shift), q)
        for (z, xyz, q), shift in parts
    ]


UNEQUAL = place(
    (WATER, [0.0, 0, 0]), (AMMONIA, [3.1, 0.2, 0.3]), (HELIUM, [1.2, 3.0, 0.4])
)
WATERS = place((WATER, [0.0, 0, 0]), (WATER, [2.9, 0.1, 0.2]), (WATER, [1.3, 2.7, 0.4]))
IONS = place(
    (WATER, [0.0, 0, 0]), (SODIUM, [-1.6, -1.6, 0.2]), (CHLORIDE, [3.1, 0.3, 0.1])
)


def cat(fragments):
    z = [n for f in fragments for n in f[0]]
    return z, torch.cat([f[1] for f in fragments])


def evaluate(model, *trimers):
    fragments = [f for t in trimers for f in t]
    counts = [[len(f[0]) for f in t] for t in trimers]
    charges = [[f[2] for f in t] for t in trimers]
    with torch.no_grad():
        out = fixed_site_3b(model, *cat(fragments), counts, charges)
    assert all(v.shape == (len(trimers),) for v in out)
    return torch.stack(list(out), 1)


@pytest.fixture(scope="module")
def model():
    """Random weights, scaled so every three-body term is well above rounding."""
    torch.manual_seed(7)
    model = FF6DH().eval()
    with torch.no_grad():
        for weight in (
            model.te.pair_residual.net[-1].weight,
            model.sapt_rows.weight,
            model.te.prop_head[-1].weight,
        ):
            weight.normal_(std=0.05)
        model.te.vec_readout.weight.normal_(std=10.0)
    return model


@pytest.mark.parametrize("trimer", [UNEQUAL, IONS], ids=["unequal", "ions"])
def test_matches_subset_definition(model, trimer):
    """Rebuild both components from slices of the trimer and dimer readouts."""
    z, xyz = cat(trimer)
    counts, charges = [len(f[0]) for f in trimer], [f[2] for f in trimer]
    label = torch.arange(3).repeat_interleave(torch.tensor(counts))
    te, head = model.te, model._sapt_head

    def readout(z, xyz, label):
        batch = pack(z, xyz, [len(z)], [0])
        _, h, q, at, bohr, terms, _, fields = te._sites(batch, head)
        i, j, near = batch["ai"], batch["aj"], batch["near"]
        disp = terms[:, 3].double()
        disp[near] += te.pair_residual(
            batch["R"], h, q, at["mu"], at["th"], i[near], j[near]
        )[:, 3]
        return i, j, at, bohr, fields, disp[label[i] != label[j]].sum()

    with torch.no_grad():
        i, j, at, bohr, fields, dispersion = readout(z, xyz, label)
        induction = 0.0
        for order in (1, 2, 3):
            for keep in combinations(range(3), order):
                mask = torch.isin(label, torch.tensor(keep))
                charge = sum(charges[k] for k in keep)
                sub = pack(
                    torch.tensor(z)[mask], xyz[mask], [int(mask.sum())], [charge]
                )
                energy = te._polarize(
                    sub,
                    bohr[mask],
                    {k: at[k][mask] for k in ("sqrt_alpha", "beta_pol")},
                    fields[mask[i] & mask[j]],
                    sub["ai"],
                    sub["aj"],
                    False,
                )
                induction = induction + (-1) ** (3 - order) * energy.double()
        for a, b in combinations(range(3), 2):
            pair = pack(
                *cat([trimer[a], trimer[b]]),
                [[counts[a], counts[b]]],
                [[charges[a], charges[b]]],
            )
            dispersion = dispersion - model.direct(pair)[0, 3]
    got = evaluate(model, trimer)[0]
    # Both terms are far larger than the tolerance below.
    assert min(induction.abs(), dispersion.abs()) > 2e-4
    torch.testing.assert_close(got[0], induction[0], atol=2e-5, rtol=0)
    torch.testing.assert_close(got[1], dispersion, atol=2e-5, rtol=0)
    assert got[2] == got[0] + got[1]


@pytest.mark.parametrize("trimer", [UNEQUAL, IONS], ids=["unequal", "ions"])
def test_permutation_batching_and_translation(model, trimer):
    expected = evaluate(model, trimer)
    orders = [[trimer[k] for k in p] for p in permutations(range(3))]
    batched = evaluate(model, *orders, WATERS)
    torch.testing.assert_close(batched[:6], expected.expand(6, 3), atol=3e-5, rtol=0)
    torch.testing.assert_close(batched[6:], evaluate(model, WATERS), atol=3e-5, rtol=0)
    moved = [(z, xyz + torch.tensor([5.0, -3.0, 2.0]), q) for z, xyz, q in trimer]
    torch.testing.assert_close(evaluate(model, moved), expected, atol=3e-5, rtol=0)


def test_excludes_native_atm(model):
    expected = evaluate(model, WATERS)
    z, xyz = cat(WATERS)
    whole = pack(z, xyz, [9], [0])
    kernel = model.te.many_body.kernel
    state = kernel.get_extra_state()
    with torch.no_grad():
        energy = model(whole)
        kernel.set_extra_state((3.0, None))
        changed = model(whole)
    try:
        assert changed != energy
        assert torch.equal(evaluate(model, WATERS), expected)
    finally:
        kernel.set_extra_state(state)


def test_position_gradient_matches_finite_difference(model):
    z, xyz = cat(UNEQUAL)
    pos = xyz.clone().requires_grad_()
    counts, charges = [[3, 4, 1]], [[0, 0, 0]]
    total = fixed_site_3b(model, z, pos, counts, charges).total
    (grad,) = torch.autograd.grad(total.sum(), pos)
    assert grad.isfinite().all()
    torch.testing.assert_close(grad.sum(0), torch.zeros(3).double(), atol=3e-5, rtol=0)
    step = torch.zeros_like(xyz)
    step[7, 1] = 0.01
    with torch.no_grad():
        plus, minus = (
            fixed_site_3b(model, z, xyz + s * step, counts, charges).total
            for s in (1, -1)
        )
    assert ((plus - minus) / 0.02).item() == pytest.approx(
        grad[7, 1].item(), abs=5e-3, rel=0.02
    )


def test_rejects_invalid_fragments(model):
    z, xyz = cat(WATERS)
    with pytest.raises(ValueError, match=r"\(B, 3\)"):
        fixed_site_3b(model, z, xyz, [[3, 6]], [[0, 0]])
    with pytest.raises(ValueError, match=r"\(B, 3\)"):
        fixed_site_3b(model, z, xyz, [[3, 3, 3]], [0])
    with pytest.raises(ValueError, match="match all"):
        fixed_site_3b(model, z, xyz, [[3, 3, 2]], [[0, 0, 0]])
    with pytest.raises(ValueError, match="integers"):
        fixed_site_3b(model, z, xyz, [[3, 3, 3]], [[0.5, -0.5, 0]])
    # The trimer is even-electron, but two of its fragments are radicals.
    with pytest.raises(ValueError, match="singlet"):
        fixed_site_3b(model, z, xyz, [[3, 3, 3]], [[1, -1, 0]])


@pytest.mark.skipif(not os.getenv("FF6_DH_DIR"), reason="local E49 files required")
def test_e49_trimers_and_dissociation():
    model = FF6DH.from_pretrained(os.environ["FF6_DH_DIR"])

    def apart(*shifts):
        return [
            (z, xyz + torch.tensor([0.0, s, 0.0]), q)
            for (z, xyz, q), s in zip(WATERS, shifts, strict=True)
        ]

    out = evaluate(
        model, WATERS, UNEQUAL, apart(0, 0, 1e3), apart(0, 0, 1e4), apart(-1e3, 0, 1e3)
    )
    # Induction and dispersion in kcal/mol, evaluated with float64 internals.
    expected = [[0.31197265, 0.01138663], [0.04927604, -0.10141477]]
    torch.testing.assert_close(
        out[:2, :2], torch.tensor(expected).double(), atol=2e-5, rtol=0
    )
    # Removing C leaves a small constant dispersion residual: global charge
    # equilibration still couples it to the sites of A and B.
    assert out[2:4, 0].abs().max() < 1e-6
    assert out[2:4, 1].tolist() == pytest.approx([-7.79e-5] * 2, abs=2e-6)
    assert out[4].abs().max() < 1e-6
