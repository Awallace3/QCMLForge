"""Point charges around a dimer in fused AP-Net2 and AP-Net3."""

from pathlib import Path

import numpy as np
import pytest
import qcelemental as qcel
import torch

from apnet_pt import constants
from apnet_pt.AtomModels.ap2_atom_model import AtomModel
from apnet_pt.AtomPairwiseModels.apnet2_fused import APNet2_AM_Model
from apnet_pt.AtomPairwiseModels.apnet3_fused import APNet3_AtomType_Model
from apnet_pt.AtomPairwiseModels.mtp_mtp import (
    induced_dipole_induction_optimized_no_correction,
)
from apnet_pt.external_potential import (
    field_energies,
    parse_external_potential,
    point_charge_energy,
    point_charge_field,
)

DIMER = """
0 1
O  -1.551007  -0.114520   0.000000
H  -1.934259   0.762503   0.000000
H  -0.599677   0.040712   0.000000
--
{b}
units angstrom
"""
WATER = DIMER.format(
    b="0 1\nO 1.350625 0.111469 0\nH 1.680398 -0.373741 -0.758561\n"
    "H 1.680398 -0.373741 0.758561"
)
CHLORIDE = DIMER.format(b="-1 1\nCl 1.7 0.1 0.0")
TIP3P = np.array([-0.834, 0.417, 0.417])
OHH = [8, 1, 1]
# A TIP3P water of B, in bohr, 2.2 angstrom from A.
CONTACT = [
    [-0.834000, -7.543407, -0.177461, 0.000000],
    [0.417000, -8.166588, 0.739453, 1.433473],
    [0.417000, -8.166588, 0.739453, -1.433473],
]
# The damped nuclear and electronic terms of AP-Net3 cancel from thousands of
# kcal/mol, so in float32 the same dimer varies by about 1e-3 with its place in
# the batch and the CPU.
AP3_ATOL = 5e-3


def _molecule(text):
    return qcel.models.Molecule.from_data(text, dtype="psi4")


def _water_at(x, y=0.0, z=0.0):
    """Rows of a TIP3P water with its oxygen at x, y, z angstrom."""
    xyz = np.array([[0, 0, 0], [0.76, 0, 0.59], [-0.76, 0, 0.59]]) + [x, y, z]
    return np.column_stack([TIP3P, xyz / constants.au2ang]).tolist()


@pytest.fixture(scope="module")
def model():
    """Random weights: these tests check bookkeeping, not accuracy."""
    torch.manual_seed(0)
    model = APNet2_AM_Model(atom_model=AtomModel(use_GPU=False).model, use_GPU=False)
    model.model(model.example_input())  # sets the lazy layers' sizes
    return model


@pytest.fixture(scope="module")
def ap3():
    checkpoint = Path(__file__).parent / "test_models" / "ap3d3_1_saptpbe0.pt"
    return APNet3_AtomType_Model(pre_trained_model_path=str(checkpoint), use_GPU=False)


def _multipoles(model, mol, side):
    batch = model._qcel_example_input([mol])
    q, mu, quad, _ = model.atom_model(batch[f"batch_atomic_{side}"])
    R = np.asarray(mol.geometry).reshape(-1, 3)[mol.fragments["AB".index(side)]]
    return (*(x.detach().double().numpy() for x in (q.reshape(-1), mu, quad)), R)


def _energy_in_field(q, mu, quad, R, rows):
    """Independent reference: multipoles times the potential's derivatives."""
    total = 0.0
    for charge, *xyz in rows:
        d = R - np.array(xyz)
        r = np.linalg.norm(d, axis=1)
        gradient = -d / r[:, None] ** 3
        hessian = 3 * d[:, :, None] * d[:, None] / r[:, None, None] ** 5
        hessian -= np.eye(3) / r[:, None, None] ** 3
        total += charge * (
            (q / r).sum() + (mu * gradient).sum() + (quad * hessian).sum() / 3
        )
    return 627.509 * total


def test_point_charge_energy_without_a_pair_model():
    """A model can provide just charges, or also dipoles and quadrupoles."""
    rows = [[0.7, 1.5, 2.0, -1.0], [-0.3, 0.5, -2.0, 1.0]]
    points = parse_external_potential({"B": rows})["B"]
    xyz = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.5]], dtype=torch.float64)
    R = xyz * constants.au2ang
    q = torch.tensor([0.5, -0.25])
    mu = torch.tensor([[0.1, -0.3, 0.2], [-0.1, 0.0, 0.1]])
    quad = torch.arange(18, dtype=torch.float64).reshape(2, 3, 3) / 10
    coulomb = point_charge_energy(R, q, points)
    expected = _energy_in_field(q.numpy(), 0.0, 0.0, xyz.numpy(), rows)
    assert coulomb.item() == pytest.approx(expected, abs=1e-10)
    full = point_charge_energy(
        R, q[:, None], points, mu=mu, quad=quad, quadrupole_scale=1.5
    )
    expected = _energy_in_field(
        q.numpy(), mu.numpy(), 1.5 * quad.numpy(), xyz.numpy(), rows
    )
    assert full.item() == pytest.approx(expected, abs=1e-10)


def test_field_energies_without_a_pair_model():
    """Two-sided fields count each cross interaction once, within each dimer."""
    q = torch.tensor([[1.0], [2.0]])
    R = torch.zeros(2, 3, dtype=torch.float64)
    sites = {"A": (q, None, None, R), "B": (-q, None, None, R)}
    indices = {"A": torch.tensor([1, 0]), "B": torch.tensor([0, 1])}
    points = parse_external_potential({"A": [[1, -1, 0, 0]], "B": [[2, 1, 0, 0]]})
    energy = field_energies(sites, indices, [points, parse_external_potential(None)])
    # A atoms with B points, B atoms with A points, then point-point.
    expected = 627.509 * (2 * 2 - 1 * 1 + 1 * 2 / 2)
    np.testing.assert_allclose(energy.numpy(), [expected, 0.0], atol=1e-10, rtol=0)
    assert sites["A"][0] is q


def test_point_charge_energy_rejects_mismatched_sites():
    points = parse_external_potential({"A": CONTACT})["A"]
    with pytest.raises(ValueError, match="one charge"):
        point_charge_energy(torch.zeros(2, 3), torch.ones(1), points)


@pytest.mark.parametrize("text", [WATER, CHLORIDE])
def test_field_adds_the_energy_of_the_other_monomer_only(model, text):
    mol = _molecule(text)
    side_a, side_b = _water_at(-4.5, 0.3, 0.2), _water_at(5.0, 0.5)
    base = model.predict_qcel_mols([mol])[0]
    changes = [
        model.predict_qcel_mols([mol], external_potentials=[field])[0] - base
        for field in ({"B": side_b}, {"A": side_a}, {"A": side_a, "B": side_b})
    ]
    np.testing.assert_allclose(np.array(changes)[:, 1:], 0, atol=1e-6)
    on_a = _energy_in_field(*_multipoles(model, mol, "A"), side_b)
    on_b = _energy_in_field(*_multipoles(model, mol, "B"), side_a)
    a, b = np.array(side_a), np.array(side_b)
    r = np.linalg.norm(a[:, None, 1:] - b[None, :, 1:], axis=-1)
    between = 627.509 * (np.outer(a[:, 0], b[:, 0]) / r).sum()
    expected = [on_a, on_b, on_a + on_b + between]
    assert abs(on_a) > 1e-3 and abs(between) > 1e-3
    np.testing.assert_allclose([c[0] for c in changes], expected, atol=1e-4)


def test_ap3_field_uses_its_own_multipoles(ap3):
    mol = _molecule(WATER)
    batch = ap3._qcel_example_input([mol])
    with torch.no_grad():
        q, mu, quad = ap3.dimer_prop_model.AtomTypeParam(batch.batch_atomic_A)[:3]
    expected = _energy_in_field(
        q.reshape(-1).numpy(),
        mu.numpy(),
        quad.numpy(),
        mol.geometry[mol.fragments[0]],
        CONTACT,
    )
    bare = ap3.predict_qcel_mols([mol])[0]
    field = ap3.predict_qcel_mols([mol], external_potentials=[{"B": CONTACT}])[0]
    assert abs(expected) > 0.1
    np.testing.assert_allclose(field - bare, [expected, 0, 0, 0], atol=1e-5)


def test_ap3_fields_follow_valid_dimers_across_batches(ap3):
    water = _molecule(WATER)
    invalid = _molecule(DIMER.format(b="0 1\nHe 3 0 0"))
    both = {"A": _water_at(-4.5), "B": _water_at(5)}
    bare = ap3.predict_qcel_mols([water])[0]
    charged = ap3.predict_qcel_mols([water], external_potentials=[both])[0]
    assert abs(charged[0] - bare[0]) > 1e-3
    mols = [invalid, water, water, invalid, invalid, invalid, water]
    baseline = ap3.predict_qcel_mols(mols, batch_size=3)
    actual = ap3.predict_qcel_mols(
        mols,
        batch_size=3,
        external_potentials=[{"B": CONTACT}, None, both, None, None, None, both],
    )
    assert np.isnan(actual[[0, 3, 4, 5]]).all()
    np.testing.assert_array_equal(actual[1], baseline[1])
    # Compare corrections at matching batch sizes. Even the bare AP-Net3
    # electrostatics vary slightly with batch size in single precision.
    for row in (2, 6):
        np.testing.assert_allclose(
            actual[row] - baseline[row], charged - bare, atol=2e-5
        )


def test_ap3_atoms_change_all_components_and_follow_valid_dimers(ap3):
    mol = _molecule(WATER)
    invalid = _molecule(DIMER.format(b="0 1\nHe 3 0 0"))
    both = {"A": _water_at(3, 3), "B": CONTACT}
    numbers = {"A": OHH, "B": OHH}
    actual = ap3.predict_qcel_mols(
        [invalid, mol, mol, mol, mol],
        batch_size=3,
        external_potentials=[None, both, None, both, {"B": CONTACT}],
        external_mode="atoms",
        external_atomic_numbers=[None, numbers, None, numbers, {"B": [0, 0, 0]}],
    )
    bare, field = ap3.predict_qcel_mols(
        [mol, mol], batch_size=2, external_potentials=[None, {"B": CONTACT}]
    )
    single = ap3.predict_qcel_mols(
        [mol], external_potentials=[both], external_mode="atoms",
        external_atomic_numbers=[numbers],
    )[0]
    zeros = ap3.predict_qcel_mols(
        [mol], external_potentials=[{"B": CONTACT}], external_mode="atoms",
        external_atomic_numbers=[{"B": [0, 0, 0]}],
    )[0]
    # Point charges have no short-range terms, but in this mode they polarize.
    np.testing.assert_allclose(zeros[[0, 1, 3]], field[[0, 1, 3]], atol=AP3_ATOL)
    assert abs(zeros[2] - field[2]) > 10 * AP3_ATOL
    assert np.isnan(actual[0]).all()
    assert np.isfinite(actual[1:]).all()
    assert (abs(single - bare) > 1e-4).all()
    np.testing.assert_allclose(actual[1:], [single, bare, single, zeros], atol=AP3_ATOL)


def test_ap3_isolated_external_atom_uses_supplied_charge(ap3):
    # Beyond the short-range and damping regions the electrostatic response
    # to reversing an isolated atom's charge must match the point charge.
    mol = _molecule(WATER)
    potentials = [{"B": [[q, -40.0, 0.0, 0.0]]} for q in (-0.7, 0.7)]
    field = ap3.predict_qcel_mols(
        [mol, mol], batch_size=2, external_potentials=potentials
    )
    atoms = ap3.predict_qcel_mols(
        [mol, mol],
        batch_size=2,
        external_potentials=potentials,
        external_mode="atoms",
        external_atomic_numbers=[{"B": [1]}, {"B": [1]}],
    )
    assert np.isfinite(atoms).all()
    assert abs(field[1, 0] - field[0, 0]) > 20 * AP3_ATOL
    np.testing.assert_allclose(atoms[:, 0], field[:, 0], atol=AP3_ATOL)


@pytest.mark.parametrize("side, x", [("A", -1), ("B", 1)])
def test_ap3_atoms_keep_fixed_charges_and_isolated_qm_multipoles(ap3, side, x):
    # A residual point must see the original QM multipoles of the other monomer
    # plus exactly the supplied charges, even when the external water is close
    # to QM atoms.
    mol = _molecule(WATER)
    other = "AB".replace(side, "")
    water = _water_at(3 * x, 2)
    water[0][0] = -0.64
    probe = [[0.37, 3.5 * x, 8.0, 1.0]]
    # One dimer per batch: both have the same graph, so its rounding cancels.
    atoms, mixed = ap3.predict_qcel_mols(
        [mol, mol],
        batch_size=1,
        external_potentials=[{side: water}, {side: water, other: probe}],
        external_mode="atoms",
        external_atomic_numbers=[{side: OHH}, {side: OHH, other: [0]}],
    )
    batch = ap3._qcel_example_input([mol])
    with torch.no_grad():
        q, mu, quad = ap3.dimer_prop_model.AtomTypeParam(
            batch[f"batch_atomic_{side}"]
        )[:3]
    qm = _energy_in_field(
        q.reshape(-1).numpy(), mu.numpy(), quad.numpy(),
        mol.geometry[mol.fragments["AB".index(side)]], probe,
    )
    distances = np.linalg.norm(np.array(water)[:, 1:] - probe[0][1:], axis=1)
    mm = 627.509 * probe[0][0] * np.sum(np.array(water)[:, 0] / distances)
    change = mixed - atoms
    np.testing.assert_allclose(change[[0, 1, 3]], [qm + mm, 0, 0], atol=2e-5)
    assert abs(change[2]) > 1e-3


@pytest.mark.parametrize("side, x", [("A", -1), ("B", 1)])
def test_ap3_distant_atoms_polarize_alike_as_point_charges(ap3, side, x):
    # Beyond the damping, giving 0 for an atom only removes its polarizability.
    mol = _molecule(WATER)
    ions = [[1.0, 14.0 * x, 3.0, 0.0], [1.0, 13.0 * x, -9.0, 4.0]]
    bare, atoms, points = ap3.predict_qcel_mols(
        [mol] * 3,
        batch_size=1,
        external_potentials=[None, {side: ions}, {side: ions}],
        external_mode="atoms",
        external_atomic_numbers=[None, {side: [1, 1]}, {side: [0, 0]}],
    )
    assert abs(atoms[2] - bare[2]) > 0.05
    np.testing.assert_allclose(points[2], atoms[2], atol=0.1 * abs(atoms[2] - bare[2]))


def test_external_field_induction_energy():
    # Far apart and without multipoles, each atom has the energy -alpha F^2 / 2.
    fields = [
        point_charge_field(
            torch.tensor([[x, 0.0, 0.0]]),
            parse_external_potential({"B": rows})["B"],
        )
        for x, rows in ((0.0, [[0.5, 6.0, 0.0, 0.0]]), (900.0, [[-1.0, 1700.0, 8.0, 0.0]]))
    ]
    torch.testing.assert_close(fields[0], torch.tensor([[-0.5 / 36, 0.0, 0.0]]))
    zero = torch.zeros(1)
    edge, no_edge = torch.zeros(1, dtype=torch.long), torch.zeros(0, dtype=torch.long)
    energy = induced_dipole_induction_optimized_no_correction(
        torch.tensor([8]), torch.zeros(1, 3), zero, torch.zeros(1, 3), None,
        torch.tensor([6]), torch.tensor([[900.0, 0.0, 0.0]]), zero, torch.zeros(1, 3), None,
        edge, edge, no_edge, no_edge, no_edge, no_edge,
        torch.ones(1), torch.ones(1),
        external_field_A=fields[0], external_field_B=fields[1],
    )  # fmt: skip
    alpha = torch.as_tensor(constants.polarizability_table)[[8, 6]]
    squares = torch.stack([(field**2).sum() for field in fields])
    expected = -constants.h2kcalmol * (alpha * squares).sum() / 2
    np.testing.assert_allclose(energy.sum(), expected, rtol=1e-5)


def test_ap3_rejects_unsupported_external_outputs(ap3):
    mol = _molecule(WATER)
    fields = [{"B": CONTACT}]
    for options in ({"return_pairs": True}, {"return_classical_pairs": True}):
        with pytest.raises(ValueError, match="dimer energies"):
            ap3.predict_qcel_mols([mol], external_potentials=fields, **options)
    with pytest.raises(ValueError, match="needs external_atomic_numbers"):
        ap3.predict_qcel_mols([mol], external_potentials=fields, external_mode="atoms")
    with pytest.raises(ValueError, match="one external potential"):
        ap3.predict_qcel_mols([mol, mol], external_potentials=fields)


def test_ap3_fields_require_full_dimer_energies():
    checkpoint = Path(__file__).parent / "test_models" / "ap3d3_1_saptpbe0.pt"
    ap3 = APNet3_AtomType_Model(
        pre_trained_model_path=str(checkpoint),
        use_precomputed_classical=True,
        use_GPU=False,
    )
    with pytest.raises(ValueError, match="use_precomputed_classical=False"):
        ap3.predict_qcel_mols([_molecule(WATER)], external_potentials=[{"B": CONTACT}])


def test_far_atoms_act_like_point_charges(model):
    """Beyond every cutoff only the electrostatics are left, so the modes agree."""
    mol = _molecule(WATER)
    potential = [{"A": _water_at(-30), "B": _water_at(25)}]
    numbers = [{"A": OHH, "B": OHH}]
    field = model.predict_qcel_mols([mol], external_potentials=potential)
    atoms = model.predict_qcel_mols(
        [mol], external_potentials=potential, external_mode="atoms",
        external_atomic_numbers=numbers,
    )
    np.testing.assert_allclose(atoms, field, atol=2e-5)


def test_near_atoms_change_every_component(model):
    mol = _molecule(WATER)
    potential = [{"B": _water_at(-2.0, -3.0)}]
    field = model.predict_qcel_mols([mol], external_potentials=potential)
    atoms = model.predict_qcel_mols(
        [mol], external_potentials=potential, external_mode="atoms",
        external_atomic_numbers=[{"B": OHH}],
    )
    assert (abs(atoms - field) > 1e-4).all()


def test_charges_without_an_element_stay_point_charges(model):
    """With only zeros on one side, that side is evaluated as a field."""
    mol = _molecule(WATER)
    rows = _water_at(25) + [[0.3, 9.0, 1.0, 0.0]]  # the last sits on a cut bond
    field = model.predict_qcel_mols([mol], external_potentials=[{"B": rows}])
    atoms = model.predict_qcel_mols(
        [mol], external_potentials=[{"B": rows}], external_mode="atoms",
        external_atomic_numbers=[{"B": [*OHH, 0]}],
    )
    np.testing.assert_allclose(atoms, field, atol=2e-5)


@pytest.mark.parametrize("mode", ["field", "atoms"])
def test_a_batch_gives_the_same_as_one_by_one(model, mode):
    """The potentials, None included, stay with their dimers."""
    mols = [_molecule(t) for t in (WATER, CHLORIDE, WATER)]
    potentials = [{"B": _water_at(-2, -3)}, None, {"A": _water_at(3, 3), "B": []}]
    numbers = [{"B": OHH}, None, {"A": OHH}]
    run = lambda m, p, z, n: model.predict_qcel_mols(  # noqa: E731
        m, batch_size=n, external_potentials=p, external_mode=mode,
        external_atomic_numbers=z,
    )
    together = run(mols, potentials, numbers, 3)
    single = [run([m], [p], [z], 1)[0] for m, p, z in zip(mols[:1], potentials, numbers)]
    single += [model.predict_qcel_mols(mols[1:2])[0]]
    single += [run(mols[2:], potentials[2:], numbers[2:], 1)[0]]
    np.testing.assert_allclose(together, single, atol=2e-5)


def test_psi4_row_formats_and_errors(model):
    flat = parse_external_potential({"B": [[0.5, 1.0, 2.0, 3.0]]})["B"]
    nested = parse_external_potential({"B": [[0.5, [1.0, 2.0, 3.0]]]})["B"]
    np.testing.assert_array_equal(flat.R, nested.R)
    np.testing.assert_allclose(flat.R[0, 0], constants.au2ang)
    rows = _water_at(5)
    with pytest.raises(ValueError, match="'C' in psi4"):
        parse_external_potential({"C": rows})
    with pytest.raises(ValueError, match="'C' in psi4"):
        parse_external_potential(rows)
    with pytest.raises(ValueError, match="3 charges but 2"):
        parse_external_potential({"B": rows}, {"B": [8, 1]})
    with pytest.raises(ValueError, match="not supported"):
        parse_external_potential({"B": rows}, {"B": [92, 1, 1]})
    mol = _molecule(WATER)
    with pytest.raises(ValueError, match="needs external_atomic_numbers"):
        model.predict_qcel_mols(
            [mol], external_potentials=[{"B": rows}], external_mode="atoms"
        )
    both = [{"A": _water_at(-5), "B": rows}]
    with pytest.raises(ValueError, match="for the charges of B"):
        model.predict_qcel_mols(
            [mol],
            external_potentials=both,
            external_mode="atoms",
            external_atomic_numbers=[{"A": OHH}],
        )
    # Zeros say that the charges are no atoms, so they stay a field.
    atoms = model.predict_qcel_mols(
        [mol], external_potentials=[{"B": rows}], external_mode="atoms",
        external_atomic_numbers=[{"B": [0, 0, 0]}],
    )  # fmt: skip
    field = model.predict_qcel_mols([mol], external_potentials=[{"B": rows}])
    np.testing.assert_allclose(atoms, field, atol=1e-5)
    with pytest.raises(ValueError, match="one external potential"):
        model.predict_qcel_mols([mol, mol], external_potentials=[None])
    with pytest.raises(ValueError, match="dimer energies"):
        model.predict_qcel_mols([mol], external_potentials=[None], return_pairs=True)


@pytest.mark.pretrained_models("ap2_fused_ensemble")
def test_modes_against_psi4():
    """References in kcal/mol, HF or SAPT0 in aug-cc-pVDZ."""
    model = APNet2_AM_Model(use_GPU=False).set_pretrained_model(model_id=1)
    mol = _molecule(WATER)
    base = model.predict_qcel_mols([mol])[0]
    # 4.8 angstrom from A: the charges in the unpolarized HF potential of A.
    behind_b = [
        [-0.834000, 7.938031, 0.210646, 0.000000],
        [0.417000, 8.561211, -0.706268, -1.433473],
        [0.417000, 8.561211, -0.706268, 1.433473],
    ]
    far = model.predict_qcel_mols([mol], external_potentials=[{"B": behind_b}])[0]
    assert far[0] - base[0] == pytest.approx(-0.572, abs=0.05)
    # In contact, psi4 fisapt0 with the charges on B.
    contact = model.predict_qcel_mols([mol], external_potentials=[{"B": CONTACT}])[0]
    assert contact[0] - base[0] == pytest.approx(3.79, abs=1.0)
    atoms = model.predict_qcel_mols(
        [mol], external_potentials=[{"B": CONTACT}], external_mode="atoms",
        external_atomic_numbers=[{"B": OHH}],
    )[0]
    # The same water as a QM part of B.
    np.testing.assert_allclose((atoms - base)[[1, 3]], [11.52, -2.50], rtol=0.15)
