"""The F-SAPT pair decomposition is exact, in value and in gradient."""

import pytest
import torch

from apnet_pt.total_energy import (
    FF5FullEnergy,
    continuous_dimer_batch,
    sapt_monomer_layout,
)
from apnet_pt.total_energy.fsapt import sapt_pair_components, sum_fragment_pairs

WATER = torch.tensor(
    [[0.0, 0.0, 0.0], [0.76, 0.0, 0.59], [-0.76, 0.0, 0.59]], dtype=torch.double
)


@pytest.fixture(scope="module")
def decomposition():
    torch.manual_seed(0)
    model = FF5FullEnergy(
        groups=["toy"],
        head_seed=1,
        kernel_mode="exact",
        trunk_dtype=torch.double,
        physics_dtype=torch.double,
    )
    shifts = torch.tensor([[0.2, 3.0, 0.1], [2.9, 0.3, 0.8]], dtype=torch.double)
    xyz = torch.cat([torch.cat([WATER, WATER + shift]) for shift in shifts])
    batch, is_b, _ = continuous_dimer_batch(
        torch.tensor([8, 1, 1] * 4),
        xyz,
        torch.tensor([[3, 3], [3, 3]]),
        torch.zeros(2, 2, dtype=torch.double),
    )
    layout = sapt_monomer_layout(batch, is_b)
    phys, sapt = model.forward_sapt(batch, is_b, mon_layout=layout)
    pairs, energies = sapt_pair_components(
        model.te, phys, batch, is_b, mon_layout=layout
    )
    return model, batch, is_b, sapt["pred"], pairs, energies


def test_pairs_sum_to_readout(decomposition):
    model, batch, _, pred, pairs, energies = decomposition
    total = torch.zeros_like(pred).index_add(0, batch["pair_dimer"][pairs], energies)
    assert pred[:, 2].abs().min() > 1e-6  # polarization is present
    torch.testing.assert_close(total, pred, rtol=1e-9, atol=1e-9)

    weights = torch.arange(1.0, 9.0, dtype=torch.double).reshape(2, 4)
    parameters = [p for p in model.parameters() if p.requires_grad]
    expected, actual = (
        torch.autograd.grad(
            (energy * weights).sum(), parameters, retain_graph=True, allow_unused=True
        )
        for energy in (pred, total)
    )
    for a, b in zip(actual, expected):
        if b is not None:
            torch.testing.assert_close(a, b, rtol=1e-6, atol=1e-8)


def test_fragment_sums_match_explicit_loop(decomposition):
    _, batch, is_b, _, pairs, energies = decomposition
    # Dimer 0: A split in two, B whole. Dimer 1: A whole, B split in two.
    atom_fragment = torch.tensor([0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1])
    n_fragments = torch.tensor([[2, 1], [1, 2]])
    result = sum_fragment_pairs(
        energies, pairs, batch, is_b, atom_fragment, n_fragments
    )
    expected = torch.zeros(4, 4, dtype=torch.double)
    for pair, energy in zip(pairs, energies):
        i, j = int(batch["ai"][pair]), int(batch["aj"][pair])
        a, b = (j, i) if is_b[i] else (i, j)
        dimer = int(batch["pair_dimer"][pair])
        n_b = int(n_fragments[dimer, 1])
        expected[2 * dimer + atom_fragment[a] * n_b + atom_fragment[b]] += energy
    torch.testing.assert_close(result, expected)
