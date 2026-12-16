"""Compare the optional CPU triangle kernel to the dense expression."""

import shutil
import sys

import pytest
import torch

from apnet_pt.ff1.trunk import ANG2BOHR
from apnet_pt.ff2.batching import dimer_layout
from apnet_pt.total_energy import AtomicATM, SparseATM

pytestmark = pytest.mark.skipif(
    sys.platform != "linux" or not shutil.which("ninja") or not shutil.which("c++"),
    reason="optional Linux CPU kernel requires Ninja and a C++ compiler",
)


def inputs(dtype=torch.double):
    group = torch.repeat_interleave(torch.arange(4), torch.tensor([1, 2, 5, 38]))
    layout = dimer_layout(group, 4)
    # Interleave pairs from different structures, reversing some orientations.
    gen = torch.Generator().manual_seed(471)
    order = torch.randperm(len(layout["pol_k"]), generator=gen)
    i, j = layout["pol_k"][order], layout["pol_l"][order]
    flip = order % 2 == 0
    batch = dict(
        layout, atom_dimer=group, ai=torch.where(flip, i, j), aj=torch.where(flip, j, i)
    )
    xyz = torch.rand((len(group), 3), generator=gen, dtype=dtype) * (12 * ANG2BOHR)
    xyz[3:8] = (
        torch.tensor(
            [[0, 0, 0], [0.1, 0, 0], [3, 0, 0], [9, 0, 0], [10, 0, 0]], dtype=dtype
        )
        * ANG2BOHR
    )
    alpha, eta = torch.rand((2, len(group)), generator=gen, dtype=dtype)
    return batch, tuple(v.requires_grad_() for v in (xyz, 3 + alpha * 8, 0.2 + eta))


@pytest.mark.parametrize("dtype", [torch.double, torch.float])
def test_sparse_energy_and_weighted_derivatives(dtype):
    batch, args = inputs(dtype)
    dense, sparse = AtomicATM(), SparseATM()
    weights = torch.tensor([2.0, 1.0, -0.7, 0.25], dtype=dtype)

    def run(model):
        energy = model(*args, batch)
        return energy, torch.autograd.grad(energy, args, weights)

    expected = run(dense)
    actual = run(sparse)
    assert actual[0][:2].count_nonzero() == 0
    tol = (2e-10, 1e-14) if dtype == torch.double else (3e-4, 1e-8)
    torch.testing.assert_close(actual, expected, rtol=tol[0], atol=tol[1])
    with torch.no_grad():
        torch.testing.assert_close(sparse(*args, batch), actual[0])
    _, pullback = torch.func.vjp(lambda *ts: sparse(*ts, batch), *args)
    torch.testing.assert_close(pullback(weights), expected[1], rtol=tol[0], atol=tol[1])
    with torch.no_grad():
        torch.testing.assert_close(
            pullback(weights), actual[1], rtol=tol[0], atol=tol[1]
        )


def test_sparse_pruned_list_and_second_derivatives():
    batch, args = inputs()
    i, j = batch["ai"], batch["aj"]
    keep = (args[0][i] - args[0][j]).norm(dim=1) < 7 * ANG2BOHR
    pruned = {**batch, "ai": i[keep], "aj": j[keep]}

    def run(model, layout):
        e = model(*args, layout)
        g = torch.autograd.grad(e.sum(), args, create_graph=True)
        return e, g, torch.autograd.grad(g[0].square().sum(), args)

    torch.testing.assert_close(
        run(SparseATM(beta=1.1, cutoff=7), pruned),
        run(AtomicATM(beta=1.1, cutoff=7), batch),
        rtol=1e-9,
        atol=1e-15,
    )


def test_edge_exponents_forward_pullback_and_response():
    batch, args = inputs()
    _, alpha, _ = args
    i, j = batch["ai"], batch["aj"]
    # The damping response must reach both sites, including reversed edges.
    beta = 1.3 * (alpha[i] * alpha[j] / 36).pow(-1 / 6)
    weights = alpha.new_tensor([0.1, 1.0, -2.0, 0.5])
    sparse = SparseATM()

    def run(model, higher):
        val = model(*args, batch, edge_beta=beta)
        return val, torch.autograd.grad(
            val, (*args, beta), weights, retain_graph=True, create_graph=higher
        )

    expected = run(AtomicATM(), True)
    first = run(sparse, False)
    torch.testing.assert_close(first, expected, rtol=1e-9, atol=1e-14)
    assert first[1][-1].abs().max() > 0
    _, pullback = torch.func.vjp(
        lambda b: sparse(*args, batch, edge_beta=b), beta.detach()
    )
    with torch.no_grad():
        torch.testing.assert_close(pullback(weights)[0], expected[1][-1])
    actual = run(sparse, True)
    for grad, ref in zip(actual[1], expected[1], strict=True):
        torch.testing.assert_close(
            torch.autograd.grad(grad.square().sum(), args, retain_graph=True),
            torch.autograd.grad(ref.square().sum(), args, retain_graph=True),
        )
    with torch.no_grad():
        torch.testing.assert_close(sparse(*args, batch, edge_beta=beta), expected[0])
        torch.testing.assert_close(
            sparse(*args, batch, edge_beta=torch.full_like(beta, 1.5)),
            sparse(*args, batch),
        )
        for model in (sparse, AtomicATM()):
            with pytest.raises(ValueError, match="edge_beta"):
                model(*args, batch, edge_beta=beta[:-1])
    # Independent central difference for the largest exponent derivative.
    idx = first[1][-1].abs().argmax()
    d = torch.zeros_like(beta)
    d[idx] = 1e-5
    with torch.no_grad():
        v = [sparse(*args, batch, edge_beta=beta + sign * d) for sign in (1, -1)]
    torch.testing.assert_close(
        (v[0] - v[1]) @ weights / 2e-5, first[1][-1][idx], rtol=1e-6, atol=1e-10
    )


def test_sparse_rejects_invalid_indices_and_duplicate_edges():
    batch, args = inputs()
    model = SparseATM()
    for index in [-1, len(args[0]), 0]:
        ai = batch["ai"].clone()
        ai[0] = index
        with pytest.raises(RuntimeError, match="pair"):
            model(*args, {**batch, "ai": ai})
    with pytest.raises(RuntimeError, match="duplicate"):
        model(
            *args, {**batch, "ai": batch["ai"].repeat(2), "aj": batch["aj"].repeat(2)}
        )


def test_sparse_switch_crossing_and_isolated_sites():
    xyz = torch.tensor([[0, 0, 0], [4, 0, 0], [10, 0, 0]], dtype=torch.double)
    group = torch.zeros(3, dtype=torch.long)
    layout = dimer_layout(group, 1)
    batch = dict(layout, atom_dimer=group, ai=layout["pol_k"], aj=layout["pol_l"])
    a = torch.full((3,), 8.0, dtype=torch.double)
    model = SparseATM()
    for r in (7.999, 8.0, 8.001, 9.999, 10.0, 10.001):
        xyz[2, 0] = r
        pos = (xyz * ANG2BOHR).requires_grad_()
        e = model(pos, a, a / 20, batch)
        force = -torch.autograd.grad(e.sum(), pos)[0]
        ref = AtomicATM()(pos, a, a / 20, batch)
        torch.testing.assert_close(e, ref, atol=1e-17, rtol=1e-10)
        torch.testing.assert_close(
            force, -torch.autograd.grad(ref.sum(), pos)[0], atol=1e-17, rtol=1e-10
        )
    batch.update(ai=group[:0], aj=group[:0])
    empty = model(pos, a, a / 20, batch)
    assert empty.item() == 0
    assert torch.autograd.grad(empty.sum(), pos)[0].count_nonzero() == 0
