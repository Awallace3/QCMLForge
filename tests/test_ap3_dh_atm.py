"""Compare the three-fragment readout to independent subset calculations."""

import itertools

import pytest
import torch
from apnet_pt.ff1.model import H2KCAL
from apnet_pt.ff2.ap3_dh import FF3DH
from apnet_pt.ff2.batching import batch_from_dimers, batch_from_trimers, dimer_layout
from apnet_pt.total_energy.dispersion import AtomicATM, SiteATM


def cluster(order="ABC", far=False):
    fragments = {
        "A": ([8, 1, 1], [[0, 0, 0], [0, 1, 0], [0, 0, 1]], 0),
        "B": ([9], [[3.1, 0, 0]], -1),
        "C": ([11], [[1, 100 if far else 3, 0]], 1),
    }
    return {
        key + name: value
        for name, old in zip("ABC", order)
        for key, value in zip(("z", "R", "q"), fragments[old])
    }


def subset_atm(model, batch, atoms, fragments):
    # FF7's full atomic ATM (including triples within and across two monomers).
    idx = torch.isin(batch["monomer"], torch.tensor(fragments))
    z = batch["z"][idx]
    group = torch.zeros_like(z)
    layout = dimer_layout(group, 1)
    layout.update(z=z, atom_dimer=group, ai=layout["pol_k"], aj=layout["pol_l"])
    dg = model.dispersion_globals()
    kernel = SiteATM(AtomicATM(beta=1.2, cutoff=10.0))
    return (
        kernel(
            atoms[0][idx],
            atoms[1]["alpha_iso"][idx],
            atoms[1]["eta"][idx],
            layout,
            r42=model.r42.double(),
            alpha_free=model.alpha_free.double(),
            a1=dg["a1"].double(),
            a2=dg["a2"].double(),
        )[0]
        * H2KCAL
    )


def test_trimer_atm_and_polarization():
    torch.manual_seed(42)
    model = FF3DH(charge_context="global")
    state = set(model.state_dict())
    one = batch_from_trimers([cluster()])
    atoms = model.forward_monomers(one)
    atm = sum(
        (-1 if n == 2 else 1) * subset_atm(model, one, atoms, subset)
        for n in (1, 2, 3)
        for subset in itertools.combinations(range(3), n)
    )
    assert atm > 0
    pol = model._interaction(one, *atoms)[1]["e_pol"][0]
    for pair in ("AB", "AC", "BC"):
        pol = pol - model(batch_from_dimers([cluster(pair)]))[1]["e_pol"][0]
    pred = model.three_body(one)
    torch.testing.assert_close(pred["atm"][0], atm, atol=1e-12, rtol=1e-9)
    torch.testing.assert_close(pred["polarization"][0], pol, atol=2e-5, rtol=1e-5)
    torch.testing.assert_close(pred["total"], pred["atm"] + pred["polarization"])
    model.set_stage("ap3")
    mixed = batch_from_trimers([cluster("CAB"), cluster(far=True), cluster()])
    mixed["R"].requires_grad_()
    other = model.three_body(mixed)
    for k in pred:
        torch.testing.assert_close(
            other[k][[0, 2]], pred[k].expand(2), atol=2e-5, rtol=1e-5
        )
    assert other["atm"][1] == 0
    for key in ("atm", "total"):
        grad = torch.autograd.grad(other[key].sum(), mixed["R"], retain_graph=True)[0]
        assert grad.isfinite().all() and grad.abs().max() > 0
    assert set(model.state_dict()) == state
    with pytest.raises(ValueError, match="trimer"):
        model.three_body(batch_from_dimers([cluster()]))
    with pytest.raises(ValueError, match="trimer"):
        model(one)
    with pytest.raises(ValueError, match="nonempty"):
        batch_from_trimers([dict(cluster(), zA=[])])


def test_sapt_pair_is_local_symmetric_and_frozen_for_ap3():
    opts = dict(charge_context="global", charge_feedback=True, charge_multipoles=True)
    torch.manual_seed(42)
    control = FF3DH(**opts)
    torch.manual_seed(42)
    model = FF3DH(**opts, sapt_pair=True)
    pair = model.sapt_pair
    near = batch_from_dimers([cluster("AB")])
    initial = control(near)[0]
    before = model.three_body(batch_from_trimers([cluster()]))
    energy, extra = model(near)
    torch.testing.assert_close(energy, initial, atol=0, rtol=0)
    energy.sum().backward()
    assert pair.net[-1].weight.grad.abs().sum(1).min() > 0
    torch.optim.Adam(pair.parameters(), lr=0.001).step()
    new, extra = model(near)
    correction = extra["sapt_pair_kcal"]
    assert correction.abs().min() > 0
    torch.testing.assert_close(new - initial, correction.double())
    swapped = batch_from_dimers([cluster("BA"), cluster("AC", far=True)])
    other = model(swapped)[1]["sapt_pair_kcal"]
    torch.testing.assert_close(other[0], correction[0])
    assert not other[1].any()
    model.set_stage("ap3")
    assert not any(p.requires_grad for p in pair.parameters())
    assert all(p.requires_grad for p in model.residual.parameters())
    torch.testing.assert_close(model(near)[0][:, 2], new[:, 2])
    torch.testing.assert_close(model.three_body(batch_from_trimers([cluster()])), before)


@pytest.mark.parametrize("features", ["angular", "classical", "message"])
def test_sapt_pair_features_train_without_changing_monomers(features):
    opts = dict(charge_context="global", charge_feedback=True, charge_multipoles=True,
                sapt_pair=True)
    torch.manual_seed(42)
    base = FF3DH(**opts)
    torch.manual_seed(42)
    model = FF3DH(**opts, pair_features=features)
    shared, weights = base.state_dict(), model.state_dict()
    for name, tensor in shared.items():
        torch.testing.assert_close(weights[name], tensor, atol=0, rtol=0)
    new = [p for name, p in model.named_parameters() if name not in shared]
    assert new
    # Two nonspherical partners so transverse contractions do not vanish.
    ab = dict(cluster("AB"), zB=[8, 1, 1], RB=[[3, .1, .2], [3, 1, 0], [4, 0, 0]], qB=0)
    batch = batch_from_dimers([ab])
    expected, atoms = base(batch)
    torch.testing.assert_close(model(batch)[0], expected, atol=0, rtol=0)
    optimizer = torch.optim.Adam(model.sapt_pair.parameters(), lr=0.001)
    for _ in range(3):
        model.zero_grad()
        model(batch)[0].sum().backward()
        optimizer.step()
    assert all(p.grad is not None and p.grad.isfinite().all() and p.grad.abs().max() > 0
               for p in new)
    extra = model(batch)[1]
    for key in ("q", "mu", "th"):
        torch.testing.assert_close(extra[key], atoms[key])
    ba = {k + a: ab[k + b] for k in ("z", "R", "q") for a, b in ("AB", "BA")}
    rotated = batch_from_dimers([ba, cluster("AC", far=True)])
    rotated["R"] = rotated["R"][:, [2, 0, 1]]
    correction = model(rotated)[1]["sapt_pair_kcal"]
    torch.testing.assert_close(correction[0], extra["sapt_pair_kcal"][0], atol=1e-5, rtol=1e-5)
    assert not correction[1].any()
    model.set_stage("ap3")
    assert not any(p.requires_grad for p in new)


def test_sapt_messages_switch_off_before_aggregation():
    torch.manual_seed(42)
    head = FF3DH(sapt_pair=True, pair_features="message").sapt_pair.double()
    with torch.no_grad():
        head.net[-1].weight.normal_()
    h = torch.randn(3, 128, dtype=torch.double)
    q, mu, th = torch.zeros(3), torch.zeros(3, 3), torch.zeros(3, 3, 3)
    i, j = torch.tensor([0, 0]), torch.tensor([1, 2])

    def first_edge(distance, n=2):
        pos = h.new_tensor([[0, 0, 0], [3, 0, 0], [0, distance, 0]], requires_grad=True)
        value = head(pos, h, q, mu, th, i[:n], j[:n])[0].sum()
        return value, torch.autograd.grad(value, pos)[0][2]

    isolated = first_edge(4.5, 1)
    assert (first_edge(3.5)[0] - isolated[0]).abs() > 1e-6
    torch.testing.assert_close(first_edge(4.5), isolated, atol=1e-12, rtol=0)
    torch.testing.assert_close(first_edge(4.5 - 1e-6), isolated, atol=1e-9, rtol=0)
