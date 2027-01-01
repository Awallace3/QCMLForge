import pytest
import torch

from apnet_pt.ff2.ap3_dh import FF3DH
from apnet_pt.ff2.batching import batch_from_dimers
from apnet_pt.ff2.double_helix_trunk import DoubleHelixTrunk
from apnet_pt.total_energy.ff4 import FF4FullEnergy


@pytest.mark.parametrize(
    "feedback,moments", [(True, False), (False, True), (True, True)]
)
def test_charge_refinement_isolated_and_equivariant(feedback, moments):
    d = dict(
        zA=[8, 1, 1],
        RA=[[0, 0, 0], [0, 0, 1], [0, 1, 0]],
        qA=0,
        zB=[7, 1],
        RB=[[3, 0, 0], [3, 0, 1]],
        qB=1,
    )
    b = batch_from_dimers([d])
    torch.manual_seed(42)
    baseline = FF3DH(charge_context="global")
    torch.manual_seed(42)
    model = FF3DH(
        charge_context="global", charge_feedback=feedback, charge_multipoles=moments
    )
    pred, _ = model(b)
    torch.testing.assert_close(pred, baseline(b)[0], atol=0, rtol=0)
    # The last QEq layers start at zero. Train them before testing whether
    # a change to feedback *alone* moves charge on the neutral partner.
    pred[0, 0].backward()
    torch.optim.Adam(model.native.qeq.parameters(), lr=0.001).step()
    model.zero_grad(set_to_none=True)
    pred, first = model(b)
    pred[0, 0].backward()
    shared = set(baseline.state_dict())
    extra = [p for k, p in model.named_parameters() if k not in shared]
    assert extra and all(
        p.grad is not None and p.grad.isfinite().all() and p.grad.abs().max() > 0
        for p in extra
    )
    torch.optim.Adam(extra, lr=0.001).step()
    pred, atoms = model(b)
    if feedback:
        assert not torch.equal(first["q"][:3], atoms["q"][:3])
    if moments:
        for key in ("mu", "th"):
            assert not torch.allclose(first[key], atoms[key])
    sums = torch.zeros_like(b["monomer_charge"]).index_add_(0, b["monomer"], atoms["q"])
    torch.testing.assert_close(sums, b["monomer_charge"])
    moved = batch_from_dimers([{**d, "qB": -1, "RB": [[8, 0, 0], [8, 0, 1]]}])
    other = model(moved)[1]
    for key in ("q", "mu", "th"):
        torch.testing.assert_close(atoms[key][:3], other[key][:3])
    rotated = dict(b, R=b["R"].roll(1, dims=1))
    energy, rot = model(rotated)
    torch.testing.assert_close(energy, pred, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(rot["mu"], atoms["mu"].roll(1, dims=1))
    torch.testing.assert_close(rot["th"], atoms["th"].roll((1, 1), dims=(1, 2)))
    model.set_stage("ap3")
    assert not any(p.requires_grad for p in extra)


@pytest.mark.parametrize("mode", ["global", "element"])
def test_charge_context_before_message_passing(mode):
    torch.manual_seed(42)
    model = FF3DH(charge_context=mode)
    d = dict(
        zA=[8, 1],
        RA=[[0, 0, 0], [0, 0, 1]],
        qA=-1,
        zB=[7, 1],
        RB=[[3, 0, 0], [3, 0, 1]],
        qB=1,
    )
    b = batch_from_dimers([d])
    z, mon, charge = b["z"].long(), b["monomer"], b["monomer_charge"]
    context = model.native.context
    delta = context(z, mon, charge)
    assert delta.shape == (4, 64)
    if mode == "global":
        torch.testing.assert_close(delta[0], delta[1])
    else:
        weights = context.allocation(z, mon, charge)
        torch.testing.assert_close(weights.view(2, 2).sum(1), charge)
        assert weights[0] != weights[1] and weights[0] < 0 < weights[2]
    # Synthetic separated partners share a single neutral charge input.
    assert not context(z, torch.zeros_like(mon), charge.sum().reshape(1)).any()
    x = model.native(z, b["R"].float(), b["edges"], mon, charge)[0]
    changed = model.native(z, b["R"].float(), b["edges"], mon, charge.clamp_max(0))[0]
    torch.testing.assert_close(x[:2], changed[:2])
    assert not torch.allclose(x[2:], changed[2:])
    pred, extras = model(b)
    torch.testing.assert_close(extras["q"].view(2, 2).sum(1), charge)
    pred.sum().backward()
    for param in context.parameters():
        assert torch.isfinite(param.grad).all() and param.grad.norm() > 0
    model.set_stage("ap3")
    assert not any(p.requires_grad for p in context.parameters())


def test_scratch_dh_supervision_and_stage_gradients():
    torch.manual_seed(42)
    model = FF3DH()
    b = batch_from_dimers(
        [
            dict(
                zA=[8, 1],
                RA=[[0, 0, 0], [0, 0, 1]],
                qA=-1,
                zB=[7, 1],
                RB=[[3, 0, 0], [3, 0, 1]],
                qB=1,
            )
        ]
    )
    i, j = b["edges"]
    keep = i < j
    pair = dict(
        b,
        monomer=torch.zeros_like(b["monomer"]),
        monomer_charge=b["monomer_charge"].sum().reshape(1),
    )
    at, logits = model.atomic_properties(pair, i[keep], j[keep])
    torch.testing.assert_close(at["q"].sum(), pair["monomer_charge"][0])
    assert logits.shape == (int(keep.sum()), 4)
    (at["q"][:2].sum() + at["mu"].square().sum() + logits.square().sum()).backward()
    weight = model.native.helix.layers[0].qkv.weight
    assert weight.grad[:128].norm() > 0
    assert any(
        p.grad is not None and p.grad.norm() > 0 for p in model.native.qeq.parameters()
    )
    model.zero_grad(set_to_none=True)
    model(b)[0].sum().backward()
    assert weight.grad[:128].norm() > 0
    model.set_stage("ap3")
    assert all(
        p.requires_grad == k.startswith("residual.")
        for k, p in model.named_parameters()
    )


def test_native_dh_isolation_and_frozen_base():
    torch.manual_seed(42)
    parent = FF4FullEnergy(
        DoubleHelixTrunk(),
        qeq_prior="topo_bond_flow",
        qeq_signed_eta=True,
        use_charge_embed=False,
    )
    model = FF3DH(parent.state_dict())
    d = dict(
        zA=[8, 1],
        RA=[[0, 0, 0], [0, 0, 1]],
        qA=-1,
        zB=[7, 1],
        RB=[[3, 0, 0], [3, 0, 1]],
        qB=1,
    )
    b = batch_from_dimers([d])
    far = batch_from_dimers([{**d, "RB": [[10, 0, 0], [10, 0, 1]]}])
    pred, extras = model(b)
    q = extras["q"]
    torch.testing.assert_close(q.view(2, 2).sum(1), b["monomer_charge"])
    torch.testing.assert_close(q, model(far)[1]["q"])
    pred.sum().backward()
    assert all(p.grad is None for p in model.native.parameters())
    assert model.edge_head[-1].weight.grad.norm() > 0
    model.zero_grad(set_to_none=True)
    model.set_stage("ap3")
    total, _ = model(b)
    torch.testing.assert_close(total[:, 2], pred[:, 2])
    total.sum().backward()
    assert model.residual.readout[-1].weight.grad.norm() > 0
    assert all(
        p.grad is None
        for k, p in model.named_parameters()
        if not k.startswith("residual.")
    )
    distant, _ = model(far)
    model.set_stage("physics")
    torch.testing.assert_close(distant, model(far)[0])
