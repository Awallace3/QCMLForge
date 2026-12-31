import pytest
import torch

from apnet_pt.ff2.ap3_dh import FF3DH
from apnet_pt.ff2.batching import batch_from_dimers
from apnet_pt.ff2.double_helix_trunk import DoubleHelixTrunk
from apnet_pt.total_energy.ff4 import FF4FullEnergy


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
