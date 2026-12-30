import torch

from apnet_pt.ff2.ap3_dh import FF3DH
from apnet_pt.ff2.batching import batch_from_dimers
from apnet_pt.ff2.double_helix_trunk import DoubleHelixTrunk
from apnet_pt.total_energy.ff4 import FF4FullEnergy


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
