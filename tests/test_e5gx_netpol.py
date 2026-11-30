import torch
from apnet_pt.e5gx_netpol import H2KCAL, ShellNetPol
from apnet_pt.ff2.batching import dimer_layout


def test_zero_field_and_variational_energy():
    model = ShellNetPol()
    z = torch.tensor([8, 6])
    R = torch.tensor([[0., 0., 0.], [0., 0., 3.]], dtype=torch.float64)
    i, j = torch.tensor([0]), torch.tensor([1])
    batch = dict(z=z, R=R, ai=i, aj=j, atom_dimer=torch.zeros_like(z))
    batch.update(dimer_layout(batch["atom_dimer"], 1))
    response = R[:, :2].clone().zero_().requires_grad_()
    def run(q):
        return model(batch, q, R*0, R.new_zeros(2, 3, 3), response, R*0, R.new_ones(1))
    pol0, _, _, p0, _ = run(R[:, 0]*0)
    assert pol0.item() == 0 and not p0.any()
    pol, ct, disp, p, f = run(R.new_tensor([-.8, .8]))
    torch.testing.assert_close(pol.sum(), -.5*H2KCAL*(p*f).sum())
    assert pol < 0 and ct < 0 and disp < 0
    for energy in (pol, disp):
        grad, = torch.autograd.grad(energy.sum(), response, retain_graph=True)
        assert grad.isfinite().all() and grad[:, 0].abs().sum() > 0
