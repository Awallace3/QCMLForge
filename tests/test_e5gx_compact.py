import pytest
import torch
from apnet_pt.e5gx_compact import CompactHeads, SharedFF3Dispersion


@pytest.mark.parametrize("w,count", [(32, 55171), (64, 202467)])
def test_shared_dispersion(w, count):
    heads, disp = CompactHeads(w).double(), SharedFF3Dispersion()
    assert sum(p.numel() for m in (heads, disp) for p in m.parameters()) + 4 == count
    z = torch.tensor([8, 1, 6])
    R = torch.tensor([[0., 0., 0.], [1., 0., 0.], [3., 2., 2.]], dtype=torch.float64)
    edges = torch.tensor([[0, 1], [1, 0]])
    i, j = torch.tensor([0, 1]), torch.tensor([2, 2])
    def energy(R):
        node, _ = heads(z, R, edges)
        return disp(node["disp"], z, (R[i]-R[j]).norm(dim=-1), i, j)
    e = energy(R)
    torch.testing.assert_close(energy(R[:, [1, 2, 0]] + 3), e)
    assert (e < 0).all()
    for grad in torch.autograd.grad(e.sum(), [heads.embed.weight, heads.node.disp[-1].weight, disp.raw]):
        assert grad.isfinite().all() and grad.abs().sum() > 0
