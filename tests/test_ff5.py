"""FF5 uses the Wave I fork on a single Spin-S attention trunk."""

import copy

import pytest
import torch

from apnet_pt.ff1.model import SCALAR_HEADS
from apnet_pt.total_energy import FF4WaveI, FF5FullEnergy, continuous_dimer_batch


def build(seed=42, **kwargs):
    torch.manual_seed(seed)
    return FF5FullEnergy(
        groups=["toy"],
        head_seed=seed + 1,
        kernel_mode="exact",
        trunk_dtype=torch.double,
        physics_dtype=torch.double,
        **kwargs,
    )


def test_ff5_scratch_and_control():
    a, b, c = build(), build(), build(43)
    assert a.te.so3lr_trunk.width == 17
    assert all(layer.out_features == 64 for layer in a.te.so3lr_trunk.attention)
    assert a.te.so3lr_trunk.cutoff == 4.5
    assert a.te.qeq.prior == "topo_bond_flow"
    assert all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters()))
    assert not torch.equal(
        a.te.so3lr_trunk.atom_embed.weight, c.te.so3lr_trunk.atom_embed.weight
    )
    assert not torch.equal(a.te.adapter.h_map.weight, c.te.adapter.h_map.weight)
    control = FF4WaveI(
        groups=["toy"],
        head_seed=43,
        kernel_mode="exact",
        trunk_dtype=torch.double,
        physics_dtype=torch.double,
    )
    for k, p in a.te.named_parameters():
        if not k.startswith("so3lr_trunk."):
            torch.testing.assert_close(p, control.te.get_parameter(k))


@pytest.mark.parametrize("backbone", ["so3krates", "so3krates_tp", "spin2_wide_attn"])
def test_wave_i_screen_trunks(backbone):
    from apnet_pt.ff2.trunk import real_sph
    from apnet_pt.total_energy.ff4 import FF4FullEnergy

    def fresh(name):
        torch.manual_seed(42)
        return FF4FullEnergy.from_scratch(
            name, groups=["a", "b"], head_seed=43, kernel_mode="exact",
            trunk_dtype=torch.double, physics_dtype=torch.double,
        )

    m, control = fresh(backbone), fresh("so3krates")
    trunk = m.so3lr_trunk
    if backbone == "spin2_wide_attn":
        def count(model):
            return sum(p.numel() for p in model.parameters())

        assert count(m) == pytest.approx(count(control), rel=0.002)
    else:
        assert trunk.preset is None
        for name, p in control.so3lr_trunk.named_parameters():
            torch.testing.assert_close(p, trunk.get_parameter(name))
    for name, p in control.named_parameters():
        if not name.startswith("so3lr_trunk."):
            torch.testing.assert_close(p, m.get_parameter(name))

    z = torch.tensor([1, 6, 8, 7])
    mon, q = torch.zeros_like(z), torch.zeros(1, dtype=torch.double)
    r = torch.randn(4, 3, dtype=torch.double, requires_grad=True)
    i, j = torch.triu_indices(4, 4, 1)
    gate = torch.linspace(0.1, 0.9, i.numel(), dtype=r.dtype)
    opts = dict(use_charge_embed=False, compute_q=False)

    def run(pos, g):
        return trunk.forward_undirected(z, pos, i, j, mon, q, edge_gate=g, **opts)

    x, ev, _ = run(r, gate)
    edges = torch.stack((torch.cat((i, j)), torch.cat((j, i))))
    directed = trunk(z, r, edges, mon, q, edge_gate=gate.repeat(2), **opts)
    torch.testing.assert_close((x, ev), directed[:2])
    u = torch.nn.functional.normalize(torch.randn(30, 3, dtype=r.dtype))
    rot = torch.linalg.qr(torch.randn(3, 3, dtype=r.dtype))[0]
    for mat in (rot, -rot):
        y, ey, _ = run(r @ mat + 1, gate)
        torch.testing.assert_close(x, y)
        torch.testing.assert_close(ev @ real_sph(u).T, ey @ real_sph(u @ mat).T)
    force = torch.autograd.grad(x.square().sum() + ev.square().sum(), r, create_graph=True)[0]
    force.square().mean().backward()
    if backbone == "so3krates_tp":
        w = trunk.tp.mix.weight
    elif backbone == "so3krates":
        w = trunk.layers[0].Wq1
    else:
        w = trunk.attention[0].weight
    assert torch.isfinite(w.grad).all() and w.grad.abs().sum() > 0
    far = torch.arange(4, dtype=r.dtype)[:, None] * r.new_tensor([4.5, 0, 0])
    torch.testing.assert_close(run(far, gate), run(far, gate * 0))


def test_wave_i_fork_gradients_adam_and_resume():
    m = build()
    opt = torch.optim.AdamW(m.parameters(), lr=0.003)
    head = m.te.prop_head
    x = torch.randn(7, head[0].in_features, dtype=torch.double)
    assert not m.start_joint_epoch(24, opt)
    m.sapt_head(x).sum().backward()
    assert all(p.grad is None for p in m.sapt_rows.parameters())
    opt.step()
    opt.zero_grad(set_to_none=True)
    assert m.start_joint_epoch(25, opt) and not m.start_joint_epoch(25, opt)
    assert [m.tie_coefficient(k) for k in (24, 25, 30, 35, 49)] == [0, 1, 0.5, 0, 0]
    assert torch.equal(head(x), m.sapt_head(x))
    assert m.tie_loss(25).item() == 0
    idx = [list(SCALAR_HEADS).index(k) for k in ("A", "B", "D", "C", "eta_B", "eta")]
    for k, p in m.sapt_rows.items():
        state = opt.state[getattr(head[-1], k)]
        for key in ("exp_avg", "exp_avg_sq"):
            torch.testing.assert_close(opt.state[p][key], state[key][idx])
        assert opt.state[p]["step"] == state["step"]
        assert opt.state[p]["step"] is not state["step"]
    m.sapt_head(x).sum().backward()
    assert not head[-1].bias.grad[idx].any()
    assert head[-1].bias.grad.count_nonzero() == 2
    assert m.sapt_rows.bias.grad.count_nonzero() == 6
    opt.step()
    opt.zero_grad(set_to_none=True)
    head(x).sum().backward()
    assert all(p.grad is None for p in m.sapt_rows.parameters())
    assert m.tie_loss(26) > 0
    saved = copy.deepcopy(m.state_dict())
    other = build()
    other.load_state_dict(saved)
    assert other.split_active
    torch.testing.assert_close(other.sapt_head(x), m.sapt_head(x))
    with pytest.raises(ValueError, match="schedule"):
        build(after_main_epochs=4).load_state_dict(saved)


def test_wave_i_rejects_missed_or_unoptimized_fork():
    m = build()
    with pytest.raises(ValueError, match="boundary"):
        m.start_joint_epoch(26, torch.optim.AdamW(m.parameters()))
    with pytest.raises(ValueError, match="optimizer"):
        m.start_joint_epoch(25, torch.optim.AdamW(m.te.parameters()))
    assert not m.split_active


def test_ff5_routes_only_sapt_after_fork():
    m = build(after_main_epochs=0)
    z = torch.tensor([8, 1, 1, 8, 1, 1])
    pos = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [0.96, 0.0, 0.0],
            [-0.24, 0.93, 0.0],
            [2.9, 0.1, 0.0],
            [3.86, 0.1, 0.0],
            [2.66, 1.03, 0.0],
        ],
        dtype=torch.double,
    )
    b, mask, _ = continuous_dimer_batch(
        z, pos, torch.tensor([[3, 3]]), torch.zeros(1, 2, dtype=torch.double), r_cut=4.5
    )
    energy = m(b)["energy"]
    _, before = m.forward_sapt(b, mask)
    m.start_joint_epoch(0, torch.optim.AdamW(m.parameters()))
    _, fork = m.forward_sapt(b, mask)
    torch.testing.assert_close(before["pred"], fork["pred"])
    with torch.no_grad():
        m.sapt_rows.bias.add_(0.1)
    _, after = m.forward_sapt(b, mask)
    assert not torch.allclose(after["pred"], before["pred"])
    torch.testing.assert_close(m(b)["energy"], energy)
    after["pred"].sum().backward()
    assert m.sapt_rows.bias.grad.abs().sum() > 0
    assert torch.isfinite(m.te.so3lr_trunk.attention[0].weight.grad).all()
