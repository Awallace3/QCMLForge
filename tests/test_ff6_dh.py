"""FF6-DH tests use synthetic geometries and never download by default."""

import copy
import io
import os

import pytest
import torch

from apnet_pt.ff6_dh import FF6DH, GROUPS, pack


def water_pair():
    return pack(
        [8, 1, 1, 8, 1, 1],
        [
            [0, 0, 0],
            [0.96, 0, 0],
            [-0.24, 0.93, 0],
            [2.9, 0.1, 0.2],
            [3.1, 1, 0.4],
            [3.6, -0.4, 0.1],
        ],
        [[3, 3]],
        [[0, 0]],
    )


def water_pairs(*shifts, swap=False):
    """Water dimers with B moved along x by each shift in Å, optionally as B, A."""
    xyz = water_pair()["R"]
    order = [3, 4, 5, 0, 1, 2] if swap else list(range(6))
    frames = []
    for shift in shifts:
        moved = xyz.clone()
        moved[3:, 0] += shift
        frames.append(moved[order])
    n = len(shifts)
    return pack([8, 1, 1] * 2 * n, torch.cat(frames), [[3, 3]] * n, [[0, 0]] * n)


def interactions(model, batch):
    return torch.cat((model.direct(batch), model.three_pass(batch)[:, None]), 1)


def test_joint_gradients_and_roundtrip():
    torch.manual_seed(42)
    model = FF6DH()
    batch = water_pair()
    energy, force = model.energy_forces(batch, absolute=False, create_graph=True)
    direct = model.direct(batch)
    three = model.three_pass(batch)
    assert direct.shape == (1, 4)
    assert three.shape == energy.shape == (1,)
    assert force.shape == (6, 3)
    assert torch.isfinite(force).all()
    grad = torch.autograd.grad(
        force.square().mean(), model.te.a_pol_field_raw, retain_graph=True
    )[0]
    assert torch.isfinite(grad) and grad != 0
    (energy.mean() + force.square().mean() + direct.sum() + three.mean()).backward()
    for param in (
        model.sapt_rows.weight,
        model.te.prop_head[-1].weight,
        model.te.so3lr_trunk.atom_embed.weight,
        model.te.pair_residual.net[-1].weight,
    ):
        assert torch.isfinite(param.grad).all() and param.grad.abs().sum() > 0

    with torch.no_grad():
        model.sapt_rows.bias.add_(0.5)
        assert not torch.allclose(model.direct(batch), direct)
        torch.testing.assert_close(model.three_pass(batch), three)
    stream = io.BytesIO()
    torch.save(model.state_dict(), stream)
    stream.seek(0)
    restored = FF6DH()
    restored.load_state_dict(torch.load(stream, weights_only=True))
    torch.testing.assert_close(restored.direct(batch), model.direct(batch))
    torch.testing.assert_close(restored(batch), energy)


def test_singlet_and_reference_checks():
    with pytest.raises(ValueError, match="singlet"):
        pack([8], [[0, 0, 0]], [1], [0], multiplicity=3)
    with pytest.raises(ValueError, match="singlet"):
        pack([1, 1], [[0, 0, 0], [1, 0, 0]], [[1, 1]], [[0, 0]])
    for z in (0, 10, 55):
        with pytest.raises(ValueError, match="element"):
            pack([z], [[0, 0, 0]], [1], [0])
    model = FF6DH()
    atom = pack([2], [[0, 0, 0]], [1], [0], group=GROUPS[1])
    with pytest.raises(ValueError, match="reference"):
        model.energy_forces(atom)
    with pytest.raises(ValueError, match="dimer"):
        model.direct(atom)
    _, force = model.energy_forces(atom, absolute=False)
    assert torch.equal(force, torch.zeros_like(force))


def test_three_pass_uses_fragment_charges_and_group():
    torch.manual_seed(11)
    model = FF6DH()
    xyz = [[0, 0, 0], [2.6, 0, 0]]
    ab = pack([11, 17], xyz, [[1, 1]], [[1, -1]], group=GROUPS[1])
    a = pack([11], xyz[:1], [1], [1], group=GROUPS[1])
    b = pack([17], xyz[1:], [1], [-1], group=GROUPS[1])
    with torch.no_grad():
        model.te.phi[-1].weight[1].fill_(0.01)
        expected = (model(ab) - model(a) - model(b)) * 23.060548
        torch.testing.assert_close(model.three_pass(ab), expected)


def test_float64_construction_and_cast():
    torch.manual_seed(5)
    model = FF6DH()
    with torch.no_grad():
        for param in model.parameters():
            param.add_(0.01 * torch.randn_like(param))
    state = copy.deepcopy(model.state_dict())
    double = FF6DH(dtype=torch.float64)
    double.load_state_dict(state)
    tensors = [*double.parameters(), *double.buffers()]
    assert {t.dtype for t in tensors if t.is_floating_point()} == {torch.float64}

    near = water_pairs(0.0)
    cast = copy.deepcopy(model).double()
    assert double.direct(near).dtype == torch.float64
    assert torch.equal(interactions(cast, near), interactions(double, near))
    energy, force = double.energy_forces(near, absolute=False)
    assert energy.dtype == force.dtype == torch.float64
    step = 1e-4 * torch.eye(6 * 3, dtype=torch.float64)[9].reshape(6, 3)
    with torch.no_grad():
        up, down = (double({**near, "R": near["R"] + s}) for s in (step, -step))
    torch.testing.assert_close((down - up) / 2e-4, force[3, :1], rtol=1e-6, atol=0)

    # The default keeps its mixed precision and accepts a float64 state.
    assert model.direct(near).dtype == torch.float32
    restored = FF6DH()
    restored.load_state_dict(double.state_dict())
    for key, value in restored.state_dict().items():
        if isinstance(value, torch.Tensor):
            assert value.dtype == state[key].dtype
            assert torch.equal(value, state[key]) or value.isnan().any()
    with pytest.raises(ValueError, match="dtype"):
        FF6DH(dtype=torch.float16)


@torch.no_grad()
def test_float64_batching_and_fragment_order():
    torch.manual_seed(5)
    model = FF6DH(dtype=torch.float64)
    for param in model.parameters():
        param.add_(0.01 * torch.randn_like(param))
    shifts = (0.0, 4.0, 9.0)
    batched = interactions(model, water_pairs(*shifts))
    single = torch.cat([interactions(model, water_pairs(s)) for s in shifts])
    reverse = interactions(model, water_pairs(*shifts, swap=True))
    torch.testing.assert_close(batched, single, rtol=0, atol=1e-10)
    torch.testing.assert_close(batched, reverse, rtol=0, atol=1e-10)


@pytest.mark.skipif(not os.getenv("FF6_DH_DIR"), reason="local E49 files required")
def test_e49_reference_predictions():
    # Synthetic water dimer, ion pair and far water–He from the pinned
    # reference implementation. Keep the original batch for float32 reductions.
    model = FF6DH.from_pretrained(os.environ["FF6_DH_DIR"])
    water = water_pair()["R"].tolist()
    batch = pack(
        [8, 1, 1, 8, 1, 1, 11, 17, 8, 1, 1, 2],
        water + [[0, 0, 0], [2.6, 0, 0]] + water[:3] + [[6, 0.1, 0.2]],
        [[3, 3], [1, 1], [3, 1]],
        [[0, 0], [1, -1], [0, 0]],
        group=[GROUPS[0], GROUPS[1], GROUPS[0]],
    )
    energy, force = model.energy_forces(batch)
    assert energy.tolist() == pytest.approx(
        [-4159.57416411, -16940.06367497, -2163.46393877], abs=2e-5
    )
    assert force[[0, 6, 11], 0].tolist() == pytest.approx(
        [-0.33998926, 1.20401458, -0.00024828], abs=3e-5
    )
    assert model.direct(batch)[0].tolist() == pytest.approx(
        [-6.4942188, 7.1798539, -1.8648872, -2.6274502], abs=1e-4
    )
    assert model.three_pass(batch).tolist() == pytest.approx(
        [-3.72785124, -131.7307351, 0.00051568], abs=2e-4
    )
    with pytest.raises(ValueError, match="reference"):
        model(pack([2], [[0, 0, 0]], [1], [0], group=GROUPS[1]), absolute=True)
