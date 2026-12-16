"""Exercise the optional FF5 readouts through the actual force VJPs."""

import pytest
import torch
from apnet_pt.ff2.spin_trunk import SpinTrunk, angular_environment
from apnet_pt.ff2.trunk import real_sph
from apnet_pt.total_energy import FF5FullEnergy, compile_ff4, continuous_dimer_batch
from apnet_pt.total_energy.ff5 import MixtureLinear


def test_mixture_matches_explicit_weights():
    layer = MixtureLinear(torch.nn.Linear(13, 9), 4).double()
    x = torch.randn(7, 13, dtype=torch.double)
    probs = layer.router(x).softmax(-1)
    experts = layer.base.weight + torch.einsum(
        "oe,ei->eoi", layer.up.weight, layer.down.weight
    )
    expected = torch.einsum("ne,eoi,ni->no", probs, experts, x) + layer.base.bias
    torch.testing.assert_close(layer(x), expected)


def test_legendre_addition_and_empty_neighborhood():
    directions = torch.eye(3, dtype=torch.double)
    cut = torch.tensor([1.0, 0.5, 0.0], dtype=torch.double, requires_grad=True)
    i = torch.tensor([0, 0, 1])
    boo, lae, degree = angular_environment(real_sph(directions), cut, i, 3)
    # P_l(0) for orthogonal neighbors; self term P_l(1) = 1.
    cross = cut.new_tensor([0.0, -0.5, 0.0, 0.375])
    torch.testing.assert_close(lae[0], (1 + 0.5 * cross) / (1.5 + 1e-3))
    torch.testing.assert_close(degree, cut.new_tensor([1.5, 0.0, 0.0]))
    assert not boo[1:].any()
    grad = torch.autograd.grad(boo.sum(), cut, create_graph=True)[0]
    assert torch.isfinite(torch.autograd.grad(grad.sum(), cut)[0]).all()


def test_angular_cutoff_matches_removed_edge_through_second_derivative():
    torch.manual_seed(42)
    trunk = SpinTrunk(2, attention=True, angular_attention=True).double()
    z = torch.tensor([6, 8, 1])
    pos = torch.tensor(
        [[0, 0, 0], [1, 1, 0], [0, 0, 4.5]], dtype=torch.double, requires_grad=True
    )
    edges = torch.tensor([[0, 1, 0, 2], [1, 0, 2, 0]])

    def derivatives(graph):
        x, y, _ = trunk(z, pos, graph)
        grad = torch.autograd.grad(x.sum() + y.sum(), pos, create_graph=True)[0]
        hess = torch.autograd.grad(grad[2, 2], pos)[0]
        return x, y, grad, hess

    torch.testing.assert_close(derivatives(edges), derivatives(edges[:, :2]))


def _fixture(dtype, experts, angular):
    torch.manual_seed(42)
    wrapper = FF5FullEnergy(
        groups=["toy"],
        head_seed=43,
        trunk_dtype=dtype,
        physics_dtype=dtype,
        mole_experts=experts,
        angular_attention=angular,
    )
    model = wrapper.te
    with torch.no_grad():
        for head in (model.prop_head, model.phi):
            head[-1].weight.normal_(0, 0.02)
    pos = torch.tensor(
        [[0, 0, 0], [1.9, 0.2, 0], [0.1, 2.1, -0.2], [0.3, -0.1, 2.4]],
        dtype=torch.double,
    )
    batch, _, _ = continuous_dimer_batch(
        torch.tensor([6, 1, 1, 8] * 2),
        torch.cat((pos, pos * 1.1)),
        torch.tensor([[2, 2], [2, 2]]),
        torch.zeros(2, 2),
    )
    batch["group_idx"] = torch.zeros(2, dtype=torch.long)
    return wrapper, batch


def _eager(model, batch):
    r = batch["R"].detach().requires_grad_()
    out = model({**batch, "R": r}, exact_2nd_order=True)
    out["forces"] = -torch.autograd.grad(out["energy"].sum(), r, create_graph=True)[0]
    return out


@pytest.mark.parametrize("experts,angular", [(4, False), (0, True), (4, True)])
@pytest.mark.parametrize("dtype,tol", [(torch.double, 1e-10), (torch.float, 1e-5)])
def test_o3_and_split(experts, angular, dtype, tol):
    wrapper, batch = _fixture(dtype, experts, angular)
    model = wrapper.te
    ref = _eager(model, batch)
    rot = torch.linalg.qr(torch.randn(3, 3, dtype=torch.double))[0]
    for transform in (rot, -rot):
        moved = _eager(model, {**batch, "R": batch["R"] @ transform})
        for key in ("energy", "forces", "dipole_eA", "q", "components_kcal"):
            expected = ref[key]
            if key in ("forces", "dipole_eA"):
                expected = expected @ transform.to(expected)
            assert (expected - moved[key]).abs().max() < tol, key
    x = torch.randn(7, model.prop_head[0].in_features, dtype=dtype)
    wrapper.start_joint_epoch(25, torch.optim.AdamW(wrapper.parameters()))
    torch.testing.assert_close(wrapper.sapt_head(x), model.prop_head(x))


@pytest.mark.parametrize("experts,angular", [(4, False), (0, True), (4, True)])
@pytest.mark.parametrize("dtype", [torch.double, torch.float])
def test_compiled_forces_and_mixed_derivatives(experts, angular, dtype):
    torch._dynamo.reset()
    wrapper, batch = _fixture(dtype, experts, angular)
    model = wrapper.te
    eager = _eager(model, batch)
    double = dtype == torch.double
    compiled = compile_ff4(model, backend="eager" if double else "aot_eager")
    tol = 1e-10 if double else 1e-5
    assert compiled._can_compile_te_2nd(batch, False)
    actual = compiled.forward_te_and_forces(batch)
    for key in ("energy", "forces"):
        torch.testing.assert_close(
            actual[key].double(), eager[key].double(), rtol=0, atol=tol
        )
    d = torch.randn_like(batch["R"])
    if double:
        with torch.no_grad():
            plus, minus = [
                model({**batch, "R": batch["R"] + step * d})["energy"].sum()
                for step in (1e-5, -1e-5)
            ]
        torch.testing.assert_close(
            (actual["forces"] * d).sum(), (minus - plus) / 2e-5, atol=1e-7, rtol=1e-6
        )
    params = {
        name: p
        for name, p in model.named_parameters()
        if any(s in name for s in ("router", ".up.", ".down.", "boo", "lae", "cpa"))
    }
    assert params
    grads = [
        torch.autograd.grad(out["forces"].square().sum(), tuple(params.values()))
        for out in (eager, actual)
    ]
    for name, a, b in zip(params, *grads):
        assert torch.isfinite(a).all() and a.abs().sum() > 0, name
        torch.testing.assert_close(a, b, atol=tol, rtol=1e-8 if double else 1e-4)
