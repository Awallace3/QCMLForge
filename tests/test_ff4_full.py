"""Unit tests for FF4-full (monomer-agnostic continuous SAPT + total-energy model)."""

from __future__ import annotations

import math
import numpy as np
import pytest
import torch

from apnet_pt.ff1.model import H2KCAL
from apnet_pt.ff2 import batching as ff2_batching
from apnet_pt.ff2 import physics
from apnet_pt.ff2 import total_batching as tb
from apnet_pt.total_energy import (
    BondTopoModule,
    FF4FullEnergy,
    GlobalQEqLayer,
    LossConfig,
    TrainConfig,
    Trainer,
    compile_ff4,
    continuous_dimer_batch,
    energy_and_forces,
    pack_records,
    pack_records_bucketed,
    sapt_monomer_layout,
    topology_targets_from_batch,
    zbl_switched_pairs,
)
from apnet_pt.total_energy.ff4 import _topology_targets_numpy

WATER = (
    np.array([8, 1, 1], dtype=np.int64),
    np.array([[0.0, 0.0, 0.0], [0.957, 0.0, 0.0], [-0.240, 0.927, 0.0]]),
)


def _dimer_record(
    sep: float = 2.9,
    seed: int = 0,
    charge: int = 0,
    subset: str = "train__toy",
) -> dict:
    rng = np.random.default_rng(seed)
    z = np.concatenate([WATER[0], WATER[0]])
    r_b = WATER[1] + np.array([sep, 0.15, -0.10])
    pos = np.concatenate([WATER[1], r_b], axis=0)
    if seed != 0:
        pos = pos + 0.02 * rng.standard_normal(pos.shape)
    return {
        "atomic_numbers": z,
        "positions": pos,
        "charge": charge,
        "multiplicity": 1,
        "energy": -0.5 + 0.01 * rng.standard_normal(),
        "forces": 0.1 * rng.standard_normal(pos.shape),
        "dipole": rng.standard_normal(3) * 0.5,
        "source": "toy",
        "theory": "PBE0+MBD",
        "subset": subset,
    }


def _ion_water_record(z_ion: int = 11, charge: int = 1, sep: float = 2.4) -> dict:
    z = np.concatenate([np.array([z_ion], dtype=np.int64), WATER[0]])
    pos = np.concatenate([np.array([[0.0, 0.0, 0.0]]), WATER[1] + np.array([sep, 0.0, 0.0])])
    return {
        "atomic_numbers": z,
        "positions": pos,
        "charge": charge,
        "multiplicity": 1,
        "energy": -0.2,
        "forces": np.zeros_like(pos),
        "source": "toy",
        "theory": "PBE0+MBD",
        "subset": "train__toy",
    }


def _make_ff4(
    groups=("toy|PBE0+MBD",),
    *,
    elst_screen: str = "none",
    use_nlh: bool = False,
    qeq_prior: str = "so3lr_q",
    double: bool = True,
    perturb_zero_heads: bool = False,
    **extra_kwargs,
) -> FF4FullEnergy:
    torch.manual_seed(7)
    dtype = torch.float64 if double else torch.float32
    model = FF4FullEnergy.from_preset(
        "so3lr-tauri-s-2606",
        groups=list(groups),
        n_feat=32,
        n_chan=8,
        topo_hidden=32,
        phi_hidden=32,
        elst_screen=elst_screen,
        use_nlh=use_nlh,
        qeq_prior=qeq_prior,
        trunk_dtype=dtype,
        physics_dtype=torch.float64,
        **extra_kwargs,
    )
    if perturb_zero_heads:
        with torch.no_grad():
            for head in (
                model.prop_head[-1],
                model.beta_def_head[-1],
                model.qeq.chi_mlp[-1],
                model.qeq.eta_mlp[-1],
            ):
                head.weight.normal_(0.0, 0.05)
                head.bias.normal_(0.0, 0.02)
            if model.phi is not None:
                model.phi[-1].weight.normal_(0.0, 0.05)
                model.phi[-1].bias.normal_(0.0, 0.02)
    return model


@pytest.mark.parametrize("backbone, group_size", [
    ("hybrid", None), ("hybrid_depthwise", None), ("hybrid", 4), ("hybrid", 8),
    ("spin2", None), ("spin3", None), ("spin3_attn", None), ("spin4", None),
    ("spin2_attn", None),
])
def test_hybrid_g2_symmetry_forces_and_training_gradients(backbone, group_size):
    torch.manual_seed(42)
    model = FF4FullEnergy.from_scratch(
        backbone, group_size=group_size, groups=["toy|PBE0+MBD"], qeq_prior="topo_bond_flow",
        qeq_signed_eta=True, qeq_eta_log_cap=4.6, use_charge_embed=False,
        use_nlh=True, elst_screen="topo", trunk_dtype=torch.float64,
    )
    with torch.no_grad():
        model.phi[-1].weight.normal_(0, 0.03)
    rec = _dimer_record(seed=2)
    batch = tb.batch_from_records([rec], r_cut=4.5)
    out = energy_and_forces(model, batch, create_graph=True)
    rot, _ = np.linalg.qr(np.random.default_rng(8).normal(size=(3, 3)))
    perm = np.array([4, 2, 5, 0, 1, 3])
    moved = {**rec, "atomic_numbers": rec["atomic_numbers"][perm],
             "positions": rec["positions"][perm] @ rot + 3}
    other = energy_and_forces(model, tb.batch_from_records([moved], r_cut=4.5))
    torch.testing.assert_close(out["energy"], other["energy"])
    torch.testing.assert_close(out["forces"][perm] @ torch.tensor(rot), other["forces"])
    d = torch.randn_like(batch["R"])
    h = 1e-5
    with torch.no_grad():
        plus, minus = [
            model({**batch, "R": batch["R"] + sign * h * d})["energy"].sum()
            for sign in (1, -1)
        ]
    torch.testing.assert_close((minus - plus) / (2 * h), (out["forces"] * d).sum())
    out["forces"].square().mean().backward()
    for name, p in model.so3lr_trunk.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
        assert p.grad.abs().sum() > 0, name


@pytest.mark.parametrize("arm", [
    "dh_trunk", "dh_unified", "dh_sp_atm", "dh_angular",
    "dh_bond", "dh_q4", "dh_x", "dh_recurrent",
])
def test_double_helix_physics_and_fullgraph_force_vjp(arm):
    torch.manual_seed(42)
    sp = arm not in ("dh_trunk", "dh_unified")
    model = FF4FullEnergy.from_scratch(
        "dh_trunk" if sp else arm, pair_residual=sp,
        pair_angular=arm == "dh_angular",
        pair_bond=arm == "dh_bond", qeq_formal_classes=arm == "dh_q4",
        transverse_decay=arm == "dh_x", helix_recurrent=arm == "dh_recurrent",
        pair_angular_inner=(2.0, 2.8) if arm == "dh_angular" else None,
        head_seed=43, groups=["toy|PBE0+MBD"], qeq_signed_eta=True,
        use_nlh=True, elst_screen="topo", trunk_dtype=torch.float64,
        physics_dtype=torch.float64, learnable_a_pol_field=True,
    )
    with torch.no_grad():
        if sp:
            from apnet_pt.total_energy import AtomicATM, SiteATM

            model.many_body = SiteATM(AtomicATM(beta=1.2, cutoff=10.0))
            model.pair_residual.net[-1].weight.normal_(0, 0.03)
            if arm == "dh_angular":
                model.pair_residual.angular.weight.normal_(0, 0.03)
            if arm == "dh_bond":
                model.pair_residual.bond[-1].weight.normal_(0, 0.03)
            if arm == "dh_x":
                model.kappa_ex_raw.fill_(0.3)
            if arm == "dh_q4":
                model.qeq.chi_mlp[-1].weight.normal_(0, 0.03)
        # Exercise nonzero electrostatics, bond flow and learned energy gradients.
        for net in (model.phi, model.prop_head, model.qeq.flow_mlp):
            net[-1].weight.normal_(0, 0.03)
    batch = tb.batch_from_records([_dimer_record(seed=s) for s in (1, 2)], r_cut=4.5)
    out = energy_and_forces(model, batch, create_graph=True)
    r = batch["R"]
    rot = torch.linalg.qr(torch.randn(3, 3, dtype=r.dtype)).Q
    for transform in (rot, -rot, torch.eye(3, dtype=r.dtype)):
        moved = {**batch, "R": r @ transform}
        if torch.equal(transform, torch.eye(3, dtype=r.dtype)):
            moved.update(ai=batch["aj"], aj=batch["ai"], edges=batch["edges"].flip(0))
        other = energy_and_forces(model, moved)
        for key in ("forces", "dipole_eA"):
            torch.testing.assert_close(out[key] @ transform, other[key], atol=1e-9, rtol=1e-9)
        for key in ("energy", "q", "topo_logits_near", "components_kcal"):
            torch.testing.assert_close(out[key], other[key], atol=1e-10, rtol=1e-9)

    h = 1e-5
    with torch.no_grad():
        direction = torch.randn_like(r)
        plus, minus = [
            model({**batch, "R": r + sign * h * direction})["energy"].sum()
            for sign in (1, -1)
        ]
    torch.testing.assert_close((minus - plus) / (2 * h), (out["forces"] * direction).sum())
    out["forces"].square().mean().backward()
    refs = {name: p.grad for name, p in model.so3lr_trunk.named_parameters()}
    extra = {
        "dh_x": model.kappa_ex_raw, "dh_q4": model.qeq.chi0.weight,
        "dh_bond": model.pair_residual.bond[-1].weight if arm == "dh_bond" else None,
    }.get(arm)
    if extra is not None:
        grad = extra.grad
        assert grad.abs().sum() > 0
    if arm == "dh_angular":
        angular_grad = model.pair_residual.angular.weight.grad
        assert angular_grad.abs().sum() > 0
    model.zero_grad(set_to_none=True)
    torch._dynamo.reset()
    compiled = compile_ff4(model, backend="aot_eager", fullgraph=True)
    assert compiled._can_compile_te_2nd(batch, False)
    got = compiled.forward_te_and_forces(batch)
    for key in ("energy", "forces"):
        torch.testing.assert_close(out[key], got[key], atol=1e-9, rtol=1e-8)
    got["forces"].square().mean().backward()
    if extra is not None:
        torch.testing.assert_close(extra.grad, grad, atol=1e-9, rtol=1e-6)
    if arm == "dh_angular":
        torch.testing.assert_close(model.pair_residual.angular.weight.grad, angular_grad)
    for name, p in model.so3lr_trunk.named_parameters():
        assert refs[name] is not None and refs[name].abs().sum() > 0, name
        torch.testing.assert_close(refs[name], p.grad, atol=1e-8, rtol=1e-6)


def test_o3_invariance_equivariance_and_pair_symmetry():
    model = _make_ff4(elst_screen="topo", use_nlh=True, perturb_zero_heads=True)
    model.eval()
    rec = _dimer_record(sep=2.8, seed=1)
    b0 = tb.batch_from_records([rec], r_cut=5.0)
    out0 = energy_and_forces(model, b0)

    # Random improper rotation (reflection + rotation in O(3)) + translation
    rng = np.random.default_rng(123)
    Q, _ = np.linalg.qr(rng.standard_normal((3, 3)))
    Q[:, 0] *= -1.0  # det = -1 to test O(3) parity as well as SO(3)
    shift = np.array([3.7, -2.1, 5.4])
    rec_rot = {**rec, "positions": rec["positions"] @ Q.T + shift}
    b1 = tb.batch_from_records([rec_rot], r_cut=5.0)
    out1 = energy_and_forces(model, b1)

    Qt = torch.as_tensor(Q, dtype=torch.float64)
    assert torch.allclose(out0["energy"], out1["energy"], atol=1e-11, rtol=1e-10)
    assert torch.allclose(out0["components_kcal"], out1["components_kcal"], atol=1e-10, rtol=1e-10)
    assert torch.allclose(out0["q"], out1["q"], atol=1e-12)
    assert torch.allclose(out0["forces"] @ Qt.T, out1["forces"], atol=1e-10, rtol=1e-9)
    assert torch.allclose(out0["dipole_eA"] @ Qt.T, out1["dipole_eA"], atol=1e-10, rtol=1e-9)
    assert torch.allclose(out0["topo_probs_near"], out1["topo_probs_near"], atol=1e-12)

    # Direct i <-> j symmetry check on TopologyHead
    phys = model.forward_physics(b0)
    src, dst = b0["ai"][phys["topo_pair_idx"]], b0["aj"][phys["topo_pair_idx"]]
    l_ij, p_ij = model.topo_head(phys["x"], phys["ev"], b0["R"], src, dst)
    l_ji, p_ji = model.topo_head(phys["x"], phys["ev"], b0["R"], dst, src)
    assert torch.allclose(l_ij, l_ji, atol=1e-13)
    assert torch.allclose(p_ij, p_ji, atol=1e-13)


@pytest.mark.parametrize("elst_screen,use_nlh", [("none", False), ("topo", True)])
def test_exact_finite_difference_forces_and_2nd_order_trunk_grads(elst_screen, use_nlh):
    model = _make_ff4(elst_screen=elst_screen, use_nlh=use_nlh, perturb_zero_heads=True)
    # Use a close separation (< 1.5 A on one contact when use_nlh=True) to exercise ZBL/NLH too
    rec = _dimer_record(sep=2.3, seed=2)
    if use_nlh:
        # Bring one H close enough to exercise the NLH window (< 1.5 A)
        rec["positions"] = rec["positions"].copy()
        rec["positions"][3] = rec["positions"][1] + np.array([1.15, 0.1, 0.0])
    b = tb.batch_from_records([rec], r_cut=5.0)

    out = energy_and_forces(model, b, create_graph=True)
    loss = (out["forces"] ** 2).mean() + (out["energy"] ** 2).mean()
    loss.backward()

    # Verify gradients reach unfrozen SO3LR trunk, TopologyHead, adapter, QEq, screens, and phi
    for name, mod in (
        ("so3lr_trunk", model.so3lr_trunk),
        ("topo_head", model.topo_head),
        ("adapter", model.adapter),
        ("qeq", model.qeq),
        ("phi", model.phi),
    ):
        grads = [p.grad for p in mod.parameters() if p.requires_grad and p.grad is not None]
        assert grads, f"no gradients reached {name}"
        assert all(torch.isfinite(g).all() for g in grads), f"non-finite grad in {name}"
        assert sum(float(g.abs().sum()) for g in grads) > 0.0, f"zero grad in {name}"

    # Finite-difference check of forces (-dE/dR) across multiple atoms/axes
    model.zero_grad(set_to_none=True)
    out_eval = energy_and_forces(model, b, create_graph=False)
    h = 1e-6
    for atom_idx, axis in ((0, 0), (1, 1), (3, 2), (4, 0)):
        def eval_e(delta: float) -> float:
            R_mod = b["R"].detach().clone()
            R_mod[atom_idx, axis] += delta
            with torch.no_grad():
                return float(model({**b, "R": R_mod})["energy"].sum().item())

        fd = -(eval_e(h) - eval_e(-h)) / (2.0 * h)
        assert out_eval["forces"][atom_idx, axis].item() == pytest.approx(fd, rel=1e-5, abs=1e-7)


@pytest.mark.parametrize("qeq_prior", ["so3lr_q", "so3lr_q_local", "topo_bond_flow", "none"])
def test_global_qeq_exact_charge_conservation(qeq_prior):
    model = _make_ff4(qeq_prior=qeq_prior, perturb_zero_heads=True)
    recs = [
        _dimer_record(sep=3.0, charge=0),
        _ion_water_record(z_ion=11, charge=1, sep=2.5),
        _ion_water_record(z_ion=17, charge=-1, sep=3.2),
        # Single-atom bare ion (0 pairs edge case)
        {
            "atomic_numbers": np.array([11], dtype=np.int64),
            "positions": np.array([[0.0, 0.0, 0.0]]),
            "charge": 1,
            "multiplicity": 1,
            "energy": 0.0,
            "forces": np.zeros((1, 3)),
            "source": "toy",
            "theory": "PBE0+MBD",
            "subset": "train__toy",
        },
    ]
    b = tb.batch_from_records(recs, r_cut=5.0)
    out = model(b)
    q = out["q"]
    q_sum = torch.zeros(len(recs), dtype=torch.float64).index_add(0, b["atom_dimer"], q)
    expected = torch.tensor([0.0, 1.0, -1.0, 1.0], dtype=torch.float64)
    assert torch.allclose(q_sum, expected, atol=1e-13)
    assert torch.isfinite(out["energy"]).all()


def test_sapt_q9a_split_polarization_matches_manual_three_solves():
    model = _make_ff4(perturb_zero_heads=True)
    recs = [_dimer_record(sep=2.9, seed=3), _dimer_record(sep=3.4, seed=4)]
    b = tb.batch_from_records(recs, r_cut=5.0)
    atom_is_b = torch.tensor([False, False, False, True, True, True] * 2)

    phys = model.forward_physics(b)
    sapt = model.sapt_readout_q9a(phys, b, atom_is_b)

    # Manually compute U_ind(AB) - U_ind(A; p_AB) - U_ind(B; p_AB) for each dimer
    R_b, at = phys["R_b"], phys["atoms"]
    ai, aj, pdim = b["ai"], b["aj"], b["pair_dimer"]
    f_pair = phys["pol_field_pair"]
    for d in range(2):
        # Extract monomer A and B atom ranges for dimer d
        a_idx = torch.arange(6 * d, 6 * d + 3)
        b_idx = torch.arange(6 * d + 3, 6 * d + 6)

        def mono_pol(atom_idx: Tensor) -> float:
            # Build local single-monomer layout and sum same-monomer permanent field
            lo, hi = int(atom_idx[0]), int(atom_idx[-1]) + 1
            in_m = (ai >= lo) & (ai < hi) & (aj >= lo) & (aj < hi)
            f_loc = torch.zeros((len(atom_idx), 3), dtype=torch.float64)
            f_loc.index_add_(0, ai[in_m] - lo, f_pair[in_m, 0])
            f_loc.index_add_(0, aj[in_m] - lo, f_pair[in_m, 1])
            ad = torch.zeros(len(atom_idx), dtype=torch.long)
            layout = ff2_batching.dimer_layout(ad, 1)
            layout["atom_dimer"] = ad
            e_h, _ = physics.polarization(
                R_b[atom_idx], at["sqrt_alpha"][atom_idx], at["beta_pol"][atom_idx],
                f_loc, layout, use_cholesky=True, check_spd=True,
            )
            return float(e_h.item()) * H2KCAL

        e_pol_ref = float(phys["pol_kcal"][d].item()) - mono_pol(a_idx) - mono_pol(b_idx)
        assert sapt["pol"][d].item() == pytest.approx(e_pol_ref, rel=1e-11, abs=1e-12)
        assert sapt["q_a"][d].item() == pytest.approx(float(phys["q"][a_idx].sum().item()), abs=1e-14)


def test_dipole_ift_gradient_matches_finite_difference():
    model = _make_ff4(perturb_zero_heads=True)
    b = tb.batch_from_records([_dimer_record(sep=2.7, seed=5)], r_cut=5.0)

    out = model(b, compute_dipole_grad=True)
    dip_loss = (out["dipole_eA"] ** 2).sum()
    (g_pol_screen, g_prop) = torch.autograd.grad(
        dip_loss, (model.screen_pol_logits, model.prop_head[-1].bias)
    )
    assert torch.isfinite(g_pol_screen).all()
    assert torch.isfinite(g_prop).all()
    assert g_pol_screen.abs().sum().item() > 1e-8

    # Finite-difference check on screen_pol_logits (affects ONLY induced dipoles!)
    # AND on prop_head[-1].bias[3] (alpha_iso, testing the full d(I+K)w* IFT term!)
    eps = 1e-6
    for idx in range(3):
        with torch.no_grad():
            orig = model.screen_pol_logits[idx].item()
            model.screen_pol_logits[idx] = orig + eps
            lp = float((model(b)["dipole_eA"] ** 2).sum().item())
            model.screen_pol_logits[idx] = orig - eps
            lm = float((model(b)["dipole_eA"] ** 2).sum().item())
            model.screen_pol_logits[idx] = orig
        fd = (lp - lm) / (2.0 * eps)
        assert g_pol_screen[idx].item() == pytest.approx(fd, rel=1e-4, abs=1e-7)

    alpha_idx = 3  # SCALAR_HEADS index of "alpha"
    with torch.no_grad():
        orig = model.prop_head[-1].bias[alpha_idx].item()
        model.prop_head[-1].bias[alpha_idx] = orig + eps
        lp = float((model(b)["dipole_eA"] ** 2).sum().item())
        model.prop_head[-1].bias[alpha_idx] = orig - eps
        lm = float((model(b)["dipole_eA"] ** 2).sum().item())
        model.prop_head[-1].bias[alpha_idx] = orig
    fd_alpha = (lp - lm) / (2.0 * eps)
    assert g_prop[alpha_idx].item() == pytest.approx(fd_alpha, rel=1e-4, abs=1e-7)


def test_exact_2nd_order_polarization_force_loss_gradients():
    """Verify exact analytic IFT 2nd-order force-loss backprop d(loss_F)/dtheta
    through mutual polarization (g_pol, a_pol_field, alpha_iso) against FD."""
    model = _make_ff4(elst_screen="topo", use_nlh=True, perturb_zero_heads=True)
    b = tb.batch_from_records([_dimer_record(sep=2.85, seed=6)], r_cut=4.5)

    out = energy_and_forces(model, b, create_graph=True)
    loss_f = (out["forces"] ** 2).mean()
    loss_f.backward()

    def eval_loss_f() -> float:
        o = energy_and_forces(model, b, create_graph=False)
        return float((o["forces"] ** 2).mean().item())

    eps = 1e-6
    for param, idx in (
        (model.screen_pol_logits, 0),
        (model.screen_pol_logits, 2),
        (model.a_pol_field_raw, None),
        (model.prop_head[-1].bias, 3),  # alpha_iso
        (model.disp_raw, 0),
    ):
        an = float(param.grad[idx].item() if idx is not None else param.grad.item())
        with torch.no_grad():
            orig = float(param[idx].item() if idx is not None else param.item())
            if idx is not None:
                param[idx] = orig + eps
            else:
                param.fill_(orig + eps)
        lp = eval_loss_f()
        with torch.no_grad():
            if idx is not None:
                param[idx] = orig - eps
            else:
                param.fill_(orig - eps)
        lm = eval_loss_f()
        with torch.no_grad():
            if idx is not None:
                param[idx] = orig
            else:
                param.fill_(orig)
        fd = (lp - lm) / (2.0 * eps)
        assert an == pytest.approx(fd, rel=1e-4, abs=1e-7)


def test_no_charge_embed_spectator_size_extensivity():
    """With use_charge_embed=False, a distant closed-shell ion (10 A away) must
    not perturb neutral spectator water's SO3LR trunk features (x, ev) or spin."""
    torch.manual_seed(11)
    model = FF4FullEnergy.from_preset(
        "so3lr-tauri-s-2606", groups=["toy|PBE0+MBD"],
        n_feat=32, n_chan=8, topo_hidden=32, phi_hidden=32,
        use_charge_embed=False, elst_screen="topo", use_nlh=True,
        trunk_dtype=torch.float64, physics_dtype=torch.float64,
    )
    model.eval()
    rec_h2o = {
        "atomic_numbers": WATER[0], "positions": WATER[1], "charge": 0, "multiplicity": 1,
        "energy": 0.0, "forces": np.zeros((3, 3)),
        "source": "toy", "theory": "PBE0+MBD", "subset": "probe",
    }
    rec_na_h2o = _ion_water_record(z_ion=11, charge=1, sep=10.0)
    b_iso = tb.batch_from_records([rec_h2o], r_cut=4.5)
    b_sep = tb.batch_from_records([rec_na_h2o], r_cut=4.5)
    # Also test without explicit num_unpaired_electrons (as in v6cb dimer batches)
    b_iso_ns = {k: v for k, v in b_iso.items() if k != "num_unpaired_electrons"}
    b_sep_ns = {k: v for k, v in b_sep.items() if k != "num_unpaired_electrons"}
    with torch.no_grad():
        p_iso = model.forward_physics(b_iso_ns)
        p_sep = model.forward_physics(b_sep_ns)
    assert torch.allclose(p_iso["x"], p_sep["x"][1:], atol=1e-13)
    assert torch.allclose(p_iso["ev"], p_sep["ev"][1:], atol=1e-13)
    assert torch.allclose(p_iso["h"], p_sep["h"][1:], atol=1e-13)


def test_spd_cholesky_guard_handles_non_spd_matrix():
    # Batch of 2: first SPD, second strongly indefinite (-0.5 on diagonal)
    A = torch.eye(6, dtype=torch.float64).unsqueeze(0).repeat(2, 1, 1)
    A[1, 0, 0] = -0.5
    A[1, 1, 1] = -0.2
    rhs = torch.ones((2, 6, 1), dtype=torch.float64)
    w, _, _, n_fb = physics.solve_spd_cholesky(A, rhs)
    assert n_fb == 1
    assert torch.isfinite(w).all()
    assert torch.allclose(w[0], rhs[0], atol=1e-13)


def test_boundary_masked_topology_targets_and_diag_guard():
    # Stretched O-H bond sitting right inside the covalent-cutoff transition band
    # r_cov(O)=0.66, r_cov(H)=0.31 -> r_bond = 1.25 * 0.97 = 1.2125 A; put H at 1.22 A
    z = np.array([8, 1, 1], dtype=np.int64)
    pos = np.array([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [0.0, 1.22, 0.0]])
    rec = {
        "atomic_numbers": z, "positions": pos, "charge": 0, "multiplicity": 1,
        "energy": 0.0, "forces": np.zeros((3, 3)),
        "source": "toy", "theory": "PBE0+MBD", "subset": "train__toy",
    }
    b_diag = tb.batch_from_records([rec], diagnostics=True)
    model = _make_ff4()
    with pytest.raises(ValueError, match="diag_"):
        energy_and_forces(model, b_diag)

    b = {k: v for k, v in b_diag.items() if not k.startswith("diag_")}
    cls, valid = topology_targets_from_batch(b)
    # Pairs are (0,1)=O-H_eq (0.96 A, valid 1-2), (0,2)=O-H_stretched (1.22 A, masked!), (1,2)=H-H (masked!)
    assert cls[0].item() == 0 and bool(valid[0].item()) is True
    assert bool(valid[1].item()) is False
    assert bool(valid[2].item()) is False


def test_zbl_switched_smooth_and_zero_outside_cutoff():
    r = torch.tensor([0.5, 0.96, 1.49, 1.50, 2.50], dtype=torch.float64, requires_grad=True)
    zi = torch.tensor([8, 8, 8, 8, 8], dtype=torch.long)
    zj = torch.tensor([1, 1, 1, 1, 1], dtype=torch.long)
    e = zbl_switched_pairs(r, zi, zj, r_cut=1.5)
    assert e[0].item() > e[1].item() > e[2].item() > 0.0
    assert e[3].item() == 0.0 and e[4].item() == 0.0
    (g,) = torch.autograd.grad(e.sum(), r, create_graph=True)
    assert torch.isfinite(g).all()
    assert g[0].item() < 0.0
    assert g[3].item() == 0.0 and g[4].item() == 0.0
    (g2,) = torch.autograd.grad(g.sum(), r)
    assert torch.isfinite(g2).all()


def test_continuous_dimer_batch_and_sapt_targets():
    z = torch.tensor([11, 8, 1, 1, 8, 1, 1, 8, 1, 1], dtype=torch.long)
    R = torch.tensor([
        [0.0, 0.0, 0.0],
        [2.4, 0.0, 0.0], [3.36, 0.0, 0.0], [2.16, 0.93, 0.0],
        [0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0],
        [2.9, 0.0, 0.0], [3.86, 0.0, 0.0], [2.66, 0.93, 0.0],
    ], dtype=torch.float64)
    nat = torch.tensor([[1, 3], [3, 3]], dtype=torch.long)
    q_ab = torch.tensor([[1.0, 0.0], [0.0, 0.0]], dtype=torch.float64)
    b, is_b, q_a = continuous_dimer_batch(z, R, nat, q_ab, r_cut=4.5)
    assert torch.equal(b["monomer"], b["atom_dimer"])
    assert torch.allclose(b["monomer_charge"], torch.tensor([1.0, 0.0], dtype=torch.float64))
    assert torch.equal(is_b, torch.tensor([False, True, True, True, False, False, False, True, True, True]))
    assert torch.allclose(q_a, torch.tensor([1.0, 0.0], dtype=torch.float64))
    model = _make_ff4(perturb_zero_heads=True)
    phys = model.forward_physics(b)
    sapt = model.sapt_readout_q9a(phys, b, is_b)
    cls, valid = topology_targets_from_batch(b, phys["topo_pair_idx"], atom_is_b=is_b)
    assert sapt["pred"].shape == (2, 4)
    assert torch.isfinite(sapt["pred"]).all()
    assert valid.any()
    # Cross pairs in Na+...H2O (atom 0 to 1,2,3) must be labeled inter (class 3)
    near_i = b["ai"][phys["topo_pair_idx"]]
    near_j = b["aj"][phys["topo_pair_idx"]]
    cross_near = is_b[near_i] != is_b[near_j]
    assert (cls[cross_near] == 3).all()


def test_trainer_plugin_and_exact_interrupt_resume(tmp_path):
    train = [_dimer_record(sep=2.8 + 0.1 * (k % 3), seed=10 + k) for k in range(6)]
    val = [_dimer_record(sep=3.0, seed=100 + k, subset="val__toy") for k in range(2)]
    cfg = TrainConfig(
        epochs=2, lr=1e-3, warmup_steps=1, max_atoms=18, max_pairs=None,
        max_structures=2, r_cut=5.0, seed=0, log_every=1, ckpt_every=2,
    )
    lc = LossConfig(w_forces=1.0, w_energy=0.1)

    def make_trainer(out_dir, stop_at=None):
        m = _make_ff4(double=True)
        tr = Trainer(m, train, val, None, out_dir, cfg, lc, "cpu")
        if stop_at is not None:
            def hook(rec):
                if rec.get("step") == stop_at:
                    tr._stop = True
            tr.log_fn = hook
        tr.resume(out_dir / "last.pt")
        return tr

    full = make_trainer(tmp_path / "full")
    assert full.fit() == "done"

    part = make_trainer(tmp_path / "res", stop_at=full.steps_per_epoch + 1)
    assert part.fit() == "interrupted"
    resumed = make_trainer(tmp_path / "res")
    assert resumed.fit() == "done"

    for (k, v), (_, w) in zip(
        full.model.state_dict().items(), resumed.model.state_dict().items()
    ):
        assert torch.allclose(v, w, atol=1e-11), f"mismatch on {k}"


def test_vectorized_topology_targets_matches_numpy_reference():
    """Batched tensor hop-matrix must match the reference CPU NumPy solver
    bit-for-bit across neutral, ionic, stretched-bond, and SAPT dimer batches."""
    ethane_z = np.array([6, 6, 1, 1, 1, 1, 1, 1], dtype=np.int64)
    ethane_R = np.array([
        [0.0, 0.0, 0.0], [1.53, 0.0, 0.0],
        [-0.39, 1.03, 0.0], [-0.39, -0.51, 0.89], [-0.39, -0.51, -0.89],
        [1.92, -1.03, 0.0], [1.92, 0.51, 0.89], [1.92, 0.51, -0.89],
    ])
    stretched_R = np.array([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [0.0, 1.22, 0.0]])
    recs = [
        _dimer_record(sep=2.8, seed=1),
        _ion_water_record(z_ion=11, charge=1, sep=2.4),
        {"atomic_numbers": ethane_z, "positions": ethane_R, "charge": 0, "multiplicity": 1,
         "energy": 0.0, "forces": np.zeros_like(ethane_R), "source": "toy", "theory": "PBE0+MBD", "subset": "train__toy"},
        {"atomic_numbers": WATER[0], "positions": stretched_R, "charge": 0, "multiplicity": 1,
         "energy": 0.0, "forces": np.zeros_like(stretched_R), "source": "toy", "theory": "PBE0+MBD", "subset": "train__toy"},
    ]
    b = tb.batch_from_records(recs, r_cut=4.5)
    for pair_idx in (None, b["pair_near_idx"]):
        cls_t, val_t = topology_targets_from_batch(b, pair_idx)
        cls_np, val_np = _topology_targets_numpy(b, pair_idx, None, (0.90, 1.15))
        assert torch.equal(cls_t, cls_np)
        assert torch.equal(val_t, val_np)

    # Also test SAPT dimer mode with both normal separation and a colliding cross-pair
    z = torch.tensor([11, 8, 1, 1, 8, 1, 1, 8, 1, 1], dtype=torch.long)
    R = torch.tensor([
        [0.0, 0.0, 0.0],
        [2.4, 0.0, 0.0], [3.36, 0.0, 0.0], [2.16, 0.93, 0.0],
        [0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0],
        [1.30, 0.0, 0.0], [2.26, 0.0, 0.0], [1.06, 0.93, 0.0],  # close O...O collision
    ], dtype=torch.float64)
    bd, is_b, _ = continuous_dimer_batch(
        z, R, torch.tensor([[1, 3], [3, 3]]), torch.tensor([[1.0, 0.0], [0.0, 0.0]]), r_cut=4.5
    )
    for pair_idx in (None, bd["pair_near_idx"]):
        cls_t, val_t = topology_targets_from_batch(bd, pair_idx, atom_is_b=is_b)
        cls_np, val_np = _topology_targets_numpy(bd, pair_idx, is_b, (0.90, 1.15))
        assert torch.equal(cls_t, cls_np)
        assert torch.equal(val_t, val_np)


def test_deduplicated_fast_near_and_mon_layout_match_fallback_exact():
    """Fast deduplicated TopologyHead path (pair_near_idx + edges_r_cut) and
    precomputed sapt_monomer_layout must match fallback paths to machine precision."""
    model = _make_ff4(elst_screen="topo", use_nlh=True, perturb_zero_heads=True)
    recs = [_dimer_record(sep=2.8, seed=11), _ion_water_record(z_ion=11, charge=1, sep=2.5)]
    b_fast = tb.batch_from_records(recs, r_cut=4.5)
    b_slow = {k: v for k, v in b_fast.items() if k not in ("pair_near_idx", "edges_r_cut")}

    out_fast = energy_and_forces(model, b_fast, create_graph=True)
    loss_fast = (out_fast["forces"] ** 2).mean() + (out_fast["energy"] ** 2).mean()
    loss_fast.backward()
    grads_fast = {k: p.grad.detach().clone() for k, p in model.named_parameters() if p.grad is not None}

    model.zero_grad(set_to_none=True)
    out_slow = energy_and_forces(model, b_slow, create_graph=True)
    loss_slow = (out_slow["forces"] ** 2).mean() + (out_slow["energy"] ** 2).mean()
    loss_slow.backward()
    grads_slow = {k: p.grad.detach().clone() for k, p in model.named_parameters() if p.grad is not None}

    assert torch.allclose(out_fast["energy"], out_slow["energy"], atol=1e-12, rtol=1e-12)
    assert torch.allclose(out_fast["forces"], out_slow["forces"], atol=1e-11, rtol=1e-11)
    assert torch.allclose(out_fast["dipole_eA"], out_slow["dipole_eA"], atol=1e-12)
    assert torch.allclose(out_fast["topo_logits_near"], out_slow["topo_logits_near"], atol=1e-12)
    for k in grads_slow:
        assert torch.allclose(grads_fast[k], grads_slow[k], atol=1e-10, rtol=1e-10), f"grad mismatch {k}"

    # Verify precomputed sapt_monomer_layout matches inline sapt_readout_q9a
    b_d = tb.batch_from_records([_dimer_record(sep=2.9, seed=3)], r_cut=4.5)
    is_b = torch.tensor([False, False, False, True, True, True])
    with torch.no_grad():
        phys = model.forward_physics(b_d)
        s_inline = model.sapt_readout_q9a(phys, b_d, is_b)
        ml = sapt_monomer_layout(b_d, is_b)
        s_pre = model.sapt_readout_q9a(phys, b_d, is_b, mon_layout=ml)
    assert torch.allclose(s_inline["pred"], s_pre["pred"], atol=1e-13)
    assert torch.allclose(s_inline["q_a"], s_pre["q_a"], atol=1e-14)


def test_table2d_forces_sapt_and_2nd_order_grads_match_exact():
    """kernel_mode='table2d' must match 'exact' on energies, forces, SAPT,
    and 2nd-order force-loss parameter gradients."""
    m_ex = _make_ff4(elst_screen="topo", use_nlh=True, perturb_zero_heads=True)
    m_2d = _make_ff4(elst_screen="topo", use_nlh=True, perturb_zero_heads=True)
    m_2d.kernel_mode = "table2d"

    b = tb.batch_from_records([_dimer_record(sep=2.85, seed=6)], r_cut=4.5)
    is_b = torch.tensor([False, False, False, True, True, True])

    o_ex = energy_and_forces(m_ex, b, create_graph=True)
    ((o_ex["forces"] ** 2).mean() + (o_ex["energy"] ** 2).mean()).backward()
    o_2d = energy_and_forces(m_2d, b, create_graph=True)
    ((o_2d["forces"] ** 2).mean() + (o_2d["energy"] ** 2).mean()).backward()

    assert torch.allclose(o_2d["energy"], o_ex["energy"], atol=1e-7, rtol=1e-7)
    assert torch.allclose(o_2d["forces"], o_ex["forces"], atol=1e-6, rtol=1e-6)
    for (k, p_ex), (_, p_2d) in zip(m_ex.named_parameters(), m_2d.named_parameters()):
        if p_ex.grad is not None and p_ex.grad.norm().item() > 1e-6:
            rel = (p_2d.grad - p_ex.grad).norm().item() / p_ex.grad.norm().item()
            assert rel < 1e-4, f"table2d 2nd-order grad rel diff {rel:.2e} on {k}"

    with torch.no_grad():
        s_ex = m_ex.sapt_readout_q9a(m_ex.forward_physics(b), b, is_b)["pred"]
        s_2d = m_2d.sapt_readout_q9a(m_2d.forward_physics(b), b, is_b)["pred"]
    assert torch.allclose(s_2d, s_ex, atol=1e-6, rtol=1e-6)


def test_pack_records_bucketed_reduces_slot_padding_and_preserves_records():
    rng_data = np.random.default_rng(0)
    sizes = [3] * 30 + [12] * 20 + [40] * 10
    recs = [{"atomic_numbers": np.ones(n, dtype=np.int64), "id": i}
            for i, n in enumerate(rng_data.permutation(sizes))]

    c_rand = list(pack_records(recs, max_atoms=60, max_pairs=2000, max_structures=12))
    c_b0 = pack_records_bucketed(recs, max_atoms=60, max_pairs=2000, max_structures=12,
                                 rng=np.random.default_rng(42), size_jitter=0.15)
    c_b0_rep = pack_records_bucketed(recs, max_atoms=60, max_pairs=2000, max_structures=12,
                                     rng=np.random.default_rng(42), size_jitter=0.15)
    c_b1 = pack_records_bucketed(recs, max_atoms=60, max_pairs=2000, max_structures=12,
                                 rng=np.random.default_rng(43), size_jitter=0.15)

    # Exact record conservation & determinism
    assert sorted(r["id"] for c in c_b0 for r in c) == list(range(len(recs)))
    assert [[r["id"] for r in c] for c in c_b0] == [[r["id"] for r in c] for c in c_b0_rep]
    assert [[r["id"] for r in c] for c in c_b0] != [[r["id"] for r in c] for c in c_b1]

    # Strict reduction in dense slot cost sum(len(c) * m_max^3)
    slot_cost = lambda chunks: sum(len(c) * max(len(r["atomic_numbers"]) for r in c) ** 3 for c in chunks)
    assert slot_cost(c_b0) < 0.5 * slot_cost(c_rand)


def test_compiled_ff4_modular_blocks_dynamic_shapes_match_eager():
    """Modular CompiledFF4 must compile its 6 compute blocks with zero graph
    breaks and zero recompiles across varying shapes, match eager on 1st-order
    forces and Q9(A) SAPT + gradients, and fall back cleanly for 2nd-order
    force training and single-atom batches."""
    from torch._dynamo.utils import counters

    model = _make_ff4(elst_screen="topo", use_nlh=True, perturb_zero_heads=True)
    model.kernel_mode = "table2d"

    b1 = tb.batch_from_records([_dimer_record(sep=2.8, seed=1), _dimer_record(sep=3.1, seed=2)], r_cut=4.5)
    b2 = tb.batch_from_records([_dimer_record(sep=2.9, seed=3), _ion_water_record(z_ion=11, charge=1, sep=2.5), _dimer_record(sep=3.2, seed=4)], r_cut=4.5)
    # Warm 2D tables in eager before compiling
    with torch.no_grad():
        model(b1)

    torch._dynamo.reset()
    counters.clear()
    cmodel = compile_ff4(model, backend="eager")

    # 1. 1st-order forces (exact_2nd_order=False) across two shapes: 6 block graphs, 0 recompiles on b2
    for idx, bb in enumerate((b1, b2)):
        R_e = bb["R"].detach().clone().requires_grad_(True)
        o_e = model({**bb, "R": R_e}, exact_2nd_order=False)
        (g_e,) = torch.autograd.grad(o_e["energy"].sum(), R_e, create_graph=False)

        R_c = bb["R"].detach().clone().requires_grad_(True)
        o_c = cmodel({**bb, "R": R_c}, exact_2nd_order=False)
        (g_c,) = torch.autograd.grad(o_c["energy"].sum(), R_c, create_graph=False)

        assert torch.allclose(o_c["energy"], o_e["energy"], atol=1e-12, rtol=1e-12)
        assert torch.allclose(-g_c, -g_e, atol=1e-11, rtol=1e-11)
        assert torch.allclose(o_c["dipole_eA"], o_e["dipole_eA"], atol=1e-12)
        if idx == 0:
            n_graphs_1 = counters["stats"]["unique_graphs"]
            assert n_graphs_1 == 6
        else:
            assert counters["stats"]["unique_graphs"] == n_graphs_1

    # 2. 2nd-order force-loss backprop automatically routes to eager without crashing
    model.zero_grad(set_to_none=True)
    o_e2 = energy_and_forces(model, b1, create_graph=True)
    ((o_e2["forces"] ** 2).mean() + (o_e2["energy"] ** 2).mean()).backward()
    g2_e = {k: p.grad.detach().clone() for k, p in model.named_parameters() if p.grad is not None}

    model.zero_grad(set_to_none=True)
    o_c2 = energy_and_forces(cmodel, b1, create_graph=True)
    ((o_c2["forces"] ** 2).mean() + (o_c2["energy"] ** 2).mean()).backward()
    for k, ge in g2_e.items():
        gc = dict(model.named_parameters())[k].grad
        assert torch.allclose(gc, ge, atol=1e-11, rtol=1e-11), f"2nd-order grad mismatch {k}"

    # 3. Single-atom probe (E=0, P=0) bypasses compiled blocks cleanly with zero recompiles
    ion_rec = {
        "atomic_numbers": np.array([11], dtype=np.int64),
        "positions": np.zeros((1, 3)),
        "charge": 1, "multiplicity": 1, "energy": 0.0, "forces": np.zeros((1, 3)),
        "source": "toy", "theory": "PBE0+MBD", "subset": "probe__ion",
    }
    b_ion = tb.batch_from_records([ion_rec], r_cut=4.5)
    with torch.no_grad():
        assert torch.allclose(cmodel(b_ion)["energy"], model(b_ion)["energy"], atol=1e-13)
    assert counters["stats"]["unique_graphs"] == n_graphs_1

    # 4. Q9(A) SAPT forward + 1st-order parameter backward across varying dimer shapes (0 recompiles on bs2)
    z = torch.tensor([8, 1, 1] * 8, dtype=torch.long)
    rng = np.random.default_rng(9)
    R = torch.as_tensor(rng.standard_normal((24, 3)) * 1.8, dtype=torch.float64)
    bs1, isb1, _ = continuous_dimer_batch(z[:15], R[:15], torch.tensor([[3, 3], [3, 6]]), torch.zeros(2, 2), r_cut=4.5)
    bs2, isb2, _ = continuous_dimer_batch(z, R, torch.tensor([[3, 3], [3, 6], [3, 6]]), torch.zeros(3, 2), r_cut=4.5)
    for idx, (bs, isb) in enumerate(((bs1, isb1), (bs2, isb2))):
        ml = sapt_monomer_layout(bs, isb)
        model.zero_grad(set_to_none=True)
        s_e = model.sapt_readout_q9a(model.forward_physics(bs), bs, isb, mon_layout=ml)
        (s_e["pred"].pow(2).mean() + s_e["q_a"].pow(2).mean()).backward()
        gs_e = {k: p.grad.detach().clone() for k, p in model.named_parameters() if p.grad is not None}

        model.zero_grad(set_to_none=True)
        s_c = cmodel.forward_sapt(bs, isb, mon_layout=ml)
        (s_c["pred"].pow(2).mean() + s_c["q_a"].pow(2).mean()).backward()
        assert torch.allclose(s_c["pred"], s_e["pred"], atol=1e-12, rtol=1e-12)
        assert torch.allclose(s_c["q_a"], s_e["q_a"], atol=1e-13)
        for k, ge in gs_e.items():
            gc = dict(model.named_parameters())[k].grad
            assert torch.allclose(gc, ge, atol=1e-10, rtol=1e-10), f"SAPT grad mismatch {k}"
        if idx == 0:
            n_graphs_sapt = counters["stats"]["unique_graphs"]
        else:
            assert counters["stats"]["unique_graphs"] == n_graphs_sapt

    # 5. Single-dimer (n=1) batch bypasses compiled blocks cleanly with zero recompiles
    bs_one, isb_one, _ = continuous_dimer_batch(
        z[:6], R[:6], torch.tensor([[3, 3]]), torch.zeros(1, 2), r_cut=4.5
    )
    ml_one = sapt_monomer_layout(bs_one, isb_one)
    s_one_e = model.sapt_readout_q9a(model.forward_physics(bs_one), bs_one, isb_one, mon_layout=ml_one)
    s_one_c = cmodel.forward_sapt(bs_one, isb_one, mon_layout=ml_one)
    assert torch.allclose(s_one_c["pred"], s_one_e["pred"], atol=1e-12, rtol=1e-12)
    assert counters["stats"]["unique_graphs"] == n_graphs_sapt

    # 6. Compiled 2nd-order TE energy + forces (modular VJP under aot_eager so
    # aot_autograd backward dynamic-shape guards are exercised too) matches eager
    # on E, F, and all 2nd-order param grads with zero recompiles across shapes
    torch._dynamo.reset()
    counters.clear()
    cmodel_2nd = compile_ff4(model, backend="aot_eager")
    for idx, bb in enumerate((b1, b2)):
        model.zero_grad(set_to_none=True)
        o_e2 = energy_and_forces(model, bb, create_graph=True)
        ((o_e2["forces"] ** 2).mean() + (o_e2["energy"] ** 2).mean() + (o_e2["topo_logits_near"] ** 2).mean()).backward()
        g2_e = {k: p.grad.detach().clone() for k, p in model.named_parameters() if p.grad is not None}

        model.zero_grad(set_to_none=True)
        o_c2 = cmodel_2nd.forward_te_and_forces(bb, compute_dipole_grad=False)
        ((o_c2["forces"] ** 2).mean() + (o_c2["energy"] ** 2).mean() + (o_c2["topo_logits_near"] ** 2).mean()).backward()
        assert torch.allclose(o_c2["energy"], o_e2["energy"], atol=1e-12, rtol=1e-12)
        assert torch.allclose(o_c2["forces"], o_e2["forces"], atol=1e-6, rtol=1e-6)
        assert torch.allclose(o_c2["dipole_eA"], o_e2["dipole_eA"], atol=1e-12)
        for k, ge in g2_e.items():
            gc = dict(model.named_parameters())[k].grad
            assert gc is not None, f"missing compiled 2nd-order grad {k}"
            assert torch.allclose(gc, ge, atol=5e-4, rtol=1e-4), f"compiled 2nd-order grad mismatch {k}: max={(gc - ge).abs().max()}"
        if idx == 0:
            n_graphs_2nd = counters["stats"]["unique_graphs"]
            assert n_graphs_2nd == 9
        else:
            assert counters["stats"]["unique_graphs"] == n_graphs_2nd


def test_norm_cap_float32_second_derivative_no_cancellation():
    """Both ff1 and ff2 norm_cap must match float64 2nd derivatives in float32
    at tiny norms (1e-6..1e-2) where naive tanh(n/rho)/n cancels by >1e5x."""
    from apnet_pt.ff1.trunk import norm_cap as ff1_norm_cap
    from apnet_pt.ff2.model import norm_cap as ff2_norm_cap

    w = torch.tensor([[1.0, 2.0, -1.0]], dtype=torch.float64)
    rho_t = torch.tensor([4.0], dtype=torch.float64)
    for mag in (0.0, 1e-8, 1e-6, 1e-4, 1e-2, 0.5):
        x64 = torch.tensor([[mag, 0.3 * mag, -0.5 * mag]], dtype=torch.float64, requires_grad=True)
        g64 = torch.autograd.grad(ff1_norm_cap(x64, 4.0, (1,)).sum(), x64, create_graph=True)[0]
        h64 = torch.autograd.grad((g64 * w).sum(), x64)[0]

        x32_1 = x64.detach().float().requires_grad_(True)
        g32_1 = torch.autograd.grad(ff1_norm_cap(x32_1, 4.0, (1,)).sum(), x32_1, create_graph=True)[0]
        h32_1 = torch.autograd.grad((g32_1 * w.float()).sum(), x32_1)[0]
        assert torch.allclose(h32_1.double(), h64, atol=1e-6, rtol=1e-5), f"ff1 norm_cap mag={mag}: {h32_1} vs {h64}"

        x32_2 = x64.detach().float().unsqueeze(-1).requires_grad_(True)
        g32_2 = torch.autograd.grad(ff2_norm_cap(x32_2, rho_t.float(), (1,)).sum(), x32_2, create_graph=True)[0]
        h32_2 = torch.autograd.grad((g32_2 * w.float().unsqueeze(-1)).sum(), x32_2)[0].squeeze(-1)
        assert torch.allclose(h32_2.double(), h64, atol=1e-6, rtol=1e-5), f"ff2 norm_cap mag={mag}: {h32_2} vs {h64}"


def test_ff1_layer_forward_undirected_matches_forward_2nd_order():
    """FF1Layer.forward_undirected matches directed forward across forward,
    1st-order backward, and 2nd-order dR -> param grads to machine precision."""
    from apnet_pt.ff1.trunk import FF1Layer, GaussianRBF, f_cut

    torch.manual_seed(23)
    F_dim, C, n_rbf, r_cut = 24, 6, 12, 4.5
    layer = FF1Layer(n_feat=F_dim, n_chan=C, n_rbf=n_rbf, rho=4.0).double()
    rbf_mod = GaussianRBF(n_rbf, r_cut).double()
    N = 10
    R0 = torch.randn(N, 3, dtype=torch.float64) * 1.8
    dist = (R0[:, None, :] - R0[None, :, :]).norm(dim=-1)
    while (dist + torch.eye(N, dtype=torch.float64) * 10.0).min() < 0.8:
        R0 = R0 + torch.randn_like(R0) * 0.2
        dist = (R0[:, None, :] - R0[None, :, :]).norm(dim=-1)
    mask_u = (dist < r_cut) & (torch.arange(N)[:, None] < torch.arange(N)[None, :])
    i_u, j_u = mask_u.nonzero(as_tuple=True)
    src = torch.cat([i_u, j_u])
    dst = torch.cat([j_u, i_u])

    h0 = torch.randn(N, F_dim, dtype=torch.float64)
    u0 = torch.randn(N, 3, C, dtype=torch.float64)
    Q0 = torch.randn(N, 3, 3, C, dtype=torch.float64)
    Q0 = 0.5 * (Q0 + Q0.transpose(-3, -2))
    tr = Q0[:, 0, 0] + Q0[:, 1, 1] + Q0[:, 2, 2]
    Q0 = Q0 - (tr[:, None, None, :] / 3.0) * torch.eye(3, dtype=torch.float64)[None, :, :, None]

    def _geom(R, s, d):
        dr = R[d] - R[s]
        r = torch.sqrt((dr * dr).sum(-1) + 1e-12)
        return dr / r[:, None], rbf_mod(r), f_cut(r, r_cut)

    R1, R2 = R0.clone().requires_grad_(True), R0.clone().requires_grad_(True)
    h1, h2 = h0.clone().requires_grad_(True), h0.clone().requires_grad_(True)
    u1, u2 = u0.clone().requires_grad_(True), u0.clone().requires_grad_(True)
    Q1, Q2 = Q0.clone().requires_grad_(True), Q0.clone().requires_grad_(True)

    rt1, rbf1, fc1 = _geom(R1, src, dst)
    rt2, rbf2, fc2 = _geom(R2, i_u, j_u)
    ho1, uo1, Qo1 = layer(h1, u1, Q1, src, dst, rt1, rbf1, fc1)
    ho2, uo2, Qo2 = layer.forward_undirected(h2, u2, Q2, i_u, j_u, rt2, rbf2, fc2)
    assert torch.allclose(ho2, ho1, atol=1e-13, rtol=1e-13)
    assert torch.allclose(uo2, uo1, atol=1e-13, rtol=1e-13)
    assert torch.allclose(Qo2, Qo1, atol=1e-13, rtol=1e-13)

    wh, wu, wQ = torch.randn_like(ho1), torch.randn_like(uo1), torch.randn_like(Qo1)
    g1 = torch.autograd.grad((ho1 * wh).sum() + (uo1 * wu).sum() + (Qo1 * wQ).sum(), [R1, h1, u1, Q1], create_graph=True)
    g2 = torch.autograd.grad((ho2 * wh).sum() + (uo2 * wu).sum() + (Qo2 * wQ).sum(), [R2, h2, u2, Q2], create_graph=True)
    for a, b in zip(g1, g2):
        assert torch.allclose(b, a, atol=1e-12, rtol=1e-12)

    wR = torch.randn_like(R1)
    p1 = torch.autograd.grad((g1[0] * wR).sum(), list(layer.parameters()), allow_unused=True)
    p2 = torch.autograd.grad((g2[0] * wR).sum(), list(layer.parameters()), allow_unused=True)
    for a, b in zip(p1, p2):
        assert (a is None) == (b is None)
        if a is not None:
            assert torch.allclose(b, a, atol=1e-11, rtol=1e-11)


def test_elst_point_pairs_and_isotropic_polarization_match_full():
    """Exact point-limit electrostatics matches table2d for x > 40, and 1D isotropic
    sqrt_alpha polarization matches full (N, 3, 3) polarization through autograd."""
    torch.manual_seed(31)
    P = 24
    # Distance r in bohr with beta >= 2.0 so x = beta * r >= 44 > X_TAB=40
    r = torch.linspace(22.0, 35.0, P, dtype=torch.float64, requires_grad=True)
    rhat = torch.randn(P, 3, dtype=torch.float64)
    rhat = rhat / rhat.norm(dim=-1, keepdim=True)
    zi = torch.full((P,), 6.0, dtype=torch.float64)
    zj = torch.full((P,), 8.0, dtype=torch.float64)
    nci = torch.full((P,), 2.0, dtype=torch.float64)
    ncj = torch.full((P,), 2.0, dtype=torch.float64)
    qi = torch.randn(P, dtype=torch.float64) * 0.4
    qj = torch.randn(P, dtype=torch.float64) * 0.4
    ni = zi - nci - qi
    nj = zj - ncj - qj
    bci = torch.full((P,), 6.0, dtype=torch.float64)
    bcj = torch.full((P,), 8.0, dtype=torch.float64)
    bi = torch.full((P,), 2.1, dtype=torch.float64)
    bj = torch.full((P,), 2.3, dtype=torch.float64)
    Mi = torch.randn(P, 3, dtype=torch.float64) * 0.3
    Mj = torch.randn(P, 3, dtype=torch.float64) * 0.3
    Ti = torch.randn(P, 3, 3, dtype=torch.float64) * 0.2
    Ti = 0.5 * (Ti + Ti.transpose(-1, -2))
    Ti = Ti - Ti.diagonal(dim1=-2, dim2=-1).sum(-1, keepdim=True).unsqueeze(-1) / 3.0 * torch.eye(3, dtype=torch.float64)
    Tj = torch.randn(P, 3, 3, dtype=torch.float64) * 0.2
    Tj = 0.5 * (Tj + Tj.transpose(-1, -2))
    Tj = Tj - Tj.diagonal(dim1=-2, dim2=-1).sum(-1, keepdim=True).unsqueeze(-1) / 3.0 * torch.eye(3, dtype=torch.float64)

    src_i = {
        "q": qi, "z": zi, "nc": nci, "n": ni, "bc": bci, "b": bi,
        "bs": torch.stack([bi, bi], 1),
        "M": torch.stack([Mi, torch.zeros_like(Mi)], 1),
        "T": torch.stack([Ti, torch.zeros_like(Ti)], 1),
    }
    src_j = {
        "q": qj, "z": zj, "nc": ncj, "n": nj, "bc": bcj, "b": bj,
        "bs": torch.stack([bj, bj], 1),
        "M": torch.stack([Mj, torch.zeros_like(Mj)], 1),
        "T": torch.stack([Tj, torch.zeros_like(Tj)], 1),
    }
    e_tab = physics.elst_pairs_single(r, rhat, src_i, src_j, mode="table2d")
    e_pt = physics.elst_point_pairs_single(r, rhat, qi, qj, Mi, Mj, Ti, Tj)
    assert torch.allclose(e_pt, e_tab, atol=1e-13, rtol=1e-13)
    (g_tab,) = torch.autograd.grad(e_tab.sum(), (r,), retain_graph=True)
    (g_pt,) = torch.autograd.grad(e_pt.sum(), (r,))
    assert torch.allclose(g_pt, g_tab, atol=1e-13, rtol=1e-13)

    # Isotropic 1D sqrt_alpha polarization fast path vs full (N, 3, 3) tensor path
    b_pol = tb.batch_from_records(
        [_dimer_record(sep=2.8, seed=1), _dimer_record(sep=3.2, seed=2)],
        r_cut=4.5,
    )
    N = b_pol["z"].shape[0]
    R_b = (b_pol["R"] / 0.529177210903).detach().clone().requires_grad_(True)
    s_iso = torch.rand(N, dtype=torch.float64) * 1.2 + 0.6
    s_mat = s_iso[:, None, None] * torch.eye(3, dtype=torch.float64)[None, :, :]
    beta_p = torch.full((N,), 1.5, dtype=torch.float64)
    fp = torch.randn(N, 3, dtype=torch.float64) * 0.05

    e_mat, p_mat = physics.polarization(
        R_b, s_mat, beta_p, fp, b_pol, mode="table2d", check_spd=True, exact_2nd_order=True
    )
    e_iso, p_iso = physics.polarization(
        R_b, s_iso, beta_p, fp, b_pol, mode="table2d", check_spd=True, exact_2nd_order=True
    )
    assert torch.allclose(e_iso, e_mat, atol=1e-13, rtol=1e-13)
    assert torch.allclose(p_iso, p_mat, atol=1e-13, rtol=1e-13)
    (gr_mat,) = torch.autograd.grad(e_mat.sum(), (R_b,), retain_graph=True)
    (gr_iso,) = torch.autograd.grad(e_iso.sum(), (R_b,))
    assert torch.allclose(gr_iso, gr_mat, atol=1e-12, rtol=1e-12)


def test_ff4_point_x_range_split_and_noce_compiled_parity():
    """FF4FullEnergy with use_charge_embed=False and point_x=26 matches exact X_TAB=40
    across short- and long-range pairs in both eager and compiled 2nd-order modes."""
    torch.manual_seed(41)
    model = _make_ff4(elst_screen="topo", use_nlh=True, double=True, perturb_zero_heads=True)
    model.kernel_mode = "table2d"
    model.use_charge_embed = False
    b = tb.batch_from_records(
        [_dimer_record(sep=18.0, seed=1), _dimer_record(sep=2.8, seed=2)],
        r_cut=4.5,
    )

    model.point_x = None
    o_exact = energy_and_forces(model, b, create_graph=False)
    model.point_x = 26.0
    o_pt = energy_and_forces(model, b, create_graph=False)
    assert torch.allclose(o_pt["energy"], o_exact["energy"], atol=1e-4, rtol=1e-5)
    assert torch.allclose(o_pt["forces"], o_exact["forces"], atol=1e-4, rtol=1e-5)

    torch._dynamo.reset()
    cmodel = compile_ff4(model, backend="aot_eager")
    o_c = cmodel.forward_te_and_forces(b, compute_dipole_grad=False)
    assert torch.allclose(o_c["energy"], o_pt["energy"], atol=1e-12, rtol=1e-12)
    assert torch.allclose(o_c["forces"], o_pt["forces"], atol=1e-6, rtol=1e-6)


def test_so3lr_q_local_spectator_invariance_and_compiled_qeq_grad_parity():
    """qeq_prior='so3lr_q_local' + qeq_eta_log_cap gives strictly local q_unc & eta
    (invariant to distant charged/neutral spectators), bounded eta, exact charge
    conservation, and eager == compiled 2nd-order gradients through chi & eta_qeq."""
    torch.manual_seed(53)
    model = _make_ff4(
        elst_screen="topo",
        use_nlh=True,
        double=True,
        qeq_prior="so3lr_q_local",
        perturb_zero_heads=True,
    )
    model.qeq = GlobalQEqLayer(
        n_feat=model.n_feat, prior="so3lr_q_local", eta_log_cap=4.6
    ).to(model.trunk_dtype)
    with torch.no_grad():
        for p in model.qeq.parameters():
            p.normal_(0.0, 0.25)
    model.use_charge_embed = False
    model.kernel_mode = "table2d"
    model.point_x = 26.0

    # 1. Strict locality of q_unc = -chi/eta and eta_qeq when adding a distant Na+ ion (50 A away)
    w_only = _dimer_record(sep=2.9, seed=7)
    w_plus_ion = {
        **w_only,
        "atomic_numbers": np.concatenate([w_only["atomic_numbers"], np.array([11], dtype=np.int64)]),
        "positions": np.concatenate([w_only["positions"], np.array([[50.0, 0.0, 0.0]])], axis=0),
        "charge": 1,
        "forces": np.zeros((len(w_only["atomic_numbers"]) + 1, 3)),
    }
    b_w = tb.batch_from_records([w_only], r_cut=4.5)
    b_wi = tb.batch_from_records([w_plus_ion], r_cut=4.5)
    with torch.no_grad():
        o_w = model(b_w)
        o_wi = model(b_wi)
    n_w = len(w_only["atomic_numbers"])
    qunc_w = -o_w["chi"] / o_w["eta_qeq"]
    qunc_wi = -o_wi["chi"][:n_w] / o_wi["eta_qeq"][:n_w]
    assert torch.allclose(qunc_wi, qunc_w, atol=1e-13, rtol=1e-13)
    assert torch.allclose(o_wi["eta_qeq"][:n_w], o_w["eta_qeq"], atol=1e-13, rtol=1e-13)
    assert float(o_wi["eta_qeq"].min()) >= math.exp(-4.6) - 1e-12
    assert float(o_wi["eta_qeq"].max()) <= math.exp(4.6) + 1e-12
    assert abs(float(o_wi["q"].sum()) - 1.0) < 1e-13

    # 2. Eager vs compiled 2nd-order gradient parity when loss includes chi & eta_qeq
    b = tb.batch_from_records(
        [_dimer_record(sep=2.9, seed=1), _ion_water_record(z_ion=11, charge=1, sep=2.6)],
        r_cut=4.5,
    )

    def _loss_with_qeq(out_d: dict) -> torch.Tensor:
        qunc = -out_d["chi"] / out_d["eta_qeq"]
        inv_eta = 1.0 / out_d["eta_qeq"]
        q_sum_s = qunc.new_zeros(2).index_add(0, b["atom_dimer"], qunc)
        c_sum_s = inv_eta.new_zeros(2).index_add(0, b["atom_dimer"], inv_eta)
        l_qunc = ((q_sum_s - b["monomer_charge"]) ** 2).mean()
        # Synthetic cross-structure QEq loss exercising eta_qeq gradient directly
        lam_pair = (b["monomer_charge"].sum() - q_sum_s.sum()) / c_sum_s.sum()
        q0_pair = q_sum_s[0] + c_sum_s[0] * lam_pair
        l_asym = (q0_pair - b["monomer_charge"][0]) ** 2
        return out_d["energy"].sum() + (out_d["forces"] ** 2).mean() + 2.0 * l_qunc + 2.0 * l_asym

    model.zero_grad(set_to_none=True)
    o_e = energy_and_forces(model, b, create_graph=True)
    _loss_with_qeq(o_e).backward()
    g_eager = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}

    torch._dynamo.reset()
    cmodel = compile_ff4(model, backend="aot_eager")
    model.zero_grad(set_to_none=True)
    o_c = cmodel.forward_te_and_forces(b, compute_dipole_grad=False)
    _loss_with_qeq(o_c).backward()
    g_comp = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}

    assert set(g_eager) == set(g_comp)
    for name in g_eager:
        assert torch.allclose(g_comp[name], g_eager[name], atol=1e-7, rtol=1e-6), f"grad mismatch on {name}"


@pytest.mark.parametrize("signed_eta", [False, True])
def test_topo_bond_flow_and_signed_eta_conservation_fd_and_compiled_parity(signed_eta):
    """Wave G: topology-gated covalent bond-flow (+ optional signed hardness) satisfies:
    1) Exact zero net bond-flow sum on every separated neutral molecule (no 1/N drift),
    2) Exact charge conservation across neutral/cation/anion/bare-ion structures,
    3) Exact fast_near=True vs fast_near=False parity (<1e-13),
    4) Strict distant-spectator locality of q_unc & eta_qeq (<1e-13),
    5) Analytic forces match central finite differences (<1e-5),
    6) Eager vs compiled all_2nd 2nd-order gradient parity through chi & eta_qeq."""
    torch.manual_seed(67 if not signed_eta else 71)
    model = _make_ff4(
        elst_screen="topo",
        use_nlh=True,
        double=True,
        qeq_prior="topo_bond_flow",
        qeq_eta_log_cap=4.6,
        qeq_flow_cap=1.5,
        qeq_signed_eta=signed_eta,
        qeq_signed_eta_tau=0.02,
        perturb_zero_heads=True,
    )
    with torch.no_grad():
        for p in model.qeq.parameters():
            p.normal_(0.0, 0.25)
    model.use_charge_embed = False
    model.kernel_mode = "table2d"
    model.point_x = 26.0

    # 1. Exact zero net bond-flow sum on separated molecules when q_formal == 0
    dimer_far = _dimer_record(sep=12.0, seed=5)
    b_far = tb.batch_from_records([dimer_far], r_cut=4.5)
    with torch.no_grad():
        chi0_bak = model.qeq.chi0.weight.clone()
        chim_bak = [p.clone() for p in model.qeq.chi_mlp.parameters()]
        model.qeq.chi0.weight.zero_()
        for p in model.qeq.chi_mlp.parameters():
            p.zero_()
        o_flow = model(b_far)
        qu_flow, _, _ = GlobalQEqLayer.unpack_qunc_inv_eta(o_flow["chi"], o_flow["eta_qeq"])
        assert qu_flow.abs().max().item() > 1e-4  # bond flow is genuinely non-trivial
        assert abs(float(qu_flow[:3].sum())) < 1e-14
        assert abs(float(qu_flow[3:].sum())) < 1e-14
        model.qeq.chi0.weight.copy_(chi0_bak)
        for p, b_ in zip(model.qeq.chi_mlp.parameters(), chim_bak):
            p.copy_(b_)

    # 2. Exact fast_near=True vs fast_near=False parity + charge conservation (incl. bare ion)
    recs = [
        _dimer_record(sep=2.9, seed=1),
        _ion_water_record(z_ion=11, charge=1, sep=2.6),
        _ion_water_record(z_ion=17, charge=-1, sep=3.1),
        {
            "atomic_numbers": np.array([11], dtype=np.int64),
            "positions": np.array([[0.0, 0.0, 0.0]]),
            "charge": 1,
            "multiplicity": 1,
            "energy": 0.0,
            "forces": np.zeros((1, 3)),
            "source": "toy",
            "theory": "PBE0+MBD",
            "subset": "train__toy",
        },
    ]
    b_fast = tb.batch_from_records(recs, r_cut=4.5)
    b_slow = {k: v for k, v in b_fast.items() if k != "pair_near_idx"}
    with torch.no_grad():
        o_fast = model(b_fast)
        o_slow = model(b_slow)
    assert torch.allclose(o_fast["q"], o_slow["q"], atol=1e-13, rtol=1e-13)
    assert torch.allclose(o_fast["energy"], o_slow["energy"], atol=1e-12, rtol=1e-12)
    q_sum = torch.zeros(len(recs), dtype=torch.float64).index_add(0, b_fast["atom_dimer"], o_fast["q"])
    assert torch.allclose(q_sum, torch.tensor([0.0, 1.0, -1.0, 1.0], dtype=torch.float64), atol=1e-13)
    if signed_eta:
        assert o_fast["eta_qeq"].shape == (b_fast["z"].shape[0], 2)
    else:
        assert o_fast["eta_qeq"].shape == (b_fast["z"].shape[0],)

    # 3. Distant-spectator strict locality (<1e-13)
    w_only = _dimer_record(sep=2.9, seed=7)
    w_plus_ion = {
        **w_only,
        "atomic_numbers": np.concatenate([w_only["atomic_numbers"], np.array([11], dtype=np.int64)]),
        "positions": np.concatenate([w_only["positions"], np.array([[50.0, 0.0, 0.0]])], axis=0),
        "charge": 1,
        "forces": np.zeros((len(w_only["atomic_numbers"]) + 1, 3)),
    }
    with torch.no_grad():
        o_w = model(tb.batch_from_records([w_only], r_cut=4.5))
        o_wi = model(tb.batch_from_records([w_plus_ion], r_cut=4.5))
    nw = len(w_only["atomic_numbers"])
    qu_w, ip_w, in_w = GlobalQEqLayer.unpack_qunc_inv_eta(o_w["chi"], o_w["eta_qeq"])
    qu_wi, ip_wi, in_wi = GlobalQEqLayer.unpack_qunc_inv_eta(o_wi["chi"][:nw], o_wi["eta_qeq"][:nw])
    assert torch.allclose(qu_wi, qu_w, atol=1e-13, rtol=1e-13)
    assert torch.allclose(ip_wi, ip_w, atol=1e-13, rtol=1e-13)
    assert torch.allclose(in_wi, in_w, atol=1e-13, rtol=1e-13)

    # 4. Analytic forces match central finite differences (on charged ion-water complex!)
    b_fd = tb.batch_from_records([_ion_water_record(z_ion=11, charge=1, sep=2.7)], r_cut=4.5)
    o_fd = energy_and_forces(model, b_fd, create_graph=False)
    h_fd = 1e-5
    for atom_idx, axis in ((0, 0), (1, 1), (3, 2)):
        def _e(delta: float) -> float:
            Rm = b_fd["R"].clone()
            Rm[atom_idx, axis] += delta
            with torch.no_grad():
                return float(model({**b_fd, "R": Rm})["energy"].sum().item())
        fd = -(_e(h_fd) - _e(-h_fd)) / (2.0 * h_fd)
        assert o_fd["forces"][atom_idx, axis].item() == pytest.approx(fd, rel=1e-5, abs=1e-6)

    # 5. Eager vs compiled all_2nd 2nd-order gradient parity through chi & eta_qeq
    b_c = tb.batch_from_records(
        [_dimer_record(sep=2.9, seed=1), _ion_water_record(z_ion=11, charge=1, sep=2.6)],
        r_cut=4.5,
    )

    def _loss(out_d: dict) -> torch.Tensor:
        qu, ip, in_ = GlobalQEqLayer.unpack_qunc_inv_eta(out_d["chi"], out_d["eta_qeq"])
        ad = b_c["atom_dimer"]
        S = qu.new_zeros(2).index_add(0, ad, qu)
        Cp = ip.new_zeros(2).index_add(0, ad, ip)
        Cn = in_.new_zeros(2).index_add(0, ad, in_)
        Q = b_c["monomer_charge"]
        dQ = Q.sum() - S.sum()
        sig = torch.sigmoid(dQ / 0.02) if signed_eta else torch.tensor(0.5, dtype=torch.float64)
        Ceff = sig * Cp + (1.0 - sig) * Cn
        q0_p = S[0] + (Ceff[0] / Ceff.sum()) * dQ
        l_ec = (torch.log(out_d["eta_qeq"]).mean()) ** 2
        return (
            out_d["energy"].sum()
            + (out_d["forces"] ** 2).mean()
            + 2.0 * ((S - Q) ** 2).mean()
            + 2.0 * ((q0_p - Q[0]) ** 2)
            + 0.01 * l_ec
        )

    model.zero_grad(set_to_none=True)
    _loss(energy_and_forces(model, b_c, create_graph=True)).backward()
    g_eager = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}

    torch._dynamo.reset()
    cmodel = compile_ff4(model, backend="aot_eager")
    model.zero_grad(set_to_none=True)
    _loss(cmodel.forward_te_and_forces(b_c, compute_dipole_grad=False)).backward()
    g_comp = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}

    assert set(g_eager) == set(g_comp)
    for name in g_eager:
        assert torch.allclose(g_comp[name], g_eager[name], atol=1e-7, rtol=1e-6), f"grad mismatch on {name}"


def _chain4_dimer_with_ion_record() -> dict:
    """Two trans 4-carbon chains (containing 1-2, 1-3, and a 3.92 A 1-4 pair
    beyond r_cut_bond=3.8 A) plus a close non-covalent contact and a Na+ ion."""
    # Trans C-C-C-C zig-zag: bond=1.54 A, angle=109.5 deg -> 1-4 distance ~3.90 A!
    c_chain = np.array([
        [0.000, 0.000, 0.000],
        [1.540, 0.000, 0.000],
        [2.054, 1.452, 0.000],
        [3.594, 1.452, 0.000],
    ], dtype=np.float64)
    # Second chain displaced by 2.9 A along z (close non-covalent contact < 4.5 A)
    c_chain2 = c_chain + np.array([0.2, -0.1, 2.9])
    # Na+ ion at 2.4 A from atom 0
    na_pos = np.array([[-2.4, 0.0, 0.0]])
    z = np.array([6, 6, 6, 6, 6, 6, 6, 6, 11], dtype=np.int64)
    pos = np.concatenate([c_chain, c_chain2, na_pos], axis=0)
    return {
        "atomic_numbers": z,
        "positions": pos,
        "charge": 1,
        "multiplicity": 1,
        "energy": -1.0,
        "forces": np.zeros_like(pos),
        "source": "toy",
        "theory": "PBE0+MBD",
        "subset": "train__toy",
    }


def test_bond_topo_step0_accuracy_symmetry_and_gating():
    """Wave H BondTopoModule achieves 100% step-0 4-class accuracy including
    3.9 A 1-4 pairs beyond r_cut_bond=3.8, excludes NONBONDING Na+, preserves
    O(3) invariance, and drives g_trunk -> 0 on all non-covalent pairs."""
    rec = _chain4_dimer_with_ion_record()
    b = tb.batch_from_records([rec, _dimer_record(sep=2.6, seed=3)], r_cut=4.5)
    bt = BondTopoModule().double()
    near = b["pair_near_idx"]
    i_n, j_n, pdim_n = b["ai"][near], b["aj"][near], b["pair_dimer"][near]
    tgt, _ = topology_targets_from_batch(b, near)

    with torch.no_grad():
        logits, probs, g_trunk = bt(
            b["z"], b["R"], i_n, j_n, pdim_n, b["atom_local"], b["slots"]
        )
    assert torch.allclose(probs.sum(dim=-1), torch.ones_like(g_trunk), atol=1e-12)
    pred = probs.argmax(dim=-1)
    assert torch.equal(pred, tgt), f"pred={pred.tolist()} vs tgt={tgt.tolist()}"
    # Verify all 4 classes are present in this fixture (including 3.9 A 1-4!)
    assert set(tgt.tolist()) == {0, 1, 2, 3}
    assert float(g_trunk[tgt < 3].min()) > 0.95
    assert float(g_trunk[tgt == 3].max()) < 1e-4

    # Strict i <-> j symmetry and O(3) invariance
    q_mat, _ = torch.linalg.qr(torch.randn(3, 3, dtype=torch.float64))
    R_rot = b["R"] @ q_mat.T + torch.tensor([3.1, -2.4, 5.7], dtype=torch.float64)
    with torch.no_grad():
        _, probs_rot, g_rot = bt(
            b["z"], R_rot, j_n, i_n, pdim_n, b["atom_local"], b["slots"]
        )
    assert torch.allclose(probs_rot, probs, atol=1e-12, rtol=1e-12)
    assert torch.allclose(g_rot, g_trunk, atol=1e-12, rtol=1e-12)


def test_wave_h_noncovalent_invariance_and_monotonic_screening():
    """Wave H (bond_graph + covalent_trunk_gate + monotonic screening + learned_23):
    1) Non-covalent neighbor at 2.6 A leaves x, h, and E_phi invariant (<1e-4) and
       aligns supermolecular (S) and interaction (I) energies (<1e-3 kcal/mol).
    2) Monotonic screening enforces pol_field=[0, 0, s14, 1] and 0<=s12<=s13<=s14<=1.
    3) msg_gate_mode='learned_23' pins w_12=1.0 against adapter collapse."""
    torch.manual_seed(83)
    model = _make_ff4(
        elst_screen="topo",
        use_nlh=True,
        double=True,
        topo_mode="bond_graph",
        covalent_trunk_gate=True,
        screen_mode="monotonic",
        msg_gate_mode="learned_23",
        qeq_prior="topo_bond_flow",
        qeq_eta_log_cap=4.6,
        qeq_signed_eta=False,
        use_charge_embed=False,
        perturb_zero_heads=True,
    )
    # 1. Monotonic screening & pinned w_12=1.0 under extreme logits
    with torch.no_grad():
        model.screen_exch_logits.copy_(torch.tensor([5.0, -4.0, 2.0], dtype=torch.float64))
        model.screen_ct_logits.copy_(torch.tensor([-3.0, 4.0, -1.0], dtype=torch.float64))
        model.screen_elst_logits.copy_(torch.tensor([2.0, 2.0, -2.0], dtype=torch.float64))
        model.screen_pol_logits.copy_(torch.tensor([8.0, 8.0, -1.0], dtype=torch.float64))
        model.w_msg_logits.copy_(torch.tensor([-10.0, -2.0, -3.0], dtype=torch.float64))
    ss = model.screening_summary()
    assert ss["msg"][0] == 1.0 and ss["msg"][3] == 0.0
    assert ss["pol_field"][0] == 0.0 and ss["pol_field"][1] == 0.0 and ss["pol_field"][3] == 1.0
    for k in ("elst", "exch", "ct"):
        s = ss[k]
        assert 0.0 <= s[0] <= s[1] <= s[2] <= s[3] == 1.0, f"{k} non-monotonic: {s}"

    # 2. Strict non-covalent trunk/phi invariance & (I) == (S) alignment on close neutral dimer
    # Zero q_formal so neutral monomers have exact zero net unconstrained charge
    with torch.no_grad():
        model.qeq.chi0.weight.zero_()
        for p in model.qeq.chi_mlp.parameters():
            p.zero_()
        for p in model.qeq.flow_mlp.parameters():
            p.normal_(0.0, 0.2)

    dimer = _dimer_record(sep=2.6, seed=4)
    mon_a = {
        **dimer,
        "atomic_numbers": dimer["atomic_numbers"][:3],
        "positions": dimer["positions"][:3],
        "forces": dimer["forces"][:3],
    }
    mon_b = {
        **dimer,
        "atomic_numbers": dimer["atomic_numbers"][3:],
        "positions": dimer["positions"][3:],
        "forces": dimer["forces"][3:],
    }
    b_ab = tb.batch_from_records([dimer], r_cut=4.5)
    b_a = tb.batch_from_records([mon_a], r_cut=4.5)
    b_b = tb.batch_from_records([mon_b], r_cut=4.5)
    atom_is_b = torch.tensor([False, False, False, True, True, True])
    with torch.no_grad():
        p_ab = model.forward_physics(b_ab)
        p_a = model.forward_physics(b_a)
        p_b = model.forward_physics(b_b)
        o_ab = model(b_ab)
        o_a = model(b_a)
        o_b = model(b_b)
        sapt_i = model.sapt_readout_q9a(p_ab, b_ab, atom_is_b)

    # Trunk features x, adapter features h, and phi residual must be invariant to monomer B at 2.6 A!
    assert (p_ab["x"][:3] - p_a["x"]).abs().max().item() < 1e-4
    assert (p_ab["h"][:3] - p_a["h"]).abs().max().item() < 1e-4
    assert (p_ab["q"][:3] - p_a["q"]).abs().max().item() < 1e-4
    d_phi_kcal = float((o_ab["energy_phi"] - o_a["energy_phi"] - o_b["energy_phi"]).item()) / 0.0433641153087705
    assert abs(d_phi_kcal) < 1e-3, f"non-zero intermolecular delta_phi: {d_phi_kcal:.4e} kcal/mol"
    e_int_s_kcal = float((o_ab["energy"] - o_a["energy"] - o_b["energy"]).item()) / 0.0433641153087705
    e_int_i_kcal = float(sapt_i["total"].item())
    assert abs(e_int_s_kcal - e_int_i_kcal) < 2e-3, (
        f"(S) vs (I) mismatch on close neutral dimer: S={e_int_s_kcal:.5f} vs I={e_int_i_kcal:.5f}"
    )


def test_wave_h_fd_forces_and_compiled_all_2nd_grad_parity():
    """Wave H end-to-end verification:
    1) fast_near=True vs fast_near=False parity (<1e-12), including bare ion & 0-near structure,
    2) Analytic forces match central finite differences (<1e-5) with non-zero bond_mlp,
    3) CompiledFF4 forward (1st-order), forward_sapt, and forward_te_and_forces (2nd-order)
       match eager energies, forces, topo logits, and EVERY parameter gradient."""
    torch.manual_seed(97)
    model = _make_ff4(
        elst_screen="topo",
        use_nlh=True,
        double=True,
        topo_mode="bond_graph",
        covalent_trunk_gate=True,
        screen_mode="monotonic",
        msg_gate_mode="learned_23",
        qeq_prior="topo_bond_flow",
        qeq_eta_log_cap=4.6,
        qeq_signed_eta=False,
        use_charge_embed=False,
        perturb_zero_heads=True,
    )
    assert model.bond_topo is not None
    with torch.no_grad():
        for p in model.qeq.parameters():
            p.normal_(0.0, 0.2)
        model.bond_topo.bond_mlp[-1].weight.normal_(0.0, 0.05)
        model.bond_topo.bond_mlp[-1].bias.normal_(0.0, 0.02)
    model.kernel_mode = "table2d"
    model.point_x = 26.0

    # 1. fast_near vs slow parity + bare ion + 0-near-edge Ar...Ar pair (zero NaNs)
    recs = [
        _chain4_dimer_with_ion_record(),
        _dimer_record(sep=2.8, seed=2),
        _ion_water_record(z_ion=11, charge=1, sep=2.6),
        {
            "atomic_numbers": np.array([18, 18], dtype=np.int64),
            "positions": np.array([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]]),
            "charge": 0,
            "multiplicity": 1,
            "energy": 0.0,
            "forces": np.zeros((2, 3)),
            "source": "toy",
            "theory": "PBE0+MBD",
            "subset": "train__toy",
        },
    ]
    b_fast = tb.batch_from_records(recs, r_cut=4.5)
    b_slow = {k: v for k, v in b_fast.items() if k != "pair_near_idx"}
    with torch.no_grad():
        o_fast = model(b_fast)
        o_slow = model(b_slow)
    assert torch.isfinite(o_fast["energy"]).all()
    assert torch.allclose(o_fast["energy"], o_slow["energy"], atol=1e-12, rtol=1e-12)
    assert torch.allclose(o_fast["q"], o_slow["q"], atol=1e-13, rtol=1e-13)

    # 2. Analytic forces vs central finite differences (including BondTopo + gated trunk!)
    b_fd = tb.batch_from_records([_chain4_dimer_with_ion_record()], r_cut=4.5)
    o_fd = energy_and_forces(model, b_fd, create_graph=False)
    h_fd = 1e-5
    for atom_idx, axis in ((0, 0), (3, 1), (4, 2), (8, 0)):
        def _e(delta: float) -> float:
            Rm = b_fd["R"].clone()
            Rm[atom_idx, axis] += delta
            with torch.no_grad():
                return float(model({**b_fd, "R": Rm})["energy"].sum().item())
        fd = -(_e(h_fd) - _e(-h_fd)) / (2.0 * h_fd)
        assert o_fd["forces"][atom_idx, axis].item() == pytest.approx(fd, rel=1e-5, abs=1e-6)

    # 3. Eager vs CompiledFF4 parity: 1st-order forward, forward_sapt, and 2nd-order all_2nd grads
    b_c = tb.batch_from_records(
        [_chain4_dimer_with_ion_record(), _dimer_record(sep=2.8, seed=1)],
        r_cut=4.5,
    )
    tgt_topo, _ = topology_targets_from_batch(b_c, b_c["pair_near_idx"])

    torch._dynamo.reset()
    cmodel = compile_ff4(model, backend="aot_eager")

    with torch.no_grad():
        o1_e = model(b_c, exact_2nd_order=False)
        o1_c = cmodel(b_c, exact_2nd_order=False)
    assert torch.allclose(o1_c["energy"], o1_e["energy"], atol=1e-12, rtol=1e-12)
    assert torch.allclose(o1_c["topo_probs_near"], o1_e["topo_probs_near"], atol=1e-12, rtol=1e-12)

    # SAPT compiled parity
    z_d = torch.tensor([8, 1, 1, 8, 1, 1, 8, 1, 1, 11], dtype=torch.long)
    R_d = torch.tensor(
        np.concatenate([
            _dimer_record(sep=2.8, seed=1)["positions"],
            _ion_water_record(z_ion=11, charge=1, sep=2.5)["positions"][[1, 2, 3, 0]],
        ], axis=0),
        dtype=torch.float64,
    )
    nat_ab = torch.tensor([[3, 3], [3, 1]], dtype=torch.long)
    q_ab = torch.tensor([[0.0, 0.0], [0.0, 1.0]], dtype=torch.float64)
    b_sapt, is_b, _ = continuous_dimer_batch(z_d, R_d, nat_ab, q_ab, r_cut=4.5)
    with torch.no_grad():
        s_e = model.sapt_readout_q9a(model.forward_physics(b_sapt, exact_2nd_order=False), b_sapt, is_b)
        s_c = cmodel.forward_sapt(b_sapt, is_b)
    assert torch.allclose(s_c["pred"], s_e["pred"], atol=1e-11, rtol=1e-11)
    assert torch.allclose(s_c["q_a"], s_e["q_a"], atol=1e-12, rtol=1e-12)

    # 2nd-order all_2nd parity across EVERY parameter gradient
    def _loss(out_d: dict) -> torch.Tensor:
        qu, ip, _ = GlobalQEqLayer.unpack_qunc_inv_eta(out_d["chi"], out_d["eta_qeq"])
        ad = b_c["atom_dimer"]
        S = qu.new_zeros(2).index_add(0, ad, qu)
        C = ip.new_zeros(2).index_add(0, ad, ip)
        Q = b_c["monomer_charge"]
        dQ = Q.sum() - S.sum()
        q0_p = S[0] + (C[0] / C.sum()) * dQ
        l_topo = torch.nn.functional.cross_entropy(out_d["topo_logits_near"], tgt_topo)
        l_ec = (torch.log(out_d["eta_qeq"]).mean()) ** 2
        return (
            out_d["energy"].sum()
            + (out_d["forces"] ** 2).mean()
            + 0.5 * l_topo
            + 2.0 * ((S - Q) ** 2).mean()
            + 2.0 * ((q0_p - Q[0]) ** 2)
            + 0.01 * l_ec
        )

    model.zero_grad(set_to_none=True)
    o2_e = energy_and_forces(model, b_c, create_graph=True)
    _loss(o2_e).backward()
    g_eager = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}

    model.zero_grad(set_to_none=True)
    o2_c = cmodel.forward_te_and_forces(b_c, compute_dipole_grad=False)
    _loss(o2_c).backward()
    g_comp = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}

    assert torch.allclose(o2_c["energy"], o2_e["energy"], atol=1e-12, rtol=1e-12)
    assert torch.allclose(o2_c["forces"], o2_e["forces"], atol=1e-9, rtol=1e-9)
    assert any(k.startswith("bond_topo.") for k in g_eager), "bond_topo missing grads!"
    assert set(g_eager) == set(g_comp)
    for name in g_eager:
        assert torch.allclose(g_comp[name], g_eager[name], atol=1e-7, rtol=1e-6), f"grad mismatch on {name}"
