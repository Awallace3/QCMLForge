"""FF-2: parity with FF-1 (one-mu mode), symmetry, conservation, compile."""

import math

import pytest
import torch
from torch._dynamo.utils import counters
from torch.torch_version import TorchVersion

from apnet_pt.ff1 import FF1Model, gordon1
from apnet_pt.ff2 import FF2Model, compile_ff2, ff2_loss
from apnet_pt.ff2 import charges, kernels, physics
from apnet_pt.ff2.batching import batch_from_dimers, monomer_batch, with_coordinates
from apnet_pt.ff2.md import (KCAL2KJ, FF2Energy, cluster_batch, compile_energy,
                             trace_energy)

TORCH_GE_215 = TorchVersion(torch.__version__) >= (2, 15)

F64 = torch.float64
DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)]

WATER = [[0.0, 0.0, 0.0], [0.7586, 0.0, 0.5043], [-0.7586, 0.0, 0.5043]]
NH3 = [[0.0, 0.0, 0.0], [0.94, 0.0, -0.33], [-0.47, 0.81, -0.33],
       [-0.47, -0.81, -0.33]]
ACETATE = ([6, 6, 8, 8, 1, 1, 1],
           [[0.0, 0.0, 0.0], [1.52, 0.0, 0.0], [2.15, 1.07, 0.0],
            [2.15, -1.07, 0.0], [-0.39, 1.02, 0.0], [-0.39, -0.51, 0.88],
            [-0.39, -0.51, -0.88]])
GLYCINE_ZW = ([7, 1, 1, 1, 6, 1, 1, 6, 8, 8],
              [[-1.90, 0.10, 0.0], [-2.30, 1.03, 0.0], [-2.30, -0.38, 0.82],
               [-2.30, -0.38, -0.82], [-0.42, 0.12, 0.0], [-0.07, 0.65, 0.89],
               [-0.07, 0.65, -0.89], [0.17, -1.29, 0.0], [1.42, -1.33, 0.0],
               [-0.57, -2.28, 0.0]])
# two waters as ONE monomer: FF-1's covalent rule would split it, one-mu not
WATER2 = WATER + [[x + 2.9, y, z] for x, y, z in WATER]


def shift(coords, dx=0.0, dy=0.0, dz=0.0):
    return [[x + dx, y + dy, z + dz] for x, y, z in coords]


def dimers():
    return [
        {"zA": [8, 1, 1], "RA": WATER, "zB": [7, 1, 1, 1],
         "RB": shift(NH3, 0.3, 0.4, 3.0)},
        {"zA": ACETATE[0], "RA": ACETATE[1], "qA": -1, "zB": [8, 1, 1],
         "RB": shift(WATER, 0.0, 0.0, 3.2)},
        {"zA": GLYCINE_ZW[0], "RA": GLYCINE_ZW[1], "zB": [7, 1, 1, 1],
         "RB": shift(NH3, 1.0, 0.5, 3.5)},
        {"zA": [8, 1, 1, 8, 1, 1], "RA": WATER2, "qA": 1, "zB": [7, 1, 1, 1],
         "RB": shift(NH3, 0.0, 1.0, -3.1)},
    ]


def make_ff1(seed=0, device="cpu", scale=0.15, **options):
    torch.manual_seed(seed)
    opts = {"g0_init": -2.5, "elst_beta_def": True, "elst_sr_shell": True,
            **options}
    model = FF1Model(n_feat=32, n_chan=4, n_layers=2, n_rbf=8,
                     trunk_dtype=F64, physics_dtype=F64, **opts).to(device)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(scale * torch.randn_like(p))
    return model


def random_orthogonal(det, seed=1):
    g = torch.Generator().manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(3, 3, generator=g, dtype=F64))
    if torch.det(q) * det < 0:
        q[:, 0] = -q[:, 0]
    return q


def grads(model, value):
    out = torch.autograd.grad(value, list(model.parameters()), allow_unused=True)
    return {n: g for (n, _), g in zip(model.named_parameters(), out)}


def assert_parity(ff1, ff2, batch, e_tol=1e-9, g_tol=1e-9):
    p1, x1 = ff1(monomer_batch(batch))
    p2, x2 = ff2(batch)
    assert torch.allclose(p1, p2, rtol=0, atol=e_tol), (p1 - p2).abs().max()
    for key in ("q", "mu", "th", "alpha_iso", "beta", "induced_dipole",
                "e_pol", "e_ct", "exch_pair", "disp_pair", "ct_pair"):
        assert torch.allclose(x1[key], x2[key], rtol=1e-9, atol=1e-11), key
    w = torch.arange(1, 5, dtype=p1.dtype, device=p1.device)
    g1, g2 = grads(ff1, (p1 * w).sum()), grads(ff2, (p2 * w).sum())
    for name, a in g1.items():
        b = g2[name]
        if a is None:
            assert b is None or float(b.abs().max()) == 0.0, name
            continue
        scale = float(a.abs().max()) + 1e-12
        assert float((a - b).abs().max()) <= g_tol * scale, name


# --- FF-1 parity -------------------------------------------------------------

def test_state_dict_is_ff1_v5():
    ff1 = make_ff1()
    ff2 = FF2Model(n_feat=32, n_chan=4, n_layers=2, n_rbf=8)
    assert list(ff2.state_dict()) == list(ff1.state_dict())
    assert ff2.config()["g0_init"] == -2.5
    assert ff2.elst_beta_def and ff2.elst_sr_shell


@pytest.mark.parametrize("device", DEVICES)
def test_parity_with_ff1_monomer_mode(device):
    ff1 = make_ff1(0, device)
    ff2 = FF2Model.from_ff1(ff1)
    assert_parity(ff1, ff2, batch_from_dimers(dimers(), device=device))


@pytest.mark.parametrize("options", [{}, {"elst_sr_shell": False},
                                     {"elst_beta_def": False, "elst_sr_shell": False,
                                      "g0_init": -6.0}])
def test_from_ff1_reproduces_reduced_configurations(options):
    """FF-1 models without beta_def/sr shell load into FF-2 exactly."""
    ff1 = make_ff1(2, **options)
    ff2 = FF2Model.from_ff1(ff1)
    assert ff2.g0_init == ff1.g0_init
    assert_parity(ff1, ff2, batch_from_dimers(dimers()))


def test_parity_all_float64_and_independent_weights():
    """An FF-1 cast to float64 throughout (element tables included) loads with
    its dtypes, and the copy does not alias FF-1's parameters."""
    ff1 = make_ff1(10).double()
    ff2 = FF2Model.from_ff1(ff1)
    assert all(p.dtype == F64 for p in ff2.parameters())
    assert_parity(ff1, ff2, batch_from_dimers(dimers()), e_tol=1e-10, g_tol=1e-10)
    with torch.no_grad():
        ff2.gamma_raw.add_(1.0)
    assert not torch.equal(ff2.gamma_raw, ff1.gamma_raw)


def test_parity_with_s_cut():
    ff1 = make_ff1(4, s_cut=(3.0, 4.0))
    ff2 = FF2Model.from_ff1(ff1)
    assert_parity(ff1, ff2, batch_from_dimers(dimers()))


def test_forward_monomers_matches_ff1():
    ff1 = make_ff1(5)
    ff2 = FF2Model.from_ff1(ff1)
    b = batch_from_dimers(dimers())
    _, a1 = ff1.forward_monomers(monomer_batch(b))
    _, a2 = ff2.forward_monomers(b)
    for key in ("q", "mu", "th", "beta", "beta_def", "d_sr", "Q_sr", "sqrt_alpha"):
        assert torch.allclose(a1[key], a2[key], rtol=1e-10, atol=1e-12), key


# --- one-mu charges ----------------------------------------------------------

@pytest.mark.parametrize("device", DEVICES)
def test_monomer_charge_is_conserved_and_solve_converges(device):
    model = FF2Model.from_ff1(make_ff1(3, device, scale=0.5))
    b = batch_from_dimers(dimers(), device=device)
    _, x = model(b)
    q_mon = torch.zeros(len(b["monomer_charge"]), dtype=F64, device=device)
    q_mon.index_add_(0, b["monomer"], x["q"])
    assert torch.allclose(q_mon, b["monomer_charge"], atol=1e-10)
    assert float(x["mu_residual"].max()) < 1e-12


def test_solve_is_a_fixed_point_once_converged():
    """FF-1 breaks out of Newton at convergence; FF-2's fixed iteration count
    must not walk away from an exact root (f == 0 used to bisect off it)."""
    g = torch.Generator().manual_seed(0)
    mon = torch.tensor([0, 0, 0, 1, 1])
    log_n0 = torch.randn(5, generator=g, dtype=F64)
    s_pos = 0.05 + torch.rand(5, generator=g, dtype=F64)
    s_neg = 0.05 + torch.rand(5, generator=g, dtype=F64)
    log_t = torch.tensor([math.log(5.0), math.log(1.5)], dtype=F64)
    mu5, r5 = charges.solve_mu(log_n0, s_pos, s_neg, mon, log_t, 5)
    mu80, r80 = charges.solve_mu(log_n0, s_pos, s_neg, mon, log_t, 80)
    assert float(r80.max()) < 1e-12
    assert torch.equal(mu5, mu80) or float((mu5 - mu80).abs().max()) < 1e-13


def test_one_mu_gradient_is_the_ift_gradient():
    g = torch.Generator().manual_seed(1)
    mon = torch.tensor([0, 0, 0, 1, 1, 1, 1])
    n0 = (0.5 + torch.rand(7, generator=g, dtype=F64)).requires_grad_(True)
    sp = (0.1 + torch.rand(7, generator=g, dtype=F64)).requires_grad_(True)
    sn = (0.1 + torch.rand(7, generator=g, dtype=F64)).requires_grad_(True)
    target = torch.tensor([2.2, 5.5], dtype=F64)
    w = torch.randn(7, generator=g, dtype=F64)

    def f(a, b, c):
        return (charges.monomer_populations(a, b, c, mon, target)[0] * w).sum()

    assert torch.autograd.gradcheck(f, (n0, sp, sn), atol=1e-7, rtol=1e-6)


def test_bare_proton_monomer():
    model = FF2Model.from_ff1(make_ff1(6))
    b = batch_from_dimers([{"zA": [8, 1, 1], "RA": WATER, "zB": [1],
                            "RB": [[0.0, 0.0, -1.6]], "qB": 1}])
    R = b["R"].clone().requires_grad_(True)
    pred, x = model(with_coordinates(b, R))
    assert torch.isfinite(pred).all()
    assert float(x["q"][3]) == pytest.approx(1.0, abs=1e-14)
    gs = torch.autograd.grad(pred.sum(), [R, *model.parameters()], allow_unused=True)
    assert all(g is None or torch.isfinite(g).all() for g in gs)


# --- symmetry and forces -----------------------------------------------------

@pytest.mark.parametrize("det", [1.0, -1.0])
def test_o3_invariance_and_swap_symmetry(det):
    model = FF2Model.from_ff1(make_ff1(1))
    d = dimers()[0]
    b = batch_from_dimers([d])
    O = random_orthogonal(det)
    t = torch.tensor([0.3, -1.1, 2.0], dtype=F64)
    p0, x0 = model(b)
    p1, x1 = model(with_coordinates(b, b["R"] @ O.T + t))
    assert torch.allclose(p0, p1, atol=1e-9, rtol=1e-10)
    assert torch.allclose(x0["induced_dipole"] @ O.T, x1["induced_dipole"], atol=1e-9)
    swapped = {"zA": d["zB"], "RA": d["RB"], "zB": d["zA"], "RB": d["RA"]}
    p2, _ = model(batch_from_dimers([swapped]))
    assert torch.allclose(p0, p2, atol=1e-9, rtol=1e-10)


def test_forces_match_finite_differences():
    model = FF2Model.from_ff1(make_ff1(9))
    b = batch_from_dimers([dimers()[0]])
    R0 = b["R"].clone().requires_grad_(True)
    pred, _ = model(with_coordinates(b, R0))
    (grad,) = torch.autograd.grad(pred.sum(), R0)
    h = 1e-4
    fd = torch.zeros_like(R0)
    with torch.no_grad():
        for a in range(R0.shape[0]):
            for x in range(3):
                vals = []
                for k in (-2, -1, 1, 2):
                    R = R0.detach().clone()
                    R[a, x] += k * h
                    vals.append(float(model(with_coordinates(b, R))[0].sum()))
                fd[a, x] = (vals[0] - 8 * vals[1] + 8 * vals[2] - vals[3]) / (12 * h)
    assert torch.allclose(grad, fd, atol=1e-6, rtol=1e-6)


# --- kernels -----------------------------------------------------------------

def test_batched_kernels_match_ff1():
    g = torch.Generator().manual_seed(2)
    r = torch.tensor([0.0, 1e-6, 0.4, 1.3, 7.5, 8.0, 12.0], dtype=F64)
    bi = 0.5 + 3 * torch.rand(7, generator=g, dtype=F64)
    bj = 0.5 + 3 * torch.rand(7, generator=g, dtype=F64)
    specs = gordon1.ELST_AA_SPECS
    got = kernels.two_center(bi, bj, r, specs)
    ref = gordon1.two_center(bi, bj, r, specs)
    for s, key in enumerate(specs):
        assert torch.allclose(got[:, s], ref[key], rtol=1e-13, atol=1e-15), key
    got = kernels.one_center(bi, r, gordon1.CHARGE_SPECS)
    ref = gordon1.one_center(bi, r, gordon1.CHARGE_SPECS)
    for s, key in enumerate(gordon1.CHARGE_SPECS):
        assert torch.allclose(got[:, s], ref[key], rtol=1e-13, atol=1e-15), key


def test_expm_sym_matches_matrix_exp():
    g = torch.Generator().manual_seed(3)
    A = torch.randn(64, 3, 3, generator=g, dtype=F64)
    A = 0.5 * (A + A.transpose(1, 2))
    A = A * (0.2 / torch.linalg.matrix_norm(A))[:, None, None]
    assert torch.allclose(physics.expm_sym(A), torch.linalg.matrix_exp(A),
                          rtol=0, atol=1e-15)


@pytest.mark.parametrize("device", DEVICES)
def test_float32_physics_tracks_float64(device):
    ff1 = make_ff1(7, device)
    ff2 = FF2Model.from_ff1(ff1)
    f32 = FF2Model.from_ff1(ff1, physics_dtype=torch.float32)
    b = batch_from_dimers(dimers(), device=device)
    p64, _ = ff2(b)
    p32, _ = f32(b)
    assert p32.dtype == torch.float32
    rel = (p32.double() - p64).abs() / (p64.abs() + 1.0)
    assert float(rel.max()) < 1e-4
    g = torch.autograd.grad(ff2_loss(p32, p64.detach())[0], list(f32.parameters()),
                            allow_unused=True)
    assert all(x is None or torch.isfinite(x).all() for x in g)


# --- torch.compile -----------------------------------------------------------

@pytest.mark.slow
@pytest.mark.parametrize("device", DEVICES)
def test_compiled_fullgraph_matches_eager(device):
    torch._dynamo.reset()
    counters.clear()
    ff1 = make_ff1(8, device)
    eager = FF2Model.from_ff1(ff1)
    compiled = compile_ff2(eager)
    # 3 dimers: a size equal to the coordinate axis must not specialize
    for batch in (batch_from_dimers(dimers(), device=device),
                  batch_from_dimers(dimers()[:3], device=device),
                  batch_from_dimers(dimers()[1:2], device=device),  # m == N, n == 1
                  batch_from_dimers(dimers()[:3] + dimers()[:2], device=device)):
        pe, _ = eager(batch)
        pc, xc = compiled(batch)
        assert torch.allclose(pe, pc, rtol=0, atol=1e-9)
        ge = grads(eager, pe.sum())
        gc = grads(eager, pc.sum())
        for name, a in ge.items():
            if a is not None:  # FF-1's element tables are float32 parameters
                tol = 1e-8 if a.dtype == F64 else 1e-5
                assert torch.allclose(a, gc[name], rtol=tol,
                                      atol=tol * 1e-2 * float(a.abs().max() + 1)), name
    # torch 2.15's Inductor lowering guards 2 <= n_dimer, so the one-dimer
    # batch compiles a second graph once; the five-dimer batch reuses the first
    assert counters["stats"]["unique_graphs"] == (2 if TORCH_GE_215 else 1)


@pytest.mark.skipif(not torch.backends.opt_einsum.is_available(),
                    reason="opt_einsum not installed: nothing to specialize on")
def test_compile_ignores_opt_einsum_paths():
    # with opt_einsum on, FF-1's three-operand trunk einsums choose their path
    # from the concrete atom count, guarding it; Phoenix job 15791285 then
    # recompiled every chunk.  Dynamo's own backend traces the same guards.
    torch._dynamo.reset()
    counters.clear()
    compiled = compile_ff2(FF2Model.from_ff1(make_ff1(9)), backend="eager")
    with torch.backends.opt_einsum.flags(enabled=True):
        for batch in (batch_from_dimers(dimers()),
                      batch_from_dimers(dimers()[:3]),
                      batch_from_dimers(dimers()[2:3] + dimers()[:1])):
            compiled(batch)
    assert counters["stats"]["unique_graphs"] == 1


# --- delayed charge transfer -------------------------------------------------

def ct_masks(model):
    """{parameter name: bool mask} of the CT-only entries."""
    params = dict(model.named_parameters())
    names = {id(p): n for n, p in params.items()}
    out = {}
    for p, dim, idx in model.ct_parameter_slices():
        mask = out.setdefault(names[id(p)], torch.zeros_like(p, dtype=torch.bool))
        mask.index_fill_(dim, torch.as_tensor(idx, device=p.device), True)
    return out


def test_ct_slices_reach_only_induction():
    model = FF2Model.from_ff1(make_ff1(11))
    batch = batch_from_dimers(dimers())
    p0, x0 = model(batch)
    masks = ct_masks(model)
    assert set(masks) == {"guess.weight", "prop_head.2.weight", "prop_head.2.bias",
                          "vec_readout.weight", "ten_readout.weight", "kappa_ct_raw"}
    torch.manual_seed(3)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name in masks:
                p.add_(0.3 * torch.randn_like(p) * masks[name])
    p1, x1 = model(batch)
    assert torch.equal(p0[:, [0, 1, 3]], p1[:, [0, 1, 3]])
    assert torch.equal(x0["e_pol"], x1["e_pol"])
    assert float((x1["e_ct"] - x0["e_ct"]).abs().max()) > 1e-6


def test_ct_grad_scale_gates_only_the_ct_gradient():
    model = FF2Model.from_ff1(make_ff1(12))
    batch = batch_from_dimers(dimers())
    w = torch.arange(1, 5, dtype=F64)
    p1, x1 = model(batch)
    g1 = grads(model, (p1 * w).sum())
    model.ct_grad_scale.fill_(0.0)
    p0, x0 = model(batch)
    assert torch.equal(p0, p1)
    g0 = grads(model, (p0 * w).sum())
    masks = ct_masks(model)
    moved = 0
    for name, g in g0.items():
        if g is None:
            continue
        if name in masks:
            assert float(g[masks[name]].abs().max()) == 0.0, name
            moved += int(float(g1[name][masks[name]].abs().max()) > 0)
    assert moved == len(masks)
    # the shared trunk loses CT's share of its gradient
    trunk = [n for n in g0 if n.startswith("trunk.") and g0[n] is not None]
    assert any(not torch.allclose(g0[n], g1[n]) for n in trunk)
    assert "ct_grad_scale" not in model.state_dict()


@pytest.mark.slow
def test_compiled_ct_grad_scale_needs_no_recompile():
    torch._dynamo.reset()
    counters.clear()
    model = FF2Model.from_ff1(make_ff1(13))
    compiled = compile_ff2(model)
    batch = batch_from_dimers(dimers())
    masks = ct_masks(model)
    for s in (1.0, 0.0, 0.5):
        model.ct_grad_scale.fill_(s)
        pc, _ = compiled(batch)
        pe, _ = model(batch)
        gc, ge = grads(model, pc.sum()), grads(model, pe.sum())
        for name, m in masks.items():
            assert torch.allclose(gc[name][m], ge[name][m], rtol=1e-6, atol=1e-10), (s, name)
            if s == 0.0:
                assert float(gc[name][m].abs().max()) == 0.0, name
    assert counters["stats"]["unique_graphs"] == 1


# --- ablation switches (ff2-simp-v1) ------------------------------------------

ABLATIONS = {"sr_shell": False, "charge_transfer": False,
             "transverse_invariants": False, "alpha_anisotropy": False,
             "element_alpha_eta": True, "atomic_dipoles": False,
             "atomic_quadrupoles": False}


def ablated(ff1, **flags):
    return FF2Model.from_ff1(ff1, **flags)


def zeroed(model, *names, rows=None):
    """``model`` with the named parameters (or rows of them) set to zero."""
    params = dict(model.named_parameters())
    with torch.no_grad():
        for name in names:
            if rows is None:
                params[name].zero_()
            else:
                params[name][rows].zero_()
    return model


def test_ablation_defaults_are_ff2():
    model = FF2Model(n_feat=32, n_chan=4, n_layers=2, n_rbf=8)
    assert model.ablations() == {k: not v for k, v in ABLATIONS.items()}
    assert set(ABLATIONS) <= set(model.config())
    assert list(ablated(make_ff1(), **ABLATIONS).state_dict()) == \
        list(model.state_dict())


@pytest.mark.parametrize("flag, names, rows", [
    ("sr_shell", ("sr_vec_readout.weight", "sr_ten_readout.weight"), None),
    ("transverse_invariants", ("kappa_ex_raw", "kappa_ct_raw"), None),
    ("alpha_anisotropy", ("ten_readout.weight",), -1),
])
def test_ablation_equals_zeroed_parameters(flag, names, rows):
    """Switching a term off is the FF-2 model with that term's readout at zero."""
    ff1 = make_ff1(21)
    off = ablated(ff1, **{flag: False})
    ref = zeroed(FF2Model.from_ff1(ff1), *names, rows=rows)
    batch = batch_from_dimers(dimers())
    p_off, x_off = off(batch)
    p_ref, x_ref = ref(batch)
    assert torch.allclose(p_off, p_ref, rtol=0, atol=1e-12)
    p_on, _ = FF2Model.from_ff1(ff1)(batch)
    assert float((p_on - p_off).abs().max()) > 1e-6  # the term was live
    if flag == "sr_shell":
        assert float(x_off["d_sr"].abs().max()) == 0.0
        assert float(x_off["Q_sr"].abs().max()) == 0.0


@pytest.mark.parametrize("flags, rows", [
    ({"atomic_quadrupoles": False}, {"ten_readout.weight": 0}),
    ({"atomic_dipoles": False, "atomic_quadrupoles": False},
     {"ten_readout.weight": 0, "vec_readout.weight": 0}),
])
def test_no_atomic_multipoles_equals_zeroed_readouts(flags, rows):
    """Dropping Theta (or mu and Theta) is the SR-free model with that
    multipole readout row at zero; the charges are untouched."""
    ff1 = make_ff1(25)
    off = ablated(ff1, sr_shell=False, **flags)
    ref = FF2Model.from_ff1(ff1, sr_shell=False)
    for name, row in rows.items():
        zeroed(ref, name, rows=row)
    batch = batch_from_dimers(dimers())
    p_off, x_off = off(batch)
    p_ref, x_ref = ref(batch)
    assert torch.allclose(p_off, p_ref, rtol=0, atol=1e-12)
    assert float(x_off["th"].abs().max()) == 0.0
    if "atomic_dipoles" in flags:
        assert float(x_off["mu"].abs().max()) == 0.0
    else:
        assert float(x_off["mu"].abs().max()) > 1e-6
    p_on, x_on = FF2Model.from_ff1(ff1, sr_shell=False)(batch)
    assert torch.equal(x_on["q"], x_off["q"])
    assert float((p_on[:, 0] - p_off[:, 0]).abs().max()) > 1e-6  # elst moved


def test_no_atomic_multipoles_also_drops_the_sr_shell_moments():
    """With the SR shell on, dropping a multipole drops its SR partner too."""
    off = ablated(make_ff1(26), atomic_dipoles=False, atomic_quadrupoles=False)
    _, x = off(batch_from_dimers(dimers()))
    for key in ("mu", "th", "d_sr", "Q_sr"):
        assert float(x[key].abs().max()) == 0.0, key


def test_no_charge_transfer_removes_only_ct():
    ff1 = make_ff1(22)
    batch = batch_from_dimers(dimers())
    p_on, x_on = FF2Model.from_ff1(ff1)(batch)
    model = ablated(ff1, charge_transfer=False)
    p_off, x_off = model(batch)
    assert float(x_off["e_ct"].abs().max()) == 0.0
    assert float(x_on["e_ct"].abs().max()) > 1e-6
    assert torch.equal(p_on[:, [0, 1, 3]], p_off[:, [0, 1, 3]])
    assert torch.allclose(p_off[:, 2], x_on["e_pol"], rtol=0, atol=1e-12)
    g = grads(model, p_off.sum())
    assert g["kappa_ct_raw"] is None or float(g["kappa_ct_raw"].abs().max()) == 0.0


def test_element_alpha_eta_drops_the_filling_dependence():
    model = ablated(make_ff1(23), element_alpha_eta=True)
    z = torch.tensor([1, 6, 8, 11, 12])
    d_a = torch.linspace(-0.5, 0.5, 5, dtype=F64)
    d_e = torch.linspace(0.3, -0.3, 5, dtype=F64)
    a1, e1 = model.alpha_eta(z, torch.zeros(5, dtype=F64), torch.zeros(5, dtype=F64),
                             d_a, d_e)
    a2, e2 = model.alpha_eta(z, torch.ones(5, dtype=F64), torch.ones(5, dtype=F64),
                             d_a, d_e)
    assert torch.equal(a1, a2) and torch.equal(e1, e2)
    assert torch.allclose(a1, model.alpha_free[z].to(F64) * d_a.exp())
    assert torch.allclose(e1, model.eta_free[z].to(F64) * d_e.exp())
    full = FF2Model.from_ff1(make_ff1(23))
    a3, _ = full.alpha_eta(z, torch.zeros(5, dtype=F64), torch.zeros(5, dtype=F64),
                           d_a, d_e)
    assert not torch.allclose(a1, a3)  # the population model differs


def test_all_ablations_compile_to_one_graph():
    torch._dynamo.reset()
    counters.clear()
    model = ablated(make_ff1(24), **ABLATIONS)
    compiled = compile_ff2(model, backend="eager")
    for batch in (batch_from_dimers(dimers()), batch_from_dimers(dimers()[:3]),
                  batch_from_dimers(dimers()[1:2])):
        pe, xe = model(batch)
        pc, _ = compiled(batch)
        assert torch.allclose(pe, pc, rtol=0, atol=1e-10)
        assert torch.isfinite(pe).all()
        assert float(xe["e_ct"].abs().max()) == 0.0
    assert counters["stats"]["unique_graphs"] == 1


# --- fixed-topology MD potential (OpenMM TorchForce) --------------------------


def md_model(seed=9, **options):
    return FF2Model.from_ff1(make_ff1(seed, **options)).eval()


def layout(dimer):
    na, nb = len(dimer["zA"]), len(dimer["zB"])
    z = list(dimer["zA"]) + list(dimer["zB"])
    x = torch.cat([torch.as_tensor(dimer["RA"], dtype=F64),
                   torch.as_tensor(dimer["RB"], dtype=F64)]) / 10.0
    return z, [0] * na + [1] * nb, [dimer.get("qA", 0), dimer.get("qB", 0)], x


def reference(model, dimer, x):
    """kJ/mol and forces from FF-2 on a batch built at ``x`` (nm)."""
    na = len(dimer["zA"])
    xr = x.clone().requires_grad_(True)
    R = xr * 10.0
    b = batch_from_dimers([{**dimer, "RA": R[:na].detach(), "RB": R[na:].detach()}],
                          r_cut=model.trunk.r_cut)
    b["R"] = R
    e = model(b)[0].sum() * KCAL2KJ
    (g,) = torch.autograd.grad(e, xr)
    return e.detach(), -g


def evaluate(module, x):
    xr = x.clone().requires_grad_(True)
    e = module(xr)
    (g,) = torch.autograd.grad(e, xr)
    return e.detach(), -g


@pytest.mark.parametrize("k", range(4))
def test_traced_energy_and_forces_match_ff2(k):
    model, dimer = md_model(), dimers()[k]
    z, mon, q, x0 = layout(dimer)
    traced = trace_energy(model, z, mon, q, x0)
    gen = torch.Generator().manual_seed(k)
    for step in range(3):
        x = x0 + 0.01 * step * torch.randn(x0.shape, generator=gen, dtype=F64)
        e_ref, f_ref = reference(model, dimer, x)
        e, f = evaluate(traced, x)
        assert torch.allclose(e, e_ref, rtol=0, atol=1e-9 * (1 + e_ref.abs()))
        assert torch.allclose(f, f_ref, rtol=0, atol=1e-8 * (1 + f_ref.abs().max()))


def test_intramonomer_pair_crossing_r_cut_is_exact():
    """A 2.5 Angstrom cutoff: stretch water's O-H through it."""
    model = md_model(r_cut=2.5)
    dimer = {"zA": [8, 1, 1], "RA": WATER, "zB": [7, 1, 1, 1],
             "RB": shift(NH3, 0.3, 0.4, 3.0)}
    z, mon, q, x0 = layout(dimer)
    traced = trace_energy(model, z, mon, q, x0)
    for h_x in (0.20, 0.249, 0.251, 0.28):   # nm: H1 in, at and past r_cut
        x = x0.clone()
        x[1, 0], x[1, 2] = h_x, 0.0
        e_ref, f_ref = reference(model, dimer, x)
        e, f = evaluate(traced, x)
        assert torch.allclose(e, e_ref, rtol=0, atol=1e-9 * (1 + e_ref.abs()))
        assert torch.allclose(f, f_ref, rtol=0, atol=1e-8 * (1 + f_ref.abs().max()))


def test_traced_forces_match_finite_differences():
    model, dimer = md_model(), dimers()[1]
    z, mon, q, x0 = layout(dimer)
    traced = trace_energy(model, z, mon, q, x0)
    _, f = evaluate(traced, x0)
    h = 1e-6
    fd = torch.zeros_like(x0)
    with torch.no_grad():
        for a in range(x0.shape[0]):
            for c in range(3):
                vals = []
                for s in (-2, -1, 1, 2):
                    x = x0.clone()
                    x[a, c] += s * h
                    vals.append(traced(x))
                fd[a, c] = -(vals[0] - 8 * vals[1] + 8 * vals[2] - vals[3]) / (12 * h)
    assert torch.allclose(f, fd, rtol=1e-6, atol=1e-5)


def test_saved_trace_round_trips(tmp_path):
    model, dimer = md_model(), dimers()[2]
    z, mon, q, x0 = layout(dimer)
    path = tmp_path / "ff2.pt"
    torch.jit.save(trace_energy(model, z, mon, q, x0), str(path))
    loaded = torch.jit.load(str(path))
    x = x0 + 0.005
    assert torch.equal(loaded(x), trace_energy(model, z, mon, q, x0)(x))


def test_float32_positions_are_promoted():
    model, dimer = md_model(), dimers()[0]
    z, mon, q, x0 = layout(dimer)
    traced = trace_energy(model, z, mon, q, x0)
    e64 = traced(x0.float().double())
    e32 = traced(x0.float())
    assert e32.dtype == F64 and torch.equal(e32, e64)


def test_cluster_pair_terms_add_over_dimers():
    """Three monomers: elst, exch, CT and dispersion are pairwise, so they sum
    over the three dimers; only polarization is many-body."""
    model = md_model()
    monos = [([8, 1, 1], WATER), ([7, 1, 1, 1], shift(NH3, 0.3, 0.4, 3.0)),
             ([8, 1, 1], shift(WATER, 3.1, -0.2, 1.0))]
    z = sum((m[0] for m in monos), [])
    mon = sum(([k] * len(m[0]) for k, m in enumerate(monos)), [])
    x = torch.cat([torch.as_tensor(m[1], dtype=F64) for m in monos]) / 10.0
    energy = FF2Energy(model, z, mon, [0, 0, 0])
    with torch.no_grad():
        pred, extras = model(energy.batch(x))
        total = pred[0] - torch.tensor([0, 0, 1, 0], dtype=F64) * extras["e_pol"][0]
        pairs = torch.zeros(4, dtype=F64)
        for a, b in ((0, 1), (0, 2), (1, 2)):
            d = {"zA": monos[a][0], "RA": monos[a][1],
                 "zB": monos[b][0], "RB": monos[b][1]}
            p, xd = model(batch_from_dimers([d]))
            pairs += p[0] - torch.tensor([0, 0, 1, 0], dtype=F64) * xd["e_pol"][0]
    assert torch.allclose(total, pairs, rtol=0, atol=1e-9)


def test_cluster_batch_validates_monomer_labels():
    with pytest.raises(ValueError):
        cluster_batch([8, 1, 1], [0, 0, 2], [0.0, 0.0])
    b = cluster_batch([8, 1, 1, 7], [0, 0, 0, 1], [0.0, 0.0])
    assert b["edges"].shape == (2, 6) and b["ai"].numel() == 3


# --- speed paths: point-multipole far field ----------------------------------


def test_point_kernel_is_the_large_separation_limit():
    bi = torch.tensor([1.3, 2.0], dtype=F64)[:, None]
    bj = torch.tensor([2.1, 1.1], dtype=F64)[:, None]
    for x in (40.0, 60.0):
        r = torch.full((2, 1), x / 1.1, dtype=F64)
        for specs in (kernels.MM, kernels.CHARGE_SHELL, kernels.DIPOLE_T, kernels.BAR1):
            exact = kernels.two_center(bi, bj, r, specs)
            pt = kernels.point(r, exact.shape[:-1], specs)
            tol = 1e-11 * pt.abs().max() + (1e-16 if specs == kernels.BAR1 else 0.0)
            assert float((exact - pt).abs().max()) <= tol, (x, specs)


def three_monomers(far=12.0):
    """Water-ammonia close contact plus a second water ``far`` Angstrom off."""
    z = [8, 1, 1, 7, 1, 1, 1, 8, 1, 1]
    R = WATER + shift(NH3, 0.3, 0.4, 3.0) + shift(WATER, far, 0.5, 1.0)
    return z, [0] * 3 + [1] * 4 + [2] * 3, [0, 0, 0], torch.tensor(R, dtype=F64) / 10


@pytest.mark.parametrize("far", [6.0, 12.0, 25.0, 80.0])
def test_point_x_split_matches_every_pair_damped(far):
    model = md_model()
    z, mon, q, x = three_monomers(far)
    e_ref, f_ref = evaluate(FF2Energy(model, z, mon, q), x)
    model.point_x = 40.0
    e, f = evaluate(FF2Energy(model, z, mon, q), x)
    if far == 80.0:  # pairs with the third water reach the point limit
        b = cluster_batch(z, mon, q)
        b["R"] = x * 10
        with torch.no_grad():
            R_b, at = model._forward_atoms(b)
            i, j = b["ai"], b["aj"]
            r = (R_b[j] - R_b[i]).norm(dim=-1)
            zf = b["z"].to(F64)
            xm = r * torch.minimum(model._beta_min(model._side(i, zf, at)),
                                   model._beta_min(model._side(j, zf, at)))
        assert 0 < int((xm > 40.0).sum()) < len(xm)  # both branches run
    assert abs(float(e - e_ref)) <= 1e-9 * (1 + abs(float(e_ref)))
    assert float((f - f_ref).abs().max()) <= 1e-8 * (1 + float(f_ref.abs().max()))


def test_point_x_trace_follows_a_changing_partition():
    """Traced with the third water far away, evaluated with it close."""
    model = md_model()
    model.point_x = 40.0
    z, mon, q, x_far = three_monomers(25.0)
    traced = trace_energy(model, z, mon, q, x_far)
    exact = md_model()
    for far in (25.0, 6.0):
        x = three_monomers(far)[3]
        e_ref, f_ref = evaluate(FF2Energy(exact, z, mon, q), x)
        e, f = evaluate(traced, x)
        assert abs(float(e - e_ref)) <= 1e-9 * (1 + abs(float(e_ref))), far
        assert float((f - f_ref).abs().max()) <= 1e-8 * (1 + float(f_ref.abs().max())), far


# --- speed paths: tabulated reduced functions --------------------------------


@pytest.mark.parametrize("specs", [kernels.MM, kernels.CHARGE_SHELL, kernels.DIPOLE_T,
                                   kernels.SHELL_FIELD, kernels.BAR1])
def test_tabulated_two_center_matches_series(specs):
    g = torch.Generator().manual_seed(3)
    bi = 1.0 + 14.0 * torch.rand(400, 1, generator=g, dtype=F64)
    bj = 1.0 + 3.0 * torch.rand(400, 1, generator=g, dtype=F64)
    r = 1.5 + 30.0 * torch.rand(400, 1, generator=g, dtype=F64)
    exact = kernels.two_center(bi, bj, r, specs)
    tab = kernels.two_center_table(bi, bj, r, specs)
    scale = r[..., None] ** -torch.tensor([float(p) for _, p in specs], dtype=F64)
    assert float(((tab - exact) / scale).abs().max()) < 1e-10


@pytest.mark.parametrize("two_center", [True, False])
def test_tabulated_reduced_functions_across_the_series_switch(two_center):
    """A table node sits exactly on X_SWITCH, where _reduced changes branch;
    its autograd slope must come from the branch that is evaluated there
    (torch >= 2.15 gives clamp a zero gradient exactly at its bound)."""
    specs = kernels.MM if two_center else kernels.CHARGE_SHELL
    x = torch.linspace(kernels.X_SWITCH - 0.05, kernels.X_SWITCH + 0.05, 2001, dtype=F64)
    ps = torch.tensor([float(p) for _, p in specs], dtype=F64)
    d = (kernels._reduced_table(x, specs, two_center)
         - kernels._reduced(x, specs, two_center)) * x[:, None] ** ps
    assert float(d.abs().max()) < 1e-10


@pytest.mark.parametrize("specs", [kernels.CHARGE_SHELL, kernels.CHARGE_FIELD,
                                   kernels.BAR1])
def test_tabulated_one_center_matches_series(specs):
    b = torch.linspace(0.8, 16.0, 300, dtype=F64)[:, None]
    r = torch.linspace(1.5, 30.0, 300, dtype=F64)[:, None]
    exact = kernels.one_center(b, r, specs)
    tab = kernels.one_center_table(b, r, specs)
    scale = r[..., None] ** -torch.tensor([float(p) for _, p in specs], dtype=F64)
    assert float(((tab - exact) / scale).abs().max()) < 1e-10


@pytest.mark.parametrize("point_x", [None, 40.0])
def test_table_mode_matches_exact_energy_and_forces(point_x):
    exact = md_model()
    fast = md_model()
    fast.kernel_mode, fast.point_x = "table", point_x
    for far in (6.0, 80.0):
        z, mon, q, x = three_monomers(far)
        e_ref, f_ref = evaluate(FF2Energy(exact, z, mon, q), x)
        e, f = evaluate(FF2Energy(fast, z, mon, q), x)
        assert abs(float(e - e_ref)) <= 1e-8 * (1 + abs(float(e_ref))), far
        assert float((f - f_ref).abs().max()) <= 1e-7 * (1 + float(f_ref.abs().max())), far


@pytest.mark.parametrize("specs", [kernels.MM, kernels.CHARGE_SHELL, kernels.DIPOLE_T,
                                   kernels.SHELL_FIELD, kernels.BAR1])
def test_2d_table_two_center_matches_quadrature(specs):
    """Exponent pairs in either order, ratios down to kernels.RHO_TAB, and
    separations through the x = 40 point-limit switch."""
    g = torch.Generator().manual_seed(4)
    bi = 1.0 + 14.0 * torch.rand(600, 1, generator=g, dtype=F64)
    bj = bi * torch.exp(torch.empty(600, 1, dtype=F64).uniform_(
        math.log(kernels.RHO_TAB), -math.log(kernels.RHO_TAB), generator=g))
    r = 0.1 + 40.0 * torch.rand(600, 1, generator=g, dtype=F64) ** 2
    exact = kernels.two_center(bi, bj, r, specs)
    tab = kernels.two_center_table2d(bi, bj, r, specs)
    scale = r[..., None] ** -torch.tensor([float(p) for _, p in specs], dtype=F64)
    assert float(((tab - exact) / scale).abs().max()) < 1e-8


def test_2d_table_gradients_match_quadrature():
    g = torch.Generator().manual_seed(6)
    args = [(1.0 + 6.0 * torch.rand(300, 1, generator=g, dtype=F64)).requires_grad_(True),
            (1.0 + 14.0 * torch.rand(300, 1, generator=g, dtype=F64)).requires_grad_(True),
            (2.0 + 20.0 * torch.rand(300, 1, generator=g, dtype=F64)).requires_grad_(True)]
    w = torch.randn(300, 1, len(kernels.MM), generator=g, dtype=F64)
    ga = torch.autograd.grad((kernels.two_center(*args, kernels.MM) * w).sum(), args)
    gb = torch.autograd.grad((kernels.two_center_table2d(*args, kernels.MM) * w).sum(), args)
    for a, b in zip(ga, gb):
        assert float((a - b).abs().max()) < 1e-7 * (1 + float(a.abs().max()))


def test_2d_tables_build_under_no_grad():
    kernels._TABLES.clear()
    with torch.no_grad():
        out = kernels.two_center_table2d(torch.tensor([[1.2]], dtype=F64),
                                         torch.tensor([[3.0]], dtype=F64),
                                         torch.tensor([[3.0]], dtype=F64), kernels.BAR1)
    assert bool(torch.isfinite(out).all())


@pytest.mark.parametrize("point_x", [None, 40.0])
def test_table2d_mode_matches_exact_energy_and_forces(point_x):
    exact = md_model()
    fast = md_model()
    fast.kernel_mode, fast.point_x = "table2d", point_x
    for far in (6.0, 80.0):
        z, mon, q, x = three_monomers(far)
        e_ref, f_ref = evaluate(FF2Energy(exact, z, mon, q), x)
        e, f = evaluate(FF2Energy(fast, z, mon, q), x)
        assert abs(float(e - e_ref)) <= 1e-7 * (1 + abs(float(e_ref))), far
        assert float((f - f_ref).abs().max()) <= 1e-6 * (1 + float(f_ref.abs().max())), far


@pytest.mark.parametrize("mode", ["table", "table2d"])
def test_trace_holds_tables_as_constants(mode):
    """A trace started with empty table caches must not record the table
    build: OpenMM would rerun it every step."""
    model = md_model()
    model.kernel_mode = mode
    z, mon, q, x = three_monomers(6.0)
    kernels._TABLES.clear()
    traced = trace_energy(model, z, mon, q, x)
    assert "linspace" not in str(traced.inlined_graph)
    e_ref, f_ref = evaluate(FF2Energy(model, z, mon, q), x)
    e, f = evaluate(traced, x)
    assert abs(float(e - e_ref)) <= 1e-10 * (1 + abs(float(e_ref)))
    assert float((f - f_ref).abs().max()) <= 1e-9 * (1 + float(f_ref.abs().max()))


def test_unknown_kernel_mode_is_rejected():
    model = md_model()
    model.kernel_mode = "fast"
    z, mon, q, x = three_monomers()
    with pytest.raises(ValueError, match="kernel mode"):
        FF2Energy(model, z, mon, q)(x)


# --- speed paths: Inductor-compiled energy -----------------------------------


@pytest.mark.slow
@pytest.mark.parametrize("mode, point_x", [("table", None), ("table", 40.0),
                                           ("table2d", 40.0)])
def test_compiled_energy_matches_eager(mode, point_x):
    model = md_model()
    model.kernel_mode, model.point_x = mode, point_x
    z, mon, q, x = three_monomers(80.0)
    compiled = compile_energy(model, z, mon, q, x)
    for far in (80.0, 6.0):  # 6.0 changes the near/far partition
        x = three_monomers(far)[3]
        e_ref, f_ref = evaluate(FF2Energy(model, z, mon, q), x)
        e, f = compiled.energy_forces(x)
        assert abs(float(e - e_ref)) <= 1e-10 * (1 + abs(float(e_ref))), far
        assert float((f - f_ref).abs().max()) <= 1e-9 * (1 + float(f_ref.abs().max())), far


def test_tables_build_under_no_grad():
    kernels._TABLES.clear()
    with torch.no_grad():
        out = kernels.one_center_table(torch.tensor([[1.2]], dtype=F64),
                                       torch.tensor([[3.0]], dtype=F64), kernels.BAR1)
    assert bool(torch.isfinite(out).all())


# --- speed paths: iterative polarization -------------------------------------


def test_cg_solve_matches_cholesky_on_an_spd_batch():
    g = torch.Generator().manual_seed(5)
    M = torch.randn(2, 30, 30, generator=g, dtype=F64)
    A = torch.eye(30, dtype=F64) + 0.02 * M @ M.transpose(1, 2)
    rhs = torch.randn(2, 30, 1, generator=g, dtype=F64)
    exact = torch.cholesky_solve(rhs, torch.linalg.cholesky(A))
    x = physics.cg_solve(A, rhs, 30)
    assert float((x - exact).norm() / exact.norm()) < 1e-12


def test_cg_polarization_matches_cholesky_energy_and_forces():
    exact, cg = md_model(), md_model()
    cg.pol_cg_iters = 20
    for far in (6.0, 12.0):
        z, mon, q, x = three_monomers(far)
        e_ref, f_ref = evaluate(FF2Energy(exact, z, mon, q), x)
        e, f = evaluate(FF2Energy(cg, z, mon, q), x)
        assert abs(float(e - e_ref)) <= 1e-9 * (1 + abs(float(e_ref))), far
        assert float((f - f_ref).abs().max()) <= 1e-8 * (1 + float(f_ref.abs().max())), far


# --- net-multipole permanent field & learnable a_pol_field -------------------


def test_net_multipole_field_short_range_finite_and_grad():
    r = torch.tensor([0.2, 0.5, 1.0, 4.0], dtype=F64, requires_grad=True)
    rhat = torch.tensor([[1.0, 0.0, 0.0]] * 4, dtype=F64)
    bp = torch.full((4,), 2.2, dtype=F64)
    bs = torch.full((4,), 1.6, dtype=F64)
    q = torch.full((4,), -0.6, dtype=F64)
    mu = torch.zeros((4, 3), dtype=F64)
    th = torch.zeros((4, 3, 3), dtype=F64)
    f_ex = physics.permanent_field_net(r, rhat, bp, bs, q, mu, th, mode="exact")
    # charge field keeps sign of q (never flips from an unscreened nucleus) and vanishes as r -> 0
    assert (f_ex[:, 0] < 0.0).all()
    assert abs(float(f_ex[0, 0].detach())) < abs(float(f_ex[2, 0].detach()))
    f_ex.sum().backward()
    assert torch.isfinite(r.grad).all()
    # table2d matches exact
    f_t2d = physics.permanent_field_net(r.detach(), rhat, bp, bs, q, mu, th, mode="table2d")
    assert torch.allclose(f_ex.detach(), f_t2d, rtol=1e-5, atol=1e-7)


def test_ff2_net_multipole_learnable_a_pol_field_compile_and_pme():
    from torch._dynamo.utils import counters
    from apnet_pt.ff2.frozen import FrozenAtoms
    from apnet_pt.ff2.pme import FF2LongRangeEnergy

    torch.manual_seed(17)
    model = FF2Model(
        n_feat=32, n_chan=4, n_layers=2, sr_shell=False,
        transverse_invariants=False, alpha_anisotropy=False,
        so3lr_backbone="tl-adapter", pol_field="net_multipole",
        learnable_a_pol_field=True, a_pol_field_init=0.70,
    )
    assert abs(float(model.a_pol_field().detach()) - 0.70) < 1e-12
    assert any(p is model.a_pol_field_raw for p in model.element_parameters())

    # Single-graph torch.compile (eager backend) across variable chunk sizes with tl-adapter
    ds = dimers()
    def with_tl(b):
        n = b["z"].shape[0]
        g = torch.Generator().manual_seed(100 + n)
        return {**b, "so3lr_x": torch.randn(n, 256, generator=g),
                "so3lr_ev": torch.randn(n, 48, generator=g)}

    counters.clear()
    compiled = compile_ff2(model, backend="eager")
    for sub in (ds, ds[:3], ds[1:2]):
        b = with_tl(batch_from_dimers(sub))
        pe, _ = model(b)
        pc, _ = compiled(b)
        assert torch.allclose(pe, pc, rtol=0, atol=1e-10)
    assert counters["stats"]["unique_graphs"] == 1

    # Gradient reaches a_pol_field_raw
    b0 = with_tl(batch_from_dimers(ds[:2]))
    model.zero_grad()
    pred, _ = model(b0)
    pred[:, 2].sum().backward()
    assert model.a_pol_field_raw.grad is not None
    assert abs(float(model.a_pol_field_raw.grad)) > 0.0

    # FrozenAtoms(extra_batch=...) + FF2LongRangeEnergy matches FF2Model.forward exactly
    model.eval()
    d0 = ds[0]
    z = list(d0["zA"]) + list(d0["zB"])
    na, nb = len(d0["zA"]), len(d0["zB"])
    mon = [0] * na + [1] * nb
    q = [float(d0.get("qA", 0)), float(d0.get("qB", 0))]
    R = torch.tensor(list(d0["RA"]) + list(d0["RB"]), dtype=F64)
    # water (0-1, 0-2) + NH3 (3-4, 3-5, 3-6)
    bonds = [[0, 1], [0, 2], [3, 4], [3, 5], [3, 6]]
    g = torch.Generator().manual_seed(77)
    extra = {"so3lr_x": torch.randn(len(z), 256, generator=g),
             "so3lr_ev": torch.randn(len(z), 48, generator=g)}
    fa = FrozenAtoms(model, z, mon, q, R.numpy(), bonds, extra_batch=extra)
    eng = FF2LongRangeEnergy(model, z, mon, q, cell=None, cutoff_switch="none",
                             r_cut=50.0, atom_params=fa)
    comp_pme = eng.components(R / 10.0, None)
    b1 = {**batch_from_dimers([d0]), **extra}
    with torch.no_grad():
        comp_ref, _ = model(b1)
    assert torch.allclose(comp_pme, comp_ref[0], rtol=1e-7, atol=1e-8)

    # Autograd vs central finite differences on FF2LongRangeEnergy (both non-periodic & periodic SPME)
    for cell, r_cut, mode in (
        (None, 50.0, "exact"),
        (torch.diag(torch.tensor([3.0, 3.0, 3.0], dtype=F64)), 12.0, "table2d"),
    ):
        model.kernel_mode = mode
        e_mod = FF2LongRangeEnergy(
            model, z, mon, q, cell=cell, r_cut=r_cut,
            cutoff_switch="none" if cell is None else "cosine",
            atom_params=fa,
        )
        pos_nm = R / 10.0
        _, f_ag = e_mod.energy_forces(pos_nm, cell)
        eps = 1e-6
        f_fd = torch.zeros_like(f_ag)
        for idx in range(len(z)):
            for ax in range(3):
                Rp = pos_nm.clone(); Rp[idx, ax] += eps
                Rm = pos_nm.clone(); Rm[idx, ax] -= eps
                ep = e_mod.energy_forces(Rp, cell)[0]
                em = e_mod.energy_forces(Rm, cell)[0]
                f_fd[idx, ax] = -(ep - em) / (2 * eps)
        assert torch.allclose(f_ag, f_fd, rtol=1e-4, atol=1e-4), (mode, (f_ag - f_fd).abs().max())
    model.kernel_mode = "exact"


def test_ff2_covalent_bond_flow_and_so3lr_qeq_compile():
    from torch._dynamo.utils import counters
    from apnet_pt.ff1.loss import ff1_loss

    torch.manual_seed(23)
    ds = dimers()

    # 1. covalent_bond_flow blocks non-bonded inter-fragment bond flow (< 5 A)
    m_all = FF2Model(n_feat=32, n_chan=4, n_layers=2, sr_shell=False,
                     transverse_invariants=False, alpha_anisotropy=False,
                     pol_field="net_multipole", learnable_a_pol_field=True,
                     covalent_bond_flow=False)
    m_cov = FF2Model(n_feat=32, n_chan=4, n_layers=2, sr_shell=False,
                     transverse_invariants=False, alpha_anisotropy=False,
                     pol_field="net_multipole", learnable_a_pol_field=True,
                     covalent_bond_flow=True)
    m_cov.load_state_dict(m_all.state_dict(), strict=True)
    with torch.no_grad():
        m_all.edge_head[-1].bias.fill_(2.0)
        m_cov.edge_head[-1].bias.fill_(2.0)
    # Build a 2-fragment monomer A (two waters 3.0 A apart, inside r_cut=5.0 A) + water B
    d_twofrag = {
        "zA": [8, 1, 1, 8, 1, 1],
        "RA": [[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0],
               [3.0, 0.0, 0.0], [3.96, 0.0, 0.0], [2.76, 0.93, 0.0]],
        "zB": [8, 1, 1],
        "RB": [[0.0, 4.0, 0.0], [0.96, 4.0, 0.0], [-0.24, 4.93, 0.0]],
        "qA": 0.0, "qB": 0.0,
    }
    b_tf = batch_from_dimers([d_twofrag])
    with torch.no_grad():
        _, ex_all = m_all(b_tf)
        _, ex_cov = m_cov(b_tf)
    # With zero charge_head nu, covalent_bond_flow keeps each neutral water fragment strictly neutral
    assert abs(float(ex_cov["q"][:3].sum())) < 1e-12
    assert abs(float(ex_cov["q"][3:6].sum())) < 1e-12
    # And on a single-fragment molecule, covalent_bond_flow matches unmasked identically
    b_sf = batch_from_dimers(ds[:1])
    with torch.no_grad():
        p_all_sf, _ = m_all(b_sf)
        p_cov_sf, _ = m_cov(b_sf)
    assert torch.allclose(p_all_sf, p_cov_sf, atol=1e-12)
    assert "n0" in ex_cov and "s_pos" in ex_cov and "s_neg" in ex_cov

    # 2. charge_prior="so3lr_qeq" + covalent_bond_flow compiles into 1 graph and conserves charge
    m_qeq = FF2Model(n_feat=32, n_chan=4, n_layers=2, sr_shell=False,
                     transverse_invariants=False, alpha_anisotropy=False,
                     so3lr_backbone="tl-adapter", pol_field="net_multipole",
                     learnable_a_pol_field=True, covalent_bond_flow=True,
                     charge_prior="so3lr_qeq", rho_nu=0.15)
    assert m_qeq.config()["covalent_bond_flow"] is True
    assert m_qeq.config()["charge_prior"] == "so3lr_qeq"
    assert abs(m_qeq.config()["rho_nu"] - 0.15) < 1e-12

    def with_tlq(b):
        n = b["z"].shape[0]
        g = torch.Generator().manual_seed(200 + n)
        # Generate zero-sum per-monomer synthetic QEq charges matching monomer_charge
        raw_q = 0.2 * torch.randn(n, generator=g, dtype=F64)
        mon = b["monomer"]
        qm = b["monomer_charge"].double()
        qsum = torch.zeros_like(qm).index_add(0, mon, raw_q)
        cnt = torch.zeros_like(qm).index_add(0, mon, torch.ones_like(raw_q))
        q_so3 = (raw_q - ((qsum - qm) / cnt)[mon]).float()
        return {**b, "so3lr_x": torch.randn(n, 256, generator=g),
                "so3lr_ev": torch.randn(n, 48, generator=g),
                "so3lr_q": q_so3}

    # With zero-init edge_head & charge_head, step 0 reproduces q_so3lr EXACTLY (to 1e-12)
    with torch.no_grad():
        for layer in (m_qeq.edge_head[-1], m_qeq.charge_head[-1]):
            torch.nn.init.zeros_(layer.weight)
            torch.nn.init.zeros_(layer.bias)
    b_check = with_tlq(batch_from_dimers(ds[:2]))
    with torch.no_grad():
        _, ex0 = m_qeq(b_check)
    assert torch.allclose(ex0["q"], b_check["so3lr_q"].double(), atol=1e-12)

    # Non-zero edge_head still conserves charge and compiles into 1 graph
    with torch.no_grad():
        m_qeq.edge_head[-1].weight.fill_(0.05)
    counters.clear()
    compiled = compile_ff2(m_qeq, backend="eager")
    for sub in (ds, ds[:3], ds[1:2]):
        b = with_tlq(batch_from_dimers(sub))
        pe, ex = m_qeq(b)
        pc, _ = compiled(b)
        assert torch.allclose(pe, pc, rtol=0, atol=1e-10)
        q_tot = torch.zeros_like(b["monomer_charge"]).index_add(0, b["monomer"], ex["q"])
        assert torch.allclose(q_tot, b["monomer_charge"].double(), atol=1e-12)
    assert counters["stats"]["unique_graphs"] == 1

    # 2b. charge_prior="so3lr_qeq" with rho_nu=0.0 & qeq_flow_cap=0.40 strictly
    # conserves each disconnected covalent fragment's SO3LR QEq charge (zero leakage!)
    m_nu0 = FF2Model(n_feat=32, n_chan=4, n_layers=2, sr_shell=False,
                     transverse_invariants=False, alpha_anisotropy=False,
                     so3lr_backbone="tl-adapter", pol_field="net_multipole",
                     learnable_a_pol_field=True, covalent_bond_flow=True,
                     charge_prior="so3lr_qeq", rho_nu=0.0, qeq_flow_cap=0.40)
    assert m_nu0.config()["rho_nu"] == 0.0
    assert abs(m_nu0.config()["qeq_flow_cap"] - 0.40) < 1e-12
    with torch.no_grad():
        m_nu0.edge_head[-1].weight.fill_(0.25)
        m_nu0.edge_head[-1].bias.fill_(1.5)
        m_nu0.charge_head[-1].bias.fill_(3.0)  # must be completely ignored when rho_nu=0
    # Two-fragment monomer A: water 1 has q=+0.8, water 2 has q=-0.8 (monomer total 0)
    b_tf_q = with_tlq(b_tf)
    q_f = torch.tensor([0.2, 0.3, 0.3, -0.4, -0.2, -0.2, -0.4, 0.2, 0.2], dtype=torch.float32)
    b_tf_q["so3lr_q"] = q_f
    p_nu0, ex_nu0 = m_nu0(b_tf_q)
    assert torch.allclose(ex_nu0["nu"], torch.zeros_like(ex_nu0["nu"]), atol=1e-12)
    # Intra-fragment charges moved (not identical to q_f), yet fragment totals are exact!
    assert not torch.allclose(ex_nu0["q"][:3], q_f[:3].double(), atol=1e-3)
    assert abs(float(ex_nu0["q"][:3].sum()) - 0.8) < 1e-6
    assert abs(float(ex_nu0["q"][3:6].sum()) - (-0.8)) < 1e-6
    assert abs(float(ex_nu0["q"][6:9].sum()) - 0.0) < 1e-6
    # Compiles cleanly into 1 graph and produces finite gradients on edge_head
    counters.clear()
    comp_nu0 = compile_ff2(m_nu0, backend="eager")
    p_nu0_c, _ = comp_nu0(b_tf_q)
    assert torch.allclose(p_nu0, p_nu0_c, rtol=0, atol=1e-10)
    assert counters["stats"]["unique_graphs"] == 1
    p_nu0.sum().backward()
    assert torch.isfinite(m_nu0.edge_head[-1].weight.grad).all()
    assert float(m_nu0.edge_head[-1].weight.grad.abs().sum()) > 0.0

    # 3. Weighted ff1_loss matches unweighted when weights == 1
    p = torch.randn(6, 4, dtype=F64)
    t = torch.randn(6, 4, dtype=F64)
    nu = torch.randn(18, dtype=F64)
    l_unw, _ = ff1_loss(p, t, nu=nu)
    l_one, _ = ff1_loss(p, t, nu=nu, weights=torch.ones(6, dtype=F64))
    assert torch.allclose(l_unw, l_one, atol=1e-12)
    l_hi, _ = ff1_loss(p, t, nu=nu, weights=torch.tensor([2.0, 2.0, 0.5, 0.5, 0.5, 0.5], dtype=F64))
    assert not torch.allclose(l_unw, l_hi)


def test_ff2_charge_equilibration_fragment_qeq():
    """charge_equilibration='fragment_qeq' matches 'monomer' on single-fragment
    molecules, conserves per-fragment SO3LR QEq charge on multi-fragment
    monomers even when nu != 0, differentiates cleanly w.r.t. coordinates and
    so3lr_q, round-trips config(), and compiles to 1 fullgraph."""
    from torch._dynamo.utils import counters

    torch.manual_seed(29)
    with pytest.raises(ValueError, match="charge_equilibration"):
        FF2Model(n_feat=32, n_chan=4, n_layers=2, charge_equilibration="bad")
    with pytest.raises(ValueError, match="so3lr_backbone"):
        FF2Model(n_feat=32, n_chan=4, n_layers=2, charge_equilibration="fragment_qeq")

    m_mon = FF2Model(
        n_feat=32, n_chan=4, n_layers=2, sr_shell=False,
        transverse_invariants=False, alpha_anisotropy=False,
        so3lr_backbone="tm-adapter", pol_field="net_multipole",
        learnable_a_pol_field=True, covalent_bond_flow=True,
        charge_prior="so3lr_qeq", charge_equilibration="monomer", rho_nu=0.15,
    )
    m_fq = FF2Model(
        n_feat=32, n_chan=4, n_layers=2, sr_shell=False,
        transverse_invariants=False, alpha_anisotropy=False,
        so3lr_backbone="tm-adapter", pol_field="net_multipole",
        learnable_a_pol_field=True, covalent_bond_flow=True,
        charge_prior="so3lr_qeq", charge_equilibration="fragment_qeq", rho_nu=0.15,
    )
    m_fq.load_state_dict(m_mon.state_dict(), strict=True)
    assert "charge_equilibration" not in m_mon.config()
    assert m_fq.config()["charge_equilibration"] == "fragment_qeq"
    with torch.no_grad():
        m_mon.edge_head[-1].weight.fill_(0.1)
        m_mon.charge_head[-1].weight.fill_(0.2)
        m_mon.charge_head[-1].bias.copy_(torch.tensor([1.0, 0.2, -0.1]))
        m_fq.load_state_dict(m_mon.state_dict(), strict=True)

    def with_tmq(b, seed_off=300):
        n = b["z"].shape[0]
        g = torch.Generator().manual_seed(seed_off + n)
        raw_q = 0.2 * torch.randn(n, generator=g, dtype=F64)
        mon = b["monomer"]
        qm = b["monomer_charge"].double()
        qsum = torch.zeros_like(qm).index_add(0, mon, raw_q)
        cnt = torch.zeros_like(qm).index_add(0, mon, torch.ones_like(raw_q))
        q_so3 = (raw_q - ((qsum - qm) / cnt)[mon]).float()
        return {**b, "so3lr_x": torch.randn(n, 128, generator=g),
                "so3lr_ev": torch.randn(n, 24, generator=g),
                "so3lr_q": q_so3}

    # 1. Exact parity on single-fragment molecules (dimers()[:3] are all single-fragment)
    ds = dimers()
    b_sf = with_tmq(batch_from_dimers(ds[:3]))
    with torch.no_grad():
        p_m, ex_m = m_mon(b_sf)
        p_f, ex_f = m_fq(b_sf)
    assert torch.allclose(p_m, p_f, rtol=0, atol=1e-11)
    assert torch.allclose(ex_m["q"], ex_f["q"], rtol=0, atol=1e-12)

    # 2. Multi-fragment monomer (two waters 3.0 A apart, nonzero nu!):
    #    fragment_qeq strictly conserves each covalent fragment's SO3LR QEq sum,
    #    while monomer mode leaks charge across fragments via nu.
    d_twofrag = {
        "zA": [8, 1, 1, 8, 1, 1],
        "RA": [[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0],
               [3.0, 0.0, 0.0], [3.96, 0.0, 0.0], [2.76, 0.93, 0.0]],
        "zB": [8, 1, 1],
        "RB": [[0.0, 4.0, 0.0], [0.96, 4.0, 0.0], [-0.24, 4.93, 0.0]],
        "qA": 0.0, "qB": 0.0,
    }
    b_tf = with_tmq(batch_from_dimers([d_twofrag]))
    q_f = torch.tensor([0.2, 0.3, 0.3, -0.4, -0.2, -0.2, -0.4, 0.2, 0.2], dtype=torch.float32)
    b_tf["so3lr_q"] = q_f
    with torch.no_grad():
        _, ex_tf_m = m_mon(b_tf)
        _, ex_tf_f = m_fq(b_tf)
    assert abs(float(ex_tf_f["nu"].abs().max())) > 1e-3  # nu is genuinely active
    assert abs(float(ex_tf_f["q"][:3].sum()) - 0.8) < 1e-6
    assert abs(float(ex_tf_f["q"][3:6].sum()) - (-0.8)) < 1e-6
    assert abs(float(ex_tf_f["q"][6:9].sum()) - 0.0) < 1e-6
    assert abs(float(ex_tf_m["q"][:3].sum()) - 0.8) > 1e-3  # monomer mode leaks

    # 3. Eager fallback works when atom_frag / n_frag are absent (e.g. forward_monomers)
    b_nof = {k: v for k, v in b_tf.items() if k not in ("atom_frag", "n_frag")}
    with torch.no_grad():
        _, at_nof = m_fq.forward_monomers(b_nof)
    assert torch.allclose(at_nof["q"], ex_tf_f["q"], atol=1e-12)

    # 4. Autograd forces & dE/d(so3lr_q) match central finite differences
    R0 = b_tf["R"].clone().requires_grad_(True)
    q0 = q_f.double().clone().requires_grad_(True)
    b_grad = {**with_coordinates(b_tf, R0), "so3lr_q": q0}
    pred_g, _ = m_fq(b_grad)
    gR, gq = torch.autograd.grad(pred_g.sum(), (R0, q0))
    assert torch.isfinite(gR).all() and torch.isfinite(gq).all()
    h = 1e-5
    with torch.no_grad():
        fd_q = torch.zeros_like(q0)
        for i in range(len(q0)):
            qp, qm_ = q0.detach().clone(), q0.detach().clone()
            qp[i] += h; qm_[i] -= h
            ep = m_fq({**b_tf, "so3lr_q": qp})[0].sum()
            em = m_fq({**b_tf, "so3lr_q": qm_})[0].sum()
            fd_q[i] = (ep - em) / (2 * h)
    assert torch.allclose(gq, fd_q, rtol=1e-5, atol=1e-5)

    # 5. Compiles cleanly into 1 fullgraph across variable dimer & fragment counts
    torch._dynamo.reset()
    counters.clear()
    comp = compile_ff2(m_fq, backend="eager")
    for sub in (ds, ds[:3], [d_twofrag], ds[1:2]):
        b = with_tmq(batch_from_dimers(sub))
        pe, _ = m_fq(b)
        pc, _ = comp(b)
        assert torch.allclose(pe, pc, rtol=0, atol=1e-10)
    assert counters["stats"]["unique_graphs"] == 1


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_table_kernels_keep_radial_slope_at_x_tab(dtype):
    """x = beta R exactly X_TAB (hit by float32 pairs near 8.8 A) must keep the
    radial derivative; clamp at its bound used to zero it."""
    from apnet_pt.ff2 import kernels as K

    b = torch.tensor(2.5, dtype=dtype)
    r0 = K.X_TAB / 2.5                              # x == X_TAB exactly
    specs = K.MM

    def slope(fn, r):
        rr = torch.tensor(r, dtype=dtype, requires_grad=True)
        g, = torch.autograd.grad(fn(rr).sum(), rr)
        return float(g)

    fns = {
        "table2d": lambda rr: K.two_center_table2d(b, b * 1.25, rr, specs),
        "table": lambda rr: K.two_center_table(b, b * 1.25, rr, specs),
        "one_center": lambda rr: K.one_center_table(b, rr, K.CHARGE_SHELL),
    }
    for name, fn in fns.items():
        at = slope(fn, r0)
        side = 0.5 * (slope(fn, r0 * (1 - 1e-5)) + slope(fn, r0 * (1 + 1e-5)))
        assert at != 0.0, name
        assert abs(at - side) <= 1e-3 * abs(side), (name, at, side)
