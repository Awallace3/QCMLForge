"""FF-4 as a stand-alone MD potential: exactness of the linear-scaling engine."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from apnet_pt.total_energy import FF4FullEnergy
from apnet_pt.total_energy.ff4_md import (FF4ClusterEnergy, FF4PeriodicEnergy,
                                          NearFarPairs, openmm_system)

WATER_Z = [8, 1, 1]
WATER_R = np.array([[0.0, 0.0, 0.0], [0.957, 0.0, 0.0], [-0.240, 0.927, 0.0]])


def _cluster(n_water: int = 5, seed: int = 0):
    """A Na+ ion plus ``n_water`` randomly oriented waters (Angstrom)."""
    rng = np.random.default_rng(seed)
    z, R, mol = [11], [np.zeros(3)], [0]
    for k in range(n_water):
        q, _ = np.linalg.qr(rng.standard_normal((3, 3)))
        c = rng.standard_normal(3)
        c = (2.6 + 1.5 * k / n_water) * c / np.linalg.norm(c)
        z += WATER_Z
        R += list(WATER_R @ q.T + c)
        mol += [k + 1] * 3
    return (np.array(z), np.array(R), np.array(mol),
            np.array([1.0] + [0.0] * n_water))


def _model(**overrides) -> FF4FullEnergy:
    torch.manual_seed(3)
    m = FF4FullEnergy.from_preset(
        "so3lr-tauri-s-2606", groups=["toy|PBE0+MBD"], n_feat=32, n_chan=8,
        topo_hidden=32, phi_hidden=32, elst_screen="topo", use_nlh=True,
        trunk_dtype=torch.float64, physics_dtype=torch.float64, **overrides)
    with torch.no_grad():
        heads = [m.prop_head[-1], m.beta_def_head[-1], m.qeq.chi_mlp[-1],
                 m.qeq.eta_mlp[-1], m.phi[-1]]
        if m.qeq.flow_mlp is not None:
            heads.append(m.qeq.flow_mlp[-1])
        for head in heads:
            head.weight.normal_(0.0, 0.05)
            head.bias.normal_(0.0, 0.02)
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


@pytest.mark.parametrize("units", ["molecule", "global"])
def test_nonperiodic_engine_matches_ff4_forward(units):
    model = _model()
    z, R, mol, mq = _cluster()
    pos = torch.as_tensor(R / 10.0)
    ref = FF4ClusterEnergy(model, z, mol, mq, charge_units=units)
    e_ref, f_ref = ref.energy_forces(pos)
    diam = float(np.linalg.norm(R[:, None] - R[None], axis=-1).max())
    eng = FF4PeriodicEnergy(model, z, mol, mq, charge_units=units,
                            r_cut=diam + 1.0, skin=0.5, pol_cg_iters=80,
                            pol_warm_start=False)
    e, f = eng.energy_forces(pos)
    assert abs(float(e - e_ref)) < 1e-8
    assert float((f - f_ref).abs().max()) < 1e-6


WAVE_G = {  # ff4-full Wave G1 / G2 charge models (no charge embedding, bond flow)
    "g1": dict(use_charge_embed=False, qeq_prior="topo_bond_flow", qeq_eta_log_cap=4.6),
    "g2": dict(use_charge_embed=False, qeq_prior="topo_bond_flow", qeq_signed_eta=True),
}


@pytest.mark.parametrize("wave", sorted(WAVE_G))
def test_wave_g_engine_matches_ff4_forward(wave):
    """Bond-flow QEq (and signed hardness) through the MD engine's own front end."""
    model = _model(**WAVE_G[wave])
    z, R, mol, mq = _cluster()
    pos = torch.as_tensor(R / 10.0)
    ref = FF4ClusterEnergy(model, z, mol, mq, charge_units="molecule")
    out = ref.forward_ev(torch.as_tensor(R))
    qm = torch.zeros(len(mq), dtype=torch.float64).index_add(0, torch.as_tensor(mol), out["q"])
    assert torch.allclose(qm, torch.as_tensor(mq), atol=1e-10)
    # the flux must actually move charge, or this test checks nothing new
    head = model.qeq.flow_mlp[-1]
    saved = head.weight.clone(), head.bias.clone()
    with torch.no_grad():
        head.weight.zero_()
        head.bias.zero_()
    q_noflow = ref.forward_ev(torch.as_tensor(R))["q"]
    with torch.no_grad():
        head.weight.copy_(saved[0])
        head.bias.copy_(saved[1])
    assert float((out["q"] - q_noflow).abs().max()) > 1e-4
    e_ref, f_ref = ref.energy_forces(pos)
    diam = float(np.linalg.norm(R[:, None] - R[None], axis=-1).max())
    eng = FF4PeriodicEnergy(model, z, mol, mq, charge_units="molecule",
                            r_cut=diam + 1.0, skin=0.5, pol_cg_iters=80,
                            pol_warm_start=False)
    e, f = eng.energy_forces(pos)
    assert eng.describe()["qeq_prior"] == "topo_bond_flow"
    assert abs(float(e - e_ref)) < 1e-8
    assert float((f - f_ref).abs().max()) < 1e-6


def test_charge_units_conserve_charge():
    model = _model()
    z, R, mol, mq = _cluster()
    for units, check in (("molecule", True), ("global", False)):
        out = FF4ClusterEnergy(model, z, mol, mq, charge_units=units).forward_ev(
            torch.as_tensor(R))
        q = out["q"]
        assert abs(float(q.sum()) - 1.0) < 1e-10
        if check:
            qm = torch.zeros(len(mq), dtype=torch.float64).index_add(
                0, torch.as_tensor(mol), q)
            assert torch.allclose(qm, torch.as_tensor(mq), atol=1e-10)


def test_near_far_partition_is_complete_and_exact():
    z, R, mol, mq = _cluster(8, seed=4)
    cell = torch.tensor([[9.0, 0.0, 0.0], [1.5, 9.5, 0.0], [-1.0, 0.5, 10.0]],
                        dtype=torch.float64)
    pos = torch.as_tensor(R)
    nl = NearFarPairs(r_cut=6.0, r_topo=4.5, skin=0.8)
    near, far, _ = nl.update(pos, cell)

    def pairs(buf):
        ai, aj, sh, mk = buf
        d = pos[aj] - pos[ai] + sh @ cell
        return ai[mk], aj[mk], d[mk].norm(dim=-1), sh[mk]

    an, bn, rn, _ = pairs(near)
    af, bf, rf, _ = pairs(far)
    assert float(rn.max()) < 4.5 + 0.8 and float(rf.min()) >= 4.5 + 0.8
    # brute force over images: number of (i<=j, image) pairs within r_cut+skin
    inv = torch.linalg.inv(cell)
    n = pos.shape[0]
    cnt = 0
    rng = range(-2, 3)
    for i in range(n):
        for j in range(i, n):
            for s in ((a, b, c) for a in rng for b in rng for c in rng):
                if i == j and s <= (0, 0, 0):
                    continue
                d = pos[j] - pos[i] + torch.tensor(s, dtype=torch.float64) @ cell
                cnt += int(float(d.norm()) < 6.8)
    assert cnt == rn.numel() + rf.numel()
    del inv


@pytest.mark.parametrize("wave", ["base", "g2"])
def test_periodic_wrap_invariance_skin_reuse_and_fd_forces(wave):
    model = _model(**WAVE_G.get(wave, {}))
    z, R, mol, mq = _cluster(6, seed=2)
    cell = torch.tensor([[11.0, 0.0, 0.0], [1.0, 11.5, 0.0], [-0.8, 0.6, 12.0]],
                        dtype=torch.float64)
    R = torch.as_tensor(R) + cell.sum(0) / 2

    def make():
        return FF4PeriodicEnergy(model, z, mol, mq, cell_nm=cell / 10, r_cut=5.0,
                                 skin=0.6, accuracy=1e-7, pol_cg_iters=60,
                                 pol_warm_start=False)

    eng = make()
    e1, f1 = eng.energy_forces(R / 10, cell / 10)
    # wrap every atom by a random lattice vector
    frac = R @ torch.linalg.inv(cell)
    k = torch.randint(-2, 3, frac.shape, generator=torch.Generator().manual_seed(1))
    e2, f2 = make().energy_forces(((frac + k) @ cell) / 10, cell / 10)
    assert abs(float(e2 - e1)) < 1e-8
    assert float((f2 - f1).abs().max()) < 1e-6
    # small move: stale (skin) list equals a fresh rebuild
    dR = 0.05 * torch.randn(R.shape, generator=torch.Generator().manual_seed(5),
                            dtype=torch.float64)
    n0 = eng.pairs.n_rebuilds
    e3, _ = eng.energy_forces((R + dR) / 10, cell / 10)
    assert eng.pairs.n_rebuilds == n0
    e4, _ = make().energy_forces((R + dR) / 10, cell / 10)
    assert abs(float(e3 - e4)) < 1e-8
    # central finite difference along a random direction
    v = torch.randn(R.shape, generator=torch.Generator().manual_seed(0),
                    dtype=torch.float64)
    v /= v.norm()
    h = 1e-5
    with torch.no_grad():
        ep = eng(R / 10 + h * v, cell / 10)
        em = eng(R / 10 - h * v, cell / 10)
    fd = float((ep - em) / (2 * h))
    an = float(-(f1 * v).sum())
    assert abs(fd - an) <= 1e-6 * max(1.0, abs(an))


def test_openmm_system_has_masses_only():
    pytest.importorskip("openmm")
    z, _, _, _ = _cluster(2)
    system = openmm_system(z, cell_nm=np.eye(3) * 2.0)
    assert system.getNumParticles() == len(z)
    assert system.getNumForces() == 0
    assert abs(system.getParticleMass(0)._value - 22.99) < 0.01


def test_outer_point_shell_is_continuous_and_close():
    """r_outer: far pairs beyond r_outer use point multipoles (no exchange/CT),
    blended by a C2 switch over [r_outer - width, r_outer].  The energy must
    not depend on when the list was built, forces must match FD, and the shell
    must stay close to the exact engine."""
    model = _model()
    z, R, mol, mq = _cluster(8, seed=3)
    cell = torch.tensor([[17.0, 0.0, 0.0], [1.0, 16.5, 0.0], [-0.8, 0.6, 17.5]],
                        dtype=torch.float64)
    R = torch.as_tensor(R) + cell.sum(0) / 2

    def make(r_outer):
        return FF4PeriodicEnergy(model, z, mol, mq, cell_nm=cell / 10, r_cut=8.0,
                                 skin=0.6, accuracy=1e-7, pol_cg_iters=60,
                                 pol_warm_start=False, r_outer=r_outer, outer_width=1.0)

    eng = make(6.5)
    e1, f1 = eng.energy_forces(R / 10, cell / 10)
    assert eng.pairs.stats["n_outer"] > 0
    e_ex, f_ex = make(None).energy_forces(R / 10, cell / 10)
    assert abs(float(e1 - e_ex)) < 5e-3  # kJ/mol
    dR = 0.05 * torch.randn(R.shape, generator=torch.Generator().manual_seed(7),
                            dtype=torch.float64)
    n0 = eng.pairs.n_rebuilds
    e3, f3 = eng.energy_forces((R + dR) / 10, cell / 10)
    assert eng.pairs.n_rebuilds == n0
    e4, f4 = make(6.5).energy_forces((R + dR) / 10, cell / 10)
    assert abs(float(e3 - e4)) < 1e-8
    assert float((f3 - f4).abs().max()) < 1e-6
    v = torch.randn(R.shape, generator=torch.Generator().manual_seed(0),
                    dtype=torch.float64)
    v /= v.norm()
    h = 1e-5
    with torch.no_grad():
        ep = eng(R / 10 + h * v, cell / 10)
        em = eng(R / 10 - h * v, cell / 10)
    fd = float((ep - em) / (2 * h))
    an = float(-(f1 * v).sum())
    assert abs(fd - an) <= 1e-6 * max(1.0, abs(an))
    assert float((f1 - f_ex).abs().max()) < 0.1


def test_trunk_mirrored_edges_match_directed():
    """Pair-symmetric filters evaluated once per pair equal the directed path."""
    trunk = _model().so3lr_trunk
    z, R, mol, mq = _cluster(4)
    zt = torch.as_tensor(z)
    Rt = torch.as_tensor(R)
    iu = torch.triu_indices(len(z), len(z), 1)
    d = Rt[iu[1]] - Rt[iu[0]]
    keep = d.norm(dim=-1) < 4.5
    ai, aj, d = iu[0][keep], iu[1][keep], d[keep]
    edges = torch.stack([torch.cat([ai, aj]), torch.cat([aj, ai])])
    ev = torch.cat([d, -d])
    mon = torch.as_tensor(mol)
    q = torch.as_tensor(mq)
    ref = trunk(zt, Rt, edges, mon, q, None, edge_vec=ev)
    out = trunk(zt, Rt, edges, mon, q, None, edge_vec=ev, mirrored_edges=True)
    for a, b in zip(ref, out):
        assert torch.allclose(a, b, rtol=0, atol=1e-12)


def test_engine_fast_paths_match_reference_paths():
    """Mirrored trunk filters and per-node split first layers (topology head,
    adapter) reproduce the plain paths: fp64 energy and forces."""
    model = _model()
    z, R, mol, mq = _cluster(6, seed=2)
    pos = torch.as_tensor(R / 10.0)
    diam = float(np.linalg.norm(R[:, None] - R[None], axis=-1).max())
    out = {}
    for fast in (True, False):
        eng = FF4PeriodicEnergy(model, z, mol, mq, r_cut=diam + 1.0, skin=0.5,
                                pol_cg_iters=60, pol_warm_start=False)
        eng.mirrored_trunk = fast
        eng.split_edge_linear = fast
        eng.undirected_front = fast
        out[fast] = eng.energy_forces(pos)
    assert abs(float(out[True][0] - out[False][0])) < 1e-9
    assert float((out[True][1] - out[False][1]).abs().max()) < 1e-8


def test_checkpointed_far_chunks_match_one_group():
    """far_chunks > 1 (checkpointed slices of the far-pair group) and
    checkpoint_front (recomputed trunk/topology/adapter) give the same energy and
    forces as the plain path (fp64, triclinic box with far pairs)."""
    model = _model()
    z, R, mol, mq = _cluster(8, seed=3)
    cell = torch.tensor([[17.0, 0.0, 0.0], [1.0, 16.5, 0.0], [-0.8, 0.6, 17.5]],
                        dtype=torch.float64)
    R = torch.as_tensor(R) + cell.sum(0) / 2
    out = {}
    for k in (1, 4):
        eng = FF4PeriodicEnergy(model, z, mol, mq, cell_nm=cell / 10, r_cut=8.0,
                                skin=0.6, accuracy=1e-7, pol_cg_iters=60,
                                pol_warm_start=False, far_chunks=k,
                                checkpoint_front=k > 1)
        out[k] = eng.energy_forces(R / 10, cell / 10)
        assert eng.pairs.stats["n_far"] > 0
    assert abs(float(out[4][0] - out[1][0])) < 1e-9
    assert float((out[4][1] - out[1][1]).abs().max()) < 1e-8


@pytest.mark.parametrize("wave", ["base", "g2"])
def test_undirected_front_matches_directed_periodic(wave):
    """Undirected trunk/adapter layers with periodic edge vectors reproduce the
    directed paths (fp64, triclinic box, pairs across the boundary)."""
    model = _model(**WAVE_G.get(wave, {}))
    z, R, mol, mq = _cluster(8, seed=3)
    cell = torch.tensor([[13.0, 0.0, 0.0], [1.0, 12.5, 0.0], [-0.8, 0.6, 13.5]],
                        dtype=torch.float64)
    R = torch.as_tensor(R) + cell.sum(0) / 2
    out = {}
    for und in (True, False):
        eng = FF4PeriodicEnergy(model, z, mol, mq, cell_nm=cell / 10, r_cut=6.0,
                                skin=0.6, accuracy=1e-7, pol_cg_iters=60,
                                pol_warm_start=False)
        eng.undirected_front = und
        out[und] = eng.energy_forces(R / 10, cell / 10)
    assert abs(float(out[True][0] - out[False][0])) < 1e-9
    assert float((out[True][1] - out[False][1]).abs().max()) < 1e-8
