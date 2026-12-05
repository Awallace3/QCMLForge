"""FF-3 batches of whole structures for total-energy and force training.

FF-2/FF-3 batches describe *dimers*: two monomers, intramonomer trunk edges,
and the intermolecular atom pairs ``ai``/``aj``.  A total-energy structure (a
molecule, a dimer, an ion-water cluster) is mapped onto the same layout:

* the structure is the "dimer" (``atom_dimer``; ``n`` structures);
* its covalent connected components are the monomers (``monomer``), so a
  DES15k dimer gets its two molecules back and an ion-water cluster gets one
  monomer per ion and per water;
* ``ai``/``aj``/``pair_dimer`` are every intermolecular (cross-monomer) pair,
  as before, and ``intra_i``/``intra_j``/``intra_dimer`` every intramolecular
  pair ``i < j``, with ``intra_hops`` the covalent bond-graph distance capped
  at ``MAX_HOPS`` (1 = 1-2, 2 = 1-3, 3 = 1-4, 4 = 1-5 or further), which is
  what exclusion and 1-4 scaling rules need.

Monomer charges are not labels of these data sets; :func:`fragment_charges`
infers them and reports how (``charge_rule``).  Energies are in eV and forces
in eV/Angstrom, exactly as stored; ``energy_ref`` holds the per-element
reference so ``energy - energy_ref`` is the trainable residual.

The default is ``mode="continuous"``: no topology at all (one unit per
structure, total charge only, structure-wide edges, all pairs), as SO3LR and
PENNE do, so bonds can break and form.  The fragment layout above is
``mode="fragments"``, kept for diagnostics and SAPT-style comparison.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch

from ..ff1 import elements as ff1_elements
from ..ff1.batching import intramonomer_edges
from . import batching as ff2_batching

MAX_HOPS = 4
BOND_SCALE = 1.25        # same covalent rule as ff2.batching.covalent_fragments
# Formal charges assumed for isolated (monatomic) ions.
ION_CHARGE = {3: 1, 11: 1, 19: 1, 37: 1, 55: 1, 4: 2, 12: 2, 20: 2, 38: 2,
              56: 2, 9: -1, 17: -1, 35: -1, 53: -1}
# charge_rule codes
RULE_SINGLE, RULE_IONS, RULE_NEUTRAL, RULE_AMBIGUOUS = 0, 1, 2, 3
RULE_NAMES = ("single_fragment", "ion_rule", "assumed_neutral", "ambiguous")
# Alkali and alkaline-earth metals never bond covalently here.  The plain
# radius rule bonds Na+ to a coordinating water O at 2.4 A (cut 2.77 A), which
# would merge every ion-water cluster into one fragment.  FF-2's own
# ``batching.covalent_fragments`` has no such exception.
NONBONDING = frozenset({3, 4, 11, 12, 19, 20, 37, 38, 55, 56})

_R_COV = np.asarray(ff1_elements.table("r_cov"))


def bond_graph(z: np.ndarray, pos: np.ndarray) -> np.ndarray:
    """(N, N) bool covalent adjacency: ``r < 1.25 (r_cov,i + r_cov,j)``,
    never for a :data:`NONBONDING` metal."""
    d = np.linalg.norm(pos[:, None] - pos[None], axis=-1)
    cut = BOND_SCALE * (_R_COV[z][:, None] + _R_COV[z][None, :])
    metal = np.isin(z, list(NONBONDING))
    adj = (d < cut) & ~metal[:, None] & ~metal[None, :]
    np.fill_diagonal(adj, False)
    return adj


def hop_matrix(adj: np.ndarray, max_hops: int = MAX_HOPS) -> np.ndarray:
    """Bond-graph distance, capped at ``max_hops`` (also for disconnected)."""
    n = len(adj)
    hops = np.full((n, n), max_hops, np.int64)
    np.fill_diagonal(hops, 0)
    reach = np.eye(n, dtype=bool)
    frontier = np.eye(n, dtype=bool)
    a = adj.astype(np.int64)
    for k in range(1, max_hops):
        frontier = ((frontier.astype(np.int64) @ a) > 0) & ~reach
        hops[frontier] = k
        reach |= frontier
    return hops


def components(adj: np.ndarray) -> np.ndarray:
    """Connected-component label per atom, numbered by first atom."""
    n = len(adj)
    label = np.full(n, -1, np.int64)
    c = 0
    for s in range(n):
        if label[s] >= 0:
            continue
        stack = [s]
        label[s] = c
        while stack:
            i = stack.pop()
            for j in np.nonzero(adj[i])[0]:
                if label[j] < 0:
                    label[j] = c
                    stack.append(j)
        c += 1
    return label


def fragment_charges(z: np.ndarray, frag: np.ndarray, total: int):
    """Integer charge per fragment and the rule that produced it.

    One fragment takes the total.  Otherwise monatomic fragments of
    :data:`ION_CHARGE` elements take their formal charge; if exactly one
    other fragment remains it takes what is left, and if the rest is zero all
    other fragments are taken as neutral (an assumption: a zwitterion pair
    would also sum to zero).  Anything else is ambiguous and the remainder is
    put on the largest fragment.
    """
    nf = int(frag.max()) + 1
    if nf == 1:
        return np.array([total]), RULE_SINGLE
    q = np.zeros(nf, np.int64)
    sizes = np.bincount(frag, minlength=nf)
    is_ion = np.zeros(nf, bool)
    for f in range(nf):
        if sizes[f] == 1:
            zi = int(z[frag == f][0])
            if zi in ION_CHARGE:
                q[f], is_ion[f] = ION_CHARGE[zi], True
    rest = total - int(q.sum())
    others = np.nonzero(~is_ion)[0]
    if len(others) == 0:
        return q, RULE_IONS if rest == 0 else RULE_AMBIGUOUS
    if len(others) == 1:
        q[others[0]] = rest
        return q, RULE_IONS if is_ion.any() else RULE_SINGLE
    if rest == 0:
        return q, RULE_IONS if is_ion.any() else RULE_NEUTRAL
    q[others[np.argmax(sizes[others])]] = rest
    return q, RULE_AMBIGUOUS


def topology(z: np.ndarray, pos: np.ndarray, total_charge: int) -> dict:
    """Per-structure fragments, fragment charges and intramolecular pairs."""
    adj = bond_graph(z, pos)
    frag = components(adj)
    q, rule = fragment_charges(z, frag, int(total_charge))
    hops = hop_matrix(adj)
    i, j = np.triu_indices(len(z), k=1)
    same = frag[i] == frag[j]
    return {"frag": frag, "frag_charge": q, "rule": rule, "hops": hops,
            "intra": (i[same], j[same], hops[i[same], j[same]]),
            "inter": (i[~same], j[~same])}


def batch_from_records(records: Sequence[dict], r_cut: float = 5.0,
                       reference=None, dtype: torch.dtype = torch.float64,
                       device="cpu", mode: str = "continuous",
                       edge_scope: str | None = None,
                       diagnostics: bool = False) -> dict:
    """Molstore records (:class:`~apnet_pt.molstore.store.MolStore`) as one
    FF-2/FF-3 batch, passed through :func:`apnet_pt.ff2.batching.prepare`.

    ``mode="continuous"`` (default) builds no topology: each structure is one
    unit (``monomer == atom_dimer``) carrying only its total charge, trunk
    edges connect every atom pair of the structure within ``r_cut``, and
    ``ai``/``aj`` list every pair ``i < j`` of a structure.  Nothing depends on
    bonds, fragments or molecule identity, so bonds may break and form.
    ``diagnostics=True`` adds the covalent analysis as ``diag_frag``,
    ``diag_frag_charge`` and ``diag_charge_rule`` (not model inputs).

    ``mode="fragments"`` is the earlier dimer-style layout: covalent fragments
    are monomers with inferred charges, ``ai``/``aj`` are cross-fragment pairs
    and ``intra_*`` the within-fragment pairs with bond-graph hop counts.
    ``edge_scope`` ("monomer" default here, or "structure") sets its trunk graph.
    """
    if mode not in ("continuous", "fragments"):
        raise ValueError(f"mode {mode!r}")
    if mode == "continuous":
        if edge_scope not in (None, "structure"):
            raise ValueError("continuous mode has structure-wide edges only")
        edge_scope = "structure"
    edge_scope = edge_scope or "monomer"
    if edge_scope not in ("monomer", "structure"):
        raise ValueError(f"edge_scope {edge_scope!r}")
    frag_mode = mode == "fragments"
    z_all, R_all, mon, mq, adim = [], [], [], [], []
    ai, aj, pdim, ii, ij, ihop, idim = [], [], [], [], [], [], []
    energy, e_ref, forces, rules, charge = [], [], [], [], []
    dfrag, dq, dhops = [], [], []
    offset = n_mon = 0
    for s, rec in enumerate(records):
        z = np.asarray(rec["atomic_numbers"], np.int64)
        pos = np.asarray(rec["positions"], np.float64)
        n = len(z)
        q_tot = int(rec.get("charge") or 0)
        top = topology(z, pos, q_tot) if (frag_mode or diagnostics) else None
        z_all.append(z)
        R_all.append(pos)
        adim.append(np.full(n, s))
        if frag_mode:
            mon.append(top["frag"] + n_mon)
            mq.append(top["frag_charge"])
            a, b = top["inter"]
            a2, b2, h = top["intra"]
            ii.append(a2 + offset), ij.append(b2 + offset), ihop.append(h)
            idim.append(np.full(len(a2), s))
            n_units = len(top["frag_charge"])
        else:
            mon.append(np.full(n, n_mon))
            mq.append(np.array([q_tot]))
            a, b = np.triu_indices(n, k=1)
            n_units = 1
        ai.append(a + offset), aj.append(b + offset), pdim.append(np.full(len(a), s))
        if diagnostics:
            dhops.append(top["hops"][a, b])
        if top is not None:
            rules.append(top["rule"])
            dfrag.append(top["frag"] + (len(np.concatenate(dq)) if dq else 0))
            dq.append(top["frag_charge"])
        e = rec.get("energy")
        energy.append(np.nan if e is None else e)
        e_ref.append(0.0 if reference is None or e is None
                     else reference.record_energy(rec))
        f = rec.get("forces")
        forces.append(np.full((n, 3), np.nan) if f is None else np.asarray(f))
        charge.append(q_tot)
        offset += n
        n_mon += n_units

    def t(x, dt=torch.long):
        return torch.as_tensor(np.concatenate(x), dtype=dt, device=device)

    R = t(R_all, dtype)
    monomer = t(mon)
    atom_dimer = t(adim)
    ai_t, aj_t, pdim_t = t(ai), t(aj), t(pdim)
    if mode == "continuous":
        # Build structure-wide directed edges directly from within-structure pairs
        # (O(sum n_s^2) instead of O(N_batch^2) cdist) in symmetric half-edge order
        # [ai[near], aj[near]] + [aj[near], ai[near]] so callers can share
        # short-range pair features with directed edges without a host-sync nonzero.
        if ai_t.numel() > 0:
            d_pair = (R[aj_t].detach() - R[ai_t].detach()).norm(dim=-1)
            pair_near_idx = torch.nonzero(d_pair < r_cut).squeeze(-1)
            src_n, dst_n = ai_t[pair_near_idx], aj_t[pair_near_idx]
            edges = torch.stack(
                [torch.cat([src_n, dst_n]), torch.cat([dst_n, src_n])], dim=0
            )
        else:
            pair_near_idx = torch.empty((0,), dtype=torch.long, device=device)
            edges = torch.empty((2, 0), dtype=torch.long, device=device)
    else:
        pair_near_idx = None
        scope = monomer if edge_scope == "monomer" else atom_dimer
        edges = intramonomer_edges(R, scope, r_cut)
    n_atoms = torch.as_tensor([len(r["atomic_numbers"]) for r in records],
                              device=device)
    batch = {
        "z": t(z_all), "R": R, "edges": edges, "monomer": monomer,
        "monomer_charge": t(mq, torch.float64), "atom_dimer": atom_dimer,
        "ai": ai_t, "aj": aj_t, "pair_dimer": pdim_t, "n": len(records),
        "n_atoms": n_atoms,
        "charge": torch.as_tensor(charge, device=device),
        # read by the SO3LR trunk's charge/spin embedding (one value per unit)
        "num_unpaired_electrons": torch.as_tensor(
            [int(r.get("multiplicity") or 1) - 1 for r in records], device=device)
        if not frag_mode else None,
        "energy": torch.as_tensor(energy, dtype=torch.float64, device=device),
        "energy_ref": torch.as_tensor(e_ref, dtype=torch.float64, device=device),
        "forces": t(forces, torch.float64),
        "theory": [str(r.get("theory")) for r in records],
        "source": [str(r.get("source")) for r in records],
        # reference group of each structure (ElementReference key "source_theory")
        "group": [f"{r.get('source')}|{r.get('theory')}" for r in records],
        "subset": [str(r.get("subset")) for r in records],
        "mode": mode,
    }
    if pair_near_idx is not None:
        batch["pair_near_idx"] = pair_near_idx
        batch["edges_r_cut"] = float(r_cut)
    if batch["num_unpaired_electrons"] is None:
        del batch["num_unpaired_electrons"]
    if frag_mode:
        batch.update({"intra_i": t(ii), "intra_j": t(ij), "intra_hops": t(ihop),
                      "intra_dimer": t(idim)})
    if rules:
        key = "charge_rule" if frag_mode else "diag_charge_rule"
        batch[key] = torch.as_tensor(rules, device=device)
    if diagnostics:
        batch["diag_frag"] = t(dfrag)
        batch["diag_frag_charge"] = t(dq)
        batch["diag_hops"] = t(dhops)       # bond-graph hops of each ai/aj pair
    # labels for the induction/charge track (NaN + mask when a source lacks them)
    def per_struct(key, width):
        vals = [np.asarray(r[key], np.float64).reshape(width)
                if r.get(key) is not None else np.full(width, np.nan) for r in records]
        return torch.as_tensor(np.stack(vals), device=device)

    def per_atom(key):
        vals = [np.asarray(r[key], np.float64).reshape(-1)
                if r.get(key) is not None
                else np.full(len(r["atomic_numbers"]), np.nan) for r in records]
        return torch.as_tensor(np.concatenate(vals), device=device)

    batch["dipole"] = per_struct("dipole", 3)                 # e*Angstrom
    # a charged structure's dipole depends on the origin, which the sources do
    # not state, so it is masked; GEMS dipoles are masked by stage labels
    batch["has_dipole"] = (~torch.isnan(batch["dipole"]).any(-1)
                           & (batch["charge"] == 0))
    for key in ("hirshfeld_ratios", "a0_ratios", "mbd_a0"):   # -, -, Bohr^3
        batch[key] = per_atom(key)
        batch["has_" + key] = ~torch.isnan(batch[key])
    batch["has_energy"] = ~torch.isnan(batch["energy"])
    batch["has_forces"] = ~torch.isnan(batch["forces"]).any(-1)
    # Set FF-2's fragment keys from our units so ``prepare`` does not recompute
    # them with its covalent rule (which also merges Na+ with its water).
    batch["atom_frag"] = monomer
    batch["n_frag"] = torch.zeros(n_mon, dtype=torch.long, device=device)
    batch["edge_same_frag"] = monomer[edges[0]] == monomer[edges[1]]
    batch.update(ff2_batching.dimer_layout(atom_dimer, len(records)))
    return ff2_batching.prepare(batch)


__all__ = ["batch_from_records", "topology", "fragment_charges", "bond_graph",
           "hop_matrix", "RULE_NAMES", "MAX_HOPS"]
