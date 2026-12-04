"""SAPT dimers as continuous (topology-free) batches.

A SAPT label is an interaction energy, ``E(AB) - E(A) - E(B)``.  In
``mode="subtract"`` (proposal decision D5) every dimer becomes three ordinary
structures, AB, A and B, built by the same
:func:`~apnet_pt.ff2.total_batching.batch_from_records` as total-energy data:
one unit per structure carrying only its total charge, structure-wide edges and
every pair ``i < j``.  The model never sees which atoms belong to which monomer;
monomer identity exists only in the supervision keys below.  A model's
interaction energy is then :func:`interaction` of its per-structure energies,
and any per-component split (elst, exch, ind, disp) is subtracted the same way.

``mode="dimer"`` emits only the AB structures (supervision keys still mark the
monomers), for objectives that read components off the dimer directly.

Extra batch keys (``n`` is the number of structures, ``D`` of dimers):

=====================  ============  ==========================================
``sapt_mode``          str           ``"subtract"`` or ``"dimer"``
``sapt_n``             int           D
``sapt_role``          (n,) long     0 = AB, 1 = A, 2 = B
``sapt_struct_dimer``  (n,) long     dimer of each structure (0..D-1)
``sapt_kcal``          (D, 4) f64    labels elst, exch, ind, disp (kcal/mol)
``sapt_qA/qB``         (D,) f64      formal monomer charges
``sapt_min_dist``      (D,) f64      closest A-B atom distance (Angstrom)
``sapt_index``         (D,) long     dimer index in its store split
``sapt_source``        list[str]     per-dimer source tag (e.g. splinter, omol25)
``atom_monomer``       (N,) long     0 if the atom is in A, 1 if in B
``atom_ab_index``      (N,) long     the same atom's index in its AB structure
=====================  ============  ==========================================

Readers: :class:`DimerStore` reads ``mastiff-classical-store-v1`` splits, the
format of the SPLINTER SAPT0 stores (``sapt0-1600k-*``) and of the
SPLINTER+OMol25 hybrid SAPT stores (``omol25-splinter-sapt0indu-*``).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch import Tensor

from ..ff2 import total_batching as tb
from .packing import pair_count

SAPT_COMPONENTS = ("elst", "exch", "ind", "disp")
KCAL_PER_EV = 23.060548
MODES = ("subtract", "dimer")
STORE_FORMAT = "mastiff-classical-store-v1"
STORE_ARRAYS = ("z", "R", "atom_offsets", "natoms", "charges", "targets",
                "pickle_row")

# label theory by dataset-id prefix (longest match wins)
THEORY_BY_DATASET = {
    "sapt0-1600k": "sapt0",
    "omol25-splinter-sapt0indu-d4i": "saptpbe0-elst-exch+sapt0-ind+d4i-disp",
    "omol25-splinter-sapt0indu": "saptpbe0-elst-exch+sapt0-ind+d4-disp",
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def theory_of(dataset_id: str) -> str:
    keys = [k for k in THEORY_BY_DATASET if dataset_id.startswith(k)]
    if not keys:
        raise KeyError(f"no SAPT theory known for dataset {dataset_id!r}; "
                       "pass theory=")
    return THEORY_BY_DATASET[max(keys, key=len)]


def lowest_multiplicity(z: np.ndarray, charge: int) -> int:
    """1 for an even electron count, 2 for odd (the stores carry no spin)."""
    return 1 + int((int(np.sum(z)) - int(charge)) % 2)


def structure_cost(na: int, nb: int, mode: str) -> tuple[int, int]:
    """(atoms, pairs) one dimer adds to a batch in ``mode``."""
    if mode == "subtract":
        return 2 * (na + nb), pair_count(na + nb) + pair_count(na) + pair_count(nb)
    return na + nb, pair_count(na + nb)


def dimer_records(dimers: Sequence[dict], mode: str = "subtract",
                  group: str | None = None) -> tuple[list[dict], list[int], list[int]]:
    """Molstore-style records for ``dimers`` (dicts with ``zA RA zB RB qA qB``
    and optional ``source``/``theory``), plus each structure's role and dimer.
    """
    if mode not in MODES:
        raise ValueError(f"mode {mode!r}")
    recs, role, owner = [], [], []
    for d, dm in enumerate(dimers):
        za, zb = np.asarray(dm["zA"], np.int64), np.asarray(dm["zB"], np.int64)
        ra = np.asarray(dm["RA"], np.float64).reshape(-1, 3)
        rb = np.asarray(dm["RB"], np.float64).reshape(-1, 3)
        qa, qb = int(round(float(dm.get("qA", 0)))), int(round(float(dm.get("qB", 0))))
        parts = [(np.concatenate([za, zb]), np.concatenate([ra, rb]), qa + qb)]
        if mode == "subtract":
            parts += [(za, ra, qa), (zb, rb, qb)]
        source = str(dm.get("source", "sapt"))
        theory = str(dm.get("theory", "sapt"))
        for k, (z, R, q) in enumerate(parts):
            rec = {"atomic_numbers": z, "positions": R, "charge": q,
                   "multiplicity": lowest_multiplicity(z, q),
                   "energy": None, "forces": None, "source": source,
                   "theory": theory, "subset": f"sapt__{source}"}
            if group is not None:
                rec["source"], rec["theory"] = group.split("|", 1) if "|" in group \
                    else (group, theory)
            recs.append(rec)
            role.append(k)
            owner.append(d)
    return recs, role, owner


def batch_from_dimers(dimers: Sequence[dict], mode: str = "subtract",
                      r_cut: float = 5.0, device="cpu",
                      group: str | None = None,
                      dtype: torch.dtype = torch.float64) -> dict:
    """Continuous batch of ``dimers`` (see the module docstring).

    ``group`` overrides each structure's ``source|theory`` group, i.e. which
    reference group / per-theory head a model applies to the SAPT structures
    (default: the dimer's own ``source|theory``).  Per-element terms cancel
    exactly in :func:`interaction`, so the choice only matters for heads that
    differ by group.
    """
    recs, role, owner = dimer_records(dimers, mode, group)
    b = tb.batch_from_records(recs, r_cut=r_cut, dtype=dtype, device=device)
    D = len(dimers)
    na = [len(dm["zA"]) for dm in dimers]
    # atom bookkeeping: monomer of every atom and its index in the AB structure
    mon, ab_index, ab_start = [], [], {}
    offset = 0
    for s, (k, d) in enumerate(zip(role, owner)):
        n = len(recs[s]["atomic_numbers"])
        if k == 0:
            ab_start[d] = offset
            mon.append(np.r_[np.zeros(na[d], np.int64), np.ones(n - na[d], np.int64)])
            ab_index.append(offset + np.arange(n))
        elif k == 1:
            mon.append(np.zeros(n, np.int64))
            ab_index.append(ab_start[d] + np.arange(n))
        else:
            mon.append(np.ones(n, np.int64))
            ab_index.append(ab_start[d] + na[d] + np.arange(n))
        offset += n

    def t(x, dt=torch.long):
        return torch.as_tensor(np.asarray(x), dtype=dt, device=device)

    dmin = []
    for dm in dimers:
        ra = np.asarray(dm["RA"], np.float64).reshape(-1, 3)
        rb = np.asarray(dm["RB"], np.float64).reshape(-1, 3)
        dmin.append(float(np.sqrt(((ra[:, None] - rb[None]) ** 2).sum(-1)).min()))
    b.update({
        "sapt_mode": mode, "sapt_n": D,
        "sapt_role": t(role), "sapt_struct_dimer": t(owner),
        "sapt_kcal": t(np.stack([np.asarray(dm.get("sapt_kcal", [np.nan] * 4),
                                            np.float64) for dm in dimers]),
                       torch.float64),
        "sapt_qA": t([float(dm.get("qA", 0)) for dm in dimers], torch.float64),
        "sapt_qB": t([float(dm.get("qB", 0)) for dm in dimers], torch.float64),
        "sapt_min_dist": t(dmin, torch.float64),
        "sapt_index": t([int(dm.get("index", -1)) for dm in dimers]),
        "sapt_source": [str(dm.get("source", "sapt")) for dm in dimers],
        "atom_monomer": t(np.concatenate(mon)),
        "atom_ab_index": t(np.concatenate(ab_index)),
    })
    return b


def interaction(e_struct: Tensor, batch: dict) -> Tensor:
    """``E(AB) - E(A) - E(B)`` per dimer from per-structure values ``(n, ...)``
    (in ``mode="dimer"``: ``E(AB)``, which is an interaction energy only if
    the model's energy is)."""
    sign = torch.where(batch["sapt_role"] == 0, 1.0, -1.0).to(e_struct.dtype)
    sign = sign.reshape(-1, *([1] * (e_struct.dim() - 1)))
    out = e_struct.new_zeros((int(batch["sapt_n"]), *e_struct.shape[1:]))
    return out.index_add(0, batch["sapt_struct_dimer"], sign * e_struct)


class DimerStore:
    """One split of a ``mastiff-classical-store-v1`` SAPT store.

    Loads only the arrays the continuous builder needs; ``verify`` checks
    their size and SHA-256 against ``manifest.json`` (slow on the 1.5 M-row
    store).  ``source_tags`` (one string per dimer, e.g. from the raw pickle's
    ``source`` column at ``pickle_row``) enables :meth:`ids` filtering;
    without it every dimer is tagged with the dataset id.
    """

    def __init__(self, root, split: str, *, verify: bool = False,
                 expect_manifest_sha256: str | None = None,
                 theory: str | None = None, source_tags=None,
                 limit: int | None = None):
        self.root = Path(root) / split
        self.split = split
        mpath = self.root / "manifest.json"
        self.manifest_sha256 = _sha256(mpath)
        if expect_manifest_sha256 and self.manifest_sha256 != expect_manifest_sha256:
            raise ValueError(f"{self.root}: manifest sha {self.manifest_sha256} "
                             f"!= {expect_manifest_sha256}")
        m = json.loads(mpath.read_text())
        if m.get("format") != STORE_FORMAT or m.get("split") != split:
            raise ValueError(f"{self.root} is not a {STORE_FORMAT} {split} split")
        self.dataset_id = m["dataset_id"]
        self.theory = theory or theory_of(self.dataset_id)
        arr = {}
        for name in STORE_ARRAYS:
            path = self.root / f"{name}.npy"
            spec = m["files"][name]
            if verify and (path.stat().st_size != spec["bytes"]
                           or _sha256(path) != spec["sha256"]):
                raise ValueError(f"{path} does not match the manifest")
            arr[name] = np.load(path, allow_pickle=False)
        n = len(arr["natoms"]) if limit is None else min(int(limit), len(arr["natoms"]))
        self.n = n
        self.atom_offsets = arr["atom_offsets"][: n + 1].astype(np.int64)
        self.z = arr["z"][: self.atom_offsets[-1]].astype(np.int64)
        self.R = arr["R"][: self.atom_offsets[-1]].astype(np.float64)
        self.natoms = arr["natoms"][:n].astype(np.int64)
        self.charges = arr["charges"][:n].astype(np.float64)
        self.targets = arr["targets"][:n].astype(np.float64)
        self.pickle_row = arr["pickle_row"][:n].astype(np.int64)
        if source_tags is None:
            self.source = np.full(n, self.dataset_id, dtype=object)
        else:
            tags = np.asarray(source_tags, dtype=object)
            if len(tags) < n:
                raise ValueError("source_tags shorter than the store")
            self.source = tags[:n]

    def __len__(self) -> int:
        return self.n

    def ids(self, source: str | Sequence[str] | None = None) -> np.ndarray:
        """Dimer indices, optionally only those whose tag is in ``source``."""
        if source is None:
            return np.arange(self.n)
        want = {source} if isinstance(source, str) else set(source)
        return np.nonzero(np.isin(self.source, list(want)))[0]

    def dimer(self, i: int) -> dict:
        a = self.atom_offsets[i]
        na, nb = (int(x) for x in self.natoms[i])
        z, R = self.z[a:a + na + nb], self.R[a:a + na + nb]
        return {"zA": z[:na], "RA": R[:na], "zB": z[na:], "RB": R[na:],
                "qA": self.charges[i, 0], "qB": self.charges[i, 1],
                "sapt_kcal": self.targets[i], "index": int(i),
                "pickle_row": int(self.pickle_row[i]),
                "source": str(self.source[i]), "theory": self.theory}

    def pack(self, ids: Sequence[int], mode: str = "subtract",
             max_atoms: int | None = 1024, max_pairs: int | None = 35_000,
             max_dimers: int | None = 32) -> list[np.ndarray]:
        """Consecutive ``ids`` in chunks under the budgets, counting every
        structure the mode emits; a dimer over budget is a chunk alone."""
        chunks, cur, atoms, pairs = [], [], 0, 0
        for i in ids:
            na, nb = (int(x) for x in self.natoms[int(i)])
            a, p = structure_cost(na, nb, mode)
            if cur and ((max_atoms is not None and atoms + a > max_atoms)
                        or (max_pairs is not None and pairs + p > max_pairs)
                        or (max_dimers is not None and len(cur) >= max_dimers)):
                chunks.append(np.asarray(cur, np.int64))
                cur, atoms, pairs = [], 0, 0
            cur.append(int(i))
            atoms += a
            pairs += p
        if cur:
            chunks.append(np.asarray(cur, np.int64))
        return chunks

    def batch(self, ids: Sequence[int], mode: str = "subtract", r_cut: float = 5.0,
              device="cpu", group: str | None = None) -> dict:
        return batch_from_dimers([self.dimer(int(i)) for i in ids], mode=mode,
                                 r_cut=r_cut, device=device, group=group)
