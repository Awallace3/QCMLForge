"""Read memory-mapped total-energy and SAPT splits for joint training.

Each structure forms one continuous graph. The SAPT fragment
assignment is returned separately for supervision; it is not an
input feature of the continuous graph.
"""

import hashlib
import json
import math
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path

import numpy as np
import torch


def shard_size_paired(
    chunks: Sequence[np.ndarray],
    world_size: int,
    rank: int,
    rng: np.random.Generator,
) -> list[np.ndarray]:
    """Assign one chunk per rank at each step while keeping neighboring sizes together.

    Supply the same size-sorted chunks and RNG state on every rank.
    An incomplete group is padded by repeating chunks from the tail.
    Returns the rank's shuffled list; a rank outside the world raises ValueError.
    """
    if not 0 <= rank < world_size:
        raise ValueError("rank must be in [0, world_size)")
    n = len(chunks)
    if not n:
        return []
    if world_size == 1:
        return [chunks[i] for i in rng.permutation(n)]
    padded = list(chunks)
    padded.extend(chunks[n - 1 - k % n] for k in range(-n % world_size))
    return [
        padded[group * world_size + rng.permutation(world_size)[rank]]
        for group in rng.permutation(len(padded) // world_size)
    ]


def plan_joint_epoch(
    te: Sequence[np.ndarray],
    sapt: Sequence[np.ndarray],
    *,
    start_idx: int = 0,
) -> Iterator[tuple[np.ndarray, Sequence[np.ndarray]]]:
    """Distribute SAPT batches across total-energy steps using integer boundaries.

    Yields a total-energy batch and its consecutive slice of SAPT batches,
    possibly empty. ``start_idx`` resumes at a zero-based total-energy step
    without redistributing earlier batches. An invalid start index or SAPT
    data without total-energy steps raises ValueError.
    """
    if not 0 <= start_idx <= len(te) or (not len(te) and len(sapt)):
        raise ValueError("invalid start index or SAPT batches without TE steps")
    for step in range(start_idx, len(te)):
        lo = step * len(sapt) // len(te)
        hi = (step + 1) * len(sapt) // len(te)
        yield te[step], sapt[lo:hi]


def _layout(group: torch.Tensor, counts: torch.Tensor) -> dict:
    """Construct local and global atom indices for unordered pairs grouped by structure."""
    n = len(counts)
    offsets = counts.cumsum(0) - counts
    local = torch.arange(len(group)) - offsets[group]
    width = int(counts.max())
    slots = torch.arange(width) < counts[:, None]
    upper = torch.ones(width, width, dtype=torch.bool).triu(1)
    # For i < j a valid j implies a valid i. No cross-structure pairs.
    pair, i, j = torch.where(slots[:, None, :] & upper)
    return {
        "pol_k": offsets[pair] + i,
        "pol_l": offsets[pair] + j,
        "pol_dimer": pair,
        "pol_lk": i,
        "pol_ll": j,
        "atom_local": local,
        "slots": slots,
        "n_dimer": torch.zeros(n, dtype=torch.long),
    }


def _digest(path: Path) -> str:
    """Read the file in binary mode and return its SHA-256 digest as hexadecimal text."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _read_arrays(
    root: Path, manifest: dict, schema: dict, verify: bool
) -> dict[str, np.ndarray]:
    """Load arrays with required shapes and dtype kinds, optionally verifying byte
    counts and SHA-256 digests.
    """
    arrays = {}
    for name, (shape, kinds) in schema.items():
        path = root / f"{name}.npy"
        spec = manifest["files"][name]
        if verify and (
            path.stat().st_size != spec["bytes"] or _digest(path) != spec["sha256"]
        ):
            raise ValueError(f"{path} digest mismatch")
        a = np.load(path, mmap_mode="r", allow_pickle=False)
        if a.dtype.kind not in kinds or a.shape != shape:
            raise ValueError(
                f"unexpected dtype or shape for {path}: {a.dtype} {a.shape}"
            )
        arrays[name] = a
    return arrays


class _Split:
    """Shared manifest reader, row packer and continuous-coordinate graph builder for
    the two training stores.
    """

    def _load(
        self,
        root,
        split,
        fmt,
        fields,
        *,
        verify,
        expect_manifest_sha256,
        limit,
        forces=False,
    ) -> tuple[dict, dict]:
        """Validate the split manifest and atom offsets, then expose the requested
        prefix of rows and atoms.
        """
        self.root = Path(root) / split
        self.split = split
        path = self.root / "manifest.json"
        data = path.read_bytes()
        self.manifest_sha256 = hashlib.sha256(data).hexdigest()
        if (
            expect_manifest_sha256 is not None
            and self.manifest_sha256 != expect_manifest_sha256
        ):
            raise ValueError(f"manifest digest mismatch: {path}")
        manifest = json.loads(data)
        if manifest.get("format") != fmt or manifest.get("split") != split:
            raise ValueError(f"unexpected format or split in {path}")
        n = manifest["records"]
        if limit is not None and limit < 0:
            raise ValueError("limit must be nonnegative")
        self.n = n if limit is None else min(n, limit)
        fields = {k: ((n, *tail), kinds) for k, (tail, kinds) in fields.items()}
        fields["atom_offsets"] = ((n + 1,), "iu")
        rows = _read_arrays(self.root, manifest, fields, verify)
        offsets = np.asarray(rows["atom_offsets"], dtype=np.int64)
        natoms = np.asarray(rows["natoms"], dtype=np.int64)
        sizes = natoms if natoms.ndim == 1 else natoms.sum(axis=1)
        if (
            offsets[0]
            or np.any(natoms <= 0)
            or not np.array_equal(np.diff(offsets), sizes)
        ):
            raise ValueError(f"atom offsets disagree with atom counts in {path}")
        self.atom_offsets = offsets[: self.n + 1]
        self.natoms = natoms[: self.n]
        self._sizes = sizes[: self.n]
        self.pair_counts = self._sizes * (self._sizes - 1) // 2
        n_atoms = int(offsets[-1])
        schema = {"z": ((n_atoms,), "iu"), "R": ((n_atoms, 3), "f")}
        if forces:
            schema["forces"] = ((n_atoms, 3), "f")
        atoms = _read_arrays(self.root, manifest, schema, verify)
        stop = self.atom_offsets[-1]
        self.z = atoms["z"][:stop]
        self.R = atoms["R"][:stop]
        if forces:
            self.forces = atoms["forces"][:stop]
        return manifest, {k: v[: self.n] for k, v in rows.items()}

    def __len__(self) -> int:
        """Count split rows after the optional record limit."""
        return self.n

    def _ids(self, ids, *, allow_empty=False) -> np.ndarray:
        """Validate one-dimensional row indices and convert them to int64, allowing
        empty input only on request.
        """
        ids = np.asarray(ids)
        if ids.ndim != 1 or (not ids.size and not allow_empty):
            raise ValueError("expected a nonempty vector of row indices")
        if ids.size and (
            ids.dtype.kind not in "iu" or ids.min() < 0 or ids.max() >= self.n
        ):
            raise ValueError("invalid row indices for split")
        return ids.astype(np.int64, copy=False)

    def _pack(
        self, ids, max_atoms, max_pairs, count, bucketed, rng, size_jitter, shuffle
    ):
        """Greedily pack rows under record, atom and pair budgets; an oversized row
        forms a singleton batch.
        """
        if min(max_atoms, max_pairs, count) <= 0 or not 0 <= size_jitter < 1:
            raise ValueError("expected positive budgets and jitter in [0, 1)")
        ids = self._ids(ids, allow_empty=True)
        if bucketed:
            keys = self._sizes[ids].astype(np.float64)
            if rng is not None:
                if size_jitter:
                    keys *= 1 + rng.uniform(-size_jitter, size_jitter, len(ids))
                else:
                    keys += rng.uniform(0.0, 1e-4, len(ids))
            ids = ids[np.argsort(keys, kind="stable")]

        batches = []
        start = atoms = pairs = 0
        for pos, idx in enumerate(ids):
            na, npairs = int(self._sizes[idx]), int(self.pair_counts[idx])
            if pos > start and (
                pos - start >= count
                or atoms + na > max_atoms
                or pairs + npairs > max_pairs
            ):
                batches.append(ids[start:pos])
                start, atoms, pairs = pos, 0, 0
            atoms += na
            pairs += npairs
        if start < len(ids):
            batches.append(ids[start:])
        if bucketed and shuffle and rng is not None and len(batches) > 1:
            return [batches[i] for i in rng.permutation(len(batches))]
        return batches

    def _graph(self, ids, charges, r_cut):
        """Return the CPU graph and source atom indices, with float64 coordinates and
        edges in both directions below the cutoff.
        """
        if not math.isfinite(r_cut) or r_cut <= 0:
            raise ValueError("r_cut must be finite and positive")
        counts = torch.from_numpy(self._sizes[ids])
        group = torch.repeat_interleave(torch.arange(len(ids)), counts)
        layout = _layout(group, counts)
        atoms = self.atom_offsets[ids][group.numpy()] + layout["atom_local"].numpy()
        z = torch.from_numpy(self.z[atoms]).long()
        xyz = torch.from_numpy(self.R[atoms]).double()
        i, j = layout["pol_k"], layout["pol_l"]
        near = torch.where((xyz[j] - xyz[i]).norm(dim=-1) < r_cut)[0]
        a, b = i[near], j[near]
        return {
            "z": z,
            "R": xyz,
            "edges": torch.stack((torch.cat((a, b)), torch.cat((b, a)))),
            "pair_near_idx": near,
            "edges_r_cut": float(r_cut),
            "monomer": group,
            "monomer_charge": charges.double(),
            "atom_dimer": group,
            "ai": i,
            "aj": j,
            "pair_dimer": layout["pol_dimer"],
            "n": len(ids),
            "n_atoms": counts,
            "charge": charges.round().long(),
            **layout,
        }, atoms


class MinimalDimerStore(_Split):
    """Read two-fragment structures and targets from a split manifest and construct
    dimer and monomer layouts on demand.
    """

    def __init__(
        self,
        root: str | Path,
        split: str,
        *,
        verify: bool = True,
        expect_manifest_sha256: str | None = None,
        limit: int | None = None,
    ) -> None:
        """Open a dimer split with manifest checks and expose charges and targets as
        float64 arrays.
        """
        _, rows = self._load(
            root,
            split,
            "mastiff-classical-store-v1",
            {"natoms": ((2,), "iu"), "charges": ((2,), "iuf"), "targets": ((4,), "f")},
            verify=verify,
            expect_manifest_sha256=expect_manifest_sha256,
            limit=limit,
        )
        self.charges = np.asarray(rows["charges"], dtype=np.float64)
        self.targets = np.asarray(rows["targets"], dtype=np.float64)

    def pack_ids(
        self,
        ids: Sequence[int] | np.ndarray,
        *,
        max_atoms: int = 768,
        max_pairs: int = 25_000,
        max_dimers: int = 32,
        bucketed: bool = False,
        rng: np.random.Generator | None = None,
        size_jitter: float = 0.15,
        shuffle_batches: bool = True,
    ) -> list[np.ndarray]:
        """Pack row indices under atom, unordered-pair and dimer budgets, preserving
        input order unless bucketing is enabled.
        """
        return self._pack(
            ids,
            max_atoms,
            max_pairs,
            max_dimers,
            bucketed,
            rng,
            size_jitter,
            shuffle_batches,
        )

    def batch_continuous_cpu(
        self,
        ids: Sequence[int] | np.ndarray,
        *,
        r_cut: float = 4.5,
        include_mon_layout: bool = True,
    ) -> tuple[dict, torch.Tensor, torch.Tensor, torch.Tensor, dict | None]:
        """Build one CPU graph for a nonempty vector of dimer row indices.

        The return tuple contains the graph dictionary, a Boolean B-fragment
        mask per atom, fragment A charges, targets in row order and an
        optional monomer layout. With ``include_mon_layout=False`` the last
        item is None. Graph coordinates and targets are float64. An invalid
        index or nonpositive or nonfinite cutoff raises ValueError.
        """
        ids = self._ids(ids)
        charges = torch.from_numpy(self.charges[ids])
        batch, _ = self._graph(ids, charges.sum(1), r_cut)
        counts = torch.from_numpy(self.natoms[ids]).flatten()
        is_b = torch.repeat_interleave(
            torch.tensor([False, True]).repeat(len(ids)), counts
        )
        layout = None
        if include_mon_layout:
            monomer = 2 * batch["atom_dimer"] + is_b.long()
            layout = _layout(monomer, counts)
            layout["atom_dimer"] = monomer
        return batch, is_b, charges[:, 0], torch.from_numpy(self.targets[ids]), layout


class CompactTEStore(_Split):
    """Read total energies, forces and dipoles with group-specific atomic reference
    energies for joint training.
    """

    def __init__(
        self,
        root: str | Path,
        split: str,
        ref_eps: Mapping[str, Mapping[int | str, float]],
        groups: Sequence[str],
        *,
        verify: bool = False,
        expect_manifest_sha256: str | None = None,
        limit: int | None = None,
    ) -> None:
        """Map the split's local group labels to global indices and build a float64
        table of element reference energies.
        """
        manifest, rows = self._load(
            root,
            split,
            "ff4-compact-te-v1",
            {
                "natoms": ((), "iu"),
                "charge": ((), "iu"),
                "multiplicity": ((), "iu"),
                "group_idx": ((), "iu"),
                "subset_idx": ((), "iu"),
                "energy": ((), "f"),
                "dipole": ((3,), "f"),
                "has_dipole": ((), "b"),
            },
            verify=verify,
            expect_manifest_sha256=expect_manifest_sha256,
            limit=limit,
            forces=True,
        )
        self.global_groups = list(groups)
        self.local_groups = manifest["groups"]
        self.subsets = manifest["subsets"]
        if len(set(groups)) != len(groups):
            raise ValueError("duplicate group names")
        for key, names in (
            ("group_idx", self.local_groups),
            ("subset_idx", self.subsets),
        ):
            if np.any(rows[key] < 0) or np.any(rows[key] >= len(names)):
                raise ValueError(f"out-of-range {key}")
        mapping = np.array(
            [self.global_groups.index(g) for g in self.local_groups], dtype=np.int64
        )
        self.group_idx = mapping[rows["group_idx"]]
        self.subset_idx = rows["subset_idx"]
        self.energy = np.asarray(rows["energy"], dtype=np.float64)
        self.charge = np.asarray(rows["charge"], dtype=np.int64)
        self.multiplicity = np.asarray(rows["multiplicity"], dtype=np.int64)
        self.dipole = np.asarray(rows["dipole"], dtype=np.float64)
        self.has_dipole = rows["has_dipole"]
        self._ref_table = torch.zeros((len(groups), 128), dtype=torch.float64)
        for i, group in enumerate(groups):
            for z, value in ref_eps.get(group, {}).items():
                if not 0 <= int(z) < self._ref_table.shape[1]:
                    raise ValueError(f"invalid reference atomic number {z}")
                self._ref_table[i, int(z)] = float(value)

    def pack_ids(
        self,
        ids: Sequence[int] | np.ndarray,
        *,
        max_atoms: int = 4096,
        max_pairs: int = 150_000,
        max_structures: int = 192,
        bucketed: bool = True,
        rng: np.random.Generator | None = None,
        size_jitter: float = 0.15,
        shuffle_batches: bool = True,
    ) -> list[np.ndarray]:
        """Pack total-energy rows by size within atom, unordered-pair and structure
        budgets, bucketing by default.
        """
        return self._pack(
            ids,
            max_atoms,
            max_pairs,
            max_structures,
            bucketed,
            rng,
            size_jitter,
            shuffle_batches,
        )

    def batch_continuous_cpu(
        self,
        ids: Sequence[int] | np.ndarray,
        *,
        r_cut: float = 4.5,
        include_strings: bool = False,
    ) -> dict:
        """Build a CPU graph dictionary with float64 coordinates, energies and forces.

        Reference energies are summed by structure using its group and atomic
        numbers. Energy validity is per structure, force validity per atom,
        and dipoles are marked available only for neutral structures with a
        dipole label. ``include_strings=True`` adds subset names. Out-of-range
        atomic numbers raise ValueError.
        """
        ids = self._ids(ids)
        charge = torch.from_numpy(self.charge[ids])
        batch, atoms = self._graph(ids, charge, r_cut)
        group = torch.from_numpy(self.group_idx[ids])
        energy = torch.from_numpy(self.energy[ids])
        forces = torch.from_numpy(self.forces[atoms]).double()
        owner = batch["atom_dimer"]
        z = batch["z"]
        if torch.any((z < 0) | (z >= self._ref_table.shape[1])):
            raise ValueError("atomic number outside reference table")
        refs = self._ref_table[group[owner], z]
        batch.update(
            group_idx=group,
            num_unpaired_electrons=(
                torch.from_numpy(self.multiplicity[ids]) - 1
            ).clamp_min(0),
            energy=energy,
            energy_ref=torch.zeros_like(energy).index_add_(0, owner, refs),
            forces=forces,
            dipole=torch.from_numpy(self.dipole[ids]),
            has_dipole=torch.from_numpy(self.has_dipole[ids]) & (charge == 0),
            has_energy=~energy.isnan(),
            has_forces=~forces.isnan().any(-1),
            atom_frag=owner,
            n_frag=torch.zeros(len(ids), dtype=torch.long),
            edge_same_frag=torch.ones(batch["edges"].shape[1], dtype=torch.bool),
        )
        if include_strings:
            batch["subset"] = [self.subsets[i] for i in self.subset_idx[ids]]
        return batch
