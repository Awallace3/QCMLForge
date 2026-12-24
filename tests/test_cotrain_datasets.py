"""Small, generated NumPy stores; no downloaded data or force field needed."""

import hashlib
import json

import numpy as np
import pytest
import torch

from apnet_pt.pt_datasets.cotrain import (
    CompactTEStore,
    MinimalDimerStore,
    plan_joint_epoch,
    shard_size_paired,
)


def write_split(root, *, dimer=False, **changes):
    folder = root / "train"
    folder.mkdir(parents=True)
    arrays = {
        "atom_offsets": [0, 3, 5],
        "z": [8, 1, 1, 1, 1],
        "R": np.array([[0, 0, 0], [1, 0, 0], [3, 0, 0], [0, 0, 0], [1, 0, 0]], "f4"),
    }
    manifest = {"split": "train", "records": 2, "files": {}}
    if dimer:
        manifest.update(format="mastiff-classical-store-v1")
        arrays.update(
            natoms=[[1, 2], [1, 1]],
            charges=[[-1, 1], [0, 1]],
            targets=[[1.0, 2, 3, 4], [5.0, 6, 7, 8]],
        )
    else:
        manifest.update(
            format="ff4-compact-te-v1", groups=["b", "a"], subsets=["s", "t"]
        )
        forces = np.zeros((5, 3), dtype="f4")
        forces[1, 2] = np.nan
        arrays.update(
            natoms=[3, 2],
            charge=[0, 1],
            multiplicity=[1, 2],
            energy=[-8.0, np.nan],
            forces=forces,
            group_idx=[0, 1],
            subset_idx=[1, 0],
            dipole=np.ones((2, 3)),
            has_dipole=[True, True],
        )
    arrays.update(changes)
    for key, values in arrays.items():
        path = folder / f"{key}.npy"
        np.save(path, values)
        manifest["files"][key] = {
            "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    data = json.dumps(manifest).encode()
    (folder / "manifest.json").write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def test_te_remaps_references_masks_and_preserves_repeated_ids(tmp_path):
    digest = write_split(tmp_path)
    store = CompactTEStore(
        tmp_path,
        "train",
        {"a": {"1": 3}, "b": {1: 1, 8: -5}},
        ["a", "b"],
        expect_manifest_sha256=digest,
        verify=True,
    )
    assert isinstance(store.forces, np.memmap) and not store.forces.flags.writeable
    batch = store.batch_continuous_cpu([1, 0, 1], include_strings=True)
    assert batch["group_idx"].tolist() == [0, 1, 0]
    assert batch["subset"] == ["s", "t", "s"]
    assert batch["energy_ref"].tolist() == [6, -3, 6]
    assert batch["has_dipole"].tolist() == [False, True, False]
    assert batch["num_unpaired_electrons"].tolist() == [1, 0, 1]
    assert batch["has_energy"].tolist() == [False, True, False]
    assert batch["has_forces"].tolist() == [True, True, True, False, True, True, True]
    assert batch["R"].dtype == batch["forces"].dtype == torch.float64
    assert batch["pair_dimer"].tolist() == [0, 1, 1, 1, 2]


def test_dimer_labels_are_external_and_edges_use_strict_cutoff(tmp_path):
    write_split(tmp_path, dimer=True)
    store = MinimalDimerStore(tmp_path, "train")
    batch, is_b, qa, targets, layout = store.batch_continuous_cpu([0, 1], r_cut=2)
    assert batch["monomer"].tolist() == [0, 0, 0, 1, 1]
    assert batch["monomer_charge"].tolist() == [0, 1]
    assert batch["ai"].tolist() == [0, 0, 1, 3]
    assert batch["aj"].tolist() == [1, 2, 2, 4]
    assert batch["pair_near_idx"].tolist() == [0, 3]
    assert batch["edges"].tolist() == [[0, 3, 1, 4], [1, 4, 0, 3]]
    assert is_b.tolist() == [False, True, True, False, True]
    assert qa.tolist() == [-1, 0]
    assert targets.tolist() == [[1, 2, 3, 4], [5, 6, 7, 8]]
    assert layout["atom_dimer"].tolist() == [0, 1, 1, 2, 3]
    assert layout["pol_k"].tolist() == [1] and layout["pol_l"].tolist() == [2]
    assert "atom_is_b" not in batch and "targets" not in batch
    assert store.batch_continuous_cpu([1], include_mon_layout=False)[-1] is None


def test_single_atom_empty_pairs_and_limit(tmp_path):
    write_split(tmp_path, natoms=[1, 4], atom_offsets=[0, 1, 5])
    store = CompactTEStore(tmp_path, "train", {}, ["a", "b"], limit=1)
    assert len(store) == len(store.z) == 1
    assert store.batch_continuous_cpu([0])["edges"].shape == (2, 0)
    for ids in ([-1], [1], [0.5], []):
        with pytest.raises(ValueError):
            store.batch_continuous_cpu(ids)


def test_manifest_and_payload_integrity(tmp_path):
    write_split(tmp_path, dimer=True)
    with pytest.raises(ValueError, match="manifest"):
        MinimalDimerStore(tmp_path, "train", expect_manifest_sha256="0" * 64)
    with pytest.raises(ValueError, match="format"):
        CompactTEStore(tmp_path, "train", {}, [])
    np.save(tmp_path / "train/z.npy", [7, 1, 1, 1, 1])
    with pytest.raises(ValueError, match="z.npy"):
        MinimalDimerStore(tmp_path, "train")


def test_repartitioning_changes_supervision_not_graph(tmp_path):
    write_split(tmp_path / "first", dimer=True)
    write_split(
        tmp_path / "second",
        dimer=True,
        natoms=[[2, 1], [1, 1]],
        charges=[[0, 0], [1, 0]],
    )
    a, b = [
        MinimalDimerStore(tmp_path / folder, "train").batch_continuous_cpu([0, 1])
        for folder in ("first", "second")
    ]
    torch.testing.assert_close(a[0], b[0], atol=0, rtol=0)
    assert not torch.equal(a[1], b[1])
    assert not torch.equal(a[2], b[2])


@pytest.mark.parametrize(
    "changes",
    [
        {"atom_offsets": [0, 2, 5]},
        {"group_idx": [0, -1]},
        {"subset_idx": [0, 2]},
        {"forces": np.zeros((4, 3))},
    ],
)
def test_invalid_layout_rejected_even_without_digests(tmp_path, changes):
    write_split(tmp_path, **changes)
    with pytest.raises(ValueError):
        CompactTEStore(tmp_path, "train", {}, ["a", "b"], verify=False)


def test_packing_budgets_sort_and_keep_oversize_singletons(tmp_path):
    write_split(tmp_path, dimer=True)
    store = MinimalDimerStore(tmp_path, "train")
    for budget in ({"max_atoms": 4}, {"max_pairs": 3}, {"max_dimers": 1}):
        chunks = store.pack_ids([0, 1, 1], **budget)
        assert [c.tolist() for c in chunks] == (
            [[0], [1], [1]] if "max_dimers" in budget else [[0], [1, 1]]
        )
    assert store.pack_ids([]) == []
    assert store.pack_ids([0, 1], bucketed=True, max_atoms=1)[0].tolist() == [1]


def test_shards_share_step_order_and_only_pad_the_tail():
    chunks = [np.array([i]) for i in range(5)]
    ranks = [
        shard_size_paired(chunks, 2, i, np.random.default_rng(7)) for i in range(2)
    ]
    pairs = sorted(sorted(int(c[0]) for c in step) for step in zip(*ranks, strict=True))
    assert pairs == [[0, 1], [2, 3], [4, 4]]
    with pytest.raises(ValueError):
        shard_size_paired(chunks, 2, 2, np.random.default_rng(7))


def test_replay_bucketed_epoch_across_ranks(tmp_path):
    write_split(tmp_path)
    store = CompactTEStore(tmp_path, "train", {}, ["a", "b"])

    def replay(rank):
        rng = np.random.default_rng([42, 17])
        chunks = store.pack_ids(
            [0, 1], max_structures=1, rng=rng, shuffle_batches=False
        )
        return shard_size_paired(chunks, 4, rank, rng)[0].item()

    first = [replay(rank) for rank in range(4)]
    assert sorted(first) == [0, 0, 1, 1]
    assert [replay(rank) for rank in range(4)] == first


@pytest.mark.parametrize("n_sapt", [0, 2, 9])
def test_joint_schedule_is_an_exact_pass_and_restartable(n_sapt):
    te = [np.array([i]) for i in range(4)]
    sapt = [np.array([i]) for i in range(n_sapt)]
    plan = list(plan_joint_epoch(te, sapt))
    assert [int(t[0]) for t, _ in plan] == list(range(4))
    assert [int(s[0]) for _, batches in plan for s in batches] == list(range(n_sapt))
    for i in range(5):
        assert sum(len(b) for _, b in plan[:i]) == i * n_sapt // 4
        assert list(plan_joint_epoch(te, sapt, start_idx=i)) == plan[i:]
    if sapt:
        with pytest.raises(ValueError):
            list(plan_joint_epoch([], sapt))
