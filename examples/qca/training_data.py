"""Turn finished records of the example datasets into qcmlforge training files.

Run in the qcml-qca environment (the F-SAPT partition needs psi4). With
--snowflake it first computes the records on a throwaway local server:

    python examples/qca/training_data.py --root data_qca --snowflake --basis sto-3g

Without it, the datasets come from QCF_URL, where run_examples.py
(mbis saptdft fsapt) must have finished with the same --basis:

    python examples/qca/training_data.py --root data_qca

Then train on the files with train_from_qca.py.
"""

import argparse

from qcmlforge import qca_datasets as qd
from qcmlforge import qca_training as qt
from qcmlforge import splits

EXAMPLES = (qd.mbis_monomer_example, qd.saptdft_singlepoint_example, qd.fsapt_example)


def write_training_files(client, root: str, basis: str | None) -> None:
    def dataset(name):
        return client.get_dataset("singlepoint", name)

    # Atomic model: one row per monomer with its MBIS multipoles.
    monomers = qt.mbis_monomers(
        dataset("Example: HF MBIS multipoles (monomers)"),
        f"hf/{basis or 'aug-cc-pv(d+d)z'} MBIS",
    )
    # 80/10/10; val picks the checkpoint. The two datasets below have too few
    # entries for three splits, so they get train and test only.
    qt.write_monomers(**splits.split(monomers, "system"), root=root)

    # Pairwise model: one row per dimer with its SAPT components.
    dimers = qt.sapt_dimers(
        dataset("Example: SAPT(PBE0) (S22)"),
        f"saptdft_dhf/{basis or 'aug-cc-pv(d+d)z'}",
    )
    qt.write_dimers(*qt.split_by_entry(dimers), root)

    # Finetuning: one row per fragment pair, partitioned by entry attributes.
    fragments = qt.fsapt_fragments(
        dataset("Example: F-SAPT0 (ethanol dimers)"),
        f"fisapt0/{basis or 'jun-cc-pv(d+d)z'}",
    )
    qt.write_fsapt_fragments(*qt.split_by_entry(fragments), root)
    print(fragments.filter(regex="entry_name|^Frag.$|^F-").to_string())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", required=True, help="directory for raw/*.pkl")
    parser.add_argument("--snowflake", action="store_true")
    parser.add_argument("--basis", help="basis the examples ran with, e.g. sto-3g")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if not args.snowflake:
        write_training_files(qd.get_client(), args.root, args.basis)
        return

    from qcfractal.snowflake import FractalSnowflake

    with FractalSnowflake(compute_workers=args.workers) as snowflake:
        client = snowflake.client()
        for example in EXAMPLES:
            example(client, **({"basis": args.basis} if args.basis else {}))
        snowflake.await_results()
        write_training_files(client, args.root, args.basis)


if __name__ == "__main__":
    main()
