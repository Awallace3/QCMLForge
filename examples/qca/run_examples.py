"""Run the qcmlforge.qca_datasets examples against a QCFractal server.

Throwaway local server (FractalSnowflake: its own PostgreSQL plus compute
workers in this process; everything is deleted on exit). STO-3G with
the default stock-psi4 settings finishes in a minute or two:

    python examples/qca/run_examples.py --snowflake --basis sto-3g \
        dft saptdft mbis fsapt manybody qmmm

Existing server (QCF_URL, QCF_USERNAME, QCF_PASSWORD in the environment).
This submits and prints the status table; run the same command again after
the compute managers finish to collect the DataFrames:

    python examples/qca/run_examples.py dft manybody --tag my_cpu_tag
    python examples/qca/run_examples.py saptdft qmmm --no-upstream-psi4 \
        --tag my_gpu_tag
    python examples/qca/run_examples.py cdk2 --no-upstream-psi4 --tag my_gpu_tag \
        --cdk2-systems path/to/systems/cdk2_0000 path/to/systems/cdk2_0001

With --no-upstream-psi4, `saptdft`, `qmmm` and `cdk2` request cuEST and the
group-only SAPT keywords, so they need psi4 built from the `saptdft_cuest`
branch of github.com/Awallace3/psi4 on a GPU worker.
"""

import argparse

import numpy as np
import pandas as pd

from qcmlforge import qca_datasets as qd

EXAMPLES = {
    "dft": qd.dft_singlepoint_example,
    "saptdft": qd.saptdft_singlepoint_example,
    "mbis": qd.mbis_monomer_example,
    "fsapt": qd.fsapt_example,
    "manybody": qd.manybody_ie_example,
    "qmmm": qd.qmmm_example,
    "cdk2": qd.cdk2_qmmm_example,
}
UPSTREAM_PSI4 = {"saptdft", "qmmm", "cdk2"}  # examples taking `upstream_psi4`


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("examples", nargs="+", choices=list(EXAMPLES))
    parser.add_argument(
        "--snowflake",
        action="store_true",
        help="start a temporary local server and wait for the results",
    )
    parser.add_argument("--tag", default="*", help="compute tag for submissions")
    parser.add_argument(
        "--basis", help="override every example's basis set, e.g. sto-3g"
    )
    parser.add_argument(
        "--upstream-psi4",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="stock conda-forge psi4 (default); --no-upstream-psi4 adds cuEST "
        "and the saptdft_cuest-branch SAPT keywords",
    )
    parser.add_argument(
        "--cdk2-systems",
        nargs="+",
        default=[],
        help="SPARCLE-QC system directories holding qca.json (cdk2 only)",
    )
    parser.add_argument(
        "--workers", type=int, default=8, help="snowflake compute workers"
    )
    return parser.parse_args()


def run(client, args: argparse.Namespace) -> dict:
    """Call each example once: creates or reuses datasets, submits, collects."""
    frames = {}
    for name in args.examples:
        kwargs = {"tag": args.tag}
        if args.basis:
            kwargs["basis"] = args.basis
        if name in UPSTREAM_PSI4:
            kwargs["upstream_psi4"] = args.upstream_psi4
        if name == "cdk2":
            if not args.cdk2_systems:
                raise SystemExit("cdk2 needs --cdk2-systems")
            kwargs["system_dirs"] = args.cdk2_systems
        print(f"\n### {name}")
        frames[name] = EXAMPLES[name](client, **kwargs)
    return frames


def main() -> None:
    args = parse_args()
    pd.set_option("display.width", 200)
    if args.snowflake:
        from qcfractal.snowflake import FractalSnowflake

        # Services (manybody records) iterate every second instead of 10.
        snowflake = FractalSnowflake(
            compute_workers=args.workers, extra_config={"service_frequency": 1}
        )
        client = snowflake.client()
        run(client, args)  # first pass: build datasets and submit
        print("\nwaiting for the snowflake workers ...")
        # Manybody records are services: the server spawns their child
        # singlepoints after the parent is claimed, so wait until nothing
        # is left running anywhere rather than on a fixed list of ids.
        snowflake.await_results()
        frames = run(client, args)  # second pass: collect
        snowflake.stop()
    else:
        frames = run(qd.get_client(), args)
    for name, df in frames.items():
        print(f"\n### {name} results ({len(df)} rows)")
        if df.empty:
            print("nothing complete yet")
            continue
        # Show gradients and charges by shape; the DataFrame keeps the arrays.
        shown = df.map(lambda v: f"array{np.shape(v)}" if np.ndim(v) else v)
        print(shown.to_string())


if __name__ == "__main__":
    main()
