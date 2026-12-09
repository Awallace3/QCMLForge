"""Run the qcmlforge.qca_datasets examples against a QCFractal server.

Throwaway local server (FractalSnowflake: its own PostgreSQL plus two
compute workers in this process; everything is deleted on exit):

    python examples/qca/run_examples.py --snowflake dft manybody

Existing server (QCF_URL, QCF_USERNAME, QCF_PASSWORD in the environment).
This submits and prints the status table; run the same command again after
the compute managers finish to collect the DataFrames:

    python examples/qca/run_examples.py dft manybody saptdft --tag my_tag
    python examples/qca/run_examples.py qmmm --tag my_gpu_tag \
        --cdk2-systems path/to/systems/cdk2_0000 path/to/systems/cdk2_0001

`saptdft` and `qmmm` request cuEST (USE_CUEST) and need a cuEST-enabled psi4
on a GPU worker; `dft` and `manybody` run on stock conda-forge psi4.
"""

import argparse

import numpy as np
import pandas as pd

from qcmlforge import qca_datasets as qd

EXAMPLES = {
    "dft": qd.dft_singlepoint_example,
    "saptdft": qd.saptdft_singlepoint_example,
    "manybody": qd.manybody_ie_example,
    "qmmm": qd.cdk2_qmmm_example,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("examples", nargs="+", choices=sorted(EXAMPLES))
    parser.add_argument(
        "--snowflake",
        action="store_true",
        help="start a temporary local server and wait for the results",
    )
    parser.add_argument("--tag", default="*", help="compute tag for submissions")
    parser.add_argument(
        "--cdk2-systems",
        nargs="+",
        default=[],
        help="SPARCLE-QC system directories holding qca.json (qmmm only)",
    )
    parser.add_argument(
        "--workers", type=int, default=2, help="snowflake compute workers"
    )
    return parser.parse_args()


def run(client, args: argparse.Namespace) -> dict:
    """Call each example once: creates or reuses datasets, submits, collects."""
    frames = {}
    for name in args.examples:
        kwargs = {"tag": args.tag}
        if name == "qmmm":
            if not args.cdk2_systems:
                raise SystemExit("qmmm needs --cdk2-systems")
            kwargs["system_dirs"] = args.cdk2_systems
        print(f"\n### {name}")
        frames[name] = EXAMPLES[name](client, **kwargs)
    return frames


def main() -> None:
    args = parse_args()
    pd.set_option("display.width", 200)
    if args.snowflake:
        from qcfractal.snowflake import FractalSnowflake

        snowflake = FractalSnowflake(compute_workers=args.workers)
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
