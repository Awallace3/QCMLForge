"""Compute the example datasets on a temporary local server and print the results.

Edit the settings at the top of main(), then run in the qcml-qca environment:

    python examples/qca/compute/main.py
"""

import pandas as pd
from qcfractal.snowflake import FractalSnowflake

from qcmlforge import qca_datasets as qd


def main():
    basis = "sto-3g"  # quick check; drop basis=basis below for production bases
    workers = 16  # one core each
    examples = [
        qd.dft_singlepoint_example,
        qd.saptdft_singlepoint_example,
        qd.mbis_monomer_example,
        qd.fsapt_example,
        qd.manybody_ie_example,
        qd.qmmm_example,
    ]

    # The server is deleted at the end. To use a real one, set QCF_URL,
    # QCF_USERNAME and QCF_PASSWORD, use client = qd.get_client(), and run this
    # again instead of waiting.
    snowflake = FractalSnowflake(
        compute_workers=workers, extra_config={"service_frequency": 1}
    )
    client = snowflake.client()

    # The first call of an example creates its dataset and submits the records.
    for example in examples:
        example(client, basis=basis)

    snowflake.await_results()

    # The second call finds the finished records and returns a DataFrame.
    pd.set_option("display.max_columns", None, "display.width", 100)
    for example in examples:
        df = example(client, basis=basis)
        print(f"\n### {example.__name__}")
        print(df)

    snowflake.stop()


if __name__ == "__main__":
    main()
