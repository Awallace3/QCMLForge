"""Task: compute DFT energies, MBIS charges and gradients.

Edit the settings at the top of main(), then run:

    python examples/qca/dft/main.py
"""

import pandas as pd
from qcfractal.snowflake import FractalSnowflake

from qcmlforge import qca_datasets as qd


def main():
    basis = "sto-3g"  # quick check; production uses aug-cc-pvdz
    workers = 16
    pd.set_option("display.max_columns", None, "display.width", 100)

    # A temporary local server. For a real one, use client = qd.get_client().
    snowflake = FractalSnowflake(
        compute_workers=workers, extra_config={"service_frequency": 1}
    )
    client = snowflake.client()

    # The first call submits the records, the second one collects them.
    qd.dft_singlepoint_example(client, basis=basis)
    snowflake.await_results()
    df = qd.dft_singlepoint_example(client, basis=basis)
    print(df)

    snowflake.stop()


if __name__ == "__main__":
    main()
