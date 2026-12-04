"""Command line: convert one raw source into a molstore.

Examples
--------
Convert QCell in one process::

    python -m apnet_pt.molstore.convert qcell --raw RAW/qcell --out STORE

Split OMol25 across a SLURM array (each task takes every n-th unit)::

    python -m apnet_pt.molstore.convert omol25 --raw RAW/omol25-colabfit \\
        --out STORE --task $SLURM_ARRAY_TASK_ID --n-tasks $SLURM_ARRAY_TASK_COUNT

Rerunning skips finished units, so a preempted task is just resubmitted.
"""

from __future__ import annotations

import argparse
import sys

from .converters import convert, get_converter


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("source", choices=["omol25", "opoly26", "qcell", "qcml", "qm7x", "aqm", "so3lr"])
    ap.add_argument("--raw", required=True, help="raw download directory")
    ap.add_argument("--out", required=True, help="molstore root")
    ap.add_argument("--task", type=int, default=0)
    ap.add_argument("--n-tasks", type=int, default=1)
    ap.add_argument("--list-units", action="store_true")
    ap.add_argument("--units", default=None,
                    help="comma-separated units to convert (a slice); default all")
    args = ap.parse_args(argv)
    conv = get_converter(args.source, args.raw)
    if args.list_units:
        print("\n".join(conv.units()))
        return 0
    if not 0 <= args.task < args.n_tasks:
        ap.error("--task must be in [0, --n-tasks)")
    convert(conv, args.out, args.task, args.n_tasks,
            log=lambda m: print(m, flush=True),
            units=args.units.split(",") if args.units else None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
