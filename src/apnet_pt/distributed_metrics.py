"""Aggregate absolute-error sums and observation counts across ranks before computing
MAEs.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.distributed as dist


def globally_reduced_mae(
    error_sums: Sequence[float | torch.Tensor],
    sample_count: int | torch.Tensor,
    *,
    component_widths: Sequence[int] | None = None,
    device: str | torch.device = "cpu",
) -> tuple[float, ...]:
    """Divide global absolute-error sums by their corresponding element counts.

    Parameters
    ----------
    error_sums : sequence of scalars
        One local sum per metric, not rank-local means.
    sample_count : int or torch.Tensor
        Local number of samples shared by all metrics.
    component_widths : sequence of int, optional
        Values per sample for each metric, e.g. 1, 3 and 9 for full
        multipoles. Defaults to one per metric.
    device : str or torch.device, optional
        Device for the float64 reduction, default CPU.

    Returns
    -------
    tuple of float
        MAEs in input order. With no initialized process group the local
        sums and count are used directly.

    Raises
    ------
    ValueError
        For no metrics, inconsistent or nonpositive widths, or a nonpositive
        global count.
    """

    if not error_sums:
        raise ValueError("At least one error numerator is required")
    widths = tuple(component_widths or (1,) * len(error_sums))
    if len(widths) != len(error_sums) or any(width < 1 for width in widths):
        raise ValueError("component_widths must contain one positive value per metric")
    values = [torch.as_tensor(value, dtype=torch.float64) for value in error_sums]
    values.append(torch.as_tensor(sample_count, dtype=torch.float64))
    packed = torch.stack(values).to(device)
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(packed, op=dist.ReduceOp.SUM)
    count = float(packed[-1].item())
    if count <= 0:
        raise ValueError("Global sample count must be positive")
    return tuple(
        float(packed[index].item()) / (count * width)
        for index, width in enumerate(widths)
    )
