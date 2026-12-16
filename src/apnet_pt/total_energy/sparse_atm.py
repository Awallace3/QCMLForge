"""Optional CPU triangle kernel for finite-system ATM inference."""

from functools import cache
from pathlib import Path

import torch
from torch import Tensor

from ..ff1.trunk import ANG2BOHR
from .dispersion import AtomicATM


@cache
def _load_kernel() -> None:
    from torch.utils.cpp_extension import load

    load(
        name="qcmlforge_sparse_atm",
        sources=[str(Path(__file__).with_suffix(".cpp"))],
        extra_cflags=["-O3", "-fopenmp"],
        extra_ldflags=["-fopenmp"],
        is_python_module=False,
    )


class _Triangles(torch.autograd.Function):
    @staticmethod
    def forward(
        xyz, alpha, eta, i, j, group, local, slots, beta, cutoff, derivatives, edge_beta
    ):
        return torch.ops.qcmlforge.sparse_atm(
            xyz.double().contiguous(),
            alpha.double().contiguous(),
            eta.double().contiguous(),
            i.contiguous(),
            j.contiguous(),
            group.contiguous(),
            slots.shape[0],
            beta,
            cutoff * ANG2BOHR,
            2 * ANG2BOHR,
            derivatives,
            None if edge_beta is None else edge_beta.double().contiguous(),
        )

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.save_for_backward(*inputs[:8], inputs[11], output[1], output[2])
        ctx.beta, ctx.cutoff = inputs[8:10]
        ctx.mark_non_differentiable(output[1], output[2])
        ctx.set_materialize_grads(False)

    @staticmethod
    def backward(ctx, cotangent, unused, unused_edge):
        xyz, alpha, eta, i, j, group, local, slots, edge_beta, jac, db = (
            ctx.saved_tensors
        )
        edge_grad = None
        if torch.is_grad_enabled():
            # Rebuild a differentiable pullback only when higher orders are
            # requested. A saved numerical Jacobian alone would lose Hessians.
            dense = AtomicATM(ctx.beta, ctx.cutoff)
            batch = {
                "ai": i,
                "aj": j,
                "atom_dimer": group,
                "atom_local": local,
                "slots": slots,
            }

            def energy(x, a, e, b=None):
                return dense(x, a, e, batch, edge_beta=b)

            args = (xyz, alpha, eta)
            if edge_beta is not None:
                args += (edge_beta,)
            _, pullback = torch.func.vjp(energy, *args)
            grads = pullback(cotangent.to(xyz))
            gradients = grads[:3]
            if edge_beta is not None:
                edge_grad = grads[3]
        else:
            weighted = jac * cotangent[group, None]
            gradients = (
                weighted[:, :3].to(xyz),
                weighted[:, 3].to(alpha),
                weighted[:, 4].to(eta),
            )
            if edge_beta is not None:
                edge_grad = (db * cotangent[group[i]]).to(edge_beta)
        return (*gradients, *(None,) * 8, edge_grad)


class SparseATM(AtomicATM):
    """Exact cutoff ATM using forward neighbor intersections on Linux CPUs.

    Construction builds or reuses a local C++ extension (Ninja, OpenMP).
    Supply unique undirected int64 pairs covering the cutoff. A full pair
    list is accepted but still costs quadratic time to scan. The fast path
    is eager CPU energy/force inference. Higher derivatives, compiled
    forwards, other devices and untruncated sums use the dense reference.
    """

    def __init__(self, beta: float = 1.5, cutoff: float | None = 10.0):
        super().__init__(beta, cutoff)
        _load_kernel()

    def forward(
        self,
        xyz: Tensor,
        alpha: Tensor,
        eta: Tensor,
        batch: dict,
        *,
        edge_beta: Tensor | None = None,
    ) -> Tensor:
        """As AtomicATM, including derivatives of optional edge exponents."""
        if torch.compiler.is_compiling() or not xyz.is_cpu or self.cutoff is None:
            return super().forward(xyz, alpha, eta, batch, edge_beta=edge_beta)
        if edge_beta is not None:
            self._check_edges(edge_beta, batch["ai"])
        if alpha.ndim != 1 or eta.ndim != 1 or batch["atom_dimer"].ndim != 1:
            raise ValueError("expected one-dimensional site responses and groups")
        energy, _, _ = _Triangles.apply(
            xyz,
            alpha,
            eta,
            batch["ai"],
            batch["aj"],
            batch["atom_dimer"],
            batch["atom_local"],
            batch["slots"],
            self.beta,
            self.cutoff,
            torch.is_grad_enabled(),
            edge_beta,
        )
        return energy.to(xyz)
