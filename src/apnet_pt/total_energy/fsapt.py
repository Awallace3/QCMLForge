"""Exact A-B atom-pair decomposition of the SAPT readout, for F-SAPT labels."""

import torch
from torch import Tensor

from ..ff1.model import H2KCAL
from ..ff2 import kernels as K
from ..ff2 import physics
from .ff4 import FF4FullEnergy, sapt_monomer_layout


def sapt_pair_components(
    model: FF4FullEnergy,
    phys: dict,
    batch: dict,
    atom_is_b: Tensor,
    *,
    mon_layout: dict | None = None,
) -> tuple[Tensor, Tensor]:
    """Split :meth:`FF4FullEnergy.sapt_readout_q9a` over A-B atom pairs.

    Electrostatics, exchange, charge transfer, dispersion and the near residual
    are pair sums already. Polarization is many-body, but its interaction
    energy ``U(AB) - U(A) - U(B)`` is also a sum over cross pairs,

    ``-1/2 F_ab . (p0 + p) + 1/2 p0 . T_ab . p``,

    with ``F_ab`` the permanent field between a pair, ``T_ab`` the damped dipole
    tensor and ``p``/``p0`` the dipoles induced in the dimer and in the isolated
    monomers. It follows from ``F_mono . p = p0 . (F - T_cross p)``. The dipoles
    carry implicit gradients, so the sum also has the readout's gradient.

    Parameters
    ----------
    model
        The energy model, i.e. ``FF5FullEnergy.te``.
    phys
        Output of its ``forward_physics`` for `batch`.

    Returns
    -------
    pairs : Tensor
        Indices into ``batch["ai"]``/``batch["aj"]`` of the A-B pairs.
    components : Tensor
        ``(n_pair, 4)`` elst, exch, ind and disp in kcal/mol.
    """
    is_b = atom_is_b.to(torch.bool)
    ai, aj = batch["ai"], batch["aj"]
    cross = is_b[ai] != is_b[aj]
    pairs = torch.nonzero(cross).squeeze(-1)
    induction = phys["ct_pair"]
    if model.use_pol:
        induction = induction + _polarization_pairs(
            model, phys, batch, cross, mon_layout or sapt_monomer_layout(batch, is_b)
        )
    components = torch.stack(
        [phys["elst_pair"], phys["exch_pair"], induction, phys["disp_pair"]], dim=1
    )
    if model.pair_residual is not None:
        components = components.index_add(
            0, phys["topo_pair_idx"], model._near_residual(batch, phys)
        )
    return pairs, components[pairs]


def _polarization_pairs(
    model: FF4FullEnergy, phys: dict, batch: dict, cross: Tensor, mon_layout: dict
) -> Tensor:
    """Cross-pair polarization in kcal/mol for all pairs (0 within a monomer)."""
    ai, aj = batch["ai"], batch["aj"]
    R_b, atoms, field = phys["R_b"], phys["atoms"], phys["pol_field_pair"]
    sqrt_alpha = atoms["sqrt_alpha"]
    if not model.alpha_anisotropy:
        sqrt_alpha = sqrt_alpha[:, 0, 0]
    beta = atoms["beta_pol"]

    def dipoles(pair_field: Tensor, layout: dict) -> Tensor:
        total = R_b.new_zeros(R_b.shape)
        total = total.index_add(0, ai, pair_field[:, 0])
        total = total.index_add(0, aj, pair_field[:, 1])
        return physics.polarization(
            R_b, sqrt_alpha, beta, total, layout,
            point_x=model.point_x, mode=model.kernel_mode,
            check_spd=model.check_spd, dipole_ift=True,
        )[1]

    same = (~cross).to(field.dtype)[:, None, None]
    p = dipoles(field, batch)
    p0 = dipoles(field * same, mon_layout)
    r, rhat = K.safe_unit(R_b[ai] - R_b[aj])
    damping = physics.by_range(
        lambda bi, bj, rr, mode: physics._two(bi, bj, rr, K.DIPOLE_T, mode),
        r * torch.minimum(beta[ai], beta[aj]), model.point_x, model.kernel_mode,
        beta[ai], beta[aj], r,
    )

    def coupling(u: Tensor, v: Tensor) -> Tensor:
        return damping[:, 0] * (u * v).sum(-1) - 3.0 * damping[:, 1] * (
            u * rhat
        ).sum(-1) * (v * rhat).sum(-1)

    p_sum = p + p0
    energy = -0.5 * (
        (field[:, 0] * p_sum[ai]).sum(-1) + (field[:, 1] * p_sum[aj]).sum(-1)
    ) + 0.5 * (coupling(p0[ai], p[aj]) + coupling(p[ai], p0[aj]))
    return energy * cross.to(energy.dtype) * H2KCAL


def sum_fragment_pairs(
    components: Tensor,
    pairs: Tensor,
    batch: dict,
    atom_is_b: Tensor,
    atom_fragment: Tensor,
    n_fragments: Tensor,
) -> Tensor:
    """Sum atom pairs over F-SAPT fragment pairs.

    Parameters
    ----------
    components, pairs
        Output of :func:`sapt_pair_components`.
    atom_fragment
        Fragment of each atom, counted from 0 within its monomer.
    n_fragments
        ``(n_dimer, 2)`` number of fragments of A and B.

    Returns
    -------
    Tensor
        ``(n_fragment_pair, 4)`` energies, ordered by dimer, then A fragment,
        then B fragment.
    """
    i, j, dimer = (batch[key][pairs] for key in ("ai", "aj", "pair_dimer"))
    in_a = torch.where(atom_is_b[i], j, i)
    in_b = torch.where(atom_is_b[i], i, j)
    counts = n_fragments[:, 0] * n_fragments[:, 1]
    first = torch.cumsum(counts, 0) - counts
    index = (
        first[dimer]
        + atom_fragment[in_a] * n_fragments[dimer, 1]
        + atom_fragment[in_b]
    )
    return components.new_zeros((int(counts.sum()), 4)).index_add(0, index, components)
