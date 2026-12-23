"""Fragment-pair energies and losses shared by the F-SAPT training loops."""

import torch

from ..util import scatter_sum_compile


def sum_fragment_edges(batch, energies, source, target, dimer_ind):
    """Sum the A-B edge energies that join each dimer's two fragments.

    Parameters
    ----------
    batch
        Output of ``ap3_fused_fsapt_collate_update``. ``frag1_ind`` and
        ``frag2_ind`` list each dimer's fragment atoms in batch numbering.
    energies : torch.Tensor
        ``(n_edge, n_comp)`` energies.
    source, target, dimer_ind : torch.Tensor
        Monomer A atom, monomer B atom and dimer of each edge.

    Returns
    -------
    torch.Tensor
        ``(n_dimer, n_comp)`` fragment-pair energies.
    """
    in_frag1 = energies.new_zeros(batch.ZA.size(0))
    in_frag2 = energies.new_zeros(batch.ZB.size(0))
    in_frag1[torch.cat(batch.frag1_ind)] = 1.0
    in_frag2[torch.cat(batch.frag2_ind)] = 1.0
    mask = in_frag1[source] * in_frag2[target]
    return scatter_sum_compile(
        energies * mask.unsqueeze(-1), dimer_ind, batch.total_charge_A.size(0)
    )


def sum_fragment_components(batch, E_sr, E_elst, E_ind, E_disp=None, n_comp=4):
    """Fragment-pair elst, exch, ind (and disp) of the AP3 models.

    Parameters
    ----------
    E_sr : torch.Tensor
        ``(n_sr, n_comp)`` network energies on the short-range edges.
    E_elst, E_ind, E_disp : torch.Tensor
        Classical energies on the full edge list.
    """
    classical = E_sr.new_zeros((E_elst.size(0), n_comp))
    classical[:, 0] = E_elst
    classical[:, 2] = E_ind
    if E_disp is not None and n_comp > 3:
        classical[:, 3] = E_disp
    return sum_fragment_edges(
        batch, E_sr, batch.e_ABsr_source, batch.e_ABsr_target, batch.dimer_ind
    ) + sum_fragment_edges(
        batch,
        classical,
        batch.e_ABfull_source,
        batch.e_ABfull_target,
        batch.dimer_ind_full,
    )


def fragment_component_loss(preds, labels, loss_fn=None, include_total_mse=False):
    """Component loss that skips NaN labels, and the component errors.

    A NaN label marks a component that the reference data does not provide for
    that fragment pair; its error is NaN, which :func:`fragment_maes` skips. A
    NaN prediction for a known label gives an infinite error instead, so that a
    diverged model is not mistaken for missing data. The total-energy term only
    uses rows with every component.
    """
    known = ~torch.isnan(labels)
    errors = preds - labels
    errors = errors.masked_fill(known & torch.isnan(errors), float("inf"))
    if known.all():
        kept, kept_labels = preds, labels
    else:
        kept, kept_labels = preds[known], labels[known]
    if loss_fn is None:
        loss = (kept - kept_labels).square().mean()
    else:
        loss = loss_fn(kept, kept_labels)
    if include_total_mse:
        totals = (preds - labels)[known.all(dim=1)].sum(dim=1)
        loss = loss + totals.square().sum() / max(totals.numel(), 1)
    return loss, errors


def fragment_maes(errors):
    """Total, elst, exch, ind and disp MAEs over the labels that are present.

    The total MAE covers the rows with every component. Dispersion is 0 when
    the model has no dispersion output.
    """
    maes = [errors.sum(dim=1).abs().nanmean(), *errors.abs().nanmean(dim=0)]
    return (*maes, *[torch.tensor(0.0)] * (5 - len(maes)))
