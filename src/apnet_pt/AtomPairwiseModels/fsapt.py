"""Sum atom-pair terms over selected fragments and score only available F-SAPT component
labels.
"""

import torch

from ..util import scatter_sum_compile


def sum_fragment_edges(batch, energies, source, target, dimer_ind):
    """Sum edge energies with both endpoints in the selected fragments.

    ``source`` and ``target`` index the batched A and B atom arrays.
    The lists ``frag1_ind`` and ``frag2_ind`` must already use those
    zero-based indices. The result has one row per dimer and the same
    number of columns as the input edge energies.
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
    """Combine selected short-range edges with full-edge electrostatics, induction and
    optional dispersion.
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
    """Return the selected-component loss and the full signed error tensor.

    NaN labels are omitted from the loss. A NaN residual for a known
    label becomes infinity in the returned errors, not in the loss input.
    The default loss averages squared errors; a custom loss sees flattened
    values if labels are missing. Optional total MSE uses complete rows
    only, contributing zero when no row is complete.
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
    """Return total and component MAEs, ignoring NaNs and padding missing trailing
    metrics with zeros.
    """
    maes = [errors.sum(dim=1).abs().nanmean(), *errors.abs().nanmean(dim=0)]
    return (*maes, *[torch.tensor(0.0)] * (5 - len(maes)))
