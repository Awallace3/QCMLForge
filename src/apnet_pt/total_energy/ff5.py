"""Wave I task-specific property rows on a shared continuous energy model."""

import copy
import math
from collections.abc import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..ff1.model import SCALAR_HEADS
from .dispersion import AtomicATM, SiteATM
from .ff4 import FF4FullEnergy

SAPT_ROWS = ("A", "B", "D", "C", "eta_B", "eta")


class FF4WaveI(nn.Module):
    """From-scratch Wave I control with a delayed TE/SAPT readout split.

    ``forward`` always computes total energies with the TE projection.
    ``forward_sapt`` uses the same projection through SAPT pretraining and
    the first ``after_main_epochs`` joint epochs. Use ``start_joint_epoch``
    at each zero-based joint epoch boundary and add ``tie_loss`` once per
    optimizer update. Construct the optimizer over the entire wrapper.
    """

    backbone = "so3krates"

    def __init__(
        self,
        groups: Sequence[str] = (),
        *,
        head_seed: int | None = None,
        after_main_epochs: int = 25,
        tie_epochs: int = 10,
        tie_weight: float = 1.0,
        **model_options,
    ):
        super().__init__()
        if after_main_epochs < 0 or tie_epochs <= 0:
            raise ValueError(
                "expected a nonnegative split epoch and positive tie duration"
            )
        if not math.isfinite(tie_weight) or tie_weight < 0:
            raise ValueError("tie_weight must be finite and nonnegative")
        self.after_main_epochs = after_main_epochs
        self.tie_epochs = tie_epochs
        self.tie_weight = tie_weight
        self.split_active = False
        options = {
            "qeq_signed_eta": True,
            "qeq_eta_log_cap": 4.6,
            "qeq_flow_cap": 1.5,
            "use_nlh": True,
            "elst_screen": "topo",
            "learnable_a_pol_field": True,
            "a_pol_field_init": 0.7,
            "point_x": 26.0,
            "kernel_mode": "table2d",
            "physics_dtype": torch.float32,
            "check_spd": False,
        }
        options.update(model_options)
        self.te = FF4FullEnergy.from_scratch(
            self.backbone, groups=groups, head_seed=head_seed, **options
        )
        base = self.te.prop_head[-1]
        self.register_buffer(
            "row_indices",
            torch.tensor(
                [list(SCALAR_HEADS).index(k) for k in SAPT_ROWS],
                device=base.weight.device,
            ),
            persistent=False,
        )
        # Register before constructing the optimizer. No additional RNG draws.
        self.sapt_rows = nn.ParameterDict(
            {
                k: nn.Parameter(v.detach().index_select(0, self.row_indices))
                for k, v in base.named_parameters()
            }
        )

    def get_extra_state(self) -> dict:
        """Include task routing and its schedule in ordinary model checkpoints."""
        return {
            "backbone": self.backbone,
            "rows": SAPT_ROWS,
            "active": self.split_active,
            "schedule": (self.after_main_epochs, self.tie_epochs, self.tie_weight),
        }

    def set_extra_state(self, state: dict) -> None:
        """Reject a checkpoint with incompatible model or split semantics."""
        if state != {**self.get_extra_state(), "active": state["active"]}:
            raise ValueError("incompatible backbone, property rows or split schedule")
        self.split_active = state["active"]

    @torch.no_grad()
    def start_joint_epoch(self, epoch: int, optimizer: torch.optim.Optimizer) -> bool:
        """At the fork, copy the six trained rows and their optimizer moments."""
        if self.split_active or epoch < self.after_main_epochs:
            return False
        if epoch != self.after_main_epochs:
            raise ValueError("missed delayed readout split boundary")
        params = {p for group in optimizer.param_groups for p in group["params"]}
        base = self.te.prop_head[-1]
        if not params.issuperset((*base.parameters(), *self.sapt_rows.parameters())):
            raise ValueError("optimizer must include both shared and private rows")
        for key, shared in base.named_parameters():
            private = self.sapt_rows[key]
            private.copy_(shared.index_select(0, self.row_indices))
            optimizer.state[private] = {
                k: v.index_select(0, self.row_indices)
                if torch.is_tensor(v) and v.shape == shared.shape
                else copy.deepcopy(v)
                for k, v in optimizer.state.get(shared, {}).items()
            }
        self.split_active = True
        return True

    def tie_coefficient(self, epoch: int) -> float:
        """Linearly taper the tie from full strength at the split to zero."""
        offset = epoch - self.after_main_epochs
        return (
            self.tie_weight * (1 - offset / self.tie_epochs)
            if 0 <= offset < self.tie_epochs
            else 0.0
        )

    def row_distance2(self) -> Tensor:
        """Squared Euclidean distance over both projection weights and biases."""
        return sum(
            (self.sapt_rows[k] - v.index_select(0, self.row_indices)).square().sum()
            for k, v in self.te.prop_head[-1].named_parameters()
        )

    def tie_loss(self, epoch: int) -> Tensor:
        """Return the Wave I penalty, leaving dormant optimizer gradients unset."""
        coeff = self.tie_coefficient(epoch)
        if not self.split_active or not coeff:
            return self.sapt_rows.weight.new_zeros(())
        return coeff * self.row_distance2()

    def sapt_head(self, features: Tensor) -> Tensor:
        """Replace only the split rows without mutating the TE projection."""
        head = self.te.prop_head
        if not self.split_active:
            return head(features)
        for i in range(len(head) - 1):
            features = head[i](features)
        w = head[-1].weight.index_copy(0, self.row_indices, self.sapt_rows.weight)
        b = head[-1].bias.index_copy(0, self.row_indices, self.sapt_rows.bias)
        return F.linear(features, w, b)

    def forward(self, batch: dict, **kwargs) -> dict:
        """Return total-energy outputs, including the energy in eV."""
        return self.te(batch, **kwargs)

    def forward_sapt(
        self, batch: dict, atom_is_b: Tensor, *, mon_layout: dict | None = None
    ) -> tuple[dict, dict]:
        """Return SAPT-task physics and Q9(A) readout, including kcal/mol predictions."""
        phys = self.te.forward_physics(
            batch,
            exact_2nd_order=False,
            _prop_head=self.sapt_head if self.split_active else None,
        )
        return phys, self.te.sapt_readout_q9a(
            phys, batch, atom_is_b, mon_layout=mon_layout
        )


class FF5FullEnergy(FF4WaveI):
    """Wave I physics and delayed readout with 4.5 Å Spin-S + QK attention.

    Set ``many_body=AtomicATM()`` for atomic triple dispersion. For existing
    checkpoints load strictly first, then attach ``model.te.many_body``
    before moving the model to its device or creating an optimizer.

    Pass ``pair_residual=True`` to add a shared, zero-initialized local
    correction. Total energy includes all unordered pairs within 4.5 Å;
    SAPT includes only cross-fragment pairs. The learned induction correction
    is separate from the analytical polarization and charge-transfer terms.
    Both routes expose ``pair_residual_components_kcal`` in elst, exch, ind,
    disp order. The per-theory ``energy_phi`` remains exclusive to TE.
    ``pair_angular=True`` additionally resolves relative rotations around
    the pair axis using transverse multipole contractions in both routes.
    With a Double Helix backbone, ``pair_bond=True`` augments the shared
    residual with a zero-start readout of the final bonds; ``helix_recurrent``
    reuses the final layer for a fourth update. ``qeq_formal_classes`` uses
    soft integer states for the pre-flow charge prior. ``transverse_decay``
    modulates the exchange and charge-transfer range rather than amplitude.
    ``pair_angular_inner=(2.0, 2.8)`` for example suppresses only the
    transverse term below 2 Å and switches it fully on by 2.8 Å.
    """

    backbone = "spin2_attn"

    def __init__(
        self, *args, many_body: nn.Module | None = None,
        backbone: str | None = None, **kwargs,
    ):
        """Use Spin-S by default or select a scratch FF4 backbone explicitly."""
        if backbone is not None:
            self.backbone = backbone
        super().__init__(*args, **kwargs)
        self.te.many_body = many_body


class FF7(FF5FullEnergy):
    """Spin-conditioned double helix with shared pair corrections and site ATM.

    Supply explicit ``num_unpaired_electrons`` (multiplicity minus one) per
    charge unit, including closed shells. D's spin energy is TE-only.
    """

    def __init__(
        self, groups: Sequence[str] = (), *, variant: str, extension: str = "", **options
    ) -> None:
        if variant not in tuple("ABCDE") or extension not in ("", *"FGHIJ"):
            raise ValueError("expected FF7 variant A–E and optional extension F–J")
        if not options.get("use_disp", True):
            raise ValueError("FF7 requires dispersion")
        super().__init__(
            groups, backbone=f"ff7_{variant}{extension}", pair_residual=True,
            many_body=SiteATM(AtomicATM(beta=1.2, cutoff=10.0)), **options,
        )
