"""Isolated Double Helix monomers, FF3 physics and an optional AP3 residual."""

import torch
from torch import nn

from ..ff1.trunk import ANG2BOHR, EPS_R, f_cut, mlp
from ..total_energy.ff4 import DEFAULT_MSG_WEIGHTS, GlobalQEqLayer, TopologyHead
from .double_helix_trunk import DoubleHelixTrunk
from .model import FF2Model
from .so3lr_backbone import SO3LRFeatureTrunk, ev_cartesian


class ChargeContext(nn.Module):
    """Condition scalar node features on the supplied unit charge before DH.

    Global mode broadcasts Q. Element mode partitions Q using positive
    element- and sign-dependent weights. Neither replaces the QEq solve.
    Neutral units get exactly zero context, including net-neutral synthetic
    pairs whose individual charges are unknown to the model.
    """

    def __init__(self, mode: str):
        super().__init__()
        if mode not in ("global", "element"):
            raise ValueError(f"Unknown charge context: {mode}")
        self.direction = nn.Parameter(torch.empty(2, 64))
        nn.init.normal_(self.direction, std=0.1)
        self.logits = nn.Embedding(119, 2) if mode == "element" else None

    def allocation(
        self, z: torch.Tensor, unit: torch.Tensor, charge: torch.Tensor
    ) -> torch.Tensor:
        """Return the signed scalar used for each atom's charge embedding."""
        q = charge[unit]
        if self.logits is None:
            return q
        raw = self.logits(z).gather(1, (q < 0).long()[:, None]).squeeze(1)
        weights = nn.functional.softplus(raw.double()).clamp_min(1e-12)
        total = weights.new_zeros(charge.shape).index_add(0, unit, weights)
        return q * weights / total[unit]

    def forward(
        self, z: torch.Tensor, unit: torch.Tensor, charge: torch.Tensor
    ) -> torch.Tensor:
        amount = self.allocation(z, unit, charge)
        return (
            amount.to(self.direction)[:, None]
            * self.direction[(charge[unit] < 0).long()]
        )


class DHMonomers(nn.Module):
    """The local and charge blocks only; equilibrate each fragment separately."""

    def __init__(self, state=None):
        super().__init__()
        self.context = None
        self.feedback = None
        self.helix = DoubleHelixTrunk()
        self.topo_head = TopologyHead()
        self.adapter = SO3LRFeatureTrunk(
            adapter=True, x_dim=128, degrees=self.helix.degrees, r_cut=4.5
        )
        self.qeq = GlobalQEqLayer(
            prior="topo_bond_flow", eta_log_cap=4.6, signed_eta=True
        )
        if state is None:
            self.w_msg_logits = nn.Parameter(
                torch.tensor(DEFAULT_MSG_WEIGHTS, dtype=torch.float64).logit()
            )
            return
        self.register_buffer(
            "w_msg_logits", torch.empty(3, dtype=state["w_msg_logits"].dtype)
        )
        # FF6's historical attribute name is shared by several different trunks.
        # Strict loading includes the native atom/bond blocks, not energy heads.
        self.load_state_dict(
            {
                k.replace("so3lr_trunk.", "helix."): v
                for k, v in state.items()
                if k.startswith(("so3lr_trunk.", "topo_head.", "adapter.", "qeq."))
                or k == "w_msg_logits"
            }
        )
        self.requires_grad_(False)

    def forward(self, z, R, edges, mon, charge):
        a, b = edges
        keep = (a < b) & (mon[a] == mon[b]) & ((R[b] - R[a]).square().sum(1) < 4.5**2)
        return self.features(z, R, a[keep], b[keep], mon, charge)[:3]

    def features(self, z, R, i, j, mon, charge):
        """Return topology logits in the order of the supplied local pairs."""
        x0 = None
        if self.context is not None:
            x0 = self.helix.init_node_features(z) + self.context(z, mon, charge)
        x, ev, _ = self.helix.forward_undirected(z, R, i, j, x0=x0)
        U, T = ev_cartesian(ev, self.helix.degrees)
        delta = R[j] - R[i]
        r2 = delta.square().sum(-1)
        length = (r2 + EPS_R**2).sqrt()
        direction = delta / length[:, None]
        logits, p = self.topo_head(
            x, ev, R, i, j, U=U, T=T, rt_len=length, rt=direction
        )
        fc = f_cut((r2 + 1e-30).sqrt(), 4.5)
        weight = fc * (p[:, :3] * self.w_msg_logits.to(x).sigmoid()).sum(1)
        rbf = self.adapter.rbf(length)
        h, u, Q = self.adapter.project(x, ev, U=U, T=T)
        for layer in self.adapter.layers:
            h, u, Q = layer.forward_undirected(h, u, Q, i, j, direction, rbf, weight)
        local = dict(
            edge_i=i,
            edge_j=j,
            edge_rbf=rbf,
            edge_gate=fc * p[:, 0].square(),
        )
        q, _, _ = self.qeq(z, h, mon, charge, **local)
        if self.feedback is not None:
            # One differentiable pass on the same isolated graph. Each atom
            # receives the radial distribution of its neighbors' signed QEq
            # charges, including in neutral molecules. Keep topology fixed.
            site = q.to(h)[:, None]
            kernel = fc[:, None] * rbf
            neighbors = h.new_zeros((len(h), rbf.shape[1]))
            neighbors.index_add_(0, i, kernel * site[j])
            neighbors.index_add_(0, j, kernel * site[i])
            dx, dh = self.feedback(torch.cat((site, neighbors), 1)).chunk(2, 1)
            x = x + dx
            q, _, _ = self.qeq(z, h + dh, mon, charge, **local)
        return x, ev, q, logits


def _switch(t):
    return torch.where(t < 1, 1 - 28 * t**6 + 48 * t**7 - 21 * t**8, 0.0)


class PairResidual(nn.Module):
    """Two symmetric message passes. Leave induction entirely to FF3."""

    def __init__(self):
        super().__init__()
        self.register_buffer("centers", torch.linspace(0.0, 6.0, 24))
        self.embed = mlp(134, 64, 64)
        self.vec = nn.Linear(16, 8, bias=False)
        self.inter = nn.ModuleList(mlp(172, 64, 64) for _ in range(2))
        self.readout = mlp(172, 64, 4, 3)

    def forward(self, batch, h, u, at):
        a, b = batch["ai"], batch["aj"]
        delta = (batch["R"][b] - batch["R"][a]).to(h)
        keep = delta.square().sum(1) < 36
        i, j, d = a[keep], b[keep], delta[keep]
        r = d.norm(dim=1)
        unit = d / r.clamp_min(1e-6)[:, None]
        features = torch.stack(
            (
                at["q"],
                at["alpha_iso"].clamp_min(1e-6).log(),
                at["beta"].clamp_min(1e-6).log(),
                at["n_act"],
                at["nu"],
                at["cn"],
            ),
            1,
        ).to(h)
        x = self.embed(torch.cat((h, features), 1))
        v = self.vec(u)
        vi = torch.einsum("pan,pa->pn", v[i], unit)
        vj = torch.einsum("pan,pa->pn", v[j], -unit)
        q = features[:, 0]
        classical = torch.stack(
            (
                332.0637133 * q[i] * q[j] / r,
                *(at[k][keep].to(h) for k in ("exch_pair", "disp_pair", "ct_pair")),
            ),
            1,
        ).asinh()
        radial = (-(((r[:, None] - self.centers) / (6 / 23)) ** 2)).exp()

        def pairs(nodes):
            return (
                torch.cat((nodes[i], nodes[j], radial, vi, vj, classical), 1),
                torch.cat((nodes[j], nodes[i], radial, vj, vi, classical), 1),
            )

        env = _switch(r / 6)[:, None]
        for layer in self.inter:
            ab, ba = pairs(x)
            x = x + torch.zeros_like(x).index_add(0, i, layer(ab) * env).index_add(
                0, j, layer(ba) * env
            )
        t = ((r - 1) * 2).clamp(0, 1)
        fade = t**3 * (10 - 15 * t + 6 * t**2)
        window = torch.stack(
            (_switch(r / 5), _switch(r / 4), torch.zeros_like(r), _switch(r / 6)), 1
        )
        ab, ba = pairs(x)
        pair = (self.readout(ab) + self.readout(ba)) * window * (fade / r**3)[:, None]
        return (
            pair.new_zeros((len(batch["slots"]), 4))
            .index_add(0, batch["pair_dimer"][keep], pair)
            .double()
        )


class FF3DH(FF2Model):
    """Native DH initialization, new FF3 adapter/readouts, frozen-base AP3 fit."""

    def __init__(
        self,
        dh_state=None,
        *,
        charge_context: str | None = None,
        charge_feedback: bool = False,
        charge_multipoles: bool = False,
    ):
        # These legacy flags select the 128-channel feature adapter shape and
        # conservative external-QEq flux, never a pretrained SO3LR network.
        super().__init__(
            so3lr_backbone="tm-adapter",
            embed_so3lr_trunk=False,
            charge_prior="so3lr_qeq",
            covalent_bond_flow=True,
            pol_field="net_multipole",
            learnable_a_pol_field=True,
            a_pol_field_init=0.7,
            rho_nu=0.15,
            sr_shell=False,
            transverse_invariants=False,
            alpha_anisotropy=False,
        )
        nn.init.zeros_(self.edge_head[-1].weight)
        nn.init.zeros_(self.edge_head[-1].bias)
        self.tune_native = dh_state is None
        self.native = DHMonomers(dh_state)
        if dh_state is not None and (charge_feedback or charge_multipoles):
            raise ValueError("Charge refinement requires a trainable DH backbone")
        self.residual = PairResidual()
        if charge_context is not None:
            if dh_state is not None:
                raise ValueError("Charge context requires a trainable DH backbone")
            # Construct last to preserve the seeded initialization of all shared layers.
            self.native.context = ChargeContext(charge_context)
        # Start exactly at the unmodified prediction, with shared weights
        # initialized identically regardless of the optional residuals.
        if charge_feedback:
            adapter = self.native.adapter
            self.native.feedback = nn.Linear(
                1 + adapter.rbf.centers.numel(), 2 * adapter.n_feat, bias=False
            )
            nn.init.zeros_(self.native.feedback.weight)
        self.moment_mix = None
        if charge_multipoles:
            self.moment_mix = nn.Linear(
                self.trunk.n_feat + 1, 2 * self.trunk.n_chan, bias=False
            )
            nn.init.zeros_(self.moment_mix.weight)
        self.set_stage("physics")

    def set_stage(self, stage):
        if stage not in ("physics", "ap3"):
            raise ValueError(stage)
        self.stage = stage
        self.requires_grad_(stage == "physics")
        self.native.requires_grad_(self.tune_native and stage == "physics")
        self.residual.requires_grad_(stage == "ap3")

    def _encode(self, batch):
        z, R, edges = batch["z"].long(), batch["R"].float(), batch["edges"]
        x, ev, q = self.native(z, R, edges, batch["monomer"], batch["monomer_charge"])
        return self._read_atoms(batch, z, R, edges, x, ev, q)

    def atomic_properties(self, batch, i, j):
        """Predict moments and topology without evaluating interaction energies.

        For separated synthetic pairs, group both partners under a single
        charge constraint but supply only intra-partner edges and local pairs.
        """
        z, R = batch["z"].long(), batch["R"].float()
        x, ev, q, logits = self.native.features(
            z, R, i, j, batch["monomer"], batch["monomer_charge"]
        )
        return self._read_atoms(batch, z, R, batch["edges"], x, ev, q)[1], logits

    def _read_atoms(self, batch, z, R, edges, x, ev, q):
        h, u, Q, geo = self.trunk(z, R, edges, x, ev)
        at = self._charges(batch, z, h, geo, so3lr_q=q)
        at.update(self._properties(z, h, u, Q, at, geo))
        if self.moment_mix is not None:
            # Refined q and scalar features mix channels, not Cartesian axes.
            features = torch.cat((h, at["q"].to(h)[:, None]), 1)
            a, b = self.moment_mix(features).chunk(2, dim=1)
            gate = at["g_el"]
            at["mu"] = at["mu"] + gate[:, None] * (u * a[:, None]).sum(-1)
            at["th"] = at["th"] + gate[:, None, None] * (Q * b[:, None, None]).sum(-1)
            # Penetration and permanent fields consume the two shells, not
            # just the net moments supervised by MBIS.
            at["shell_M"] = torch.stack((at["mu"] + at["d_sr"], -at["d_sr"]), 1)
            at["shell_T"] = torch.stack((at["th"] + at["Q_sr"], -at["Q_sr"]), 1)
        return batch["R"].double() * ANG2BOHR, at, h, u

    def _forward_atoms(self, batch):
        return self._encode(batch)[:2]

    def forward(self, batch):
        R, atoms, h, u = self._encode(batch)
        pred, extras = self._interaction(batch, R, atoms)
        if self.stage == "ap3":
            pred = pred + self.residual(batch, h, u, extras)
        return pred, extras
