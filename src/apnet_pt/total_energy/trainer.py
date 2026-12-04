"""Forces by autograd, the energy/force loss, metrics and a training loop.

The loop is model-agnostic (see :mod:`.models` for the contract) and built for
preemptible queues: the data order is a pure function of ``(seed, epoch)``, so
a checkpoint stores only ``(epoch, batch_in_epoch)`` and resumes the same
sequence of batches; SIGTERM/SIGUSR1 set a flag that the loop honours after the
current step by writing ``last.pt`` and returning ``"interrupted"``.

Units: energies eV, forces eV/Angstrom; metrics in meV/atom and meV/Angstrom.
"""

from __future__ import annotations

import collections
import gc
import json
import math
import os
import signal
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np
import torch
from torch import nn

from ..ff2 import total_batching as tb
from .models import check_model_inputs
from .packing import pack_records


@dataclass
class LossConfig:
    """``w_forces * Huber(F) + w_energy * Huber(E / n_atoms)``, both means
    over labelled entries (force components, structures)."""

    w_forces: float = 1.0
    w_energy: float = 0.01
    delta_forces: float = 0.1     # eV/Angstrom
    delta_energy: float = 0.01    # eV/atom


@dataclass
class TrainConfig:
    epochs: int = 10
    lr: float = 1e-3
    weight_decay: float = 0.0
    warmup_steps: int = 200
    final_lr_fraction: float = 0.03
    grad_clip: float = 1.0
    max_atoms: int | None = 2048
    max_pairs: int | None = 60_000
    max_structures: int | None = 64
    r_cut: float = 5.0
    seed: int = 0
    log_every: int = 50
    ckpt_every: int = 500
    max_bad_steps: int = 50       # consecutive non-finite or OOM steps
    extra: dict = field(default_factory=dict)


def to_device(batch: dict, device) -> dict:
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}


def energy_and_forces(model: nn.Module, batch: dict,
                      create_graph: bool = False) -> dict:
    """Model output with ``forces = -dE/dR`` (eV/Angstrom) added."""
    check_model_inputs(batch)
    R = batch["R"].detach().requires_grad_(True)
    out = model({**batch, "R": R})
    (grad,) = torch.autograd.grad(out["energy"].sum(), R, create_graph=create_graph)
    return {**out, "forces": -grad}


def _huber(x: torch.Tensor, delta: float) -> torch.Tensor:
    return torch.nn.functional.huber_loss(x, torch.zeros_like(x), delta=delta,
                                          reduction="none")


def loss_terms(out: dict, batch: dict, cfg: LossConfig) -> dict:
    """Loss and the per-structure errors the metrics need."""
    target = batch["energy"] - batch["energy_ref"]
    n = batch["n_atoms"].to(target.dtype)
    has_e = batch["has_energy"]
    e_err = torch.where(has_e, (out["energy"] - torch.nan_to_num(target)) / n,
                        torch.zeros_like(target))
    has_f = batch["has_forces"]
    f_err = torch.where(has_f[:, None],
                        out["forces"].to(torch.float64)
                        - torch.nan_to_num(batch["forces"]),
                        torch.zeros_like(batch["forces"]))
    l_e = _huber(e_err, cfg.delta_energy).sum() / has_e.sum().clamp_min(1)
    l_f = _huber(f_err, cfg.delta_forces).sum() / (3 * has_f.sum()).clamp_min(1)
    return {"loss": cfg.w_forces * l_f + cfg.w_energy * l_e,
            "loss_forces": l_f, "loss_energy": l_e,
            "e_err": e_err.detach(), "f_err": f_err.detach()}


class _Tally:
    """Running sums for MAE/RMSE per subset and overall."""

    def __init__(self):
        self.s = collections.defaultdict(lambda: collections.Counter())

    def add(self, batch: dict, terms: dict):
        sys_ = batch["atom_dimer"]
        n = int(batch["n"])
        fa = terms["f_err"].abs().sum(1)
        f2 = terms["f_err"].pow(2).sum(1)
        cnt = batch["has_forces"].to(torch.float64) * 3
        by = torch.zeros(n, 3, dtype=torch.float64, device=fa.device)
        by.index_add_(0, sys_, torch.stack([fa, f2, cnt], 1))
        by = by.cpu().numpy()
        e = terms["e_err"].cpu().numpy()
        has_e = batch["has_energy"].cpu().numpy()
        for s in range(n):
            for key in ("all", batch["subset"][s]):
                t = self.s[key]
                t["structures"] += 1
                if has_e[s]:
                    t["n_e"] += 1
                    t["e_abs"] += abs(e[s])
                    t["e_sq"] += e[s] ** 2
                t["n_f"] += by[s, 2]
                t["f_abs"] += by[s, 0]
                t["f_sq"] += by[s, 1]

    def metrics(self) -> dict:
        out = {}
        for key, t in sorted(self.s.items()):
            ne, nf = max(t["n_e"], 1), max(t["n_f"], 1)
            out[key] = {"structures": int(t["structures"]),
                        "e_mae_mev_atom": 1e3 * t["e_abs"] / ne,
                        "e_rmse_mev_atom": 1e3 * math.sqrt(t["e_sq"] / ne),
                        "f_mae_mev_A": 1e3 * t["f_abs"] / nf,
                        "f_rmse_mev_A": 1e3 * math.sqrt(t["f_sq"] / nf)}
        return out


def evaluate(model: nn.Module, batches: Iterable[dict], loss_cfg: LossConfig,
             device) -> dict:
    """Per-subset and overall metrics plus the mean loss over ``batches``
    (already collated, any device)."""
    model.eval()
    tally, loss_sum, n_b = _Tally(), 0.0, 0
    for b in batches:
        b = to_device(b, device)
        out = energy_and_forces(model, b, create_graph=False)
        with torch.no_grad():
            terms = loss_terms({k: (v.detach() if torch.is_tensor(v) else v)
                                for k, v in out.items()}, b, loss_cfg)
        tally.add(b, terms)
        loss_sum += float(terms["loss"])
        n_b += 1
    model.train()
    m = tally.metrics()
    m["loss"] = loss_sum / max(n_b, 1)
    return m


def _atomic_save(obj, path: Path):
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


class Trainer:
    """Train ``model`` on in-memory records (one epoch = every training record
    once, shuffled by ``(seed, epoch)``, packed under the budgets)."""

    def __init__(self, model: nn.Module, train_records: Sequence[dict],
                 val_records: Sequence[dict], reference, out_dir: Path,
                 cfg: TrainConfig, loss_cfg: LossConfig, device,
                 log_fn: Callable[[dict], None] | None = None):
        self.model, self.cfg, self.loss_cfg = model.to(device), cfg, loss_cfg
        self.train_records, self.reference = list(train_records), reference
        self.device, self.out = torch.device(device), Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.log_fn = log_fn or (lambda d: None)
        params = [p for p in model.parameters() if p.requires_grad]
        if not params:
            raise ValueError("model has no trainable parameters")
        self.n_trainable = sum(p.numel() for p in params)
        self.opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
        # packing depends on the shuffle, so epochs differ by a few batches;
        # the schedule spans the exact total (packing is cheap)
        self.epoch_steps = [len(self._epoch_chunks(e)) for e in range(cfg.epochs)]
        self.steps_per_epoch = self.epoch_steps[0]
        self.total_steps = sum(self.epoch_steps)
        self.sched = torch.optim.lr_scheduler.LambdaLR(self.opt, self._lr_factor)
        # validation batches collated once, kept on the CPU
        self.val_batches = [self._collate(c, "cpu") for c in pack_records(
            val_records, cfg.max_atoms, cfg.max_pairs, cfg.max_structures)]
        self.state = {"step": 0, "epoch": 0, "batch_in_epoch": 0,
                      "best": math.inf, "best_step": None, "skipped": 0,
                      "history": []}
        self._stop = False

    # -- data ------------------------------------------------------------------
    def _epoch_chunks(self, epoch: int) -> list[list[dict]]:
        rng = np.random.default_rng([self.cfg.seed, epoch])
        order = rng.permutation(len(self.train_records))
        return list(pack_records((self.train_records[i] for i in order),
                                 self.cfg.max_atoms, self.cfg.max_pairs,
                                 self.cfg.max_structures))

    def _collate(self, chunk: list[dict], device) -> dict:
        return tb.batch_from_records(chunk, r_cut=self.cfg.r_cut,
                                     reference=self.reference, device=device)

    def _lr_factor(self, step: int) -> float:
        c = self.cfg
        if step < c.warmup_steps:
            return (step + 1) / c.warmup_steps
        span = max(self.total_steps - c.warmup_steps, 1)
        x = min((step - c.warmup_steps) / span, 1.0)
        return c.final_lr_fraction + (1 - c.final_lr_fraction) * 0.5 * (1 + math.cos(math.pi * x))

    # -- checkpoints -------------------------------------------------------------
    def checkpoint(self) -> dict:
        return {"model": self.model.state_dict(), "optimizer": self.opt.state_dict(),
                "scheduler": self.sched.state_dict(), "state": self.state,
                "train_config": asdict(self.cfg), "loss_config": asdict(self.loss_cfg),
                "steps_per_epoch": self.steps_per_epoch}

    def save(self, name: str):
        _atomic_save(self.checkpoint(), self.out / name)

    def resume(self, path: Path) -> bool:
        if not Path(path).is_file():
            return False
        ck = torch.load(path, map_location=self.device, weights_only=False)
        if ck["steps_per_epoch"] != self.steps_per_epoch:
            raise ValueError("checkpoint was written with a different packing "
                             f"({ck['steps_per_epoch']} vs {self.steps_per_epoch} "
                             "steps/epoch); refuse to resume a different run")
        self.model.load_state_dict(ck["model"])
        self.opt.load_state_dict(ck["optimizer"])
        self.sched.load_state_dict(ck["scheduler"])
        self.state = ck["state"]
        return True

    def _on_signal(self, signum, frame):
        self._stop = True

    # -- loop --------------------------------------------------------------------
    def _step(self, chunk: list[dict]) -> dict | None:
        """One optimizer step; ``None`` when the batch ran out of memory."""
        oom = False
        try:
            b = self._collate(chunk, self.device)
            out = energy_and_forces(self.model, b, create_graph=True)
            terms = loss_terms(out, b, self.loss_cfg)
            self.opt.zero_grad(set_to_none=True)
            terms["loss"].backward()
        except torch.OutOfMemoryError:
            oom = True          # handled outside: the traceback pins tensors
        if oom:
            self.opt.zero_grad(set_to_none=True)
            gc.collect()
            torch.cuda.empty_cache()
            return None
        params = [p for p in self.model.parameters() if p.requires_grad]
        gnorm = torch.nn.utils.clip_grad_norm_(params, self.cfg.grad_clip)
        ok = bool(torch.isfinite(terms["loss"])) and bool(torch.isfinite(gnorm))
        if ok:
            self.opt.step()
        else:
            self.opt.zero_grad(set_to_none=True)
        self.sched.step()
        return {"ok": ok, "loss": float(terms["loss"]),
                "loss_forces": float(terms["loss_forces"]),
                "loss_energy": float(terms["loss_energy"]), "grad_norm": float(gnorm),
                "structures": len(chunk), "atoms": int(b["z"].numel()),
                "pairs": int(b["ai"].numel())}

    def validate(self) -> dict:
        return evaluate(self.model, self.val_batches, self.loss_cfg, self.device)

    def fit(self) -> str:
        """Train to ``epochs``; returns ``"done"``, ``"interrupted"`` or
        ``"failed"`` (too many consecutive bad steps)."""
        old = {s: signal.signal(s, self._on_signal) for s in (signal.SIGTERM, signal.SIGUSR1)}
        log = open(self.out / "history.jsonl", "a")
        try:
            return self._fit(log)
        finally:
            log.close()
            for s, h in old.items():
                signal.signal(s, h)

    def _emit(self, log, rec: dict):
        log.write(json.dumps(rec) + "\n")
        log.flush()
        self.log_fn(rec)

    def _fit(self, log) -> str:
        c, st = self.cfg, self.state
        self.model.train()
        bad, window, t0 = 0, collections.defaultdict(float), time.time()
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        while st["epoch"] < c.epochs:
            chunks = self._epoch_chunks(st["epoch"])
            while st["batch_in_epoch"] < len(chunks):
                r = self._step(chunks[st["batch_in_epoch"]])
                st["batch_in_epoch"] += 1
                st["step"] += 1
                if r is None or not r["ok"]:
                    bad += 1
                    st["skipped"] += 1
                    self._emit(log, {"event": "skip", "step": st["step"],
                                     "reason": "oom" if r is None else "nonfinite"})
                    if bad >= c.max_bad_steps:
                        self.save("last.pt")
                        return "failed"
                else:
                    bad = 0
                    for k in ("loss", "loss_forces", "loss_energy", "grad_norm"):
                        window[k] += r[k]
                    window["n"] += 1
                    window["structures"] += r["structures"]
                if st["step"] % c.log_every == 0 and window["n"]:
                    n = window.pop("n")
                    rec = {"event": "train", "step": st["step"], "epoch": st["epoch"],
                           "lr": self.sched.get_last_lr()[0],
                           **{k: v / n for k, v in window.items() if k != "structures"},
                           "structures_per_s": window["structures"] / (time.time() - t0)}
                    if self.device.type == "cuda":
                        rec["peak_gpu_gib"] = torch.cuda.max_memory_allocated(self.device) / 2**30
                    self._emit(log, rec)
                    window, t0 = collections.defaultdict(float), time.time()
                if st["step"] % c.ckpt_every == 0:
                    self.save("last.pt")
                if self._stop:
                    self.save("last.pt")
                    self._emit(log, {"event": "interrupted", "step": st["step"]})
                    return "interrupted"
            st["epoch"] += 1
            st["batch_in_epoch"] = 0
            m = self.validate()
            rec = {"event": "val", "step": st["step"], "epoch": st["epoch"], **m}
            st["history"].append({"epoch": st["epoch"], "step": st["step"],
                                  "loss": m["loss"], "all": m["all"]})
            if m["loss"] < st["best"]:
                st["best"], st["best_step"] = m["loss"], st["step"]
                self.save("best.pt")
                rec["best"] = True
            self.save("last.pt")
            self._emit(log, rec)
        return "done"
