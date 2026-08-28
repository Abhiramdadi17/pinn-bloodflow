"""PINN trainer: Adam warm-up followed by L-BFGS refinement.

Composite loss L = w_pde * L_pde + w_bc * L_bc with MSE terms. Guards against
NaN/Inf divergence and restores the best-loss parameters at the end.
"""
import copy
from dataclasses import dataclass, field

import torch

from pinn_bloodflow.physics.navier_stokes_2d import ns_residuals_2d


class TrainingDiverged(RuntimeError):
    pass


@dataclass
class TrainConfig:
    adam_iters: int = 5000
    adam_lr: float = 1e-3
    lbfgs_iters: int = 1000
    n_collocation: int = 4000
    n_boundary: int = 400
    w_pde: float = 1.0
    w_bc: float = 10.0
    resample_every: int = 200
    seed: int = 0
    log_every: int = 500


@dataclass
class TrainResult:
    history: dict[str, list[float]] = field(default_factory=dict)
    best_loss: float = float("inf")


class Trainer:
    def __init__(self, model, problem, config: TrainConfig):
        self.model = model
        self.problem = problem
        self.cfg = config
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)

    def _sample(self, generator):
        colloc = self.problem.sample_collocation(
            self.cfg.n_collocation, generator=generator
        ).to(self.device)
        bcs = [
            type(b)(b.name, b.points.to(self.device), b.values.to(self.device), b.components)
            for b in self.problem.boundary_batches(self.cfg.n_boundary, generator=generator)
        ]
        return colloc, bcs

    def _loss(self, colloc, bcs):
        residuals = ns_residuals_2d(self.model, colloc, self.problem.re)
        l_pde = sum(r.pow(2).mean() for r in residuals)
        l_bc = torch.zeros((), device=colloc.device)
        for b in bcs:
            pred = self.model(b.points)[:, list(b.components)]
            l_bc = l_bc + (pred - b.values).pow(2).mean()
        total = self.cfg.w_pde * l_pde + self.cfg.w_bc * l_bc
        return total, l_pde, l_bc

    def _check_finite(self, total, l_pde, l_bc, where: str):
        if not torch.isfinite(total):
            raise TrainingDiverged(
                f"Non-finite loss during {where}: "
                f"pde={l_pde.item():.3e}, bc={l_bc.item():.3e}"
            )

    def train(self) -> TrainResult:
        cfg = self.cfg
        generator = torch.Generator().manual_seed(cfg.seed)
        result = TrainResult(history={"total": [], "pde": [], "bc": []})
        best_state = copy.deepcopy(self.model.state_dict())

        colloc, bcs = self._sample(generator)
        opt = torch.optim.Adam(self.model.parameters(), lr=cfg.adam_lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=max(cfg.adam_iters, 1)
        )
        for it in range(cfg.adam_iters):
            if cfg.resample_every and it > 0 and it % cfg.resample_every == 0:
                colloc, bcs = self._sample(generator)
            opt.zero_grad()
            total, l_pde, l_bc = self._loss(colloc, bcs)
            self._check_finite(total, l_pde, l_bc, f"Adam iter {it}")
            total.backward()
            opt.step()
            sched.step()
            if total.item() < result.best_loss:
                result.best_loss = total.item()
                best_state = copy.deepcopy(self.model.state_dict())
            if it % cfg.log_every == 0 or it == cfg.adam_iters - 1:
                result.history["total"].append(total.item())
                result.history["pde"].append(l_pde.item())
                result.history["bc"].append(l_bc.item())
                print(
                    f"[adam {it:6d}] total={total.item():.3e} "
                    f"pde={l_pde.item():.3e} bc={l_bc.item():.3e}"
                )

        if cfg.lbfgs_iters > 0:
            colloc, bcs = self._sample(generator)  # fixed set for deterministic closure
            lbfgs = torch.optim.LBFGS(
                self.model.parameters(),
                max_iter=cfg.lbfgs_iters,
                history_size=50,
                line_search_fn="strong_wolfe",
            )

            def closure():
                lbfgs.zero_grad()
                total, l_pde, l_bc = self._loss(colloc, bcs)
                self._check_finite(total, l_pde, l_bc, "L-BFGS")
                total.backward()
                return total

            lbfgs.step(closure)
            # note: no torch.no_grad() here — the PDE residual needs input gradients
            total, l_pde, l_bc = self._loss(colloc, bcs)
            total = total.detach()
            if torch.isfinite(total) and total.item() < result.best_loss:
                result.best_loss = total.item()
                best_state = copy.deepcopy(self.model.state_dict())
            result.history["total"].append(total.item())
            result.history["pde"].append(l_pde.item())
            result.history["bc"].append(l_bc.item())
            print(
                f"[lbfgs  done] total={total.item():.3e} "
                f"pde={l_pde.item():.3e} bc={l_bc.item():.3e}"
            )

        self.model.load_state_dict(best_state)
        return result
