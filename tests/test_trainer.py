import torch

from pinn_bloodflow.models.mlp import MLP
from pinn_bloodflow.problems.poiseuille import PoiseuilleProblem
from pinn_bloodflow.training.trainer import Trainer, TrainConfig


def test_smoke_training_reduces_loss():
    torch.manual_seed(0)
    model = MLP(width=16, depth=2)
    prob = PoiseuilleProblem()
    cfg = TrainConfig(
        adam_iters=200,
        lbfgs_iters=20,
        n_collocation=256,
        n_boundary=64,
        resample_every=100,
        log_every=50,
        seed=0,
    )
    result = Trainer(model, prob, cfg).train()
    assert set(result.history) == {"total", "pde", "bc"}
    totals = result.history["total"]
    assert len(totals) >= 2
    assert all(torch.isfinite(torch.tensor(t)) for t in totals)
    assert result.best_loss < totals[0]
    assert torch.isfinite(torch.tensor(result.best_loss))


def test_deterministic_given_seed():
    def run():
        torch.manual_seed(0)
        model = MLP(width=8, depth=2)
        cfg = TrainConfig(
            adam_iters=50, lbfgs_iters=0, n_collocation=128,
            n_boundary=32, resample_every=25, log_every=25, seed=1,
        )
        return Trainer(model, PoiseuilleProblem(), cfg).train().best_loss

    assert run() == run()
