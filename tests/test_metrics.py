import math

import torch
from torch import nn

from pinn_bloodflow.evaluation.metrics import r2, relative_l2, rmse, wall_shear_rate


def test_relative_l2_hand_computed():
    pred = torch.tensor([1.0, 2.0, 3.0])
    ref = torch.tensor([1.0, 2.0, 5.0])
    # ||pred-ref|| = 2, ||ref|| = sqrt(30)
    assert math.isclose(relative_l2(pred, ref), 2 / math.sqrt(30), rel_tol=1e-6)


def test_rmse_hand_computed():
    pred = torch.tensor([0.0, 0.0])
    ref = torch.tensor([3.0, 4.0])
    assert math.isclose(rmse(pred, ref), math.sqrt(12.5), rel_tol=1e-6)


def test_r2_perfect_and_mean_predictor():
    ref = torch.tensor([1.0, 2.0, 3.0, 4.0])
    assert math.isclose(r2(ref, ref), 1.0, abs_tol=1e-9)
    mean_pred = torch.full_like(ref, ref.mean().item())
    assert math.isclose(r2(mean_pred, ref), 0.0, abs_tol=1e-6)


class ExactPoiseuille(nn.Module):
    def forward(self, xy):
        x, y = xy[:, 0:1], xy[:, 1:2]
        return torch.cat([1 - y**2, torch.zeros_like(x), torch.zeros_like(x)], dim=1)


def test_wall_shear_rate_poiseuille_both_walls():
    model = ExactPoiseuille()
    x = torch.linspace(0.5, 3.5, 8).unsqueeze(1)
    # bottom wall y=-1: inward normal (0,1); du/dy = -2y = 2 there
    bottom = torch.cat([x, torch.full_like(x, -1.0)], dim=1)
    n_b = torch.tensor([[0.0, 1.0]]).expand(8, 2)
    t_b = torch.tensor([[1.0, 0.0]]).expand(8, 2)
    s_b = wall_shear_rate(model, bottom, n_b, t_b)
    assert torch.allclose(s_b, torch.full_like(s_b, 2.0), atol=1e-5)
    # top wall y=+1: inward normal (0,-1); shear rate also +2 (drag along +x)
    top = torch.cat([x, torch.full_like(x, 1.0)], dim=1)
    n_t = torch.tensor([[0.0, -1.0]]).expand(8, 2)
    s_t = wall_shear_rate(model, top, n_t, t_b)
    assert torch.allclose(s_t, torch.full_like(s_t, 2.0), atol=1e-5)
