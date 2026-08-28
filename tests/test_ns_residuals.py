import torch
from torch import nn

from pinn_bloodflow.physics.navier_stokes_2d import grad, ns_residuals_2d

RE = 100.0
LENGTH = 4.0


class ExactPoiseuille(nn.Module):
    """u = 1 - y^2, v = 0, p = (2/Re)(L - x): exact steady NS solution."""

    def forward(self, xy):
        x, y = xy[:, 0:1], xy[:, 1:2]
        u = 1 - y**2
        v = torch.zeros_like(x)
        p = (2.0 / RE) * (LENGTH - x)
        return torch.cat([u, v, p], dim=1)


class WrongPressure(nn.Module):
    """Same velocity but p = 0: momentum-x residual should be 2/Re, not 0."""

    def forward(self, xy):
        x, y = xy[:, 0:1], xy[:, 1:2]
        return torch.cat([1 - y**2, torch.zeros_like(x), torch.zeros_like(x)], dim=1)


def _points(n=200, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(n, 1, generator=g) * LENGTH
    y = torch.rand(n, 1, generator=g) * 2 - 1
    return torch.cat([x, y], dim=1)


def test_grad_of_known_function():
    xy = _points(50).requires_grad_(True)
    f = (xy[:, 0:1] ** 2) * xy[:, 1:2]  # df/dx = 2xy, df/dy = x^2
    g = grad(f, xy)
    assert torch.allclose(g[:, 0:1], 2 * xy[:, 0:1] * xy[:, 1:2], atol=1e-6)
    assert torch.allclose(g[:, 1:2], xy[:, 0:1] ** 2, atol=1e-6)


def test_exact_solution_has_zero_residuals():
    cont, mom_x, mom_y = ns_residuals_2d(ExactPoiseuille(), _points(), RE)
    for r in (cont, mom_x, mom_y):
        assert r.abs().max().item() < 1e-5


def test_wrong_field_has_nonzero_momentum_residual():
    cont, mom_x, mom_y = ns_residuals_2d(WrongPressure(), _points(), RE)
    assert cont.abs().max().item() < 1e-5
    # missing pressure gradient: residual = -(1/Re) * u_yy = 2/Re everywhere
    assert torch.allclose(mom_x, torch.full_like(mom_x, 2.0 / RE), atol=1e-5)
