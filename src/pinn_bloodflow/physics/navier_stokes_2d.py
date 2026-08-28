"""Steady incompressible Navier-Stokes residuals (non-dimensional) via autograd.

Non-dimensional form with Reynolds number Re:
    u u_x + v u_y + p_x - (1/Re)(u_xx + u_yy) = 0
    u v_x + v v_y + p_y - (1/Re)(v_xx + v_yy) = 0
    u_x + v_y = 0
"""
import torch


def grad(out: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """d(out)/dx for out [n,1] w.r.t. x [n,d], keeping the graph for higher derivatives."""
    return torch.autograd.grad(
        out, x, grad_outputs=torch.ones_like(out), create_graph=True
    )[0]


def ns_residuals_2d(model, xy: torch.Tensor, re: float):
    """Return (continuity, momentum_x, momentum_y) residuals at points xy [n,2]."""
    xy = xy.clone().requires_grad_(True)
    uvp = model(xy)
    u, v, p = uvp[:, 0:1], uvp[:, 1:2], uvp[:, 2:3]

    du, dv, dp = grad(u, xy), grad(v, xy), grad(p, xy)
    u_x, u_y = du[:, 0:1], du[:, 1:2]
    v_x, v_y = dv[:, 0:1], dv[:, 1:2]
    p_x, p_y = dp[:, 0:1], dp[:, 1:2]

    u_xx = grad(u_x, xy)[:, 0:1]
    u_yy = grad(u_y, xy)[:, 1:2]
    v_xx = grad(v_x, xy)[:, 0:1]
    v_yy = grad(v_y, xy)[:, 1:2]

    continuity = u_x + v_y
    momentum_x = u * u_x + v * u_y + p_x - (u_xx + u_yy) / re
    momentum_y = u * v_x + v * v_y + p_y - (v_xx + v_yy) / re
    return continuity, momentum_x, momentum_y
