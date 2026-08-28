"""Error metrics and wall shear stress evaluation."""
import torch

from pinn_bloodflow.physics.navier_stokes_2d import grad


def relative_l2(pred: torch.Tensor, ref: torch.Tensor) -> float:
    return (torch.linalg.norm(pred - ref) / torch.linalg.norm(ref)).item()


def rmse(pred: torch.Tensor, ref: torch.Tensor) -> float:
    return torch.sqrt(torch.mean((pred - ref) ** 2)).item()


def r2(pred: torch.Tensor, ref: torch.Tensor) -> float:
    ss_res = torch.sum((ref - pred) ** 2)
    ss_tot = torch.sum((ref - ref.mean()) ** 2)
    return (1 - ss_res / ss_tot).item()


def wall_shear_rate(
    model,
    pts: torch.Tensor,
    normals: torch.Tensor,
    tangents: torch.Tensor,
) -> torch.Tensor:
    """Non-dimensional wall shear rate t . (grad_u + grad_u^T) . n at wall points.

    normals point INTO the fluid; tangents point along the main flow direction.
    Multiply by mu * U_char / L_char to obtain WSS in Pa.
    """
    pts = pts.clone().requires_grad_(True)
    uvp = model(pts)
    du = grad(uvp[:, 0:1], pts)
    dv = grad(uvp[:, 1:2], pts)
    g11, g12 = du[:, 0:1], du[:, 1:2]
    g21, g22 = dv[:, 0:1], dv[:, 1:2]
    n1, n2 = normals[:, 0:1], normals[:, 1:2]
    t1, t2 = tangents[:, 0:1], tangents[:, 1:2]
    # rows of (grad_u + grad_u^T): [2 g11, g12+g21], [g12+g21, 2 g22]
    a = 2 * g11 * n1 + (g12 + g21) * n2
    b = (g12 + g21) * n1 + 2 * g22 * n2
    return (t1 * a + t2 * b).detach()
