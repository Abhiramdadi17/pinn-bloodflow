"""Steady Poiseuille flow in a straight 2D channel (non-dimensional).

Domain [0, L] x [-1, 1]. Exact solution: u = 1 - y^2, v = 0, p = (2/Re)(L - x).
"""
import torch

from pinn_bloodflow.problems.base import BCBatch


class PoiseuilleProblem:
    def __init__(self, re: float = 100.0, length: float = 4.0):
        self.re = re
        self.length = length

    def sample_collocation(self, n: int, generator=None) -> torch.Tensor:
        x = torch.rand(n, 1, generator=generator) * self.length
        y = torch.rand(n, 1, generator=generator) * 2 - 1
        return torch.cat([x, y], dim=1)

    def boundary_batches(self, n: int, generator=None) -> list[BCBatch]:
        xw = torch.rand(n, 1, generator=generator) * self.length
        sign = torch.where(torch.rand(n, 1, generator=generator) < 0.5, -1.0, 1.0)
        walls = BCBatch(
            "walls",
            torch.cat([xw, sign], dim=1),
            torch.zeros(n, 2),
            (0, 1),
        )
        yi = torch.rand(n, 1, generator=generator) * 2 - 1
        inlet = BCBatch(
            "inlet",
            torch.cat([torch.zeros(n, 1), yi], dim=1),
            torch.cat([1 - yi**2, torch.zeros(n, 1)], dim=1),
            (0, 1),
        )
        yo = torch.rand(n, 1, generator=generator) * 2 - 1
        outlet = BCBatch(
            "outlet",
            torch.cat([torch.full((n, 1), self.length), yo], dim=1),
            torch.zeros(n, 1),
            (2,),
        )
        return [walls, inlet, outlet]

    def exact(self, xy: torch.Tensor) -> torch.Tensor:
        x, y = xy[:, 0:1], xy[:, 1:2]
        u = 1 - y**2
        v = torch.zeros_like(x)
        p = (2.0 / self.re) * (self.length - x)
        return torch.cat([u, v, p], dim=1)
