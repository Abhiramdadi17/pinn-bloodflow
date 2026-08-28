"""Idealized 2D stenosed artery: cosine-bump narrowing of a straight channel.

Half-height h(x) = 1 - (delta/2) * (1 + cos(pi (x - xc)/w)) for |x - xc| <= w,
else 1. delta=0.4 => 40% reduction of the half-height at the throat.
"""
import numpy as np
import torch

from pinn_bloodflow.problems.base import BCBatch


class StenosisProblem:
    def __init__(
        self,
        re: float = 100.0,
        length: float = 6.0,
        delta: float = 0.4,
        center: float = 3.0,
        width: float = 1.0,
    ):
        self.re = re
        self.length = length
        self.delta = delta
        self.center = center
        self.width = width

    def h(self, x: torch.Tensor) -> torch.Tensor:
        bump = 1 - 0.5 * self.delta * (
            1 + torch.cos(torch.pi * (x - self.center) / self.width)
        )
        return torch.where((x - self.center).abs() <= self.width, bump, torch.ones_like(x))

    def _dh(self, x: torch.Tensor) -> torch.Tensor:
        slope = (
            0.5
            * self.delta
            * (torch.pi / self.width)
            * torch.sin(torch.pi * (x - self.center) / self.width)
        )
        return torch.where((x - self.center).abs() <= self.width, slope, torch.zeros_like(x))

    def numpy_h(self, x: np.ndarray) -> np.ndarray:
        return self.h(torch.from_numpy(np.asarray(x, dtype=np.float64))).numpy()

    def sample_collocation(self, n: int, generator=None) -> torch.Tensor:
        pts = []
        remaining = n
        while remaining > 0:
            m = max(2 * remaining, 64)
            x = torch.rand(m, generator=generator) * self.length
            y = torch.rand(m, generator=generator) * 2 - 1
            keep = y.abs() < self.h(x)
            got = torch.stack([x[keep], y[keep]], dim=1)[:remaining]
            pts.append(got)
            remaining -= got.shape[0]
        return torch.cat(pts, dim=0)

    def boundary_batches(self, n: int, generator=None) -> list[BCBatch]:
        xw = torch.rand(n, generator=generator) * self.length
        sign = torch.where(torch.rand(n, generator=generator) < 0.5, -1.0, 1.0)
        yw = sign * self.h(xw)
        walls = BCBatch(
            "walls", torch.stack([xw, yw], dim=1), torch.zeros(n, 2), (0, 1)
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

    def wall_geometry(self, n: int):
        """Upper-wall points, inward unit normals, downstream unit tangents."""
        x = torch.linspace(0.1, self.length - 0.1, n)
        y = self.h(x)
        dh = self._dh(x)
        norm = torch.sqrt(1 + dh**2)
        # surface y = h(x): tangent (1, h') / |.|; inward (downward) normal (h', -1) / |.|
        tangents = torch.stack([1 / norm, dh / norm], dim=1)
        normals = torch.stack([dh / norm, -1 / norm], dim=1)
        return torch.stack([x, y], dim=1), normals, tangents
