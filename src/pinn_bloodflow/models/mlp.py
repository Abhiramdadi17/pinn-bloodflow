"""Fully connected tanh networks for PINNs, with optional Fourier feature embedding."""
import torch
from torch import nn


class FourierFeatures(nn.Module):
    """Random Fourier feature embedding: x -> [sin(2*pi*x@B), cos(2*pi*x@B)]."""

    def __init__(self, in_dim: int, n_features: int, scale: float = 1.0):
        super().__init__()
        self.register_buffer("B", torch.randn(in_dim, n_features) * scale)

    @property
    def out_dim(self) -> int:
        return 2 * self.B.shape[1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        proj = 2 * torch.pi * x @ self.B
        return torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1)


class MLP(nn.Module):
    """Tanh MLP mapping coordinates to flow variables (u, v, p)."""

    def __init__(
        self,
        in_dim: int = 2,
        out_dim: int = 3,
        width: int = 64,
        depth: int = 4,
        fourier_features: int = 0,
        fourier_scale: float = 1.0,
    ):
        super().__init__()
        self.embed = None
        first = in_dim
        if fourier_features > 0:
            self.embed = FourierFeatures(in_dim, fourier_features, fourier_scale)
            first = self.embed.out_dim
        layers: list[nn.Module] = []
        dims = [first] + [width] * depth
        for a, b in zip(dims[:-1], dims[1:]):
            layers += [nn.Linear(a, b), nn.Tanh()]
        layers.append(nn.Linear(width, out_dim))
        self.net = nn.Sequential(*layers)
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.embed is not None:
            x = self.embed(x)
        return self.net(x)
