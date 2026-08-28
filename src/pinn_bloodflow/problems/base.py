"""Shared problem-definition types."""
from dataclasses import dataclass

import torch


@dataclass
class BCBatch:
    """Dirichlet boundary data: constrain model output columns `components` to `values` at `points`."""

    name: str
    points: torch.Tensor  # [n, 2]
    values: torch.Tensor  # [n, len(components)]
    components: tuple[int, ...]  # indices into (u, v, p) = (0, 1, 2)
