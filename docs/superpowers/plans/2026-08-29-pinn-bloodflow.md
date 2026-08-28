# PINN Blood Flow Framework Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A PyTorch PINN framework solving steady incompressible Navier–Stokes for arterial blood flow, with two validated benchmarks (2D Poiseuille channel, 2D stenosed artery) reporting velocity/pressure/WSS against reference solutions.

**Architecture:** Modular src-layout package: `models` (MLP), `physics` (autograd NS residuals + finite-difference reference solver), `problems` (geometry/BC/sampling per benchmark), `training` (Adam→L-BFGS trainer), `evaluation` (metrics + WSS), `viz` (matplotlib figures). Experiments are thin scripts wiring these together.

**Tech Stack:** Python 3.11, PyTorch (CPU build installed; code device-agnostic), NumPy, SciPy (sparse solver for FD reference), Matplotlib, pytest.

## Global Constraints

- Project root: `D:\pinn-bloodflow` (its own git repo, branch `master`).
- Python ≥ 3.11; PyTorch is CPU-only on this machine — never hardcode `"cuda"`; use `"cuda" if torch.cuda.is_available() else "cpu"`.
- All PDEs non-dimensionalized; blood properties for re-dimensionalization: ρ = 1060 kg/m³, μ = 3.5e-3 Pa·s.
- Network output convention everywhere: columns `(u, v, p)` = indices `(0, 1, 2)`.
- Reproducibility: every stochastic routine accepts a seed or `torch.Generator`.
- All commands below run from `D:\pinn-bloodflow` (bash: `cd /d/pinn-bloodflow`).
- Commit messages end with: `Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>`.
- `outputs/` is gitignored; figures/metrics land there.

---

### Task 1: Scaffolding + MLP model

**Files:**
- Create: `pyproject.toml`, `requirements.txt`, `.gitignore`
- Create: `src/pinn_bloodflow/__init__.py`, `src/pinn_bloodflow/models/__init__.py`, `src/pinn_bloodflow/models/mlp.py`
- Test: `tests/test_mlp.py`

**Interfaces:**
- Produces: `MLP(in_dim=2, out_dim=3, width=64, depth=4, fourier_features=0, fourier_scale=1.0)` — an `nn.Module`; `forward(x: Tensor[n,2]) -> Tensor[n,3]`. `FourierFeatures(in_dim, n_features, scale)` with `.out_dim`.

- [ ] **Step 1: Write scaffolding files**

`pyproject.toml`:
```toml
[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "pinn-bloodflow"
version = "0.1.0"
description = "Physics-informed neural networks for arterial blood flow dynamics"
requires-python = ">=3.11"
dependencies = ["torch", "numpy", "scipy", "matplotlib"]

[project.optional-dependencies]
dev = ["pytest"]

[tool.setuptools.packages.find]
where = ["src"]

[tool.pytest.ini_options]
testpaths = ["tests"]
```

`requirements.txt`:
```
torch
numpy
scipy
matplotlib
pytest
```

`.gitignore`:
```
__pycache__/
*.pyc
*.egg-info/
outputs/
*.pt
.pytest_cache/
```

`src/pinn_bloodflow/__init__.py` and `src/pinn_bloodflow/models/__init__.py`: empty files.

Run: `pip install -e ".[dev]"`
Expected: installs successfully.

- [ ] **Step 2: Write the failing test**

`tests/test_mlp.py`:
```python
import torch

from pinn_bloodflow.models.mlp import MLP, FourierFeatures


def test_mlp_shapes():
    model = MLP(in_dim=2, out_dim=3, width=32, depth=3)
    x = torch.rand(17, 2)
    y = model(x)
    assert y.shape == (17, 3)


def test_mlp_is_differentiable():
    model = MLP()
    x = torch.rand(5, 2, requires_grad=True)
    y = model(x)
    g = torch.autograd.grad(y.sum(), x)[0]
    assert g.shape == (5, 2)
    assert torch.isfinite(g).all()


def test_fourier_features_shape_and_determinism():
    torch.manual_seed(0)
    ff = FourierFeatures(2, 16, scale=1.0)
    x = torch.rand(4, 2)
    out = ff(x)
    assert ff.out_dim == 32
    assert out.shape == (4, 32)
    # buffer registered -> moves with state_dict
    assert "B" in dict(ff.named_buffers())


def test_mlp_with_fourier_features():
    model = MLP(in_dim=2, out_dim=3, width=32, depth=3, fourier_features=16)
    x = torch.rand(7, 2)
    assert model(x).shape == (7, 3)
```

- [ ] **Step 3: Run test to verify it fails**

Run: `python -m pytest tests/test_mlp.py -v`
Expected: FAIL / collection error — `ModuleNotFoundError: No module named 'pinn_bloodflow.models.mlp'`

- [ ] **Step 4: Write the implementation**

`src/pinn_bloodflow/models/mlp.py`:
```python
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
```

- [ ] **Step 5: Run test to verify it passes**

Run: `python -m pytest tests/test_mlp.py -v`
Expected: 4 passed

- [ ] **Step 6: Commit**

```bash
git add -A && git commit -m "feat: project scaffolding and MLP model with optional Fourier features

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 2: Navier–Stokes residuals via autograd

**Files:**
- Create: `src/pinn_bloodflow/physics/__init__.py`, `src/pinn_bloodflow/physics/navier_stokes_2d.py`
- Test: `tests/test_ns_residuals.py`

**Interfaces:**
- Consumes: any `nn.Module` mapping `[n,2] -> [n,3]` as `(u, v, p)`.
- Produces: `grad(out: Tensor[n,1], x: Tensor[n,2]) -> Tensor[n,2]` (autograd helper, `create_graph=True`); `ns_residuals_2d(model, xy: Tensor[n,2], re: float) -> tuple[Tensor[n,1], Tensor[n,1], Tensor[n,1]]` returning `(continuity, momentum_x, momentum_y)` residuals of the steady non-dimensional incompressible NS equations.

- [ ] **Step 1: Write the failing test**

`tests/test_ns_residuals.py`:
```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_ns_residuals.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'pinn_bloodflow.physics'`

- [ ] **Step 3: Write the implementation**

`src/pinn_bloodflow/physics/__init__.py`: empty file.

`src/pinn_bloodflow/physics/navier_stokes_2d.py`:
```python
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_ns_residuals.py -v`
Expected: 3 passed

- [ ] **Step 5: Commit**

```bash
git add -A && git commit -m "feat: steady 2D Navier-Stokes residuals via autograd, verified on manufactured solutions

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 3: Metrics and wall shear stress

**Files:**
- Create: `src/pinn_bloodflow/evaluation/__init__.py`, `src/pinn_bloodflow/evaluation/metrics.py`
- Test: `tests/test_metrics.py`

**Interfaces:**
- Consumes: `grad` from `pinn_bloodflow.physics.navier_stokes_2d`.
- Produces: `relative_l2(pred, ref) -> float`, `rmse(pred, ref) -> float`, `r2(pred, ref) -> float` (all accept same-shape tensors); `wall_shear_rate(model, pts: Tensor[n,2], normals: Tensor[n,2], tangents: Tensor[n,2]) -> Tensor[n,1]` — non-dimensional wall shear rate `t . (grad_u + grad_u^T) . n`. Dimensional WSS in Pa = `mu * (U_char / L_char) * wall_shear_rate`.

- [ ] **Step 1: Write the failing test**

`tests/test_metrics.py`:
```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_metrics.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'pinn_bloodflow.evaluation'`

- [ ] **Step 3: Write the implementation**

`src/pinn_bloodflow/evaluation/__init__.py`: empty file.

`src/pinn_bloodflow/evaluation/metrics.py`:
```python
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_metrics.py -v`
Expected: 4 passed

- [ ] **Step 5: Commit**

```bash
git add -A && git commit -m "feat: error metrics (rel-L2, RMSE, R2) and wall shear rate evaluation

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 4: Problem protocol + Poiseuille problem

**Files:**
- Create: `src/pinn_bloodflow/problems/__init__.py`, `src/pinn_bloodflow/problems/base.py`, `src/pinn_bloodflow/problems/poiseuille.py`
- Test: `tests/test_poiseuille_problem.py`

**Interfaces:**
- Produces: `BCBatch(name: str, points: Tensor[n,2], values: Tensor[n,k], components: tuple[int, ...])` dataclass. `PoiseuilleProblem(re=100.0, length=4.0)` with attributes `re`, `length` and methods `sample_collocation(n, generator=None) -> Tensor[n,2]`, `boundary_batches(n, generator=None) -> list[BCBatch]` (walls: components (0,1) value 0; inlet x=0: components (0,1) values (1-y², 0); outlet x=length: components (2,) value 0), `exact(xy) -> Tensor[n,3]`. Later tasks (Trainer, experiments) rely on exactly these names.

- [ ] **Step 1: Write the failing test**

`tests/test_poiseuille_problem.py`:
```python
import torch

from pinn_bloodflow.problems.poiseuille import PoiseuilleProblem


def test_collocation_inside_domain():
    prob = PoiseuilleProblem(re=100.0, length=4.0)
    g = torch.Generator().manual_seed(0)
    xy = prob.sample_collocation(500, generator=g)
    assert xy.shape == (500, 2)
    assert (xy[:, 0] >= 0).all() and (xy[:, 0] <= 4.0).all()
    assert (xy[:, 1] >= -1).all() and (xy[:, 1] <= 1).all()


def test_boundary_batches_structure():
    prob = PoiseuilleProblem()
    g = torch.Generator().manual_seed(0)
    batches = {b.name: b for b in prob.boundary_batches(40, generator=g)}
    assert set(batches) == {"walls", "inlet", "outlet"}
    walls, inlet, outlet = batches["walls"], batches["inlet"], batches["outlet"]
    assert walls.components == (0, 1)
    assert (walls.points[:, 1].abs() == 1.0).all()
    assert (walls.values == 0).all()
    assert inlet.components == (0, 1)
    assert (inlet.points[:, 0] == 0.0).all()
    y = inlet.points[:, 1:2]
    assert torch.allclose(inlet.values[:, 0:1], 1 - y**2, atol=1e-6)
    assert (inlet.values[:, 1:2] == 0).all()
    assert outlet.components == (2,)
    assert (outlet.points[:, 0] == prob.length).all()
    assert (outlet.values == 0).all()


def test_exact_solution_matches_bcs():
    prob = PoiseuilleProblem(re=100.0, length=4.0)
    xy = torch.tensor([[0.0, 0.0], [4.0, 0.5], [2.0, -1.0]])
    uvp = prob.exact(xy)
    assert torch.allclose(uvp[0], torch.tensor([1.0, 0.0, 0.08]), atol=1e-6)
    assert torch.allclose(uvp[1], torch.tensor([0.75, 0.0, 0.0]), atol=1e-6)
    assert torch.allclose(uvp[2], torch.tensor([0.0, 0.0, 0.04]), atol=1e-6)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_poiseuille_problem.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'pinn_bloodflow.problems'`

- [ ] **Step 3: Write the implementation**

`src/pinn_bloodflow/problems/__init__.py`: empty file.

`src/pinn_bloodflow/problems/base.py`:
```python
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
```

`src/pinn_bloodflow/problems/poiseuille.py`:
```python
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_poiseuille_problem.py -v`
Expected: 3 passed

- [ ] **Step 5: Commit**

```bash
git add -A && git commit -m "feat: BCBatch protocol and Poiseuille benchmark problem

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 5: Trainer (Adam -> L-BFGS, NaN guards, checkpoints)

**Files:**
- Create: `src/pinn_bloodflow/training/__init__.py`, `src/pinn_bloodflow/training/trainer.py`
- Test: `tests/test_trainer.py`

**Interfaces:**
- Consumes: `ns_residuals_2d`, `BCBatch`, problem objects with `re`, `sample_collocation(n, generator)`, `boundary_batches(n, generator)`.
- Produces:
  - `TrainConfig(adam_iters=5000, adam_lr=1e-3, lbfgs_iters=1000, n_collocation=4000, n_boundary=400, w_pde=1.0, w_bc=10.0, resample_every=200, seed=0, log_every=500)` dataclass.
  - `TrainingDiverged(RuntimeError)`.
  - `TrainResult(history: dict[str, list[float]], best_loss: float)` dataclass; `history` keys: `"total"`, `"pde"`, `"bc"`.
  - `Trainer(model, problem, config)` with `train() -> TrainResult`; on return, `model` holds the best-loss parameters.

- [ ] **Step 1: Write the failing test**

`tests/test_trainer.py`:
```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_trainer.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'pinn_bloodflow.training'`

- [ ] **Step 3: Write the implementation**

`src/pinn_bloodflow/training/__init__.py`: empty file.

`src/pinn_bloodflow/training/trainer.py`:
```python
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
            with torch.no_grad():
                total, l_pde, l_bc = self._loss(colloc, bcs)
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_trainer.py -v`
Expected: 2 passed (takes ~10-60 s on CPU)

- [ ] **Step 5: Run the full suite**

Run: `python -m pytest -q`
Expected: all tests pass

- [ ] **Step 6: Commit**

```bash
git add -A && git commit -m "feat: Adam->L-BFGS PINN trainer with NaN guards and best-state restore

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 6: Visualization helpers

**Files:**
- Create: `src/pinn_bloodflow/viz/__init__.py`, `src/pinn_bloodflow/viz/plots.py`
- Test: `tests/test_plots.py`

**Interfaces:**
- Produces (all save a PNG and return the path; numpy arrays in, no torch):
  - `plot_fields(xy: ndarray[n,2], fields: dict[str, ndarray[n]], path, suptitle="") -> path` — one tricontourf panel per entry.
  - `plot_wall_profile(x: ndarray[n], values: dict[str, ndarray[n]], path, ylabel, title="") -> path` — line plot, one line per dict entry.
  - `plot_loss_history(history: dict[str, list[float]], path) -> path` — log-scale loss curves.

- [ ] **Step 1: Write the failing test**

`tests/test_plots.py`:
```python
import numpy as np

from pinn_bloodflow.viz.plots import plot_fields, plot_loss_history, plot_wall_profile


def test_plot_fields_creates_file(tmp_path):
    rng = np.random.default_rng(0)
    xy = rng.uniform(size=(200, 2))
    out = plot_fields(xy, {"u": xy[:, 0], "p": xy[:, 1]}, tmp_path / "f.png")
    assert out.exists() and out.stat().st_size > 0


def test_plot_wall_profile_creates_file(tmp_path):
    x = np.linspace(0, 1, 50)
    out = plot_wall_profile(
        x, {"PINN": np.sin(x), "exact": np.cos(x)}, tmp_path / "w.png", ylabel="WSS [Pa]"
    )
    assert out.exists() and out.stat().st_size > 0


def test_plot_loss_history_creates_file(tmp_path):
    hist = {"total": [1.0, 0.1, 0.01], "pde": [0.5, 0.05, 0.005]}
    out = plot_loss_history(hist, tmp_path / "l.png")
    assert out.exists() and out.stat().st_size > 0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_plots.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'pinn_bloodflow.viz'`

- [ ] **Step 3: Write the implementation**

`src/pinn_bloodflow/viz/__init__.py`: empty file.

`src/pinn_bloodflow/viz/plots.py`:
```python
"""Matplotlib figure helpers (save-to-file only; Agg backend)."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_fields(xy: np.ndarray, fields: dict, path, suptitle: str = "") -> Path:
    path = Path(path)
    n = len(fields)
    fig, axes = plt.subplots(n, 1, figsize=(9, 3 * n), squeeze=False)
    for ax, (name, values) in zip(axes[:, 0], fields.items()):
        tc = ax.tricontourf(xy[:, 0], xy[:, 1], values, levels=50, cmap="viridis")
        fig.colorbar(tc, ax=ax, label=name)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_aspect("equal")
    if suptitle:
        fig.suptitle(suptitle)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_wall_profile(x: np.ndarray, values: dict, path, ylabel: str, title: str = "") -> Path:
    path = Path(path)
    fig, ax = plt.subplots(figsize=(8, 4))
    for name, v in values.items():
        ax.plot(x, v, label=name)
    ax.set_xlabel("x")
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_loss_history(history: dict, path) -> Path:
    path = Path(path)
    fig, ax = plt.subplots(figsize=(8, 4))
    for name, vals in history.items():
        ax.semilogy(vals, label=name)
    ax.set_xlabel("logged step")
    ax.set_ylabel("loss")
    ax.legend()
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_plots.py -v`
Expected: 3 passed

- [ ] **Step 5: Commit**

```bash
git add -A && git commit -m "feat: figure helpers for fields, wall profiles, and loss curves

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 7: Poiseuille experiment (full run + acceptance)

**Files:**
- Create: `experiments/run_poiseuille.py`

**Interfaces:**
- Consumes: everything from Tasks 1-6 (exact names as defined there).
- Produces: `outputs/poiseuille/metrics.json`, `fields.png`, `wss.png`, `loss.png`. Console PASS/FAIL against spec criteria: rel-L2(u) ≤ 1e-2, rel-L2(p) ≤ 1e-2, wall shear rate within 5% of exact value 2.0.

- [ ] **Step 1: Write the experiment script**

`experiments/run_poiseuille.py`:
```python
"""Benchmark 1: steady Poiseuille channel flow.

Trains a PINN on the non-dimensional steady NS equations and validates
velocity, pressure, and WSS against the exact solution.

Dimensional mapping (blood): rho = 1060 kg/m^3, mu = 3.5e-3 Pa.s,
half-height H = 2 mm, centerline speed U chosen so Re = rho*U*H/mu = 100
=> U = 0.165 m/s. WSS [Pa] = mu * (U/H) * shear_rate_nondim.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from pinn_bloodflow.evaluation.metrics import r2, relative_l2, rmse, wall_shear_rate
from pinn_bloodflow.models.mlp import MLP
from pinn_bloodflow.problems.poiseuille import PoiseuilleProblem
from pinn_bloodflow.training.trainer import Trainer, TrainConfig
from pinn_bloodflow.viz.plots import plot_fields, plot_loss_history, plot_wall_profile

RHO, MU, H_CHAR = 1060.0, 3.5e-3, 2e-3  # kg/m^3, Pa.s, m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adam-iters", type=int, default=8000)
    ap.add_argument("--lbfgs-iters", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out = Path("outputs/poiseuille")
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)

    prob = PoiseuilleProblem(re=100.0, length=4.0)
    u_char = prob.re * MU / (RHO * H_CHAR)  # so that Re matches blood properties
    model = MLP(width=64, depth=4)
    cfg = TrainConfig(
        adam_iters=args.adam_iters,
        lbfgs_iters=args.lbfgs_iters,
        n_collocation=4000,
        n_boundary=400,
        seed=args.seed,
    )
    result = Trainer(model, prob, cfg).train()
    model.cpu().eval()

    # --- field evaluation on a regular grid ---
    xg, yg = torch.meshgrid(
        torch.linspace(0, prob.length, 160),
        torch.linspace(-1, 1, 80),
        indexing="ij",
    )
    xy = torch.stack([xg.reshape(-1), yg.reshape(-1)], dim=1)
    with torch.no_grad():
        pred = model(xy)
    ref = prob.exact(xy)

    metrics = {}
    for i, name in enumerate(("u", "v", "p")):
        metrics[name] = {
            "relative_l2": relative_l2(pred[:, i], ref[:, i]) if name != "v" else None,
            "rmse": rmse(pred[:, i], ref[:, i]),
            "r2": r2(pred[:, i], ref[:, i]) if name != "v" else None,
        }

    # --- WSS along the bottom wall ---
    xw = torch.linspace(0.2, prob.length - 0.2, 60).unsqueeze(1)
    wall = torch.cat([xw, torch.full_like(xw, -1.0)], dim=1)
    normals = torch.tensor([[0.0, 1.0]]).expand(60, 2)
    tangents = torch.tensor([[1.0, 0.0]]).expand(60, 2)
    shear = wall_shear_rate(model, wall, normals, tangents).squeeze(1)
    wss_pa = (MU * u_char / H_CHAR) * shear
    wss_exact_pa = (MU * u_char / H_CHAR) * 2.0
    metrics["wss"] = {
        "mean_nondim": shear.mean().item(),
        "exact_nondim": 2.0,
        "mean_pa": wss_pa.mean().item(),
        "exact_pa": wss_exact_pa,
        "max_rel_error": ((shear - 2.0).abs() / 2.0).max().item(),
    }
    metrics["best_loss"] = result.best_loss
    metrics["u_char_m_per_s"] = u_char

    # --- figures ---
    xy_np = xy.numpy()
    plot_fields(
        xy_np,
        {
            "u (PINN)": pred[:, 0].numpy(),
            "u error": (pred[:, 0] - ref[:, 0]).numpy(),
            "p (PINN)": pred[:, 2].numpy(),
        },
        out / "fields.png",
        suptitle="Poiseuille: PINN fields",
    )
    plot_wall_profile(
        xw.squeeze(1).numpy(),
        {"PINN": wss_pa.numpy(), "exact": np.full(60, wss_exact_pa)},
        out / "wss.png",
        ylabel="WSS [Pa]",
        title="Bottom-wall shear stress",
    )
    plot_loss_history(result.history, out / "loss.png")

    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))

    ok_u = metrics["u"]["relative_l2"] <= 1e-2
    ok_p = metrics["p"]["relative_l2"] <= 1e-2
    ok_w = metrics["wss"]["max_rel_error"] <= 0.05
    for label, ok in (("rel-L2(u) <= 1e-2", ok_u), ("rel-L2(p) <= 1e-2", ok_p), ("WSS within 5%", ok_w)):
        print(f"{'PASS' if ok else 'FAIL'}: {label}")
    raise SystemExit(0 if (ok_u and ok_p and ok_w) else 1)


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Quick sanity run (small budget)**

Run: `python experiments/run_poiseuille.py --adam-iters 500 --lbfgs-iters 100`
Expected: completes, writes `outputs/poiseuille/*`; criteria may FAIL at this budget — that's fine, this step only checks the pipeline runs end-to-end.

- [ ] **Step 3: Full acceptance run**

Run: `python experiments/run_poiseuille.py`
Expected: exit code 0, all three PASS lines. If rel-L2 marginally misses 1e-2, rerun with `--adam-iters 15000 --lbfgs-iters 4000`; if it still misses, debug with superpowers:systematic-debugging (typical culprits: `w_bc` too low — try 20; L-BFGS diverged — check the printed lbfgs loss vs adam loss).

- [ ] **Step 4: Commit**

```bash
git add -A && git commit -m "feat: Poiseuille benchmark experiment with acceptance criteria

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 8: Finite-difference reference solver (validated on Poiseuille)

**Files:**
- Create: `src/pinn_bloodflow/physics/fd_reference.py`
- Test: `tests/test_fd_reference.py`

**Interfaces:**
- Produces: `FDResult(x: ndarray[nx], y: ndarray[ny], u: ndarray[ny,nx], v: ndarray[ny,nx], p: ndarray[ny,nx], converged: bool, steps: int)` — cell-center fields; `solve_channel(re, length, nx, ny, h_func=None, tol=1e-6, max_steps=60000) -> FDResult`. `h_func: Callable[[ndarray], ndarray] | None` gives the half-height h(x) ≤ 1 (None = straight channel, walls at y = ±1). Numerics: MAC staggered grid, first-order upwind advection + central diffusion, explicit predictor, volume penalization (factor `1/(1+dt/eta)`, `eta=1e-8`) in solid cells where `|y| > h(x)`, pressure Poisson via pre-factorized `scipy.sparse.linalg.splu`, outlet pressure pinned to 0, march to steady state (`max |du|/dt < tol`).

- [ ] **Step 1: Write the failing test**

`tests/test_fd_reference.py`:
```python
import numpy as np

from pinn_bloodflow.physics.fd_reference import solve_channel


def test_straight_channel_matches_poiseuille():
    res = solve_channel(re=100.0, length=4.0, nx=120, ny=40, tol=1e-6)
    assert res.converged
    yy = res.y[:, None]
    u_exact = 1 - yy**2
    interior = slice(res.x.searchsorted(0.5), res.x.searchsorted(3.5))
    err = np.linalg.norm(res.u[:, interior] - u_exact) / np.linalg.norm(
        np.broadcast_to(u_exact, res.u[:, interior].shape)
    )
    assert err < 0.02
    assert np.abs(res.v).max() < 5e-3


def test_mass_conservation_straight_channel():
    res = solve_channel(re=100.0, length=4.0, nx=120, ny=40, tol=1e-6)
    dy = res.y[1] - res.y[0]
    fluxes = res.u.sum(axis=0) * dy
    assert np.abs(fluxes - fluxes[0]).max() / fluxes[0] < 0.01


def test_stenosis_speeds_up_at_throat():
    def h(x):
        w, xc, delta = 1.0, 3.0, 0.4
        out = np.ones_like(x)
        m = np.abs(x - xc) <= w
        out[m] = 1 - 0.5 * delta * (1 + np.cos(np.pi * (x[m] - xc) / w))
        return out

    res = solve_channel(re=100.0, length=6.0, nx=180, ny=60, h_func=h, tol=1e-6)
    assert res.converged
    i_throat = np.argmin(np.abs(res.x - 3.0))
    i_inlet = np.argmin(np.abs(res.x - 0.5))
    assert res.u[:, i_throat].max() > 1.3 * res.u[:, i_inlet].max()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_fd_reference.py -v`
Expected: FAIL — `ImportError: cannot import name 'solve_channel'`

- [ ] **Step 3: Write the implementation**

`src/pinn_bloodflow/physics/fd_reference.py`:
```python
"""Finite-difference reference solver: steady 2D channel flow, optionally stenosed.

Unsteady non-dimensional incompressible NS marched to steady state with a
Chorin projection method on a MAC staggered grid. Stenosis walls are imposed by
volume penalization on the rectangle [0,L] x [-1,1] (solid where |y| > h(x)).
First-order upwind advection + central diffusion: robust, and accurate enough
on fine grids for use as a validation reference.
"""
from dataclasses import dataclass
from typing import Callable

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


@dataclass
class FDResult:
    x: np.ndarray
    y: np.ndarray
    u: np.ndarray  # [ny, nx] cell-center
    v: np.ndarray
    p: np.ndarray
    converged: bool
    steps: int


def _build_poisson(nx, ny, dx, dy):
    """Poisson matrix for cell-center pressure, Neumann walls/inlet, Dirichlet outlet."""
    n = nx * ny
    A = sp.lil_matrix((n, n))
    idx = lambda i, j: j * nx + i  # i: x-index, j: y-index
    for j in range(ny):
        for i in range(nx):
            k = idx(i, j)
            diag = 0.0
            # x-neighbors
            if i > 0:
                A[k, idx(i - 1, j)] = 1 / dx**2
                diag -= 1 / dx**2
            if i < nx - 1:
                A[k, idx(i + 1, j)] = 1 / dx**2
                diag -= 1 / dx**2
            else:
                diag -= 2 / dx**2  # outlet ghost: p_ghost = -p (Dirichlet p=0 at face)
            # y-neighbors (Neumann at walls: no flux)
            if j > 0:
                A[k, idx(i, j - 1)] = 1 / dy**2
                diag -= 1 / dy**2
            if j < ny - 1:
                A[k, idx(i, j + 1)] = 1 / dy**2
                diag -= 1 / dy**2
            A[k, k] = diag
    return spla.splu(A.tocsc())


def solve_channel(
    re: float,
    length: float,
    nx: int,
    ny: int,
    h_func: Callable[[np.ndarray], np.ndarray] | None = None,
    tol: float = 1e-6,
    max_steps: int = 60000,
) -> FDResult:
    dx, dy = length / nx, 2.0 / ny
    x_c = (np.arange(nx) + 0.5) * dx
    y_c = -1.0 + (np.arange(ny) + 0.5) * dy
    x_f = np.arange(nx + 1) * dx  # u-face x-positions
    y_f = -1.0 + np.arange(ny + 1) * dy  # v-face y-positions

    u = np.zeros((ny, nx + 1))
    v = np.zeros((ny + 1, nx))
    p = np.zeros((ny, nx))

    # penalization masks (True = solid)
    if h_func is not None:
        h_at_uf = h_func(x_f)
        solid_u = np.abs(y_c[:, None]) > h_at_uf[None, :]
        h_at_c = h_func(x_c)
        solid_v = np.abs(y_f[:, None]) > h_at_c[None, :]
    else:
        solid_u = np.zeros((ny, nx + 1), dtype=bool)
        solid_v = np.zeros((ny + 1, nx), dtype=bool)

    u_in = 1 - y_c**2  # parabolic inlet on u-faces at i=0
    u[:, 0] = u_in

    umax = max(1.0, 1.5)
    dt = 0.4 * min(dx / umax, 0.25 * re * min(dx, dy) ** 2)
    eta = 1e-8
    pen = 1.0 / (1.0 + dt / eta)

    lu = _build_poisson(nx, ny, dx, dy)

    def ghost_u(u):
        """Rows padded with wall ghosts: no-slip at y=+/-1 via reflection."""
        ug = np.vstack([-u[0:1, :], u, -u[-1:, :]])
        return ug

    def ghost_v(v):
        vg = np.vstack([np.zeros((1, nx)), v, np.zeros((1, nx))])
        return vg

    steps = 0
    converged = False
    for steps in range(1, max_steps + 1):
        un, vn = u.copy(), v.copy()

        # --- u predictor (interior faces i=1..nx-1; outlet handled after) ---
        ug = ghost_u(un)  # [ny+2, nx+1]
        # v interpolated to u-face corners then averaged to u locations
        v_at_u = np.zeros((ny, nx + 1))
        v_at_u[:, 1:-1] = 0.25 * (
            vn[:-1, :-1] + vn[:-1, 1:] + vn[1:, :-1] + vn[1:, 1:]
        )
        du_dx_up = np.zeros((ny, nx + 1))
        du_dy_up = np.zeros((ny, nx + 1))
        # upwind x-derivative on interior u-faces
        du_dx_bw = (un[:, 1:-1] - un[:, :-2]) / dx
        du_dx_fw = (un[:, 2:] - un[:, 1:-1]) / dx
        du_dx_up[:, 1:-1] = np.where(un[:, 1:-1] > 0, du_dx_bw, du_dx_fw)
        # upwind y-derivative using ghost rows
        du_dy_bw = (ug[1:-1, :] - ug[:-2, :]) / dy
        du_dy_fw = (ug[2:, :] - ug[1:-1, :]) / dy
        du_dy_up = np.where(v_at_u > 0, du_dy_bw, du_dy_fw)
        lap_u = np.zeros((ny, nx + 1))
        lap_u[:, 1:-1] = (
            (un[:, 2:] - 2 * un[:, 1:-1] + un[:, :-2]) / dx**2
            + (ug[2:, 1:-1] - 2 * ug[1:-1, 1:-1] + ug[:-2, 1:-1]) / dy**2
        )
        conv_u = un * du_dx_up + v_at_u * du_dy_up
        u_star = un + dt * (-conv_u + lap_u / re)
        u_star[:, 0] = u_in  # inlet Dirichlet
        u_star[:, -1] = u_star[:, -2]  # outlet: zero-gradient
        u_star[solid_u] *= pen

        # --- v predictor (interior v-faces j=1..ny-1) ---
        vg_x = np.hstack([vn[:, 0:1], vn, vn[:, -1:]])  # zero-gradient in x at in/outlet
        u_at_v = np.zeros((ny + 1, nx))
        u_at_v[1:-1, :] = 0.25 * (
            un[:-1, :-1] + un[:-1, 1:] + un[1:, :-1] + un[1:, 1:]
        )
        dv_dx_bw = (vg_x[:, 1:-1] - vg_x[:, :-2]) / dx
        dv_dx_fw = (vg_x[:, 2:] - vg_x[:, 1:-1]) / dx
        dv_dx_up = np.where(u_at_v > 0, dv_dx_bw, dv_dx_fw)
        dv_dy_up = np.zeros((ny + 1, nx))
        dv_dy_bw = (vn[1:-1, :] - vn[:-2, :]) / dy
        dv_dy_fw = (vn[2:, :] - vn[1:-1, :]) / dy
        dv_dy_up[1:-1, :] = np.where(vn[1:-1, :] > 0, dv_dy_bw, dv_dy_fw)
        lap_v = np.zeros((ny + 1, nx))
        lap_v[1:-1, :] = (
            (vg_x[1:-1, 2:] - 2 * vn[1:-1, :] + vg_x[1:-1, :-2]) / dx**2
            + (vn[2:, :] - 2 * vn[1:-1, :] + vn[:-2, :]) / dy**2
        )
        conv_v = u_at_v * dv_dx_up + vn * dv_dy_up
        v_star = vn + dt * (-conv_v + lap_v / re)
        v_star[0, :] = 0.0
        v_star[-1, :] = 0.0
        v_star[solid_v] *= pen

        # --- pressure Poisson and projection ---
        div = (u_star[:, 1:] - u_star[:, :-1]) / dx + (
            v_star[1:, :] - v_star[:-1, :]
        ) / dy
        rhs = (div / dt).ravel()
        p = lu.solve(rhs).reshape(ny, nx)
        u[:, 1:-1] = u_star[:, 1:-1] - dt * (p[:, 1:] - p[:, :-1]) / dx
        u[:, 0] = u_in
        u[:, -1] = u_star[:, -1] - dt * (0.0 - p[:, -1]) * 2 / dx  # outlet face, p=0 ghost
        v[1:-1, :] = v_star[1:-1, :] - dt * (p[1:, :] - p[:-1, :]) / dy
        v[0, :] = 0.0
        v[-1, :] = 0.0
        u[solid_u] *= pen
        v[solid_v] *= pen

        change = max(np.abs(u - un).max(), np.abs(v - vn).max()) / dt
        if change < tol:
            converged = True
            break

    u_c = 0.5 * (u[:, :-1] + u[:, 1:])
    v_c = 0.5 * (v[:-1, :] + v[1:, :])
    return FDResult(x=x_c, y=y_c, u=u_c, v=v_c, p=p, converged=converged, steps=steps)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_fd_reference.py -v`
Expected: 3 passed (may take 1-3 minutes). If the Poiseuille error test fails marginally (upwind diffusion), refine to `nx=160, ny=60` in the test and relax `tol` — but investigate with superpowers:systematic-debugging before loosening any threshold.

- [ ] **Step 5: Commit**

```bash
git add -A && git commit -m "feat: MAC projection FD reference solver with volume penalization, validated on Poiseuille

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 9: Stenosis problem definition

**Files:**
- Create: `src/pinn_bloodflow/problems/stenosis.py`
- Test: `tests/test_stenosis_problem.py`

**Interfaces:**
- Consumes: `BCBatch`.
- Produces: `StenosisProblem(re=100.0, length=6.0, delta=0.4, center=3.0, width=1.0)` with `re`, `length`, `delta`, `center`, `width`; methods `h(x: Tensor) -> Tensor` (half-height, cosine bump), `sample_collocation(n, generator=None)` (rejection sampling, |y| < h(x)), `boundary_batches(n, generator=None)` (walls on y = ±h(x) with components (0,1) value 0; inlet parabolic; outlet p = 0 — same names/components as Poiseuille), `wall_geometry(n) -> tuple[Tensor[n,2], Tensor[n,2], Tensor[n,2]]` returning (points on upper wall, inward unit normals, downstream unit tangents), `numpy_h(x: ndarray) -> ndarray` for the FD solver.

- [ ] **Step 1: Write the failing test**

`tests/test_stenosis_problem.py`:
```python
import numpy as np
import torch

from pinn_bloodflow.problems.stenosis import StenosisProblem


def test_h_profile():
    prob = StenosisProblem(delta=0.4, center=3.0, width=1.0)
    x = torch.tensor([0.0, 3.0, 6.0, 2.0, 4.0])
    h = prob.h(x)
    assert torch.allclose(h[0], torch.tensor(1.0))
    assert torch.allclose(h[1], torch.tensor(0.6))  # 1 - delta at the throat
    assert torch.allclose(h[2], torch.tensor(1.0))
    assert torch.allclose(h[3], torch.tensor(1.0))  # bump edges
    assert torch.allclose(h[4], torch.tensor(1.0))


def test_numpy_h_matches_torch():
    prob = StenosisProblem()
    x = np.linspace(0, 6, 31)
    np.testing.assert_allclose(
        prob.numpy_h(x), prob.h(torch.from_numpy(x)).numpy(), atol=1e-12
    )


def test_collocation_inside_fluid():
    prob = StenosisProblem()
    g = torch.Generator().manual_seed(0)
    xy = prob.sample_collocation(2000, generator=g)
    assert xy.shape == (2000, 2)
    assert (xy[:, 1].abs() < prob.h(xy[:, 0])).all()


def test_wall_batches_on_wall():
    prob = StenosisProblem()
    g = torch.Generator().manual_seed(0)
    batches = {b.name: b for b in prob.boundary_batches(50, generator=g)}
    walls = batches["walls"]
    assert torch.allclose(
        walls.points[:, 1].abs(), prob.h(walls.points[:, 0]), atol=1e-6
    )
    assert (walls.values == 0).all() and walls.components == (0, 1)
    assert batches["inlet"].components == (0, 1)
    assert batches["outlet"].components == (2,)


def test_wall_geometry_normals_and_tangents():
    prob = StenosisProblem()
    pts, normals, tangents = prob.wall_geometry(100)
    assert pts.shape == normals.shape == tangents.shape == (100, 2)
    # unit vectors
    assert torch.allclose(normals.norm(dim=1), torch.ones(100), atol=1e-6)
    assert torch.allclose(tangents.norm(dim=1), torch.ones(100), atol=1e-6)
    # upper wall: inward normal points downward where wall is flat
    flat = pts[:, 0] < 1.5
    assert (normals[flat, 1] < -0.99).all()
    # tangents point downstream
    assert (tangents[:, 0] > 0).all()
    # orthogonality
    assert torch.allclose((normals * tangents).sum(dim=1), torch.zeros(100), atol=1e-6)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_stenosis_problem.py -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: Write the implementation**

`src/pinn_bloodflow/problems/stenosis.py`:
```python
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_stenosis_problem.py -v`
Expected: 5 passed

- [ ] **Step 5: Commit**

```bash
git add -A && git commit -m "feat: stenosed-artery problem with rejection sampling and wall geometry

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 10: Stenosis experiment (train, validate vs FD, WSS)

**Files:**
- Create: `experiments/run_stenosis.py`

**Interfaces:**
- Consumes: everything above, exact names as defined.
- Produces: `outputs/stenosis/metrics.json`, `fields.png`, `wss.png`, `loss.png`, `reference.png`. Console PASS/FAIL: rel-L2(u) ≤ 0.05 vs FD reference in fluid interior, mass-flux deviation ≤ 2%, WSS peak within |x−3| < 0.3.

- [ ] **Step 1: Write the experiment script**

`experiments/run_stenosis.py`:
```python
"""Benchmark 2: steady flow through an idealized stenosed artery.

Trains a PINN and validates against a fine-grid FD reference (projection +
penalization), plus mass-conservation audits and the WSS profile along the
upper wall. Dimensional mapping identical to run_poiseuille.py.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from pinn_bloodflow.evaluation.metrics import relative_l2, rmse, wall_shear_rate
from pinn_bloodflow.models.mlp import MLP
from pinn_bloodflow.physics.fd_reference import solve_channel
from pinn_bloodflow.problems.stenosis import StenosisProblem
from pinn_bloodflow.training.trainer import Trainer, TrainConfig
from pinn_bloodflow.viz.plots import plot_fields, plot_loss_history, plot_wall_profile

RHO, MU, H_CHAR = 1060.0, 3.5e-3, 2e-3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adam-iters", type=int, default=15000)
    ap.add_argument("--lbfgs-iters", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fd-nx", type=int, default=360)
    ap.add_argument("--fd-ny", type=int, default=120)
    args = ap.parse_args()

    out = Path("outputs/stenosis")
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)

    prob = StenosisProblem(re=100.0)
    u_char = prob.re * MU / (RHO * H_CHAR)

    # --- PINN training ---
    model = MLP(width=96, depth=5)
    cfg = TrainConfig(
        adam_iters=args.adam_iters,
        lbfgs_iters=args.lbfgs_iters,
        n_collocation=6000,
        n_boundary=600,
        w_bc=10.0,
        seed=args.seed,
    )
    result = Trainer(model, prob, cfg).train()
    model.cpu().eval()

    # --- FD reference ---
    print("solving FD reference...")
    ref = solve_channel(
        re=prob.re, length=prob.length, nx=args.fd_nx, ny=args.fd_ny,
        h_func=prob.numpy_h, tol=1e-6,
    )
    print(f"FD reference: converged={ref.converged} steps={ref.steps}")
    if not ref.converged:
        raise SystemExit("FD reference did not converge; increase max_steps or grid")

    # --- compare on fluid-interior FD cell centers (margin avoids penalization smear) ---
    dy = ref.y[1] - ref.y[0]
    X, Y = np.meshgrid(ref.x, ref.y)
    h_at = prob.numpy_h(ref.x)[None, :]
    fluid = np.abs(Y) < (h_at - 3 * dy)
    xy = torch.from_numpy(
        np.stack([X[fluid], Y[fluid]], axis=1).astype(np.float32)
    )
    with torch.no_grad():
        pred = model(xy)
    u_ref = torch.from_numpy(ref.u[fluid].astype(np.float32))
    v_ref = torch.from_numpy(ref.v[fluid].astype(np.float32))
    p_ref = torch.from_numpy(ref.p[fluid].astype(np.float32))
    # pressure defined up to interior offset differences: align means before comparing
    p_pinn = pred[:, 2] - pred[:, 2].mean() + p_ref.mean()

    metrics = {
        "u": {"relative_l2": relative_l2(pred[:, 0], u_ref), "rmse": rmse(pred[:, 0], u_ref)},
        "v": {"rmse": rmse(pred[:, 1], v_ref)},
        "p": {"relative_l2": relative_l2(p_pinn, p_ref), "rmse": rmse(p_pinn, p_ref)},
        "fd_steps": ref.steps,
        "best_loss": result.best_loss,
    }

    # --- mass-flux audit: Q(x) = int u dy via midpoint rule on PINN ---
    q0 = 4.0 / 3.0  # exact inlet flux of the parabolic profile
    stations = [0.5, 1.5, 3.0, 4.5, 5.5]
    fluxes = {}
    for xs in stations:
        h_here = prob.numpy_h(np.array([xs]))[0]
        yq = torch.linspace(-h_here, h_here, 201)[:-1] + h_here / 200
        pts = torch.stack([torch.full_like(yq, xs), yq], dim=1)
        with torch.no_grad():
            uq = model(pts)[:, 0]
        fluxes[str(xs)] = (uq.mean() * 2 * h_here).item()
    max_flux_dev = max(abs(q - q0) / q0 for q in fluxes.values())
    metrics["mass_flux"] = {"inlet_exact": q0, "stations": fluxes, "max_rel_dev": max_flux_dev}

    # --- WSS along the upper wall ---
    wall_pts, normals, tangents = prob.wall_geometry(200)
    shear = wall_shear_rate(model, wall_pts, normals, tangents).squeeze(1)
    wss_pa = (MU * u_char / H_CHAR) * shear
    x_wall = wall_pts[:, 0].numpy()
    x_peak = float(x_wall[np.argmax(wss_pa.numpy())])
    metrics["wss"] = {
        "peak_x": x_peak,
        "peak_pa": float(wss_pa.max()),
        "inlet_region_pa": float(wss_pa[x_wall < 1.0].mean()),
    }

    # --- figures ---
    xy_np = xy.numpy()
    plot_fields(
        xy_np,
        {
            "u (PINN)": pred[:, 0].numpy(),
            "u (FD reference)": u_ref.numpy(),
            "u error": (pred[:, 0] - u_ref).numpy(),
            "p (PINN, aligned)": p_pinn.numpy(),
        },
        out / "fields.png",
        suptitle="Stenosis: PINN vs FD reference",
    )
    plot_wall_profile(
        x_wall, {"PINN": wss_pa.numpy()}, out / "wss.png",
        ylabel="WSS [Pa]", title="Upper-wall shear stress (peak should sit at the throat, x=3)",
    )
    plot_loss_history(result.history, out / "loss.png")

    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))

    ok_u = metrics["u"]["relative_l2"] <= 0.05
    ok_q = max_flux_dev <= 0.02
    ok_w = abs(x_peak - prob.center) < 0.3
    for label, ok in (
        ("rel-L2(u) vs FD <= 0.05", ok_u),
        ("mass-flux deviation <= 2%", ok_q),
        ("WSS peak at throat (|x-3| < 0.3)", ok_w),
    ):
        print(f"{'PASS' if ok else 'FAIL'}: {label}")
    raise SystemExit(0 if (ok_u and ok_q and ok_w) else 1)


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Quick sanity run (small budget)**

Run: `python experiments/run_stenosis.py --adam-iters 500 --lbfgs-iters 100 --fd-nx 180 --fd-ny 60`
Expected: completes end-to-end and writes `outputs/stenosis/*`; criteria may FAIL at this budget.

- [ ] **Step 3: Full acceptance run**

Run: `python experiments/run_stenosis.py`
Expected: exit 0, three PASS lines. This is the long run (~30-60 min on CPU). If rel-L2(u) misses: first try `--adam-iters 25000`; if the BC loss dominates, raise `w_bc` to 20 in the script's TrainConfig; if still failing, apply superpowers:systematic-debugging — compare centerline u(x) of PINN vs FD to localize where the mismatch lives before touching hyperparameters further.

- [ ] **Step 4: Commit**

```bash
git add -A && git commit -m "feat: stenosed-artery benchmark validated against FD reference with WSS and mass audits

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 11: README and documented next steps

**Files:**
- Create: `README.md`, `docs/NEXT_STEPS.md`

- [ ] **Step 1: Write README.md**

Content requirements (write actual prose, filling in the real metric numbers from `outputs/*/metrics.json` after Tasks 7 and 10):
- Project title + one-paragraph description citing the motivating review (DOI 10.1002/widm.70108).
- Install: `pip install -e ".[dev]"`; run tests: `python -m pytest`.
- Run benchmarks: the two experiment commands with expected runtime.
- Results table: benchmark | rel-L2(u) | rel-L2(p) | WSS check — real numbers from the runs.
- Architecture overview: the module map from the design spec.
- Physics: the three non-dimensional NS equations and the blood-property mapping (ρ = 1060 kg/m³, μ = 3.5e-3 Pa·s, H = 2 mm, U = 0.165 m/s at Re = 100).

- [ ] **Step 2: Write docs/NEXT_STEPS.md**

Content: the deferred roadmap, one section each with 2-3 sentences on approach:
1. **Womersley pulsatile flow** — add time input `t` to the MLP, unsteady term `u_t` to the residuals, validate against the Bessel-series analytical solution; needs periodic inlet BC `dp/dx = A cos(ωt)` and Womersley number α ≈ 3 (arterial).
2. **1D area-averaged arterial model** — implement paper Eqs. (9)-(10) (mass: `A_t + (AU)_x = 0`; momentum with area terms), new residual module `physics/blood_flow_1d.py`, MacCormack FD reference.
3. **Taxonomy variants** — IC-PINN (add integral conservation loss over control volumes, paper Eq. 25), VS-PINN, Fourier-feature ablation (flag already in `MLP`), PIGNN.
4. **GPU** — install the CUDA torch wheel; the code is already device-agnostic.

- [ ] **Step 3: Commit**

```bash
git add -A && git commit -m "docs: README with results and roadmap for deferred benchmarks/variants

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

## Self-Review Notes

- **Spec coverage:** scaffolding+MLP (T1), NS residuals (T2), metrics+WSS (T3), Poiseuille problem (T4), trainer with NaN guards/seeds/checkpointing-of-best-state (T5), viz (T6), Poiseuille acceptance vs spec criteria (T7), FD reference with its own convergence check (T8), stenosis problem (T9), stenosis acceptance incl. mass audit + WSS peak (T10), README/next-steps (T11). Spec's "checkpoint saved" is realized as best-state restore in the trainer plus `outputs/` artifacts; no separate .pt file — acceptable reading of the spec.
- **Type consistency:** `BCBatch(name, points, values, components)` used identically in T4/T5/T9; `ns_residuals_2d(model, xy, re)` in T2/T5; `wall_shear_rate(model, pts, normals, tangents)` in T3/T7/T10; `solve_channel(re, length, nx, ny, h_func, tol, max_steps)` in T8/T10.
- **Known risk:** T8's FD solver is the most intricate code; its own Poiseuille test gates it before it is trusted as the stenosis reference. T10's thresholds may need the documented escalation paths — follow them rather than silently loosening criteria.
