# PINN Blood Flow Framework — Design Spec

**Date:** 2026-08-29
**Status:** Approved (scope trimmed to two benchmarks)
**Motivating source:** *A Systematic Review and Numerical Evaluation on Physics-Informed Neural Network for Blood Flow Dynamics* (Niraimathi K. R. et al., WIREs Data Mining Knowl. Discov., 2026, DOI 10.1002/widm.70108)

## Purpose

A PyTorch research framework implementing physics-informed neural networks (PINNs)
for arterial blood flow dynamics, recreating the substance of the review paper:
solving the incompressible Navier–Stokes equations with physics-based loss terms
and evaluating velocity, pressure, and wall shear stress (WSS) against reference
solutions with the paper's metrics (relative L2, RMSE, R²).

The paper is a systematic review of 39 studies with no released code or data;
literal recreation of every study is infeasible (patient-specific 4D-flow MRI
etc.). This project instead builds the core method the review describes, as an
extensible research starting point for later variants from the paper's taxonomy.

## Scope

**Implemented benchmarks (this project):**

1. **2D steady Poiseuille flow** in a straight channel — validates the NS
   residual, trainer, and WSS computation against the exact analytical solution.
2. **2D idealized stenosed artery** (steady NS, cosine-bump stenosis) — the
   pathology case the review emphasizes: velocity jet, pressure drop, and
   elevated WSS at the throat. Validated against a fine-grid finite-difference
   reference solution plus mass-conservation audits.

**Documented next steps (not implemented now):**

- Womersley pulsatile flow (unsteady NS vs. Bessel-series analytical solution).
- 1D area-averaged arterial model (paper Eqs. 9–10, AS-PINN-style) vs. a
  MacCormack finite-difference reference.
- Taxonomy variants: IC-PINN (integral conservation loss), VS-PINN,
  Fourier-feature/adaptive activations, PIGNN.

## Architecture

Modular package; each unit has one purpose and a typed interface:

```
pinn-bloodflow/
├── src/pinn_bloodflow/
│   ├── models/mlp.py          # Configurable tanh MLP: layers, width, optional Fourier features
│   ├── physics/
│   │   └── navier_stokes_2d.py  # Steady incompressible NS residuals via torch.autograd
│   ├── problems/
│   │   ├── base.py            # Problem protocol: sample_collocation(), sample_boundary(), exact/reference()
│   │   ├── poiseuille.py      # Channel geometry, BCs, analytical solution
│   │   └── stenosis.py        # Cosine-bump stenosed artery, BCs, FD reference solver
│   ├── training/trainer.py    # Adam → L-BFGS, weighted composite loss, NaN guards, seeding, checkpoints
│   ├── evaluation/metrics.py  # relative L2, RMSE, R²; WSS from velocity gradients at walls
│   └── viz/plots.py           # Field contours, centerline/wall profiles, loss curves
├── experiments/
│   ├── run_poiseuille.py
│   └── run_stenosis.py
├── tests/                     # pytest, TDD
├── requirements.txt
└── README.md
```

## Physics

Steady incompressible Navier–Stokes, non-dimensionalized (blood: ρ = 1060 kg/m³,
μ = 3.5 mPa·s; characteristic scales chosen per problem so all fields are O(1)):

- Momentum-x: u·∂u/∂x + v·∂u/∂y + ∂p/∂x − (1/Re)·∇²u = 0
- Momentum-y: u·∂v/∂x + v·∂v/∂y + ∂p/∂y − (1/Re)·∇²v = 0
- Continuity: ∂u/∂x + ∂v/∂y = 0

Network maps (x, y) → (u, v, p). Derivatives via automatic differentiation.
WSS computed from the wall-tangential velocity gradient, re-dimensionalized to Pa.

## Loss

L = λ_pde·L_pde + λ_bc·L_bc, MSE over collocation/boundary batches.
BCs: no-slip walls, parabolic inlet, zero-pressure (reference) outlet.
λ weights configurable per problem; defaults tuned during implementation.

## Training

- Adam (lr 1e-3, cosine or plateau decay) warm-up, then L-BFGS refinement.
- Device-agnostic (`cuda` if available, else CPU — current machine is CPU torch).
- Fixed seeds; NaN detection aborts with a clear error; best-loss checkpoint saved.

## Validation & success criteria

- **Poiseuille:** relative L2 error vs. analytical u, p ≤ 1e-2 (target ~1e-3);
  WSS at walls within a few % of the exact value.
- **Stenosis:** relative L2 vs. fine-grid FD reference within a few %;
  mass-flux audit across multiple cross-sections consistent to ~1%;
  WSS peak located at the stenosis throat.
- Each experiment emits: metrics table (rel-L2 / RMSE / R²), field figures,
  WSS-along-wall profile, loss curves — mirroring the paper's Tables 6–8 style.

## Testing

TDD throughout:
- NS residual tested with manufactured solutions (analytic fields with known
  residuals; residual of the exact Poiseuille solution ≈ 0).
- Geometry/sampler tests (points inside domain, boundary points on boundary).
- Metrics unit tests against hand-computed values.
- Trainer smoke test: tiny network, few iterations, loss decreases, no NaN.

## Error handling

- Trainer guards: NaN/Inf loss → abort with diagnostic (which loss term).
- Config validation at experiment start (positive Re, valid geometry params).
- Reference FD solver checks its own convergence (residual tolerance) before
  being used as ground truth.

## Out of scope

3D geometries, patient-specific/clinical data, FSI, turbulence models,
GPU-specific optimization, the review's in-vivo comparison tables.
