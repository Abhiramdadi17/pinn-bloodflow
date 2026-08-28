# Roadmap: deferred benchmarks and PINN variants

These extensions were scoped in the design spec
(`docs/superpowers/specs/2026-08-29-pinn-bloodflow-design.md`) but deliberately
deferred. Each section sketches the intended approach so it can be picked up
independently.

## 1. Womersley pulsatile flow

Add time as a third network input `(x, y, t)` and the unsteady term `u_t` to
the residuals in `physics/navier_stokes_2d.py` (new function
`ns_residuals_2d_unsteady`). Drive the flow with an oscillating pressure
gradient `dp/dx = A cos(omega t)` and validate against the exact Womersley
solution (Bessel-function series) at an arterial Womersley number of about
alpha = 3. Needs an initial-condition loss term in the trainer (a third weight
`w_ic` in `TrainConfig`).

## 2. 1D area-averaged arterial model (AS-PINN style)

Implement the review paper's Eqs. (9)-(10): mass `A_t + (AU)_x = 0` and the
area-averaged momentum equation. New module `physics/blood_flow_1d.py` with a
network mapping `(x, t) -> (A, U, p)`; validate against a MacCormack
finite-difference reference for a pulse propagating through an elastic vessel
segment. This is the paper's Area-Specific PINN taxonomy family.

## 3. Taxonomy variants as trainer extensions

- **IC-PINN** (integral conservation): add a loss term evaluating mass/momentum
  conservation integrals over random control volumes (paper Eq. 25) via
  Monte-Carlo quadrature — a new method on `Trainer` plus a `w_integral` weight.
- **Fourier-feature ablation**: the `MLP` already accepts
  `fourier_features=N`; run the stenosis benchmark with and without to compare
  convergence.
- **VS-PINN**: separate networks per output variable sharing a trunk.
- **PIGNN**: graph neural network over a vessel-tree mesh — largest lift,
  needs `torch_geometric`.

## 4. GPU

The code auto-selects CUDA when available. This machine has an RTX 3050 (4 GB)
but a CPU-only torch wheel; install the CUDA wheel to accelerate:
`pip install torch --index-url https://download.pytorch.org/whl/cu121`

## 5. Patient-specific / clinical data

The review's clinical studies assimilate 4D-flow MRI or Doppler measurements.
The natural extension here: add a `w_data` loss term over sparse "measurement"
points (synthetic first — subsample the FD reference and add noise), which
turns the stenosis benchmark into the inverse/assimilation problem the review
emphasizes.
