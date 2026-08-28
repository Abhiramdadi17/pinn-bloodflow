# pinn-bloodflow

Physics-informed neural networks (PINNs) for arterial blood flow dynamics, in
PyTorch. Motivated by *A Systematic Review and Numerical Evaluation on
Physics-Informed Neural Network for Blood Flow Dynamics* (Niraimathi K. R.
et al., WIREs Data Mining Knowl. Discov., 2026,
[10.1002/widm.70108](https://doi.org/10.1002/widm.70108)): networks are trained
with the steady incompressible Navier–Stokes residuals in the loss so they
learn physically consistent velocity, pressure, and wall-shear-stress (WSS)
fields without any mesh or labeled flow data.

## Install and test

```
pip install -e ".[dev]"
python -m pytest
```

Runs on CPU; automatically uses CUDA when a GPU-enabled torch is installed.

## Benchmarks

```
python experiments/run_poiseuille.py    # ~10 min CPU
python experiments/run_stenosis.py      # ~30-60 min CPU
```

Each writes `outputs/<name>/metrics.json` plus field/WSS/loss figures and
exits non-zero if its acceptance criteria fail.

### Results (CPU, seed 0)

| Benchmark | rel-L2(u) | rel-L2(p) | WSS check |
|---|---|---|---|
| Poiseuille channel (vs exact solution) | 0.16% (R² = 0.99999) | 0.72% | max error 0.59% (0.580 vs 0.578 Pa) |
| Stenosed artery (vs FD reference) | 1.28% | 2.82% | peak at x = 2.87 (throat at 3.0), 4.29 Pa vs 0.57 Pa upstream |

Mass flux through the stenosis is conserved to 1.2% across five cross-sections.
The 7.5× WSS amplification at the throat is the hemodynamic signature the
review highlights for stenotic vessels.

## Physics

Non-dimensional steady incompressible Navier–Stokes, residuals via automatic
differentiation:

```
u u_x + v u_y + p_x - (1/Re)(u_xx + u_yy) = 0
u v_x + v v_y + p_y - (1/Re)(v_xx + v_yy) = 0
u_x + v_y = 0
```

Composite loss `L = w_pde L_pde + w_bc L_bc` (no-slip walls, parabolic inlet,
zero-pressure outlet), trained with Adam then L-BFGS. Dimensional mapping for
blood: ρ = 1060 kg/m³, μ = 3.5 mPa·s, half-height H = 2 mm, U = 0.165 m/s at
Re = 100; WSS [Pa] = μ (U/H) × non-dimensional wall shear rate.

## Layout

```
src/pinn_bloodflow/
├── models/mlp.py               tanh MLP, optional Fourier features
├── physics/navier_stokes_2d.py autograd NS residuals
├── physics/fd_reference.py     MAC projection FD solver (validation reference)
├── problems/                   Poiseuille + stenosis geometry/BCs/sampling
├── training/trainer.py         Adam -> L-BFGS, NaN guards, best-state restore
├── evaluation/metrics.py       rel-L2, RMSE, R², wall shear rate
└── viz/plots.py                field/profile/loss figures
experiments/                    runnable benchmarks with acceptance criteria
tests/                          pytest suite (residuals verified on
                                manufactured solutions; FD solver validated
                                against the exact Poiseuille solution)
```

Every PDE residual is unit-tested against manufactured solutions before being
trusted in training, and the FD reference validates itself against the exact
Poiseuille solution before serving as stenosis ground truth.

## Extending

See `docs/NEXT_STEPS.md` for the deferred roadmap: Womersley pulsatile flow,
the 1D area-averaged arterial model (AS-PINN), integral-conservation and other
taxonomy variants from the review, GPU setup, and sparse-data assimilation.
The design spec and implementation plan live in `docs/superpowers/`.
