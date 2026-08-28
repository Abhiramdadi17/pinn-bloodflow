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
