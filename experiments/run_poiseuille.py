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
