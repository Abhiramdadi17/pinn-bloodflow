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
