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
