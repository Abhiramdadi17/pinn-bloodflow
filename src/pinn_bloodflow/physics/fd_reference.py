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

    umax = 1.5
    dt = 0.4 * min(dx / umax, 0.25 * re * min(dx, dy) ** 2)
    eta = 1e-8
    pen = 1.0 / (1.0 + dt / eta)

    lu = _build_poisson(nx, ny, dx, dy)

    def ghost_u(u):
        """Rows padded with wall ghosts: no-slip at y=+/-1 via reflection."""
        return np.vstack([-u[0:1, :], u, -u[-1:, :]])

    steps = 0
    converged = False
    for steps in range(1, max_steps + 1):
        un, vn = u.copy(), v.copy()

        # --- u predictor ---
        ug = ghost_u(un)  # [ny+2, nx+1]
        # v averaged to u locations (interior u-faces)
        v_at_u = np.zeros((ny, nx + 1))
        v_at_u[:, 1:-1] = 0.25 * (
            vn[:-1, :-1] + vn[:-1, 1:] + vn[1:, :-1] + vn[1:, 1:]
        )
        du_dx_up = np.zeros((ny, nx + 1))
        du_dx_bw = (un[:, 1:-1] - un[:, :-2]) / dx
        du_dx_fw = (un[:, 2:] - un[:, 1:-1]) / dx
        du_dx_up[:, 1:-1] = np.where(un[:, 1:-1] > 0, du_dx_bw, du_dx_fw)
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

        # --- v predictor ---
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
