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
