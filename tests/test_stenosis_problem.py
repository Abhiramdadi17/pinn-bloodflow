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
