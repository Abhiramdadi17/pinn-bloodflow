import torch

from pinn_bloodflow.problems.poiseuille import PoiseuilleProblem


def test_collocation_inside_domain():
    prob = PoiseuilleProblem(re=100.0, length=4.0)
    g = torch.Generator().manual_seed(0)
    xy = prob.sample_collocation(500, generator=g)
    assert xy.shape == (500, 2)
    assert (xy[:, 0] >= 0).all() and (xy[:, 0] <= 4.0).all()
    assert (xy[:, 1] >= -1).all() and (xy[:, 1] <= 1).all()


def test_boundary_batches_structure():
    prob = PoiseuilleProblem()
    g = torch.Generator().manual_seed(0)
    batches = {b.name: b for b in prob.boundary_batches(40, generator=g)}
    assert set(batches) == {"walls", "inlet", "outlet"}
    walls, inlet, outlet = batches["walls"], batches["inlet"], batches["outlet"]
    assert walls.components == (0, 1)
    assert (walls.points[:, 1].abs() == 1.0).all()
    assert (walls.values == 0).all()
    assert inlet.components == (0, 1)
    assert (inlet.points[:, 0] == 0.0).all()
    y = inlet.points[:, 1:2]
    assert torch.allclose(inlet.values[:, 0:1], 1 - y**2, atol=1e-6)
    assert (inlet.values[:, 1:2] == 0).all()
    assert outlet.components == (2,)
    assert (outlet.points[:, 0] == prob.length).all()
    assert (outlet.values == 0).all()


def test_exact_solution_matches_bcs():
    prob = PoiseuilleProblem(re=100.0, length=4.0)
    xy = torch.tensor([[0.0, 0.0], [4.0, 0.5], [2.0, -1.0]])
    uvp = prob.exact(xy)
    assert torch.allclose(uvp[0], torch.tensor([1.0, 0.0, 0.08]), atol=1e-6)
    assert torch.allclose(uvp[1], torch.tensor([0.75, 0.0, 0.0]), atol=1e-6)
    assert torch.allclose(uvp[2], torch.tensor([0.0, 0.0, 0.04]), atol=1e-6)
