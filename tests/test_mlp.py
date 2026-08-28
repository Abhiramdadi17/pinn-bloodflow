import torch

from pinn_bloodflow.models.mlp import MLP, FourierFeatures


def test_mlp_shapes():
    model = MLP(in_dim=2, out_dim=3, width=32, depth=3)
    x = torch.rand(17, 2)
    y = model(x)
    assert y.shape == (17, 3)


def test_mlp_is_differentiable():
    model = MLP()
    x = torch.rand(5, 2, requires_grad=True)
    y = model(x)
    g = torch.autograd.grad(y.sum(), x)[0]
    assert g.shape == (5, 2)
    assert torch.isfinite(g).all()


def test_fourier_features_shape_and_determinism():
    torch.manual_seed(0)
    ff = FourierFeatures(2, 16, scale=1.0)
    x = torch.rand(4, 2)
    out = ff(x)
    assert ff.out_dim == 32
    assert out.shape == (4, 32)
    # buffer registered -> moves with state_dict
    assert "B" in dict(ff.named_buffers())


def test_mlp_with_fourier_features():
    model = MLP(in_dim=2, out_dim=3, width=32, depth=3, fourier_features=16)
    x = torch.rand(7, 2)
    assert model(x).shape == (7, 3)
