"""Mean squared error with every reduction, on arrays and on a tape."""

import numpy as np
import pytest

import ember
from ember.autograd import Tape
from ember.nn import Parameter
from ember.nn.functional import mse_loss

X = np.array([[-1, 2, 0.5], [3, 1, -2]], np.float32)
T = np.array([[2, 2.25, -1], [0, 2, -4]], np.float32)
SQUARES = np.array([[9, 0.0625, 2.25], [9, 1, 4]], np.float32)
WEIGHTS = np.array([[2, -3, -0.5], [7, 1.5, -1]], np.float32)


@pytest.mark.parametrize("reduction", ["none", "sum", "mean"])
@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_mse_matches_torch(device, reduction):
    if device == "gpu" and not ember.gpu_count():
        pytest.skip("requires a GPU")
    torch = pytest.importorskip("torch")
    p, q = Parameter(X, device=device), Parameter(T, device=device)
    weights = WEIGHTS if reduction == "none" else np.array(-1.5, np.float32)
    tape = Tape()
    loss = mse_loss(tape.param(p), tape.param(q), reduction=reduction)
    a, b = (torch.tensor(v, requires_grad=True) for v in (X, T))
    expected = torch.nn.functional.mse_loss(a, b, reduction=reduction)
    assert loss.shape == tuple(expected.shape)
    np.testing.assert_allclose(loss.numpy(), expected.detach().numpy(), rtol=1e-6)
    (loss * tape.input(ember.Tensor(weights, device))).sum().backward()
    (expected * torch.tensor(weights)).sum().backward()
    np.testing.assert_allclose(p.grad, a.grad.numpy(), rtol=1e-6)
    np.testing.assert_allclose(q.grad, b.grad.numpy(), rtol=1e-6)


def test_mse_arrays():
    rows = mse_loss(X, T, reduction="none")
    assert isinstance(rows, np.ndarray) and rows.dtype == np.float32
    np.testing.assert_array_equal(rows, SQUARES)
    for reduction, expected in (("sum", 25.3125), ("mean", 25.3125 / 6)):
        loss = mse_loss(X, T, reduction=reduction)
        assert isinstance(loss, float) and loss == pytest.approx(expected)
    assert mse_loss(X, T) == mse_loss(X, T, reduction="mean")
    scalar = mse_loss(3.0, 1.0, reduction="none")
    assert isinstance(scalar, np.ndarray) and scalar.shape == () and scalar == 4


def test_mse_validation():
    tape = Tape()
    x = tape.leaf(X)
    for reduction in ("batchmean", "avg"):
        with pytest.raises(Exception, match="reduction"):
            mse_loss(X, T, reduction=reduction)
        with pytest.raises(Exception, match="reduction"):
            mse_loss(x, T, reduction=reduction)
    with pytest.raises(TypeError):
        mse_loss(X, T, "sum")
    for reduction in ("none", "sum", "mean"):
        with pytest.raises(ValueError, match="matching"):
            mse_loss(X, T[:1], reduction=reduction)
        with pytest.raises(Exception, match="shape"):
            mse_loss(x, T[:1], reduction=reduction)
