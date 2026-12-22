"""LeakyReLU and SiLU through the public functions and modules."""

import numpy as np
import pytest

import ember
from ember import nn
from ember.autograd import Tape
from ember.nn import functional as F

X = (np.arange(24, dtype=np.float32).reshape(4, 6) - 9) / 4


@pytest.fixture(params=["cpu", "gpu"])
def device(request):
    if request.param == "gpu" and not ember.gpu_count():
        pytest.skip("requires a GPU")
    return request.param


def _seeded(fn, data, seed, device, dtype):
    tape = Tape(dtype)
    p = nn.Parameter(data, device=device)
    y = fn(tape.param(p)).retain()
    (y * tape.input(ember.Tensor(seed, device=device))).sum().backward()
    return y.numpy(), p.grad


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
@pytest.mark.parametrize("slope", [0.01, 0.0, 0.2, -0.25])
def test_leaky_relu_gradients(device, dtype, slope):
    pytest.importorskip("torch")
    from activation_reference import reference

    x = np.array([-7, -1e-8, -0.0, 0.0, 1e-8, 7, -2], np.float32)
    seed = np.array([9, -3, 2, -9, 0.5, 4, -1], np.float32)
    actual = _seeded(nn.LeakyReLU(negative_slope=slope), x, seed, device, dtype)
    expected = reference(
        "leaky_relu",
        x,
        seed,
        "cpu" if device == "cpu" else "cuda",
        "rounded" if dtype == "bfloat16" else "fp32",
        negative_slope=slope,
    )
    for got, want in zip(actual, expected):
        np.testing.assert_array_equal(got, want)
    np.testing.assert_array_equal(np.signbit(actual[0]), np.signbit(expected[0]))
    if dtype == "bfloat16":
        if slope == 0.01:
            assert actual[0][0] == -0.06982421875
        if slope == 0.2:
            assert actual[1][0] == 1.796875


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_silu_gradients(device, dtype):
    # At -94 the BF16 value is subnormal, but its seeded gradient is normal.
    x = np.array([-94, -90, -20, -2, -0.0, 0.0, 5, 17, 1000], np.float32)
    seed = np.array([9, -3, 9, 3, -2, 1, -3, 1, 0.5], np.float32)
    y, dx = _seeded(F.silu, x, seed, device, dtype)
    z = x.astype(np.float64)
    s = 1 / (1 + np.exp(-z))
    value, grad = z * s, (s + z * s * (1 - s)) * seed
    if dtype == "bfloat16":
        torch = pytest.importorskip("torch")
        value, grad = (
            torch.tensor(a).float().bfloat16().float().numpy() for a in (value, grad)
        )
        print("SiLU(-94) BF16 subnormal", device, y[0], "rounded", value[0])
        assert y[0] == 0 or y[0] == value[0]
        np.testing.assert_array_equal(y[1:], value[1:])
        np.testing.assert_array_equal(dx, grad)
    else:
        np.testing.assert_allclose(y, value, atol=0, rtol=1e-5)
        np.testing.assert_allclose(dx, grad, atol=0, rtol=1e-5)
        assert dx[7] > 1
    assert dx[3] < 0 and dx[5] == 0.5
    np.testing.assert_array_equal(np.signbit(y[x == 0]), np.signbit(value[x == 0]))


@pytest.mark.parametrize("fn", [F.leaky_relu, F.silu])
def test_arrays_and_tape_lifetime(fn):
    torch = pytest.importorskip("torch")
    expected = getattr(torch.nn.functional, fn.__name__)(torch.tensor(X.T))
    actual = fn(X.T)
    assert actual.dtype == np.float32
    np.testing.assert_allclose(actual, expected.numpy(), atol=2e-6, rtol=1e-5)
    assert fn(np.float32(-1)).shape == ()
    assert fn(X[:0]).shape == (0, 6)
    with pytest.raises(TypeError, match="tape.input"):
        fn(ember.Tensor(X))
    with pytest.raises(TypeError, match=f"{fn.__name__} is not supported in a formula"):
        ember.compile(lambda x: fn(x))(X)
    with pytest.raises(TypeError):
        fn(X, inplace=True)

    tape = Tape()
    stale = tape.leaf(X)
    tape.reset()
    x = tape.leaf(X)
    with pytest.raises(ValueError, match="reset"):
        fn(stale)
    empty = fn(x.slice(1, 1, 0, 3))
    assert empty.shape == (0, 3)
    (empty.sum() + x.sum() * 0.0).backward()
    np.testing.assert_array_equal(x.grad, np.zeros_like(X))


def test_leaky_relu_slope_validation():
    tape = Tape()
    x = tape.leaf(X)
    v = x.slice(1, 1, 2, 3).permute(1, 0)
    for slope in (np.inf, -np.inf, np.nan, 1e60, -(2.0**128 - 2.0**103)):
        with pytest.raises(ValueError, match="negative_slope"):
            nn.LeakyReLU(negative_slope=slope)
        for data in (X, v):
            with pytest.raises(ValueError, match="negative_slope"):
                F.leaky_relu(data, negative_slope=slope)
    with pytest.raises(TypeError):
        nn.LeakyReLU(0.2)
    with pytest.raises(TypeError):
        F.leaky_relu(X, 0.2)
    F.leaky_relu(v).sum().backward()
    expected = np.zeros_like(X)
    expected[1:3, 1:4] = [[0.01, 0.01, 0.01], [1, 1, 1]]
    np.testing.assert_array_equal(x.grad, expected)


class DoubledLeaky(nn.LeakyReLU):
    def forward(self, x):
        return super().forward(x + x)


class DoubledSiLU(nn.SiLU):
    def forward(self, x):
        return super().forward(x + x)


def test_activation_modules(device):
    model = nn.Sequential(
        nn.LeakyReLU(negative_slope=-0.25),
        nn.SiLU(),
        DoubledLeaky(negative_slope=0.2),
        DoubledSiLU(),
    )
    assert repr(nn.LeakyReLU()) == "LeakyReLU(negative_slope=0.01)"
    assert repr(model[0]) == "LeakyReLU(negative_slope=-0.25)"
    assert repr(model[1]) == "SiLU()"
    assert model.parameters() == [] and model.to(device) is model
    assert all(not layer.training for layer in model.eval())
    assert all(layer.training for layer in model.train())

    def by_hand(x):
        y = F.silu(F.leaky_relu(x, negative_slope=-0.25))
        z = F.leaky_relu(y + y, negative_slope=0.2)
        return F.silu(z + z)

    np.testing.assert_array_equal(model(X), by_hand(X))
    seed = np.where(X > 0, 3, -2).astype(np.float32)
    for dtype in ("float32", "bfloat16"):
        actual = _seeded(model, X, seed, device, dtype)
        expected = _seeded(by_hand, X, seed, device, dtype)
        np.testing.assert_array_equal(actual, expected)
