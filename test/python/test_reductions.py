"""Axis reductions, shared broadcast views and gradients on both devices."""

import numpy as np
import pytest

import ember
from ember.autograd import Tape, gradcheck


@pytest.fixture(params=["cpu", "gpu"])
def device(request):
    if request.param == "gpu" and not ember.gpu_count():
        pytest.skip("requires a GPU")
    return request.param


@pytest.mark.parametrize("op", ["sum", "mean", "max", "min", "var", "std"])
@pytest.mark.parametrize("keep", [True, False])
def test_axes_and_gradient(device, op, keep):
    torch = pytest.importorskip("torch")
    data = np.linspace(-1, 2, 24, dtype=np.float32).reshape(2, 3, 4)
    a = ember.Tensor(data, device=device)
    p = ember.nn.Parameter(data, device=device)
    tape = Tape()
    v = tape.param(p)
    ref = torch.tensor(data, requires_grad=True)
    dims = (-1, 0)
    options = dict(dim=dims, keepdim=keep)
    if op in ("var", "std"):
        options["correction"] = 1
    expected = getattr(torch, {"max": "amax", "min": "amin"}.get(op, op))(
        ref.permute(1, 2, 0), **options
    )
    y = getattr(v.permute(1, 2, 0), op)(**options)
    raw = getattr(a.permute(1, 2, 0), op)(**options)
    assert y.shape == raw.shape == tuple(expected.shape)
    for actual in (y, raw):
        np.testing.assert_allclose(actual.numpy(), expected.detach().numpy(), atol=1e-6)
    (y * y).sum().backward()
    (expected * expected).sum().backward()
    np.testing.assert_allclose(p.grad, ref.grad.numpy(), atol=2e-6)


def test_extrema_and_constant_std(device):
    data = np.array([[3, 3, 1], [4, 4, 4]], dtype=np.float32)
    p = ember.nn.Parameter(data, device=device)
    tape = Tape()
    x = tape.param(p)
    indices = x.argmax(-1, keepdim=True)
    assert indices.dtype == "int32"
    np.testing.assert_array_equal(indices.numpy(), [[0], [0]])
    assert x.argmax().numpy().item() == 3
    x.max(1).sum().backward()
    np.testing.assert_allclose(p.grad, [[0.5, 0.5, 0], [1 / 3] * 3])
    tape.reset()
    q = ember.nn.Parameter(data[1:], device=device)
    tape.param(q).std(dim=1, correction=0).sum().backward()
    np.testing.assert_array_equal(q.grad, np.zeros((1, 3)))


def test_broadcast_arithmetic(device):
    a = np.arange(1, 7, dtype=np.float32).reshape(2, 1, 3)
    b = np.array([[1], [2], [3], [4]], dtype=np.float32)
    x = ember.Tensor(a, device=device)
    y = ember.Tensor(b, device=device)
    for actual, expected in [
        (x + y, a + b),
        (y - x, b - a),
        (x * y, a * b),
        (x / y, a / b),
        (x**y, a**b),
    ]:
        np.testing.assert_allclose(actual.numpy(), expected, rtol=2e-6)
    expanded = x.expand(-1, 4, -1)
    assert expanded.stride() == (3, 0, 1)
    np.testing.assert_array_equal(expanded.numpy(), np.broadcast_to(a, (2, 4, 3)))
    np.testing.assert_array_equal(expanded.sum_to_shape(a.shape).numpy(), a * 4)
    with pytest.raises(Exception, match="overlap"):
        expanded.copy_from(np.zeros((2, 4, 3), dtype=np.float32))
    np.testing.assert_array_equal(x.numpy(), a)
    with pytest.raises(Exception):
        x.expand(-1, 2, 1, 3)
    with pytest.raises(Exception):
        x.broadcast_to((2, -1, 3))
    with pytest.raises(Exception):
        x.sum_to_shape((2, 2))
    with pytest.raises(Exception, match="shapes"):
        _ = y + ember.Tensor.zeros((5, 3), device=device)


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_broadcast_both_operands(device, dtype):
    a = np.arange(1, 7, dtype=np.float32).reshape(2, 1, 3)
    b = np.array([[1], [2], [3], [4]], dtype=np.float32)
    p = ember.nn.Parameter(a, device=device)
    q = ember.nn.Parameter(b, device=device)
    tape = Tape(dtype=dtype)
    x, y = tape.param(p), tape.param(q)
    z = x * y + y + x.expand(2, 4, 3) + y.broadcast_to((2, 4, 3))
    z.sum((0, -1), keepdim=True).sum().backward()
    np.testing.assert_array_equal(p.grad, np.full(a.shape, 14))
    np.testing.assert_array_equal(q.grad, np.full(b.shape, 33))


def test_empty_scalar_and_invalid_axes(device):
    scalar = ember.Tensor(np.array(3.0, dtype=np.float32), device=device)
    assert scalar.sum(-1, keepdim=True).shape == ()
    assert scalar.mean().numpy().item() == 3
    data = ember.Tensor.zeros((2, 0, 3), device=device)
    assert (data + scalar).shape == data.shape
    assert data.max(2).shape == (2, 0)
    np.testing.assert_array_equal(data.sum(1).numpy(), np.zeros((2, 3)))
    for op in ("mean", "max", "min", "argmax", "std", "var"):
        with pytest.raises(Exception, match="non-empty"):
            getattr(data, op)(1)
    with pytest.raises(Exception, match="duplicate"):
        data.sum((0, -3))
    with pytest.raises(Exception, match="range"):
        data.mean(3)
    with pytest.raises(Exception, match="correction"):
        scalar.var()
    with pytest.raises(Exception, match="one dimension"):
        data.argmax((0, 1))
    p = ember.nn.Parameter(np.ones((1, 3)), device=device)
    tape = Tape()
    (tape.input(data) * tape.param(p)).sum().backward()
    np.testing.assert_array_equal(p.grad, np.zeros((1, 3)))


def test_scalar_broadcast_gradient(device):
    a = np.array(2.0, dtype=np.float32)
    tape = Tape()
    assert tape.input(a).shape == tape.leaf(a).shape == ()
    p = ember.nn.Parameter(a, device=device)
    x = tape.param(p)
    assert x.shape == ()
    y = tape.input(ember.Tensor(np.ones((2, 3)), device=device))
    (x * y + x).sum().backward()
    assert p.grad.shape == ()
    assert p.grad.item() == 12


def test_invalid_reduction_preserves_tape(device):
    tape = Tape()
    p = ember.nn.Parameter(np.ones((3, 4)), device=device)
    x = tape.param(p)
    for bad in [
        lambda: x.sum((1, -1)),
        lambda: x.std(1, correction=4),
        lambda: x.expand(3, 5),
        lambda: x.mean(-3),
    ]:
        with pytest.raises(Exception):
            bad()
    assert len(tape) == 1
    x.sum(0).sum().backward()
    np.testing.assert_array_equal(p.grad, np.ones((3, 4)))


def test_gradcheck_broadcast_and_moments():
    a = np.array([[0.2], [0.7]], dtype=np.float32)
    b = np.array([0.3, 0.4, 0.9], dtype=np.float32)
    for op in ("var", "std"):

        def loss(x, y):
            return getattr(x * y + y, op)(-1, correction=0).mean()

        assert gradcheck(loss, (a, b))


@pytest.mark.skipif(not ember.gpu_count(), reason="GPU unavailable")
def test_capture_broadcast_reduction():
    x = ember.Tensor.zeros((2, 1, 3), device="gpu")
    y = ember.Tensor.zeros((4, 1), device="gpu")
    out = ember.Tensor.zeros((4,), device="gpu")
    graph = ember.capture(lambda: out.copy_from((x * y).sum((0, -1))))
    for step in (1, 2):
        a = np.arange(6, dtype=np.float32).reshape(2, 1, 3) + step
        b = np.arange(4, dtype=np.float32).reshape(4, 1) - step
        x.copy_from(a)
        y.copy_from(b)
        graph.replay()
        np.testing.assert_array_equal(out.numpy(), (a * b).sum((0, -1)))


def test_high_rank_and_bf16_moments(device):
    a = np.ones((2,) * 9, dtype=np.float32)
    b = np.array([3, 5], dtype=np.float32)
    values = ember.Tensor(a, device=device) + ember.Tensor(b, device=device)
    np.testing.assert_array_equal(values.numpy(), a + b)
    p = ember.nn.Parameter(np.array([[1, 3], [3, 7]], dtype=np.float32), device=device)
    tape = Tape(dtype="bfloat16")
    y = tape.param(p).var(1, correction=0)
    np.testing.assert_array_equal(y.numpy(), [1, 4])
    y.sum().backward()
    np.testing.assert_array_equal(p.grad, [[-1, 1], [-2, 2]])
