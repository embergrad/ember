"""Tuple formulas read every input before publishing updates to the same lanes."""

import numpy as np
import pytest

import ember

DEVICES = ["cpu"] + (["gpu"] if ember.gpu_count() else [])


@pytest.fixture(scope="module", autouse=True)
def cache(tmp_path_factory):
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("EMBER_COMPILE_CACHE", str(tmp_path_factory.mktemp("tuple")))
        yield


@ember.compile
def pair(a, scale, b):
    return a + scale * b, a - b


@ember.compile
def four(a, b, c, d, e, f, g, h, i, j, k, last):
    shared = (a + b) * e + (c - d) * f
    return shared + g + h, a + i, b + j, c + k + last


@ember.compile
def update(p, m, v, g, lr):
    nm = 0.875 * m + 0.125 * g
    nv = 0.75 * v + 0.25 * g * g
    return p - lr * nm / (np.sqrt(nv) + 1e-6), nm, nv


def test_allocate_reuse_and_swap():
    x = np.arange(51, dtype=np.float64).reshape(3, 17).T
    y = x + 5
    a, b = pair(x, 2, y)
    assert a.dtype == b.dtype == np.float32
    assert a.flags.c_contiguous and b.flags.c_contiguous
    assert not np.shares_memory(a, b)
    np.testing.assert_array_equal(a, x + 2 * y)
    np.testing.assert_array_equal(b, x - y)
    outputs = (b, a)
    expected = a - 3 * b, a - b
    result = pair(a, b=b, scale=-3, out=outputs)
    for actual, dst, want in zip(result, outputs, expected, strict=True):
        assert actual is dst
        np.testing.assert_array_equal(actual, want)
    empty = np.empty((0, 3), dtype=np.float32)
    assert [arr.shape for arr in pair(empty, 1, empty)] == [empty.shape] * 2


def test_one_array_multiple_outputs():
    @ember.compile
    def split(x):
        return x, x * x

    x = np.arange(19, dtype=np.float32)
    a, b = split(x)
    assert not np.shares_memory(a, x)
    np.testing.assert_array_equal(a, x)
    np.testing.assert_array_equal(b, x * x)


def test_invalid_numpy_destinations_are_atomic():
    x = np.arange(18, dtype=np.float32)
    a = x[:-1]
    b = a.copy()
    dst = np.full_like(a, -7)
    ro = np.empty_like(a)
    ro.setflags(write=False)
    other = np.empty_like(x)
    for outputs in (
        (dst,),
        [dst, b],
        (dst, b[:-1]),
        (dst, b.astype(np.float64)),
        (dst, np.zeros(34, dtype=np.float32)[::2]),
        (dst, ro),
        (dst, dst),
        (other[1:], other[:-1]),
        (dst, x[1:]),
    ):
        with pytest.raises(ValueError):
            pair(a, 1, b, out=outputs)
        np.testing.assert_array_equal(dst, -7)
        np.testing.assert_array_equal(x, np.arange(18))
    with pytest.raises(ValueError):
        pair(a, 1, b.reshape(17, 1))


def test_invalid_tuple_signatures_and_tape():
    x = np.ones(3, dtype=np.float32)
    for f in (
        lambda a: (a,),
        lambda a: (a, 1),
        lambda a: (a, (a, a)),
        lambda a: (a,) * 5,
    ):
        with pytest.raises(TypeError):
            ember.compile(f)(x)

    @ember.compile
    def too_wide(a, b, c, d, e, f, g, h, i, j, k, last, m):
        return a + b, m

    with pytest.raises(TypeError, match="12"):
        too_wide(x, *range(12))
    tape = ember.autograd.Tape()
    with pytest.raises(TypeError, match="Value"):
        pair(tape.input(x), 1, x)


@pytest.mark.parametrize("device", DEVICES)
def test_four_outputs_max_arity(device):
    arrays = tuple(np.arange(257, dtype=np.float32) + i for i in range(4))
    state = tuple(ember.Tensor(a, device=device) for a in arrays)
    scalars = tuple(range(1, 9))
    expected = four(*arrays, *scalars)
    result = four(*state, *scalars, out=state)
    a, b, c, d = arrays
    for actual, dst, want, ref in zip(
        result,
        state,
        expected,
        ((a + b) + 2 * (c - d) + 7, a + 5, b + 6, c + 15),
        strict=True,
    ):
        assert actual is dst
        np.testing.assert_array_equal(want, ref)
        np.testing.assert_array_equal(actual.numpy(), ref)


@pytest.mark.parametrize("device", DEVICES)
def test_parameter_grad_three_outputs(device):
    x = np.linspace(-1, 1, 3 * 1031, dtype=np.float32).reshape(3, -1)
    g = 0.5 * x
    p = ember.nn.Parameter(x, device=device)
    assert p.grad_tensor() is None
    tape = ember.autograd.Tape()
    tape.backward((tape.param(p) * tape.input(ember.Tensor(g, device=device))).sum())
    tape.reset()
    grad = p.grad_tensor()
    state = (
        p,
        ember.Tensor.zeros(x.shape, device=device),
        ember.Tensor.zeros(x.shape, device=device),
    )
    w = x.astype(np.float64)
    m, v = np.zeros_like(w), np.zeros_like(w)
    for lr in (0.01, 0.1, 0.025):
        result = update(*state, grad, lr, out=state)
        m = 0.875 * m + 0.125 * g
        v = 0.75 * v + 0.25 * g.astype(np.float64) ** 2
        w -= lr * m / (np.sqrt(v) + 1e-6)
        for actual, dst, want in zip(result, state, (w, m, v), strict=True):
            assert actual is dst
            np.testing.assert_allclose(actual.numpy(), want, rtol=2e-5, atol=2e-6)
        np.testing.assert_array_equal(grad.numpy(), g)
    with pytest.raises(Exception, match="overlap"):
        update(*state, state[1].view(x.shape), 0.1, out=state)


@pytest.mark.parametrize("device", DEVICES)
def test_invalid_resident_arguments(device):
    x = np.arange(16, dtype=np.float32).reshape(4, 4)
    a, b = (ember.Tensor(x, device=device) for _ in range(2))
    with pytest.raises(ValueError):
        pair(a, 1, b)
    with pytest.raises(ValueError):
        pair(a, 1, b, out=(b, a))
    with pytest.raises(TypeError):
        pair(a, 1, x, out=(a, b))
    with pytest.raises(ValueError):
        pair(a, 1, a, out=(a, a))
    for bad in (b.permute(1, 0), a.view(x.shape), b.view((16,))):
        with pytest.raises(Exception, match="contiguous|share memory|shape|overlap"):
            pair(a, 1, bad, out=(a, bad))
    integers = ember.Tensor.zeros(x.shape, dtype="int32", device=device)
    with pytest.raises(TypeError):
        pair(a, 1, integers, out=(a, integers))
    np.testing.assert_array_equal(a.numpy(), x)
    np.testing.assert_array_equal(b.numpy(), x)


@pytest.mark.skipif("gpu" not in DEVICES, reason="requires a GPU")
def test_capture_resident_pair():
    a, b = (ember.Tensor.zeros((513,), device="gpu") for _ in range(2))

    def step():
        pair(a, 2, b, out=(a, b))

    step()
    graph = ember.capture(step)
    x, y = np.arange(513, dtype=np.float32), np.ones(513, dtype=np.float32)
    a.copy_from(x)
    b.copy_from(y)
    for _ in range(3):
        graph.replay()
        x, y = x + 2 * y, x - y
    np.testing.assert_array_equal(a.numpy(), x)
    np.testing.assert_array_equal(b.numpy(), y)
