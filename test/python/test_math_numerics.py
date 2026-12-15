"""Special values, vector tails and boundaries in eager and compiled math."""

import numpy as np
import pytest

import ember


@pytest.fixture(params=["cpu", "gpu"])
def device(request):
    if request.param == "gpu" and not ember.gpu_count():
        pytest.skip("requires a GPU")
    return request.param


@ember.compile
def compiled_exp(x):
    return np.exp(x)


@ember.compile
def compiled_log(x):
    return np.log(x)


@ember.compile
def compiled_nan_mask(x):
    return np.where(x != x, 1.0, 0.0)


def special_values():
    # Repeat special inputs at the end so they also exercise scalar tails.
    return np.array(
        [
            np.nan,
            np.inf,
            -np.inf,
            -0.0,
            0,
            1,
            -1,
            0.5,
            0.99999994,
            1.00000012,
            1e-45,
            1e-37,
            -103,
            -104,
            88.72,
            88.73,
            -np.inf,
            np.inf,
            np.nan,
        ],
        dtype=np.float32,
    )


@pytest.mark.parametrize("op,compiled", [("exp", compiled_exp), ("log", compiled_log)])
def test_special_values(device, op, compiled):
    data = special_values()
    with np.errstate(all="ignore"):
        expected = getattr(np, op)(data.astype(np.float64)).astype(np.float32)
    x = ember.Tensor(data, device)
    tape = ember.autograd.Tape()
    v = tape.input(x)
    for y in (getattr(x, op)(), getattr(v, op)(), compiled(v)):
        actual = y.numpy()
        np.testing.assert_array_equal(np.isnan(actual), np.isnan(expected))
        np.testing.assert_array_max_ulp(actual, expected, maxulp=2)
        np.testing.assert_array_equal(actual[expected == 0], 0)
        np.testing.assert_array_equal(
            actual[np.isinf(expected)], expected[np.isinf(expected)]
        )
        np.testing.assert_array_equal(
            actual[expected == np.float32(1e-45)], np.float32(1e-45)
        )


def test_comparison_masks(device):
    data = special_values()
    mask = np.isnan(data)
    x = ember.Tensor(data, device)
    v = ember.autograd.Tape().input(x)
    for a in (x, v):
        np.testing.assert_array_equal((a != a).numpy(), mask)
        np.testing.assert_array_equal((a == a).numpy(), ~mask)
        np.testing.assert_array_equal((a != 1).numpy(), data != 1)
        np.testing.assert_array_equal((a <= a).numpy(), ~mask)
    np.testing.assert_array_equal(compiled_nan_mask(v).numpy(), mask)


def test_math_gradients(device):
    data = np.linspace(0.125, 3, 19, dtype=np.float32)
    p = ember.nn.Parameter(data, device=device)
    tape = ember.autograd.Tape()
    x = tape.param(p)
    (x.exp() + x.log()).sum().backward()
    ref = data.astype(np.float64)
    np.testing.assert_allclose(p.grad, np.exp(ref) + 1 / ref, rtol=3e-7)


@ember.compile
def negative_exp(x):
    return -np.exp(x)


@pytest.mark.parametrize("formula,sign", [(compiled_exp, 1), (negative_exp, -1)])
def test_bfloat16_subnormals(device, formula, sign):
    data = np.array([-93, -92, -90, 0] * 4 + [-92], np.float32)
    tape = ember.autograd.Tape("bfloat16")
    p = ember.nn.Parameter(data, device=device)
    x = tape.param(p)
    # BF16 subnormals are integer multiples of 2**-133.
    step = 2.0**-133
    expected = np.rint(np.exp(data.astype(np.float64)) / step) * step
    np.testing.assert_array_equal(x.exp().numpy(), expected)
    y = formula(x)
    np.testing.assert_array_equal(y.numpy(), sign * expected)
    y.sum().backward()
    np.testing.assert_array_equal(p.grad, sign * expected)
