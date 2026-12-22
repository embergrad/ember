"""Check the actual taped view, not a packed copy made before recording."""

import numpy as np
import pytest

import ember
from ember.nn import functional as F

torch = pytest.importorskip("torch")
from activation_reference import LAYOUTS, fixture


def _view(x, layout):
    if layout == "dense":
        return x
    if layout == "offset":
        return x.slice(1, 0, 1, 6)
    if layout == "slice":
        return x.slice(1, 1, 2, 3)
    if layout == "permute":
        return x.permute(1, 0)
    if layout == "transpose":
        return x.transpose(0, 1)
    assert layout == "rectangle"
    return x.slice(1, 1, 2, 3).permute(1, 0)


@pytest.mark.parametrize("name,options", [("tanh", {})])
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_activation_view(name, options, layout, device):
    if device == "gpu" and not ember.gpu_count():
        pytest.skip("requires GPU")
    x, direction, weights, expected, gradient = fixture(
        name, layout, "cuda" if device == "gpu" else "cpu", **options
    )

    def evaluate(data, seed=None):
        tape = ember.autograd.Tape()
        p = ember.nn.Parameter(data, device=device)
        y = getattr(F, name)(_view(tape.param(p), layout), **options)
        output = y.numpy()
        assert np.isfinite(output).all()
        if seed is None:
            return np.vdot(output.astype(np.float64), weights)
        (y * tape.input(ember.Tensor(seed, device=device))).sum().backward()
        return output, p.grad

    actual, dx = evaluate(x, weights)
    for got, want in ((actual, expected), (dx, gradient)):
        np.testing.assert_array_equal(got == 0, want == 0)
        np.testing.assert_allclose(got, want, atol=2e-6, rtol=1e-5)
    if device == "gpu":
        return

    step = direction / 128
    for delta in (step, -step):
        np.testing.assert_array_equal((x + delta) - x, delta)
        assert np.all((x + delta) * x > 0) and np.max(x + delta) < 20
    numerical = (evaluate(x + step) - evaluate(x - step)) * 64

    def project(seed):
        _, grad = evaluate(x, seed)
        result = np.vdot(grad.astype(np.float64), direction)
        assert np.isfinite(result) and np.isfinite(numerical)
        return result

    swapped = weights.copy()
    swapped.flat[:2] = -3, 2
    wrong = project(swapped)
    assert abs(wrong - numerical) > 0.001
    restored = project(weights)
    assert abs(restored - numerical) <= 0.001
    if name == "leaky_relu":
        assert restored - wrong == 10
