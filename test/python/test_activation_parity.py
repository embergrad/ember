"""Check the actual taped view, not a packed copy made before recording."""

import numpy as np
import pytest

import ember
from ember.nn import functional as F

torch = pytest.importorskip("torch")
from activation_reference import LAYOUTS, PROBES, _gelu64, cases, compare_probes, fixture, reference

ACTIVATIONS = list(cases())
# Probe the Softplus threshold separately, away from the finite differences.
SMOOTH = [(name, opts) for name, opts in ACTIVATIONS if name != "softplus" or not opts]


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


@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_exact_gelu_range_boundaries(device):
    if device == "gpu" and not ember.gpu_count():
        pytest.skip("requires GPU")
    # Mix both sides of the erfc splits within vectors. A rounded 1 + erf
    # would lose the negative tail, so check relative error even near zero.
    tail_split = np.uint32(0x4036DB8C).view(np.float32)
    splits = np.array([0.25, 0.84375, 1.25, tail_split, 5, 11], np.float32)
    # Allow for rounding when GELU rescales the input by 1/sqrt(2).
    centers = (splits / np.float32(2**-0.5)).view(np.int32)
    offsets = np.arange(-2, 3, dtype=np.int32)
    edges = (centers + offsets[:, None]).view(np.float32).ravel()
    data = np.concatenate([edges, -edges, [-0.0, 0.0, -9.0, -16.0, 16.0]]).astype(np.float32)
    # Beyond the last split the negative tail rounds to signed zero in FP32.
    expected = np.array([_gelu64(float(x), "none") for x in data], dtype=np.float32)
    tape = ember.autograd.Tape()
    p = ember.nn.Parameter(data, device=device)
    y = F.gelu(tape.param(p))
    output = y.numpy()
    y.sum().backward()
    np.testing.assert_array_equal(np.signbit(output), np.signbit(expected[:, 0]))
    np.testing.assert_allclose(output, expected[:, 0], rtol=1e-5, atol=0)
    np.testing.assert_allclose(p.grad, expected[:, 1], rtol=1e-5, atol=0)


@pytest.mark.parametrize("name,options", [("tanh", {}), *SMOOTH])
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


@pytest.mark.parametrize("name,options", ACTIVATIONS)
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
@pytest.mark.parametrize("mode", ["cpu", "gpu", "replay"])
@pytest.mark.parametrize("layout", ["dense", "rectangle"])
def test_seeded_activation(name, options, dtype, mode, layout):
    device = "cpu" if mode == "cpu" else "gpu"
    if device == "gpu" and not ember.gpu_count():
        pytest.skip("requires GPU")
    backend = "cpu" if device == "cpu" else "cuda"
    if layout == "dense":
        data = np.append(PROBES, np.float32(-6))
        weights = np.resize(np.array([9, -3, 0.3, -0.7], np.float32), data.shape)
    else:
        data, _, weights, _, _ = fixture(name, layout, backend, **options)
    p = ember.nn.Parameter(data, device=device)
    opt = ember.optim.SGD([p], lr=0.125)
    seed = ember.Tensor(weights, device=device)
    output = ember.Tensor.zeros(weights.shape, device=device)
    tape = ember.autograd.Tape(dtype)

    def step():
        opt.zero_grad()
        y = getattr(F, name)(_view(tape.param(p), layout), **options)
        output.copy_from(y)
        (y * tape.input(seed)).sum().backward()
        tape.reset()

    if mode == "replay":
        graph = ember.capture(step)
        del tape
    bf16 = dtype == "bfloat16"
    for alternate in (False, True, False):
        x = np.roll(data, 3) if alternate else data
        w = np.ones_like(weights) if alternate else weights
        p.assign(x)
        seed.copy_from(w)
        if mode == "replay":
            graph.replay()
        else:
            step()
        actual = output.numpy(), p.grad
        if layout == "dense":
            compare_probes(actual, name, x, w, backend, bf16, **options)
        else:
            expected = reference(name, x, w, backend, "rounded" if bf16 else "fp32",
                                 layout=layout, **options)
            for got, want in zip(actual, expected):
                np.testing.assert_array_equal(got == 0, want == 0)
                np.testing.assert_allclose(got, want, atol=2e-6, rtol=0.008 if bf16 else 1e-5)
