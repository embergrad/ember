"""ELU and Softplus boundaries, scalar options and seeded gradients."""

import numpy as np
import pytest

import ember
from ember import nn
from ember.autograd import Tape
from ember.nn import functional as F

X = (np.arange(24, dtype=np.float32).reshape(4, 6) - 8) / 4
SEED = np.array([[2, -3], [9, 0.5], [-1, 4]], np.float32)


def _gradients(name, options, device, dtype):
    pytest.importorskip("torch")
    from activation_reference import reference

    if device == "gpu" and not ember.gpu_count():
        pytest.skip("requires a GPU")
    backend = "cuda" if device == "gpu" else "cpu"
    precision = "rounded" if dtype == "bfloat16" else "fp32"
    for seed in (None, SEED):
        p = nn.Parameter(X, device=device)
        tape = Tape(dtype)
        view = tape.param(p).slice(1, 1, 2, 3).permute(1, 0)
        y = getattr(F, name)(view, **options).retain()
        assert y.device == p.device and y.shape == (3, 2)
        if seed is None:
            y.sum().backward()
            weights = np.ones_like(SEED)
        else:
            (y * tape.input(ember.Tensor(seed, device))).sum().backward()
            weights = seed
        expected, dx = reference(
            name, X, weights, backend, precision, layout="rectangle", **options
        )
        np.testing.assert_array_equal(y.grad, weights)
        for got, want in ((y.numpy(), expected), (p.grad, dx)):
            if dtype == "bfloat16":
                np.testing.assert_array_equal(got, want)
            else:
                np.testing.assert_allclose(got, want, atol=0, rtol=1e-5)
        outside = np.ones_like(X, dtype=bool)
        outside[1:3, 1:4] = False
        np.testing.assert_array_equal(p.grad[outside], 0)


@pytest.mark.parametrize("device", ["cpu", "gpu"])
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_elu_gradients(device, dtype):
    # The middle seed of 9 hits x=0. Rounding alpha first changes its gradient.
    _gradients("elu", {"alpha": 0.2}, device, dtype)


@pytest.mark.parametrize("device", ["cpu", "gpu"])
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_softplus_gradients(device, dtype):
    _gradients("softplus", {"beta": 1.5, "threshold": 2.25}, device, dtype)


def test_elu_and_softplus_tails():
    tape = Tape()
    x = tape.leaf(np.array([-20, -1e-8, -0.0, 0, 1e-8, 1000], np.float32))
    y = F.elu(x, alpha=2).retain()
    y.sum().backward()
    np.testing.assert_allclose(y.numpy(), [-2, -2e-8, 0, 0, 1e-8, 1000], atol=0, rtol=1e-5)
    np.testing.assert_allclose(x.grad, [2 * np.exp(-20), 2, 2, 2, 1, 1], atol=0, rtol=1e-5)

    tape.reset()
    x = tape.leaf(np.array([-20, 0, 100], np.float32))
    y = F.softplus(x, threshold=100).retain()
    y.sum().backward()
    np.testing.assert_allclose(
        y.numpy(), [np.logaddexp(0, -20), np.log(2), 100], atol=0, rtol=1e-5
    )
    np.testing.assert_allclose(x.grad, [1 / (1 + np.exp(20)), 0.5, 1], atol=0, rtol=1e-5)


@pytest.mark.parametrize("op,module", [(F.elu, nn.ELU), (F.softplus, nn.Softplus)])
def test_arrays_and_invalid_calls(op, module):
    torch = pytest.importorskip("torch")
    result = op(X.T)
    expected = getattr(torch.nn.functional, op.__name__)(torch.tensor(X.T))
    assert result.dtype == np.float32
    np.testing.assert_allclose(result, expected.numpy(), atol=0, rtol=1e-5)
    assert op(np.float32(1)).shape == ()
    assert op(X[:0]).shape == (0, 6)
    with pytest.raises(TypeError):
        module(2.0)
    with pytest.raises(TypeError, match="tape.input"):
        op(ember.Tensor(X))

    tape = Tape()
    stale = tape.leaf(X)
    tape.reset()
    base = tape.leaf(X)
    view = base.slice(1, 1, 2, 3)
    count = len(tape)
    with pytest.raises(ValueError, match="reset"):
        op(stale)
    for key in (["alpha"] if op is F.elu else ["beta", "threshold"]):
        invalid = [np.nan, np.inf, -np.inf, 1e60]
        if key == "beta":
            invalid += [0.0, -1.0, 1e-60]
        for bad in invalid:
            with pytest.raises(ValueError, match=key):
                module(**{key: bad})
            for arg in (X, view):
                with pytest.raises(ValueError, match=key):
                    op(arg, **{key: bad})
    assert len(tape) == count
    op(view).sum().backward()
    assert np.count_nonzero(base.grad) == 6
    tape.reset()
    base = tape.leaf(X)
    empty = op(base.slice(1, 1, 0, 3))
    assert empty.shape == (0, 3)
    empty.sum().backward()
    np.testing.assert_array_equal(base.grad, np.zeros_like(X))


def test_sequence_preserves_fractional_options():
    model = nn.Sequential(nn.ELU(alpha=-0.25), nn.Softplus(beta=1.5, threshold=2.25))

    def by_hand(x):
        return F.softplus(F.elu(x, alpha=-0.25), beta=1.5, threshold=2.25)

    np.testing.assert_array_equal(model(X), by_hand(X))
    results = []
    for run in (model, by_hand):
        tape = Tape()
        x = tape.leaf(X)
        y = run(x).retain()
        y.sum().backward()
        results.append((y.numpy(), x.grad))
    np.testing.assert_array_equal(*results)


# The shared activation probes replay dense inputs and the permuted rectangle.
@pytest.mark.parametrize("layout", ["offset", "slice", "permute", "transpose"])
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_replay_other_layouts(layout, dtype):
    if not ember.gpu_count():
        pytest.skip("requires a GPU")
    pytest.importorskip("torch")
    from activation_reference import cases, fixture, reference

    def view(x):
        if layout == "offset":
            return x.slice(1, 0, 1, 6)
        if layout == "slice":
            return x.slice(1, 1, 2, 3)
        if layout == "permute":
            return x.permute(1, 0)
        return x.transpose(0, 1)

    for name, options in cases():
        if name not in ("elu", "softplus"):
            continue
        data, _, weights, _, _ = fixture(name, layout, "cuda", **options)
        p = nn.Parameter(data, device="gpu")
        opt = ember.optim.SGD([p], lr=0.125)
        seed = ember.Tensor(weights, "gpu")
        output = ember.Tensor.zeros(weights.shape, device="gpu")

        def step():
            opt.zero_grad()
            tape = Tape(dtype)
            y = getattr(F, name)(view(tape.param(p)), **options)
            output.copy_from(y)
            (y * tape.input(seed)).sum().backward()

        graph = ember.capture(step)
        batches = [(data, weights), (np.roll(data, 3), -weights)]
        snapshots = []
        for i in (0, 1, 0):
            p.assign(batches[i][0])
            seed.copy_from(batches[i][1])
            graph.replay()
            snapshots.append((i, output.clone(), p.grad_tensor().clone()))
        for i, value, gradient in snapshots:
            precision = "rounded" if dtype == "bfloat16" else "fp32"
            expected = reference(
                name, *batches[i], "cuda", precision, layout=layout, **options
            )
            for got, want in zip((value.numpy(), gradient.numpy()), expected):
                np.testing.assert_array_equal(got == 0, want == 0)
                np.testing.assert_allclose(
                    got, want, atol=0, rtol=0.008 if dtype == "bfloat16" else 1e-5
                )
