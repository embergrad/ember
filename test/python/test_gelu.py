"""GELU in both forms: values, gradients through views, the module and replay."""

import numpy as np
import pytest

import ember
from ember import nn
from ember.autograd import Tape, gradcheck
from ember.nn import Parameter, functional as F

FORMS = ["none", "tanh"]
# Eighths fit into bfloat16, so only the results are rounded there.
X = (np.arange(24, dtype=np.float32).reshape(4, 6) - 11) / 4
SEED = np.array([[2, -3], [-0.5, 0.25], [7, 1.5]], np.float32)


def window(x):
    """A strided 3 x 2 view of six of the 24 values."""
    return x.slice(1, 1, 2, 3).permute(1, 0)


def torch_reference(torch, x, form, seed=None):
    leaf = torch.tensor(x, requires_grad=True)
    y = torch.nn.functional.gelu(leaf[1:3, 1:4].T, approximate=form)
    y.backward(torch.ones_like(y) if seed is None else torch.tensor(seed))
    return y.detach().numpy(), leaf.grad.numpy()


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
@pytest.mark.parametrize("device", ["cpu", "gpu"])
@pytest.mark.parametrize("form", FORMS)
def test_gelu_gradients(form, device, dtype):
    torch = pytest.importorskip("torch")
    if device == "gpu" and not ember.gpu_count():
        pytest.skip("requires a GPU")
    tol = {"rtol": 1e-5, "atol": 2e-6} if dtype == "float32" else {"rtol": 8e-3}
    outside = np.ones(X.shape, bool)
    outside[1:3, 1:4] = False
    for seed in (None, SEED):
        p = Parameter(X, device=device)
        tape = Tape(dtype)
        y = F.gelu(window(tape.param(p)), approximate=form)
        value = y.numpy()
        if seed is not None:
            y = y * tape.input(ember.Tensor(seed, device))
        y.sum().backward()
        expected, gradient = torch_reference(torch, X, form, seed)
        np.testing.assert_allclose(value, expected, **tol)
        np.testing.assert_allclose(p.grad, gradient, **tol)
        np.testing.assert_array_equal(p.grad[outside], 0)
    if device == "cpu" and dtype == "float32":
        # One row keeps the float32 sum, and so the differences, accurate.
        assert gradcheck(lambda x: F.gelu(x, approximate=form).sum(), (X[1:2],))


def test_gelu_arrays_and_errors():
    torch = pytest.importorskip("torch")
    for form in FORMS:
        y = F.gelu(X.T, approximate=form)  # not C-contiguous
        assert y.dtype == np.float32
        expected = torch.nn.functional.gelu(torch.tensor(X.T), approximate=form)
        np.testing.assert_allclose(y, expected.numpy(), rtol=1e-5, atol=2e-6)
        scalar = F.gelu(np.float32(-1), approximate=form)
        assert isinstance(scalar, np.ndarray) and scalar.shape == ()
        assert F.gelu(X[:0], approximate=form).shape == (0, 6)
    np.testing.assert_array_equal(F.gelu(X), F.gelu(X, approximate="none"))
    assert not np.array_equal(F.gelu(X), F.gelu(X, approximate="tanh"))

    tape = Tape()
    stale = tape.leaf(X)
    tape.reset()
    x = tape.leaf(X)
    with pytest.raises(ValueError, match="reset"):
        F.gelu(stale)
    for bad in ("Tanh", "", None):
        for value in (X, x):
            with pytest.raises(ValueError, match="approximate"):
                F.gelu(value, approximate=bad)
        with pytest.raises(ValueError, match="approximate"):
            nn.GELU(approximate=bad)
    with pytest.raises(TypeError):
        F.gelu(X, "tanh")
    with pytest.raises(TypeError, match="tape.input"):
        F.gelu(ember.Tensor(X))
    with pytest.raises(TypeError, match="gelu is not supported in a formula"):
        ember.compile(lambda v: F.gelu(v))(X)
    # The rejected calls recorded nothing on the tape.
    F.gelu(x).sum().backward()
    assert np.isfinite(x.grad).all() and x.grad.any()


def test_gelu_empty_view_gives_zero_gradient():
    for form in FORMS:
        tape = Tape()
        x = tape.leaf(X)
        y = F.gelu(x.slice(1, 1, 0, 3), approximate=form)
        assert y.shape == (0, 3)
        (y.sum() + x.sum() * 0.0).backward()
        np.testing.assert_array_equal(x.grad, np.zeros_like(X))


class Doubled(nn.GELU):
    def forward(self, x):
        return super().forward(x + x)


@pytest.mark.parametrize("form", FORMS)
def test_gelu_module(form):
    layer = nn.GELU(approximate=form)
    assert repr(layer) == f"GELU(approximate={form!r})"
    assert repr(nn.GELU()) == "GELU(approximate='none')"
    assert layer.parameters() == [] and layer.to("cpu") is layer
    linear = nn.Linear(6, 6)
    model = nn.Sequential(linear, layer, Doubled(approximate=form), nn.ReLU())
    model.eval()
    assert not layer.training and model.train()[1].training

    def by_hand(x):
        h = F.gelu(linear(x), approximate=form)
        return F.relu(F.gelu(h + h, approximate=form))

    np.testing.assert_array_equal(model(X), by_hand(X))
    results = []
    for run in (model, by_hand):
        tape = Tape()
        x = tape.leaf(X)
        y = run(x)
        value = y.numpy()
        y.sum().backward()
        results.append((value, x.grad))
    np.testing.assert_array_equal(results[0], results[1])


@pytest.mark.parametrize("form", FORMS)
def test_gelu_replay_reads_new_inputs_and_seeds(form):
    if not ember.gpu_count():
        pytest.skip("requires a GPU")
    torch = pytest.importorskip("torch")
    batches = [(X, SEED), (X[::-1] * 0.5, -SEED[::-1])]
    batches = [[np.ascontiguousarray(v) for v in batch] for batch in batches]
    sources = [[ember.Tensor(v, "gpu") for v in batch] for batch in batches]
    data, seed = (v.clone() for v in sources[0])
    output = ember.Tensor.zeros(SEED.shape, device="gpu")
    p = Parameter(np.zeros_like(X), device="gpu")
    opt = ember.optim.SGD([p], lr=0.125)

    def step():
        opt.zero_grad()
        tape = Tape()
        y = F.gelu(window(tape.param(p) + tape.input(data)), approximate=form)
        output.copy_from(y)
        (y * tape.input(seed)).sum().backward()

    graph = ember.capture(step)
    snapshots = []
    for i in (0, 1, 0):
        data.copy_from(sources[i][0])
        seed.copy_from(sources[i][1])
        graph.replay()
        snapshots.append((i, output.clone(), p.grad_tensor().clone()))
    for i, value, gradient in snapshots:
        expected = torch_reference(torch, batches[i][0], form, batches[i][1])
        for actual, reference in zip((value, gradient), expected):
            np.testing.assert_allclose(actual.numpy(), reference, rtol=1e-5, atol=2e-6)
        assert np.count_nonzero(gradient.numpy()) <= SEED.size
