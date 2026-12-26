"""Tests for `ember.compile`: Python formulas as one loop or one GPU kernel.

Each formula is compiled by the Mojo compiler on first use, a few seconds
each, and cached in a temporary directory, so the tests also cover a cold
cache. NumPy in float64 is the reference.

Run them against a built wheel with `make test-python`.
"""

import os
import subprocess
import sys

import numpy as np
import pytest

import ember
import ember.nn.functional as F

RNG = np.random.default_rng(11)
TOL = {"rtol": 2e-5, "atol": 2e-6}
DEVICES = ["cpu"] + (["gpu"] if ember.gpu_count() else [])


@pytest.fixture(scope="module", autouse=True)
def cache(tmp_path_factory):
    """A fresh cache directory, so every formula is compiled here."""
    patch = pytest.MonkeyPatch()
    patch.setenv("EMBER_COMPILE_CACHE", str(tmp_path_factory.mktemp("compiled")))
    yield
    patch.undo()


def rand(*shape):
    return RNG.standard_normal(shape).astype(np.float32)


def gelu_formula(x):
    return 0.5 * x * (1 + np.tanh(0.7978845608 * (x + 0.044715 * x**3)))


def gelu_slope(x):
    t = np.tanh(0.7978845608 * (x + 0.044715 * x**3))
    return 0.5 * (1 + t) + 0.5 * x * (1 - t * t) * 0.7978845608 * (1 + 0.134145 * x * x)


gelu = ember.compile(gelu_formula)


def test_normalization_on_worker():
    @ember.compile
    def normalize(x, mean, variance, gamma, beta, eps):
        return (x - mean) / np.sqrt(variance + eps) * gamma + beta

    rng = np.random.default_rng(42)
    for n in (65535, 65536, 131085, 262144, 262145):
        args = [rng.random(n, dtype=np.float32) for _ in range(5)]
        expected = normalize(*args, 1e-5)
        out = args[0]
        ember.run(normalize, *args, 1e-5, out=out)
        np.testing.assert_allclose(out, expected, **TOL)


@ember.compile
def huber(p, t, delta=1.0):
    d = p - t
    a = abs(d)
    return np.where(a < delta, 0.5 * d * d, delta * (a - 0.5 * delta))


@ember.compile(name="blend")
def blend(a, b, c, w):
    return ember.sigmoid(a) * w + np.exp(-b * b) * (1 - w) + ember.tanh(c) / (1 + c * c)


def blend_reference(a, b, c, w):
    return (
        1 / (1 + np.exp(-a)) * w + np.exp(-b * b) * (1 - w) + np.tanh(c) / (1 + c * c)
    )


@ember.compile
def many(x, y):
    """Every supported operation once."""
    p = np.sqrt(np.abs(x) + 1) + np.log(y * y + 1) + np.log1p(np.square(x))
    q = np.maximum(x, y) - np.minimum(x, 0.5) + np.clip(y, -1, 1) + np.sign(x)
    r = np.where((x > y) & ~(y <= -1) | (x == 0), x / (y * y + 2), (y * y + 1) ** 1.5)
    return p + q + r + ember.relu(x) + (-y) ** 2 + 2 ** np.minimum(x, 3) + (x != y)


def many_reference(x, y):
    p = np.sqrt(np.abs(x) + 1) + np.log(y * y + 1) + np.log1p(np.square(x))
    q = np.maximum(x, y) - np.minimum(x, 0.5) + np.clip(y, -1, 1) + np.sign(x)
    r = np.where((x > y) & ~(y <= -1) | (x == 0), x / (y * y + 2), (y * y + 1) ** 1.5)
    return p + q + r + np.maximum(x, 0) + (-y) ** 2 + 2 ** np.minimum(x, 3) + (x != y)


# --------------------------------------------------------------------------- #
# Arrays
# --------------------------------------------------------------------------- #


def test_array_matches_numpy():
    x = rand(37, 129) * 3
    y = gelu(x)
    assert y.dtype == np.float32 and y.shape == x.shape
    np.testing.assert_allclose(y, gelu_formula(x.astype(np.float64)), **TOL)


def test_array_inputs_are_converted():
    x = rand(8, 9)
    want = gelu_formula(x.astype(np.float64))
    np.testing.assert_allclose(gelu(x.astype(np.float64)), want, **TOL)
    np.testing.assert_allclose(gelu(x.tolist()), want, **TOL)
    np.testing.assert_allclose(gelu(x.T).T, want, **TOL)  # not C-contiguous
    assert gelu(np.empty((0, 4), np.float32)).shape == (0, 4)


def test_out_array():
    x = rand(33, 7)
    want = gelu_formula(x.astype(np.float64))
    out = np.empty_like(x)
    assert gelu(x, out=out) is out
    np.testing.assert_allclose(out, want, **TOL)
    y = x.copy()
    gelu(y, out=y)  # in place
    np.testing.assert_allclose(y, want, **TOL)
    for bad in (np.empty((33, 8), np.float32), np.empty((33, 7)), out.T, [0.0]):
        with pytest.raises(ValueError, match="out must be"):
            gelu(x, out=bad)
    tape = ember.autograd.Tape()
    with pytest.raises(TypeError, match="out= with a Value"):
        gelu(tape.input(x), out=out)


def test_scalars_change_without_a_new_module():
    p, t = rand(1000) * 2, rand(1000) * 2
    d = p.astype(np.float64) - t
    for delta in (0.5, 1.0, 2):
        a = np.abs(d)
        want = np.where(a < delta, 0.5 * d * d, delta * (a - 0.5 * delta))
        np.testing.assert_allclose(huber(p, t, delta), want, **TOL)
        np.testing.assert_allclose(huber(p, t, delta=np.float32(delta)), want, **TOL)
    assert len(huber._modules) == 1
    np.testing.assert_allclose(  # the default
        huber(p, t), np.where(np.abs(d) < 1, 0.5 * d * d, np.abs(d) - 0.5), **TOL
    )


def test_all_operations():
    x, y = rand(5000) * 2, rand(5000) * 2
    x[:10] = 0
    y[10:20] = x[10:20]
    want = many_reference(x.astype(np.float64), y.astype(np.float64))
    np.testing.assert_allclose(many(x, y), want, rtol=1e-4, atol=1e-5)


def test_four_inputs():
    a, b, c, w = rand(64, 33), rand(64, 33), rand(64, 33), np.abs(rand(64, 33))
    want = blend_reference(*(v.astype(np.float64) for v in (a, b, c, w)))
    np.testing.assert_allclose(blend(a, b, c, w), want, **TOL)


def test_static_arguments_select_a_formula():
    @ember.compile
    def act(x, kind="tanh"):
        return np.tanh(x) if kind == "tanh" else np.maximum(x, 0)

    x = rand(100)
    np.testing.assert_allclose(act(x), np.tanh(x.astype(np.float64)), **TOL)
    np.testing.assert_allclose(act(x, kind="relu"), np.maximum(x, 0), **TOL)
    assert len(act._modules) == 2


def test_cache_is_reused(tmp_path, monkeypatch):
    import ember._compile as c

    def cube(x):
        return x * x * x + 0.25

    monkeypatch.setenv("EMBER_COMPILE_CACHE", str(tmp_path))
    x = rand(50)
    first = ember.compile(cube)(x)
    built = sorted(f.name for f in tmp_path.iterdir())
    assert [f.rsplit(".", 1)[1] for f in built] == ["mojo", "so"]
    stamp = (tmp_path / built[1]).stat().st_mtime_ns

    calls = []
    real = c._build

    def counting(source):
        calls.append(source)
        return real(source)

    monkeypatch.setattr(c, "_build", counting)
    again = ember.compile(cube)(x)  # a new function object: same module on disk
    assert len(calls) == 1
    assert sorted(f.name for f in tmp_path.iterdir()) == built
    assert (tmp_path / built[1]).stat().st_mtime_ns == stamp
    np.testing.assert_array_equal(first, again)


@pytest.mark.skipif(not ember.gpu_count(), reason="requires a GPU")
def test_cache_separates_processes_without_a_gpu(tmp_path):
    # Mojo leaves out the GPU code when it sees no GPU. The module built by
    # the first process must not serve the second. Mojo's compiler asks NVML,
    # which ignores CUDA_VISIBLE_DEVICES, so an empty file replaces the library.
    (tmp_path / "libnvidia-ml.so.1").touch()
    paths = [str(tmp_path), os.environ.get("LD_LIBRARY_PATH")]
    libraries = ":".join(filter(None, paths))
    script = """
import numpy as np
import ember

@ember.compile
def formula(x):
    return x * x + 0.375

x = np.array([-2, 0.5, 3], np.float32)
device = "gpu" if ember.gpu_count() else "cpu"
y = formula(ember.autograd.Tape().input(ember.Tensor(x, device)))
np.testing.assert_array_equal(y.numpy(), [4.375, 0.625, 9.375])
print(device)
"""
    visible = dict(os.environ, EMBER_COMPILE_CACHE=str(tmp_path))
    hidden = dict(visible, CUDA_VISIBLE_DEVICES="", LD_LIBRARY_PATH=libraries)
    for env, device in ((hidden, "cpu"), (visible, "gpu"), (hidden, "cpu")):
        run = subprocess.run(
            [sys.executable, "-c", script],
            env=env,
            capture_output=True,
            text=True,
            check=False,
            timeout=300,
        )
        assert run.returncode == 0, run.stderr
        assert run.stdout.split() == [device]
    assert len(list(tmp_path.glob("*.so"))) == 2


def test_source_is_mojo():
    text = huber.source(rand(3), rand(3), 1.0)
    assert (
        "def _f[w: Int](x0: SIMD[F32, w], x1: SIMD[F32, w], s0: SIMD[F32, w])" in text
    )
    assert (
        "def _g1[w: Int](x0: SIMD[F32, w], x1: SIMD[F32, w], s0: SIMD[F32, w], grad"
        in text
    )


def test_source_does_not_use_the_name_map():
    # The first use of `map` in a module makes the compiler check each
    # function of that name. The module has the body of `map` in it.
    text = huber.source(rand(3), rand(3), 1.0)
    assert "from ember.ops import" not in text
    assert " map[" not in text and " map_[" not in text
    # Two arrays and one number: three values, of which the third is a scalar.
    assert "_run_inputs[3, 4, _pack3[D, _f, ...]](" in text
    # The loop on arrays writes `dst`, so it has one value more.
    assert "_run_inputs[4, 8, _pack4[F32, _into, ...]](" in text


def test_errors():
    x = rand(4)
    with pytest.raises(ValueError, match="does not broadcast"):
        huber(rand(4), rand(5))

    @ember.compile
    def branch(x):
        return x if x > 0 else -x

    with pytest.raises(TypeError, match="np.where"):
        branch(x)

    @ember.compile
    def reduce(x):
        return x.sum()

    with pytest.raises(AttributeError, match="not supported in a formula"):
        reduce(x)

    @ember.compile
    def unknown(x):
        return np.arctan(x)

    with pytest.raises(TypeError, match="np.arctan is not supported"):
        unknown(x)

    @ember.compile
    def captured(x):
        return x + np.ones(4, np.float32)

    with pytest.raises(TypeError, match="pass it as an argument"):
        captured(x)

    @ember.compile
    def constant(x):
        return 1.0

    with pytest.raises(TypeError, match="must return one formula"):
        constant(x)

    with pytest.raises(TypeError, match="at least one array"):
        huber(1.0, 2.0)

    @ember.compile
    def wide(a, b, c, d, e, f, g, h):
        return a + b + c + d + e + f + g + h

    with pytest.raises(TypeError, match="at most 7"):
        wide(*([x] * 8))

    with pytest.raises(TypeError, match=r"\*args"):
        ember.compile(lambda *xs: xs[0])

    with pytest.raises(TypeError, match="tape.input"):
        gelu(ember.Tensor(x))


# --------------------------------------------------------------------------- #
# On a tape
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("device", DEVICES)
def test_tape_forward_and_gradient(device):
    x = rand(16, 24)
    layer = ember.nn.Linear(24, 12, device=device)
    tape = ember.autograd.Tape()
    h = layer(tape.input(ember.Tensor(x, device=device))).retain()
    y = gelu(h).retain()
    tape.backward(y.sum())
    hn = h.numpy().astype(np.float64)
    np.testing.assert_allclose(y.numpy(), gelu_formula(hn), **TOL)
    want = gelu_slope(hn).T @ x.astype(np.float64)
    np.testing.assert_allclose(layer.weight.grad, want, rtol=1e-4, atol=1e-4)
    assert "gelu_formula" in tape.summary()


@pytest.mark.parametrize("device", DEVICES)
def test_tape_gradient_by_differences(device):
    """The derivative that compile works out, against central differences in
    float64, for each input of a formula of four."""
    shape = (6, 7)
    arrays = [rand(*shape) for _ in range(3)] + [np.abs(rand(*shape)) + 0.1]
    params = [ember.nn.Parameter(a, device=device) for a in arrays]
    tape = ember.autograd.Tape()
    out = blend(*[tape.param(p) for p in params])
    assert "blend" in tape.summary()
    tape.backward(out.sum())
    eps = 1e-6
    wide = [a.astype(np.float64) for a in arrays]
    for i, p in enumerate(params):
        up = [a.copy() for a in wide]
        down = [a.copy() for a in wide]
        up[i] += eps
        down[i] -= eps
        want = (blend_reference(*up) - blend_reference(*down)) / (2 * eps)
        np.testing.assert_allclose(p.grad, want, rtol=1e-3, atol=1e-4)


@pytest.mark.parametrize("device", DEVICES)
def test_tape_all_operations_gradient(device):
    # Away from the kinks of abs, max, min, clip and sign.
    x = (np.abs(rand(40)) + 0.6) * np.where(RNG.random(40) < 0.5, -1, 1)
    y = (np.abs(rand(40)) + 1.2) * np.where(RNG.random(40) < 0.5, -1, 1)
    x, y = x.astype(np.float32), y.astype(np.float32)
    px, py = ember.nn.Parameter(x, device=device), ember.nn.Parameter(y, device=device)
    tape = ember.autograd.Tape()
    tape.backward(many(tape.param(px), tape.param(py)).sum())
    eps = 1e-6
    x64, y64 = x.astype(np.float64), y.astype(np.float64)
    dx = (many_reference(x64 + eps, y64) - many_reference(x64 - eps, y64)) / (2 * eps)
    dy = (many_reference(x64, y64 + eps) - many_reference(x64, y64 - eps)) / (2 * eps)
    np.testing.assert_allclose(px.grad, dx, rtol=2e-3, atol=2e-4)
    np.testing.assert_allclose(py.grad, dy, rtol=2e-3, atol=2e-4)


def test_tape_mixes_values_arrays_and_scalars():
    p = ember.nn.Parameter(rand(5, 5))
    target = rand(5, 5)
    tape = ember.autograd.Tape()
    loss = huber(tape.param(p), target, 0.7).mean()
    tape.backward(loss)
    d = p.numpy().astype(np.float64) - target
    want = np.where(np.abs(d) < 0.7, d, 0.7 * np.sign(d)) / d.size
    np.testing.assert_allclose(p.grad, want, rtol=1e-4, atol=1e-6)
    # A Parameter beside a Value joins the tape.
    tape.reset()
    q = ember.nn.Parameter(p.numpy())
    tape.backward(huber(q, tape.input(target), 0.7).mean())
    np.testing.assert_allclose(q.grad, want, rtol=1e-4, atol=1e-6)
    with pytest.raises(TypeError, match="tape.param"):
        huber(q, target)


@pytest.mark.parametrize("device", DEVICES)
def test_compiled_parameter_accumulation(device):
    @ember.compile
    def product(a, b):
        return a * b

    x = rand(1003)
    weights = rand(1003)
    p = ember.nn.Parameter(x, device=device)
    opt = ember.optim.SGD([p], lr=0.1)
    tape = ember.autograd.Tape()
    for step in range(3):
        if step == 2:
            opt.zero_grad()
        v = tape.param(p)
        # A repeated input must see the contribution from its first use.
        y = product(v, v)
        if step == 1:
            y = y * tape.input(ember.Tensor(weights, device=device))
        tape.backward(y.sum())
        expected = 2 * x * (1 + weights) if step == 1 else 2 * x
        np.testing.assert_allclose(p.grad, expected, **TOL)
        tape.reset()


@pytest.mark.parametrize("device", DEVICES)
def test_compiled_bfloat16_rounds_before_accumulation(device):
    @ember.compile
    def difference(a, b):
        return 1.003 * b - a

    p = ember.nn.Parameter(rand(37), device=device)
    tape = ember.autograd.Tape(dtype="bfloat16")
    v = tape.param(p)
    tape.backward(difference(v, v).sum())
    # The second contribution rounds to 1 in bfloat16 before it meets -1.
    np.testing.assert_array_equal(p.grad, 0)


@pytest.mark.parametrize("device", DEVICES)
def test_compiled_gradient_at_argument_limit(device):
    # Seven arguments plus the upstream gradient fill all eight slots.
    # A prior gradient must still be added, in a separate pass.
    @ember.compile
    def scale(x, a, b, c, d, e, f):
        return x * (a + b + c + d + e + f)

    p = ember.nn.Parameter(rand(37), device=device)
    tape = ember.autograd.Tape()
    for factor in (1, 2):
        y = scale(tape.param(p), 1.0, 2.0, 3.0, 4.0, 5.0, 6.0)
        tape.backward(y.sum())
        np.testing.assert_array_equal(p.grad, 21 * factor)
        tape.reset()


def test_relu_slope_at_zero_is_zero():
    @ember.compile
    def my_relu(x):
        return np.maximum(x, 0)

    p = ember.nn.Parameter(np.array([-1.0, 0.0, 2.0], np.float32))
    tape = ember.autograd.Tape()
    tape.backward(my_relu(tape.param(p)).sum())
    np.testing.assert_array_equal(p.grad, [0.0, 0.0, 1.0])


@pytest.mark.parametrize("device", DEVICES)
def test_tape_bfloat16(device):
    x = rand(16, 24)
    layer = ember.nn.Linear(24, 12, device=device)
    tape = ember.autograd.Tape(dtype="bfloat16")
    h = layer(tape.input(ember.Tensor(x, device=device))).retain()
    y = gelu(h).retain()
    tape.backward(y.sum())
    hn = h.numpy().astype(np.float64)
    np.testing.assert_allclose(y.numpy(), gelu_formula(hn), rtol=1e-2, atol=1e-2)
    want = gelu_slope(hn).T @ x.astype(np.float64)
    np.testing.assert_allclose(layer.weight.grad, want, rtol=5e-2, atol=5e-2)


def test_training_with_a_compiled_activation():
    """A small regression learns with a compiled activation between layers."""
    ember.seed(3)
    x = rand(64, 8)
    target = np.tanh(x @ rand(8, 1))
    a, b = ember.nn.Linear(8, 16), ember.nn.Linear(16, 1)
    opt = ember.optim.Adam([*a.parameters(), *b.parameters()], lr=0.02)
    tape = ember.autograd.Tape()
    losses = []
    for _ in range(60):
        loss = F.mse_loss(b(gelu(a(tape.input(x)))), tape.input(target))
        tape.backward(loss)
        losses.append(loss.item())
        opt.step()
        opt.zero_grad()
        tape.reset()
    assert losses[-1] < 0.2 * losses[0]


@pytest.mark.skipif(ember.gpu_count() == 0, reason="no GPU")
def test_captured_step_replays_a_compiled_formula():
    """A compiled formula launches through the GPU context that Ember's own
    kernels use, so a captured step records it."""

    def model():
        ember.seed(5)
        return ember.nn.Linear(20, 16, device="gpu"), ember.nn.Linear(16, 1, device="gpu")

    batches = [(rand(8, 20), rand(8, 1)) for _ in range(4)]

    a, b = model()
    opt = ember.optim.SGD([*a.parameters(), *b.parameters()], lr=0.05)
    tape = ember.autograd.Tape()
    eager = []
    for xb, yb in batches:
        opt.zero_grad()
        loss = F.mse_loss(
            b(gelu(a(tape.input(ember.Tensor(xb, device="gpu"))))),
            tape.input(ember.Tensor(yb, device="gpu")),
        )
        tape.backward(loss)
        opt.step()
        eager.append(loss.item())
        tape.reset()

    a, b = model()
    opt = ember.optim.SGD([*a.parameters(), *b.parameters()], lr=0.05)
    x = ember.Tensor.zeros((8, 20), device="gpu")
    y = ember.Tensor.zeros((8, 1), device="gpu")
    out = ember.Tensor.zeros((), device="gpu")

    def step():
        opt.zero_grad()
        loss = F.mse_loss(b(gelu(a(tape.input(x)))), tape.input(y))
        tape.backward(loss)
        opt.step()
        out.copy_from(loss)
        tape.reset()

    graph = ember.capture(step)
    replayed = []
    for xb, yb in batches:
        x.copy_from(xb)
        y.copy_from(yb)
        graph.replay()
        replayed.append(out.item())
    assert len(set(eager)) == 4
    np.testing.assert_allclose(replayed, eager, rtol=1e-6, atol=1e-7)
