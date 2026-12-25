"""Tests for the training API: tape, layers, losses and optimizers.

The NumPy tests run everywhere. The tests marked `torch` compare whole
models with PyTorch and are skipped where it is not installed.

Run them against a built wheel with `make test-python`.
"""

import os
import signal
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

import ember
import ember.nn.functional as F
import branch_reference as branch
from branch_training import batches, build
from ember.optim.lr_scheduler import StepLR

RNG = np.random.default_rng(7)
TOL = {"rtol": 1e-4, "atol": 1e-5}
GPU = pytest.param("gpu", marks=pytest.mark.skipif(not ember.gpu_count(), reason="GPU"))


def rand(*shape):
    return RNG.standard_normal(shape).astype(np.float32)


def test_invalid_binary_shapes_leave_tape_usable():
    tape = ember.autograd.Tape()
    x = tape.leaf(np.ones((2, 3), dtype=np.float32))
    wrong = tape.leaf(np.ones((3, 2), dtype=np.float32))
    with pytest.raises(Exception, match="shapes"):
        _ = x + wrong
    with pytest.raises(Exception, match="shapes"):
        _ = x * wrong
    bias = tape.leaf(np.ones(3, dtype=np.float32))
    (x + bias).sum().backward()
    np.testing.assert_array_equal(bias.grad, np.full(3, 2))


def test_invalid_shapes_and_losses():
    with pytest.raises(Exception, match="extent"):
        ember.Tensor.zeros((-1, 3))
    with pytest.raises(Exception, match="extent"):
        ember.Tensor.zeros((2**61, 8))
    with pytest.raises(ValueError, match="matching"):
        F.mse_loss(rand(2, 3), rand(3))
    with pytest.raises(ValueError, match="integer"):
        F.cross_entropy(rand(2, 3), np.array([0.1, 1.0]))
    with pytest.raises(Exception, match="range"):
        F.cross_entropy(rand(2, 3), [0, 3])
    tape = ember.autograd.Tape()
    empty = tape.input(rand(0, 2))
    with pytest.raises(Exception, match="non-empty"):
        empty.mean()
    with pytest.raises(Exception, match="non-empty"):
        F.mse_loss(empty, empty)
    assert empty.sum().item() == 0


def test_invalid_layer_arguments():
    with pytest.raises(Exception, match="dimensions"):
        ember.nn.Linear(-1, 4)
    with pytest.raises(Exception, match="dimensions"):
        ember.nn.Conv2d(1, 4, 0)
    with pytest.raises(ValueError, match="stride"):
        ember.nn.Conv2d(1, 4, 3, stride=0)
    with pytest.raises(ValueError, match="stride"):
        ember.nn.MaxPool2d(2, stride=-1)
    with pytest.raises(ValueError, match="bias"):
        F.linear(rand(2, 3), rand(4, 3), rand(2, 2))
    tape = ember.autograd.Tape()
    other = ember.autograd.Tape()
    with pytest.raises(ValueError, match="different tapes"):
        F.linear(tape.input(rand(2, 3)), tape.input(rand(4, 3)), other.input(rand(4)))


def test_invalid_optimizer_arguments_leave_parameter_unchanged():
    data = rand(2, 3)
    p = ember.nn.Parameter(data)
    for lr in (-1, float("nan"), float("inf")):
        for optimizer in (ember.optim.SGD, ember.optim.Adam):
            with pytest.raises(Exception, match="learning rate"):
                optimizer([p], lr=lr)
    for betas in ((1.0, 0.9), (0.9, -0.5)):
        with pytest.raises(Exception, match="betas"):
            ember.optim.Adam([p], betas=betas)
    with pytest.raises(Exception, match="epsilon"):
        ember.optim.Adam([p], eps=0)
    np.testing.assert_array_equal(p.numpy(), data)


def softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


@pytest.mark.parametrize("square", [False, True])
def test_cross_entropy_backward_seed(square):
    logits = rand(5, 3)
    labels = np.array([0, 1, 2, 1, 2])
    tape = ember.autograd.Tape()
    x = tape.leaf(logits)
    loss = F.cross_entropy(x, labels)
    factor = 2 * loss.item() if square else 1
    (loss * loss if square else loss).backward()
    expected = softmax(logits)
    expected[np.arange(len(labels)), labels] -= 1
    np.testing.assert_allclose(x.grad, expected * (factor / len(labels)), **TOL)


def conv_reference(x, w, b, stride, padding):
    """A direct NumPy convolution, NCHW."""
    n, _, h, wd = x.shape
    oc, _, k, _ = w.shape
    xp = np.pad(x, ((0, 0), (0, 0), (padding, padding), (padding, padding)))
    oh = (h + 2 * padding - k) // stride + 1
    ow = (wd + 2 * padding - k) // stride + 1
    out = np.zeros((n, oc, oh, ow), np.float64)
    for i in range(oh):
        for j in range(ow):
            patch = xp[:, :, i * stride : i * stride + k, j * stride : j * stride + k]
            out[:, :, i, j] = np.einsum("nckl,ockl->no", patch, w)
    if b is not None:
        out += b.reshape(1, -1, 1, 1)
    return out.astype(np.float32)


def pool_reference(x, k, s):
    n, c, h, w = x.shape
    oh, ow = (h - k) // s + 1, (w - k) // s + 1
    out = np.empty((n, c, oh, ow), np.float32)
    for i in range(oh):
        for j in range(ow):
            out[:, :, i, j] = x[:, :, i * s : i * s + k, j * s : j * s + k].max(
                axis=(2, 3)
            )
    return out


# --------------------------------------------------------------------------- #
# Functions on arrays
# --------------------------------------------------------------------------- #


def test_activations_on_arrays():
    x = rand(3, 50)
    np.testing.assert_allclose(ember.relu(x), np.maximum(x, 0))
    np.testing.assert_allclose(ember.sigmoid(x), 1 / (1 + np.exp(-x)), **TOL)
    np.testing.assert_allclose(ember.tanh(x), np.tanh(x), **TOL)


@pytest.mark.parametrize(
    "shape, k, stride, padding, bias",
    [
        ((2, 3, 9, 9), 3, 1, 1, True),
        ((2, 3, 9, 9), 3, 1, 0, False),
        ((1, 2, 11, 7), 5, 2, 2, True),
        ((3, 4, 6, 6), 1, 1, 0, True),
    ],
)
def test_conv2d_on_arrays(shape, k, stride, padding, bias):
    x = rand(*shape)
    w = rand(5, shape[1], k, k)
    b = rand(5) if bias else None
    np.testing.assert_allclose(
        F.conv2d(x, w, b, stride=stride, padding=padding),
        conv_reference(x, w, b, stride, padding),
        **TOL,
    )


def test_max_pool2d_on_arrays():
    x = rand(2, 3, 8, 8)
    np.testing.assert_allclose(F.max_pool2d(x, 2), pool_reference(x, 2, 2))
    np.testing.assert_allclose(F.max_pool2d(x, 3, 1), pool_reference(x, 3, 1))


def test_losses_on_arrays():
    z = rand(16, 10)
    y = RNG.integers(0, 10, 16)
    expected = -np.mean(np.log(softmax(z.astype(np.float64))[np.arange(16), y]))
    assert F.cross_entropy(z, y) == pytest.approx(expected, rel=1e-5)
    t = rand(16, 10)
    assert F.mse_loss(z, t) == pytest.approx(np.mean((z - t) ** 2), rel=1e-5)


# --------------------------------------------------------------------------- #
# Gradients on a tape
# --------------------------------------------------------------------------- #


def test_linear_cross_entropy_gradients():
    x, w, b = rand(8, 5), rand(3, 5), rand(1, 3)
    y = RNG.integers(0, 3, 8)
    tape = ember.autograd.Tape()
    xv, wv, bv = tape.leaf(x), tape.leaf(w), tape.leaf(b)
    loss = F.cross_entropy(F.linear(xv, wv, bv), y)
    tape.backward(loss)

    z = x @ w.T + b
    dz = softmax(z)
    dz[np.arange(8), y] -= 1
    dz /= 8
    assert loss.item() == pytest.approx(
        -np.mean(np.log(softmax(z)[np.arange(8), y])), rel=1e-5
    )
    np.testing.assert_allclose(wv.grad, dz.T @ x, **TOL)
    np.testing.assert_allclose(bv.grad, dz.sum(axis=0, keepdims=True), **TOL)
    np.testing.assert_allclose(xv.grad, dz @ w, **TOL)


@pytest.mark.parametrize(
    "op, derivative",
    [
        ("relu", lambda x: (x > 0).astype(np.float32)),
        ("sigmoid", lambda x: (s := 1 / (1 + np.exp(-x))) * (1 - s)),
        ("tanh", lambda x: 1 - np.tanh(x) ** 2),
    ],
)
def test_activation_gradients(op, derivative):
    x = rand(4, 33)
    tape = ember.autograd.Tape()
    xv = tape.leaf(x)
    getattr(ember, op)(xv).sum().backward()
    np.testing.assert_allclose(xv.grad, derivative(x), **TOL)


def test_add_mul_mean_mse_reshape():
    a, b, t = rand(4, 6), rand(4, 6), rand(3, 8)
    tape = ember.autograd.Tape()
    av, bv = tape.leaf(a), tape.leaf(b)
    loss = F.mse_loss((av * bv + av).reshape(3, -1), t)
    tape.backward(loss)
    d = 2 * ((a * b + a).reshape(3, 8) - t) / t.size
    d = d.reshape(4, 6)
    np.testing.assert_allclose(av.grad, d * (b + 1), **TOL)
    np.testing.assert_allclose(bv.grad, d * a, **TOL)

    tape.reset()
    av = tape.leaf(a)
    av.mean().backward()
    np.testing.assert_allclose(av.grad, np.full_like(a, 1 / a.size))


def test_conv_gradients_by_finite_differences():
    # tanh keeps the loss smooth, so central differences are accurate.
    x = rand(2, 2, 6, 6)
    w = rand(3, 2, 3, 3) * 0.3
    r = rand(2, 3, 3, 3)

    def run(x_array, w_array):
        tape = ember.autograd.Tape()
        xv, wv = tape.leaf(x_array), tape.leaf(w_array)
        loss = (
            ember.tanh(F.conv2d(xv, wv, stride=2, padding=1)) * tape.input(r)
        ).sum()
        tape.backward(loss)
        return loss.item(), xv.grad, wv.grad

    _, dx, dw = run(x, w)
    eps = 1e-2
    for array, grad, slot in [(x, dx, 0), (w, dw, 1)]:
        for idx in [(0, 0, 1, 1), (1, 1, 2, 0), (2, 1, 0, 2)][: 2 + slot]:
            if any(i >= s for i, s in zip(idx, array.shape)):
                continue
            plus, minus = array.copy(), array.copy()
            plus[idx] += eps
            minus[idx] -= eps
            args_p = (plus, w) if slot == 0 else (x, plus)
            args_m = (minus, w) if slot == 0 else (x, minus)
            numeric = (run(*args_p)[0] - run(*args_m)[0]) / (2 * eps)
            assert grad[idx] == pytest.approx(numeric, rel=2e-2, abs=5e-3)


def test_max_pool2d_gradient():
    x = rand(2, 3, 6, 6)
    tape = ember.autograd.Tape()
    xv = tape.leaf(x)
    up = rand(2, 3, 3, 3)
    (F.max_pool2d(xv, 2) * tape.input(up)).sum().backward()
    expected = np.zeros_like(x)
    for i in range(3):
        for j in range(3):
            window = x[:, :, 2 * i : 2 * i + 2, 2 * j : 2 * j + 2].reshape(2, 3, 4)
            arg = window.argmax(axis=2)
            for n in range(2):
                for c in range(3):
                    a, b = divmod(int(arg[n, c]), 2)
                    expected[n, c, 2 * i + a, 2 * j + b] = up[n, c, i, j]
    np.testing.assert_allclose(xv.grad, expected, **TOL)


# --------------------------------------------------------------------------- #
# Tape behaviour
# --------------------------------------------------------------------------- #


def test_freed_and_retained_values():
    tape = ember.autograd.Tape()
    x = tape.input(rand(4, 5))
    fc = ember.nn.Linear(5, 3)
    h = fc(x)
    kept = ember.tanh(fc(x)).retain()
    loss = (h + kept).sum()
    tape.backward(loss)
    assert kept.numpy().shape == (4, 3)
    assert kept.grad is not None
    with pytest.raises(Exception, match="freed"):
        h.numpy()
    assert loss.item() == pytest.approx(float(loss.numpy()))
    assert tape.memory()["peak"] > 0
    assert "linear" in tape.summary()


@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_freed_scalar_raises_and_empty_values_read(device):
    if device == "gpu" and not ember.gpu_count():
        pytest.skip("requires a GPU")
    p = ember.nn.Parameter([3.0, 1.0], device=device)
    target = ember.Tensor([1.0, 2.0], device)
    out = ember.zeros((), device=device)
    for retain in (False, True):
        tape = ember.autograd.Tape()
        empty = [
            tape.input(ember.zeros(shape, device=device)) for shape in ((0,), (0, 3))
        ]
        empty.append(empty[1].permute(1, 0))  # an output that backward may free
        loss = F.mse_loss(tape.param(p), target)
        if retain:
            loss.retain()
        (loss * 2).backward()
        assert loss.shape == () and loss.device.startswith(device)
        if retain:
            assert loss.numpy().shape == () and loss.numpy() == loss.item() == 2.5
            out.copy_from(loss)
            assert out.item() == 2.5
        else:
            for read in (loss.numpy, loss.item, lambda: out.copy_from(loss)):
                with pytest.raises(Exception, match=r"freed.*call retain\(\)"):
                    read()
        assert [v.numpy().shape for v in empty] == [(0,), (0, 3), (3, 0)]


def forced_tape(dtype="float32"):
    """A tape that sends every CPU step to a thread of the Mojo runtime.
    Without this, only a step with two or more large values goes there."""
    tape = ember.autograd.Tape(dtype)
    tape._tape.runtime_thread_min(0)
    return tape


def test_runtime_thread_keeps_the_input_array():
    """The layers and the backward pass of a large step run on a thread of
    the Mojo runtime, which does not hold the GIL. They must not release the
    array of an input, also when the backward pass frees a view of it."""
    model = ember.nn.Sequential(ember.nn.Flatten(), ember.nn.Linear(12, 3))
    x = rand(2, 3, 4)
    before = sys.getrefcount(x)
    tape = forced_tape()
    xv = tape.input(x)
    held = sys.getrefcount(x)
    assert held > before
    loss = model(xv).sum()
    assert sys.getrefcount(x) == held
    tape.backward(loss)
    assert sys.getrefcount(x) == held
    tape.reset()
    del xv, loss
    assert sys.getrefcount(x) == before


def test_runtime_thread_errors_reach_python():
    tape = forced_tape()
    x = tape.input(rand(4, 5))
    with pytest.raises(Exception, match="matmul_nt"):
        ember.nn.Sequential(ember.nn.Linear(5, 3), ember.nn.ReLU(), ember.nn.Linear(7, 2))(x)
    loss = ember.nn.Sequential(ember.nn.Linear(5, 3))(x).sum()
    tape.backward(loss)
    with pytest.raises(Exception, match="already ran"):
        tape.backward(loss)


def test_runtime_thread_from_a_second_python_thread():
    x = rand(3, 4)
    result = {}

    def work():
        tape = forced_tape()
        xv = tape.leaf(x)
        (ember.nn.Sequential(ember.nn.Tanh())(xv) * xv).sum().backward()
        result["grad"] = xv.grad

    thread = threading.Thread(target=work)
    thread.start()
    thread.join()
    t = np.tanh(x)
    np.testing.assert_allclose(result["grad"], t + x * (1 - t * t), **TOL)


class OwnForward(ember.nn.Module):
    """A model that calls its layers one by one: no `Sequential` path."""

    def __init__(self):
        self.conv = ember.nn.Conv2d(1, 4, 3, padding=1)
        self.pool = ember.nn.MaxPool2d(2)
        self.flat = ember.nn.Flatten()
        self.first = ember.nn.Linear(4 * 4 * 4, 16)
        self.last = ember.nn.Linear(16, 5)

    def forward(self, x):
        x = self.flat(self.pool(self.conv(x).relu_()))
        return self.last(self.first(x).tanh())


def _train_own_forward(optimizer, steps):
    ember.seed(11)
    rng = np.random.default_rng(11)
    model = OwnForward()
    opt = (
        ember.optim.SGD(model.parameters(), lr=0.05)
        if optimizer == "sgd"
        else ember.optim.Adam(model.parameters(), lr=1e-2)
    )
    tape = ember.autograd.Tape()
    x = rng.standard_normal((6, 1, 8, 8)).astype(np.float32)
    y = rng.integers(0, 5, 6)
    losses = []
    for _ in range(steps):
        opt.zero_grad()
        loss = F.cross_entropy(model(tape.input(x)), y)
        tape.backward(loss)
        opt.step()
        losses.append(loss.item())
        tape.reset()
    return losses, model.state_dict()


@pytest.mark.parametrize("optimizer", ["sgd", "adam"])
def test_run_trains_the_same(optimizer):
    """`ember.run` changes the thread, not the results."""
    losses, state = _train_own_forward(optimizer, 6)
    run_losses, run_state = ember.run(_train_own_forward, optimizer, 6)
    assert run_losses == losses
    assert losses[-1] < losses[0]
    assert state.keys() == run_state.keys()
    for name in state:
        np.testing.assert_array_equal(run_state[name], state[name])


def test_run_passes_arguments_and_the_result():
    assert ember.run(lambda a, b=1: (a, b), 3, b=4) == (3, 4)
    assert ember.run(lambda: None) is None
    caller = threading.get_ident()
    assert ember.run(threading.get_ident) != caller


def test_run_raises_what_the_function_raises():
    class Stop(Exception):
        pass

    def fails():
        raise Stop("from the function")

    with pytest.raises(Stop, match="from the function"):
        ember.run(fails)
    with pytest.raises(Exception, match="matmul_nt"):
        ember.run(lambda: ember.nn.Linear(5, 3)(rand(4, 7)))
    assert ember.run(lambda: 7) == 7  # the next call works


def test_run_inside_run_and_from_two_threads():
    """A nested call, and a call while another thread uses `run`, call the
    function directly."""

    def nested():
        inner = ember.run(threading.get_ident)
        return inner == threading.get_ident()

    assert ember.run(nested)
    results = {}
    started = threading.Event()
    go_on = threading.Event()

    def first():
        def body():
            started.set()
            go_on.wait(30)
            return threading.get_ident()

        results["first"] = (threading.get_ident(), ember.run(body))

    thread = threading.Thread(target=first)
    thread.start()
    assert started.wait(30)
    me = threading.get_ident()
    assert ember.run(threading.get_ident) == me  # the other call is active
    losses, _ = ember.run(_train_own_forward, "sgd", 2)
    go_on.set()
    thread.join()
    caller, ran_on = results["first"]
    assert ran_on != caller
    assert losses == _train_own_forward("sgd", 2)[0]


def test_run_waits_for_parallel_work_on_another_thread():
    # A worker waiting for a second thread must not prevent that thread
    # from finishing a large matmul. Bound the test even if the GIL is stuck.
    subprocess.run(
        [sys.executable, "-c", """
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import ember

x = np.ones((1024, 1024), dtype=np.float32)
with ThreadPoolExecutor(1) as pool:
    def wait():
        return pool.submit(ember.matmul, x, x).result()
    np.testing.assert_array_equal(ember.run(wait), 1024)
np.testing.assert_array_equal(ember.matmul(x, x), 1024)
"""],
        # Pass Python's environment explicitly, excluding native runtime
        # changes that can cause the child to lose its virtual environment.
        env=os.environ.copy(),
        check=True,
        timeout=60,
    )


def test_run_dispatch_error(monkeypatch):
    def fail(call):
        raise RuntimeError("runtime unavailable")

    monkeypatch.setattr(ember._ext, "run_on_runtime", fail)
    with pytest.raises(RuntimeError, match="runtime unavailable"):
        ember.run(lambda: None)


def test_run_stops_at_ctrl_c():
    """Ctrl-C reaches the function, and `run` works again after it."""
    state = {"stopped": False}

    def loop():
        try:
            end = time.monotonic() + 30
            while time.monotonic() < end:
                pass
        except KeyboardInterrupt:
            state["stopped"] = True
            raise

    timer = threading.Timer(0.3, signal.raise_signal, [signal.SIGINT])
    timer.start()
    start = time.monotonic()
    with pytest.raises(KeyboardInterrupt):
        ember.run(loop)
    timer.join()
    assert time.monotonic() - start < 10
    assert state["stopped"]
    assert ember.run(lambda: 5) == 5


def test_large_values_decide_the_runtime_thread():
    """A value with 262,144 elements or more is large. The count of the last
    step decides where the next one runs."""
    tape = ember.autograd.Tape()
    assert tape._tape.runtime_thread_min(-1) == 2
    small = ember.nn.Sequential(ember.nn.Linear(8, 8), ember.nn.ReLU())
    small(tape.input(rand(4, 8))).sum().backward()
    assert tape._tape.large_values() == 0
    tape.reset()
    large = ember.nn.Sequential(ember.nn.Linear(512, 512), ember.nn.ReLU())  # the weight
    for _ in range(2):  # the second step runs on a thread of the runtime
        large(tape.input(rand(512, 512))).sum().backward()  # x, product, ReLU
        assert tape._tape.large_values() == 4
        tape.reset()
    small(tape.input(rand(4, 8)))  # a step without a backward pass
    tape.reset()
    assert tape._tape.large_values() == 0


class Twice(ember.nn.Module):
    def forward(self, x):
        return x + x


class OwnLinear(ember.nn.Linear):
    def forward(self, x):
        return super().forward(x).tanh()


def sequential_models():
    ember.seed(11)
    cnn = [
        ember.nn.Conv2d(2, 4, 3, padding=1),
        ember.nn.ReLU(inplace=True),
        ember.nn.MaxPool2d(2),
        ember.nn.Conv2d(4, 3, 3, stride=2, padding=1, bias=False),
        ember.nn.Sigmoid(),
        ember.nn.MaxPool2d(2, stride=1),
        ember.nn.Flatten(),
        ember.nn.Linear(3, 6, bias=False),
        ember.nn.Tanh(),
        ember.nn.ReLU(),
        ember.nn.Linear(6, 2),
    ]
    mixed = [
        ember.nn.Flatten(),
        ember.nn.Linear(128, 5),
        Twice(),
        ember.nn.Sequential(ember.nn.ReLU(), OwnLinear(5, 4)),
        ember.nn.Linear(4, 2),
    ]
    return {"cnn": cnn, "mixed": mixed}


@pytest.mark.parametrize("name", ["cnn", "mixed"])
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
@pytest.mark.parametrize("forced", [False, True])
def test_sequential_records_what_its_layers_record(name, dtype, forced):
    """`Sequential` gives each row of built-in layers to the extension in
    one call. The tape, the result and the gradients must be those of the
    layers called one after another."""
    layers = sequential_models()[name]
    params = ember.nn.Sequential(*layers).parameters()
    opt = ember.optim.SGD(params, lr=0.1)
    x = rand(3, 2, 8, 8)
    results = []
    for one_call in (False, True):
        tape = forced_tape(dtype) if forced else ember.autograd.Tape(dtype)
        v = tape.input(x)
        if one_call:
            v = ember.nn.Sequential(*layers)(v)
        else:
            for layer in layers:
                v = layer(v)
        loss = v.sum()
        summary = tape.summary()
        tape.backward(loss)
        results.append((summary, loss.item(), [p.grad.copy() for p in params]))
        opt.zero_grad()
        tape.reset()
    assert results[0][0] == results[1][0]
    assert results[0][1] == results[1][1]
    assert len(results[0][2]) == len(results[1][2]) > 0
    for a, b in zip(results[0][2], results[1][2]):
        np.testing.assert_array_equal(a, b)


def test_sequential_on_arrays_and_empty():
    x = rand(2, 5)
    model = ember.nn.Sequential(ember.nn.Linear(5, 3), ember.nn.ReLU())
    tape = ember.autograd.Tape()
    np.testing.assert_allclose(model(tape.input(x)).numpy(), model(x), **TOL)
    xv = tape.input(x)
    assert ember.nn.Sequential()(xv) is xv

    class ToArray(ember.nn.Module):
        def forward(self, x):
            return x.numpy()

    mixed = ember.nn.Sequential(ember.nn.Linear(5, 3), ToArray(), ember.nn.ReLU())
    np.testing.assert_allclose(mixed(tape.input(x)), np.maximum(mixed[0](x), 0), **TOL)


def test_stale_values_and_mixed_tapes():
    tape, other = ember.autograd.Tape(), ember.autograd.Tape()
    x = tape.input(rand(2, 2))
    with pytest.raises(ValueError, match="different tapes"):
        x + other.input(rand(2, 2))
    tape.reset()
    with pytest.raises(ValueError, match="reset"):
        x.relu()


def test_relu_inplace_refuses_inputs():
    tape = ember.autograd.Tape()
    x = tape.input(rand(3, 3))
    with pytest.raises(Exception, match="relu_"):
        x.relu_()
    y = ember.relu_(ember.nn.Linear(3, 3)(x))
    assert y.shape == (3, 3)


def test_input_is_converted():
    tape = ember.autograd.Tape()
    x = tape.input(np.arange(12, dtype=np.int64).reshape(3, 4)[:, ::2])
    np.testing.assert_array_equal(x.numpy(), [[0, 2], [4, 6], [8, 10]])


# --------------------------------------------------------------------------- #
# Layers and optimizers
# --------------------------------------------------------------------------- #


def test_layers_on_arrays_match_the_tape():
    ember.seed(1)
    model = ember.nn.Sequential(
        ember.nn.Conv2d(1, 4, 3, padding=1),
        ember.nn.ReLU(),
        ember.nn.MaxPool2d(2),
        ember.nn.Flatten(),
        ember.nn.Linear(64, 10),
        ember.nn.Sigmoid(),
    )
    x = rand(3, 1, 8, 8)
    tape = ember.autograd.Tape()
    np.testing.assert_allclose(model(x), model(tape.input(x)).numpy(), **TOL)
    assert len(model.parameters()) == 4
    assert [p.shape for p in model.parameters()] == [
        (4, 1, 3, 3),
        (4,),
        (10, 64),
        (1, 10),
    ]


def test_state_dict_round_trip():
    a, b = ember.nn.Linear(4, 2), ember.nn.Linear(4, 2)
    b.load_state_dict(a.state_dict())
    x = rand(5, 4)
    np.testing.assert_array_equal(a(x), b(x))
    with pytest.raises(ValueError):
        a.weight.assign(np.zeros((3, 3), np.float32))


def test_state_dict_file_round_trip(tmp_path):
    """The docs' way to save a model: `np.savez` and `np.load`."""

    def build():
        return ember.nn.Sequential(
            ember.nn.Conv2d(1, 4, 3, padding=1),
            ember.nn.ReLU(),
            ember.nn.Flatten(),
            ember.nn.Linear(4 * 6 * 6, 3),
        )

    a, b = build(), build()
    path = tmp_path / "model.npz"
    np.savez(path, **a.state_dict())
    x = rand(2, 1, 6, 6)
    assert not np.array_equal(a(x), b(x))
    b.load_state_dict(np.load(path))
    np.testing.assert_array_equal(a(x), b(x))
    assert list(a.state_dict()) == ["p0", "p1", "p2", "p3"]
    with pytest.raises(ValueError):
        ember.nn.Linear(4, 2).load_state_dict(np.load(path))


def test_sgd_step():
    p = ember.nn.Parameter(rand(3, 4))
    before = p.numpy()
    tape = ember.autograd.Tape()
    x = rand(2, 4)
    F.linear(tape.input(x), p).sum().backward()
    opt = ember.optim.SGD([p], lr=0.1)
    grad = p.grad
    np.testing.assert_allclose(grad, np.tile(x.sum(axis=0), (3, 1)), **TOL)
    opt.step()
    np.testing.assert_allclose(p.numpy(), before - 0.1 * grad, **TOL)
    opt.zero_grad()
    assert p.grad is None or not np.any(p.grad)


def test_adam_first_step():
    p = ember.nn.Parameter(rand(5, 3))
    before = p.numpy()
    tape = ember.autograd.Tape()
    F.linear(tape.input(rand(4, 3)), p).sum().backward()
    g = p.grad
    ember.optim.Adam([p], lr=0.01).step()
    # After one step m̂ = g and v̂ = g², so the step is lr * g / (|g| + eps).
    np.testing.assert_allclose(p.numpy(), before - 0.01 * g / (np.abs(g) + 1e-8), **TOL)


def test_adam_lr_assignment_preserves_moments():
    p = ember.nn.Parameter(np.array([1.0], dtype=np.float32))
    opt = ember.optim.Adam([p], lr=0.1)
    for bad in (-1, -1e-300, float("nan"), float("inf"), 1e40):
        with pytest.raises(ValueError, match="learning rate"):
            opt.lr = bad
        assert opt.lr == 0.1
    expected, m, v = 1.0, 0.0, 0.0
    for i, (rate, g) in enumerate(((0.1, 1.0), (0.0, -2.0), (0.02, 0.5)), 1):
        if i > 1:
            opt.lr = rate
        opt.zero_grad()
        tape = ember.autograd.Tape()
        (tape.param(p) * g).sum().backward()
        opt.step()
        m, v = 0.9 * m + 0.1 * g, 0.999 * v + 0.001 * g * g
        expected -= rate * (m / (1 - 0.9**i)) / (np.sqrt(v / (1 - 0.999**i)) + 1e-8)
        np.testing.assert_allclose(p.numpy(), expected, atol=1e-6)
        assert opt.lr == rate


def test_gradients_accumulate_until_zero_grad():
    fc = ember.nn.Linear(3, 2)
    x = rand(4, 3)
    for _ in range(2):
        tape = ember.autograd.Tape()
        fc(tape.input(x)).sum().backward()
    np.testing.assert_allclose(fc.bias.grad, np.full((1, 2), 8.0), **TOL)


def test_training_reduces_the_loss():
    ember.seed(3)
    x = rand(128, 2)
    y = (x[:, 0] * x[:, 1] > 0).astype(np.int64)  # XOR of the signs
    model = ember.nn.Sequential(ember.nn.Linear(2, 32), ember.nn.Tanh(), ember.nn.Linear(32, 2))
    opt = ember.optim.Adam(model.parameters(), lr=0.05)
    tape = ember.autograd.Tape()
    losses = []
    for _ in range(150):
        loss = F.cross_entropy(model(tape.input(x)), y)
        tape.backward(loss)
        losses.append(loss.item())
        opt.step()
        opt.zero_grad()
        tape.reset()
    assert losses[-1] < 0.25 * losses[0]
    assert np.mean(model(x).argmax(axis=1) == y) > 0.9


def test_optimizer_errors():
    with pytest.raises(ValueError):
        ember.optim.SGD([], lr=0.1)
    with pytest.raises(TypeError):
        ember.optim.SGD([np.zeros(3)], lr=0.1)


# --------------------------------------------------------------------------- #
# Against PyTorch
# --------------------------------------------------------------------------- #


def test_cnn_matches_torch():
    torch = pytest.importorskip("torch")
    ember.seed(5)
    model = ember.nn.Sequential(
        ember.nn.Conv2d(1, 6, 5, padding=2),
        ember.nn.ReLU(inplace=True),
        ember.nn.MaxPool2d(2),
        ember.nn.Conv2d(6, 8, 3, stride=2),
        ember.nn.ReLU(),
        ember.nn.Flatten(),
        ember.nn.Linear(72, 10),
    )
    ref = torch.nn.Sequential(
        torch.nn.Conv2d(1, 6, 5, padding=2),
        torch.nn.ReLU(),
        torch.nn.MaxPool2d(2),
        torch.nn.Conv2d(6, 8, 3, stride=2),
        torch.nn.ReLU(),
        torch.nn.Flatten(),
        torch.nn.Linear(72, 10),
    )
    with torch.no_grad():
        for p, q in zip(model.parameters(), ref.parameters()):
            q.copy_(torch.from_numpy(p.numpy()).reshape(q.shape))
    x = rand(4, 1, 14, 14)
    y = RNG.integers(0, 10, 4)

    opt = ember.optim.SGD(model.parameters(), lr=0.1)
    ref_opt = torch.optim.SGD(ref.parameters(), lr=0.1)
    for _ in range(3):
        tape = ember.autograd.Tape()
        loss = F.cross_entropy(model(tape.input(x)), y)
        tape.backward(loss)
        ref_loss = torch.nn.functional.cross_entropy(
            ref(torch.from_numpy(x)), torch.from_numpy(y)
        )
        ref_opt.zero_grad()
        ref_loss.backward()
        assert loss.item() == pytest.approx(ref_loss.item(), rel=1e-4)
        for p, q in zip(model.parameters(), ref.parameters()):
            np.testing.assert_allclose(
                p.grad.reshape(q.shape), q.grad.numpy(), rtol=1e-3, atol=1e-5
            )
        opt.step()
        opt.zero_grad()
        ref_opt.step()


@pytest.mark.parametrize("mode", ["cpu", "gpu", "replay"])
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("cut, slope", [(None, [-3, -2]), (1, [2, -3]), (0, [-5, 1])])
def test_shared_branch_gradient(mode, dtype, reverse, cut, slope):
    if mode != "cpu" and not ember.gpu_count():
        pytest.skip("requires GPU")
    torch = pytest.importorskip("torch")
    device = "cpu" if mode == "cpu" else "gpu"
    p = ember.nn.Parameter([2, 1], device=device)
    opt = ember.optim.SGD([p], lr=0.125)
    x = ember.Tensor.zeros((2,), device=device)
    weights = np.array([[2, -3], [-5, 1]], np.float32)
    w = [ember.Tensor(row, device=device) for row in weights]
    out = ember.Tensor.zeros((), device=device)
    tape = ember.autograd.Tape(dtype)

    def step():
        opt.zero_grad()
        h = tape.param(p) * tape.input(x)
        terms = []
        for i in ((1, 0) if reverse else (0, 1)):
            edge = h.detach() if i == cut else h
            assert edge.requires_grad == (i != cut)
            terms.append(edge * tape.input(w[i]))
        loss = (terms[0] + terms[1]).sum()
        out.copy_from(loss)
        tape.backward(loss)
        opt.step()
        tape.reset()

    run = ember.capture(step).replay if mode == "replay" else step
    expected = np.array([2, 1], np.float32)
    ref = torch.nn.Parameter(torch.tensor(expected))
    for batch in np.array([[3, 0], [-2, 4]], np.float32):
        # The first coordinate isolates 2h - 5h = -18; the second replay
        # changes both coordinates and uses the preceding update.
        x.copy_from(batch)
        run()
        ref.grad = None
        h = ref * torch.tensor(batch)
        a, b = (h.detach() if i == cut else h for i in range(2))
        loss = (a * torch.tensor(weights[0]) + b * torch.tensor(weights[1])).sum()
        loss.backward()
        assert out.item() == loss.item() == np.dot(expected * batch, [-3, -2])
        grad = batch * np.array(slope, np.float32)
        np.testing.assert_array_equal(p.grad, grad)
        np.testing.assert_array_equal(ref.grad.numpy(), grad)
        expected -= 0.125 * grad
        with torch.no_grad():
            ref -= 0.125 * ref.grad
        np.testing.assert_array_equal(p.numpy(), expected)
        np.testing.assert_array_equal(ref.detach().numpy(), expected)


def _branch_run(device, dtype, kind, detach, *, replay=False, resume=None):
    model, opt, make_step = build(getattr(ember.optim, kind), device, dtype)
    model.detach = detach
    schedule = StepLR(opt, 2, gamma=0.5)
    start = 0
    if resume is not None:
        start = ember.checkpoint.load(resume / "model.npz", model, opt)
        assert start == 3
        with np.load(resume / "lr.npz", allow_pickle=False) as state:
            schedule.load_state_dict(state, step=start)

    x = ember.Tensor.zeros((2, 3), device=device)
    y = ember.Tensor.zeros((2,), dtype="int32", device=device)
    scores = ember.Tensor.zeros((2, 3), device=device)
    out = ember.Tensor.zeros((), device=device)
    step = make_step(x, y, out, scores=scores)
    run = ember.capture(step).replay if replay else step
    xs, ys = batches(6)
    for k, (xb, yb) in enumerate(zip(xs[start:], ys[start:]), start + 1):
        rates = np.array([g["lr"] for g in opt.param_groups])
        x.copy_from(xb)
        y.copy_from(yb)
        run()
        row = {"loss": out.numpy(), "logits": scores.numpy(), "rates": rates}
        for i, p in enumerate(model.parameters()):
            row[f"grad.{i}"] = p.grad
            row[f"weight.{i}"] = p.numpy()
        for key, value in opt.state_dict().items():
            if key.startswith(("step.", "exp_avg.", "exp_avg_sq.", "momentum_buffer.")):
                row[key] = value
        if k % 2 == 0:
            schedule.step()
        yield row, model, opt, schedule


def _check_branch(row, expected, dtype, kind, *, exact=False):
    assert row.keys() == expected.keys()
    for key, got in row.items():
        want = expected[key]
        field = key.split(".")[0]
        assert got.shape == want.shape and got.dtype == want.dtype, key
        assert np.isfinite(got).all() and np.isfinite(want).all(), key
        if exact or field in ("step", "rates"):
            assert got.tobytes() == want.tobytes(), key
            continue
        tol = branch.UPDATE
        if field in ("grad", "logits", "loss"):
            tol = branch.BF16[field] if dtype == "bfloat16" else branch.FP32
        elif dtype == "bfloat16" and kind == "SGD":
            tol = branch.BF16[field]
        np.testing.assert_allclose(got, want, **tol, err_msg=key)
        if field == "logits":
            np.testing.assert_array_equal(got.argmax(1), want.argmax(1))


@pytest.mark.parametrize("device", ["cpu", GPU])
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
@pytest.mark.parametrize("kind", ["SGD", "Adam"])
@pytest.mark.parametrize("detach", [None, "left", "right"])
def test_shared_branch_training(tmp_path, device, dtype, kind, detach):
    torch = pytest.importorskip("torch")
    args = device, dtype, kind, detach
    reference = branch.make_reference(
        torch, kind, dtype, detach, "cuda" if device == "gpu" else "cpu"
    )
    eager = _branch_run(*args)
    replay = device == "gpu"
    recorded = _branch_run(*args, replay=True) if replay else None
    for k in range(1, 7):
        row, model, opt, schedule = next(eager)
        np.testing.assert_array_equal(row["rates"], [0.1, 0.02] if k <= 4 else [0.05, 0.01])
        _check_branch(row, reference(k, row), dtype, kind)
        if replay:
            actual, model, opt, schedule = next(recorded)
            _check_branch(actual, row, dtype, kind, exact=True)
        if k == 3:
            ember.checkpoint.save(tmp_path / "model.npz", model, opt, step=k)
            np.savez(tmp_path / "lr.npz", **schedule.state_dict(step=k))
            restarted = _branch_run(*args, replay=replay, resume=tmp_path)
        if k > 3:
            _check_branch(next(restarted)[0], row, dtype, kind, exact=True)


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
@pytest.mark.parametrize("kind", ["SGD", "Adam"])
@pytest.mark.parametrize("skip", ["update", "tick"])
def test_shared_branch_detects_skipped_update(monkeypatch, dtype, kind, skip):
    torch = pytest.importorskip("torch")
    reference = branch.make_reference(torch, kind, dtype, None, "cpu")
    eager = _branch_run("cpu", dtype, kind, None)
    if skip == "update":
        monkeypatch.setattr(getattr(ember.optim, kind), "step", lambda self: None)
    else:
        monkeypatch.setattr(StepLR, "step", lambda self: None)
        for k in range(1, 5):
            row = next(eager)[0]
            _check_branch(row, reference(k, row), dtype, kind)
    row = next(eager)[0]
    want = reference(1 if skip == "update" else 5, row)
    # Detect the wrong update from weights alone, without rates or counters.
    actual = {"weight.0": row["weight.0"]}
    with pytest.raises(AssertionError, match=r"weight\.0"):
        _check_branch(actual, {"weight.0": want["weight.0"]}, dtype, kind)
