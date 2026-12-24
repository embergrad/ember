"""Tests for training on the GPU from Python: tensors on a device, layers
created there, and captured steps.

They compare the GPU with the CPU from the same seed, and replays with
steps run one by one. Without a GPU they are skipped.
"""

import gc
import multiprocessing

import numpy as np
import pytest

import ember
import ember.nn.functional as F

pytestmark = pytest.mark.skipif(ember.gpu_count() == 0, reason="no GPU")

RNG = np.random.default_rng(11)
TOL = {"rtol": 2e-4, "atol": 2e-5}


def rand(*shape):
    return RNG.standard_normal(shape).astype(np.float32)


def mlp(device):
    ember.seed(3)
    return ember.nn.Sequential(
        ember.nn.Linear(20, 32, device=device),
        ember.nn.ReLU(),
        ember.nn.Linear(32, 5, device=device),
    )


def cnn(device):
    ember.seed(5)
    return ember.nn.Sequential(
        ember.nn.Conv2d(1, 4, 3, padding=1, device=device),
        ember.nn.ReLU(inplace=True),
        ember.nn.MaxPool2d(2),
        ember.nn.Flatten(),
        ember.nn.Linear(4 * 4 * 4, 5, device=device),
    )


# --------------------------------------------------------------------------- #
# Tensors
# --------------------------------------------------------------------------- #


def test_tensor_round_trip():
    a = rand(3, 4)
    t = ember.Tensor(a, device="gpu")
    assert t.device == "gpu:0"
    assert t.shape == (3, 4)
    assert t.dtype == "float32"
    np.testing.assert_array_equal(t.numpy(), a)
    np.testing.assert_array_equal(t.to("cpu").numpy(), a)
    labels = ember.Tensor(np.array([1, 0, 4]), device="gpu")
    assert labels.dtype == "int32"
    np.testing.assert_array_equal(labels.numpy(), [1, 0, 4])


def test_tensor_copy_from():
    t = ember.Tensor.zeros((2, 3), device="gpu")
    a = rand(2, 3)
    t.copy_from(a)
    np.testing.assert_array_equal(t.numpy(), a)
    u = ember.Tensor.zeros((2, 3), device="gpu")
    u.copy_from(t)
    np.testing.assert_array_equal(u.numpy(), a)
    with pytest.raises(ValueError):
        t.copy_from(rand(3, 2))


def test_cpu_tensor_owns_its_memory():
    a = rand(4)
    t = ember.Tensor(a)
    a[:] = 0
    assert t.device == "cpu"
    assert np.all(t.numpy() != 0)


def test_unknown_device():
    with pytest.raises(ValueError):
        ember.Tensor(rand(2), device="tpu")


def test_tensor_is_not_an_array():
    with pytest.raises(TypeError):
        ember.relu(ember.Tensor(rand(2), device="gpu"))


def test_mixed_device_arithmetic_recovers():
    tape = ember.autograd.Tape()
    data = rand(2, 3)
    host = tape.input(data)
    gpu = tape.input(ember.Tensor(data, device="gpu"))
    bias = tape.input(rand(3))
    with pytest.raises(Exception, match="device"):
        _ = host + gpu
    with pytest.raises(Exception, match="device"):
        _ = gpu * host
    with pytest.raises(Exception, match="device"):
        _ = gpu + bias
    np.testing.assert_array_equal((gpu + gpu).numpy(), data + data)


@pytest.mark.parametrize("bad_label", [-1, 3])
@pytest.mark.parametrize("captured", [False, True])
def test_invalid_device_label_recovers(bad_label, captured):
    tape = ember.autograd.Tape()
    logits = ember.Tensor(np.zeros((2, 3), np.float32), device="gpu")
    labels = ember.Tensor.zeros((2,), dtype="int32", device="gpu")
    result = ember.Tensor.zeros((), device="gpu")

    def step():
        result.copy_from(F.cross_entropy(tape.input(logits), labels))
        tape.reset()

    run = ember.capture(step).replay if captured else step
    for label in (bad_label, 2):
        labels.copy_from(np.array([0, label], dtype=np.int32))
        run()
        if label == bad_label:
            assert np.isposinf(result.item())
        else:
            assert result.item() == pytest.approx(np.log(3), abs=1e-6)


@pytest.mark.parametrize("square", [False, True])
def test_cross_entropy_device_seed(square):
    a = rand(5, 3)
    labels = np.array([0, 2, 1, 0, 2], dtype=np.int32)
    tape = ember.autograd.Tape()
    x = tape.param(ember.nn.Parameter(a, device="gpu")).retain()
    loss = F.cross_entropy(x, ember.Tensor(labels, device="gpu"))
    factor = 2 * loss.item() if square else 1
    (loss * loss if square else loss).backward()
    expected = np.exp(a - a.max(axis=1, keepdims=True))
    expected /= expected.sum(axis=1, keepdims=True)
    expected[np.arange(len(labels)), labels] -= 1
    np.testing.assert_allclose(x.grad, expected * (factor / len(labels)), atol=1e-6)


# --------------------------------------------------------------------------- #
# Training steps: GPU against CPU
# --------------------------------------------------------------------------- #


def train(model, opt, x, labels, steps, device, dtype="float32"):
    losses = []
    tape = ember.autograd.Tape(dtype)
    for _ in range(steps):
        opt.zero_grad()
        xi = x if device == "cpu" else ember.Tensor(x, device=device)
        yi = labels if device == "cpu" else ember.Tensor(labels, device=device)
        loss = F.cross_entropy(model(tape.input(xi)), yi)
        tape.backward(loss)
        opt.step()
        losses.append(loss.item())
        tape.reset()
    return losses


@pytest.mark.parametrize("make", [mlp, cnn])
@pytest.mark.parametrize("optimizer", ["sgd", "adam"])
def test_gpu_matches_cpu(make, optimizer):
    x = rand(8, 20) if make is mlp else rand(8, 1, 8, 8)
    labels = RNG.integers(0, 5, 8)
    results = []
    for device in ("cpu", "gpu"):
        model = make(device)
        if optimizer == "sgd":
            opt = ember.optim.SGD(model.parameters(), lr=0.1)
        else:
            opt = ember.optim.Adam(model.parameters(), lr=1e-2)
        losses = train(model, opt, x, labels, 4, device)
        results.append((losses, [p.numpy() for p in model.parameters()]))
    (cpu_losses, cpu_params), (gpu_losses, gpu_params) = results
    np.testing.assert_allclose(gpu_losses, cpu_losses, **TOL)
    for g, c in zip(gpu_params, cpu_params):
        np.testing.assert_allclose(g, c, **TOL)


@pytest.mark.parametrize("make", [mlp, cnn])
@pytest.mark.parametrize("optimizer", ["sgd", "adam"])
def test_bfloat16_tracks_float32(make, optimizer):
    # A bfloat16 step rounds to 8 bits of mantissa: the losses follow the
    # float32 ones to about 1%, and the float32 parameters stay close. Adam
    # moves a weight by up to lr per step whatever the size of its gradient,
    # so where the rounding flips the sign of a tiny gradient the two runs
    # part by up to 2 lr per step: a bound on the largest difference holds
    # for any gradient, and did for the gradients of wrong labels. The mean
    # difference of a parameter is at most 0.0004 here, about 1% of how far
    # the weights move, and 0.014 or more with the gradients of wrong labels.
    x = rand(8, 20) if make is mlp else rand(8, 1, 8, 8)
    labels = RNG.integers(0, 5, 8)
    results = []
    for device, dtype in (("cpu", "float32"), ("gpu", "bfloat16")):
        model = make(device)
        if optimizer == "sgd":
            opt = ember.optim.SGD(model.parameters(), lr=0.1)
        else:
            opt = ember.optim.Adam(model.parameters(), lr=1e-2)
        losses = train(model, opt, x, labels, 4, device, dtype)
        results.append((losses, [p.numpy() for p in model.parameters()]))
    (f32_losses, f32_params), (bf_losses, bf_params) = results
    np.testing.assert_allclose(bf_losses, f32_losses, rtol=2e-2)
    for b, f in zip(bf_params, f32_params):
        assert b.dtype == np.float32
        assert np.isfinite(b).all()
        if optimizer == "sgd":
            np.testing.assert_allclose(b, f, rtol=0, atol=2e-2)
        else:
            assert np.abs(b - f).mean() <= 3e-3


def test_bfloat16_values_are_float32_copies():
    model = mlp("gpu")
    tape = ember.autograd.Tape("bfloat16")
    x = rand(4, 20)
    h = model(tape.input(ember.Tensor(x, device="gpu"))).retain()
    tape.backward(h.sum())
    assert h.numpy().dtype == np.float32
    want = np.maximum(x @ model[0].weight.numpy().T + model[0].bias.numpy(), 0)
    want = want @ model[2].weight.numpy().T + model[2].bias.numpy()
    np.testing.assert_allclose(h.numpy(), want, rtol=3e-2, atol=3e-2)
    assert model[0].weight.grad.dtype == np.float32
    assert model[0].weight.grad.shape == (32, 20)
    with pytest.raises(ValueError):
        ember.autograd.Tape("float16")


@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_bfloat16_shared_weight_gradient_overwrite_and_accumulate(device):
    layer = ember.nn.Linear(3, 3, device=device)
    layer.weight.assign(np.eye(3, dtype=np.float32))
    layer.bias.assign(np.zeros(layer.bias.shape, dtype=np.float32))
    opt = ember.optim.SGD(layer.parameters(), lr=0.1)
    tape = ember.autograd.Tape("bfloat16")
    batch = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32)
    x = ember.Tensor(batch, device=device)

    def backward():
        tape.backward(layer(layer(tape.input(x))).sum())
        tape.reset()

    # Each use of the identity contributes the same gradient.
    expected = np.tile(2 * batch.sum(axis=0), (3, 1))
    backward()
    np.testing.assert_array_equal(layer.weight.grad, expected)
    backward()
    np.testing.assert_array_equal(layer.weight.grad, 2 * expected)
    opt.zero_grad()
    backward()
    np.testing.assert_array_equal(layer.weight.grad, expected)


def test_gradients_and_values_on_gpu():
    model = mlp("gpu")
    assert model[0].weight.device == "gpu:0"
    tape = ember.autograd.Tape()
    x = tape.input(ember.Tensor(rand(4, 20), device="gpu"))
    h = model(x).retain()
    loss = F.mse_loss(h, rand(4, 5))  # an array target is copied to the GPU
    tape.backward(loss)
    assert h.device == "gpu:0"
    assert h.numpy().shape == (4, 5)
    assert h.grad.shape == (4, 5)
    assert model[0].weight.grad.shape == (32, 20)


def test_assign_and_state_dict_on_gpu():
    model = mlp("gpu")
    state = mlp("cpu").state_dict()
    state["p0"] = rand(32, 20)
    model.load_state_dict(state)
    np.testing.assert_array_equal(model[0].weight.numpy(), state["p0"])


# --------------------------------------------------------------------------- #
# Capture
# --------------------------------------------------------------------------- #


def test_adam_lr_replay_keeps_state():
    p = ember.nn.Parameter(np.array([1.0], dtype=np.float32), device="gpu")
    opt = ember.optim.Adam([p], lr=0.1)
    tape = ember.autograd.Tape()
    grad = ember.Tensor.zeros((1,), device="gpu")

    def step():
        opt.zero_grad()
        tape.backward((tape.param(p) * tape.input(grad)).sum())
        opt.step()
        tape.reset()

    first = ember.capture(step)
    grad.copy_from([1.0])
    first.replay()
    opt.lr = 0.02
    second = ember.capture(step)
    # Both graphs now read 0.02, including the graph captured before assignment.
    first.replay()
    np.testing.assert_allclose(p.numpy(), 0.88, atol=1e-6)
    grad.copy_from([-1.0])
    second.replay()
    # Bias correction and moments include both of the previous replays.
    m_hat = (0.9**2 + 0.9 - 1) / (0.9**2 + 0.9 + 1)
    np.testing.assert_allclose(p.numpy(), 0.88 - 0.02 * m_hat, atol=1e-6)


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
@pytest.mark.parametrize("optimizer", ["sgd", "adam"])
def test_replay_matches_eager(optimizer, dtype):
    batches = [(rand(8, 20), RNG.integers(0, 5, 8)) for _ in range(4)]

    def make_opt(model):
        if optimizer == "sgd":
            return ember.optim.SGD(model.parameters(), lr=0.1)
        return ember.optim.Adam(model.parameters(), lr=1e-2)

    # Eager steps on the GPU.
    model = mlp("gpu")
    opt = make_opt(model)
    tape = ember.autograd.Tape(dtype)
    eager = []
    for xb, yb in batches:
        opt.zero_grad()
        x = ember.Tensor(xb, device="gpu")
        y = ember.Tensor(yb, device="gpu")
        loss = F.cross_entropy(model(tape.input(x)), y)
        tape.backward(loss)
        opt.step()
        eager.append(loss.item())
        tape.reset()

    # The same steps, captured once and replayed.
    model = mlp("gpu")
    opt = make_opt(model)
    tape = ember.autograd.Tape(dtype)
    x = ember.Tensor.zeros((8, 20), device="gpu")
    y = ember.Tensor.zeros((8,), dtype="int32", device="gpu")
    out = ember.Tensor.zeros((), device="gpu")

    def step():
        opt.zero_grad()
        loss = F.cross_entropy(model(tape.input(x)), y)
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
    np.testing.assert_allclose(replayed, eager, rtol=1e-6, atol=1e-7)


def _replay_long_k_mlp():
    # SD19's first layer selects ordered split-K on the RTX 5060 Ti.
    # The following operations let the graph reuse the lock buffer.
    ember.set_float32_matmul_precision("highest")
    model = ember.nn.Sequential(
        ember.nn.Linear(16384, 1024, device="gpu"),
        ember.nn.ReLU(inplace=True),
        ember.nn.Linear(1024, 10, device="gpu"),
    )
    tape = ember.autograd.Tape()
    x = ember.Tensor.zeros((128, 16384), device="gpu")
    y = ember.Tensor.zeros((128,), dtype="int32", device="gpu")
    out = ember.Tensor.zeros((), device="gpu")

    def step():
        loss = F.cross_entropy(model(tape.input(x)), y)
        out.copy_from(loss)
        tape.reset()

    graph = ember.capture(step)
    for _ in range(5):
        x.copy_from(RNG.standard_normal(x.shape, dtype=np.float32))
        step()
        expected = out.item()
        graph.replay()
        assert out.item() == pytest.approx(expected, rel=1e-6)


def test_replay_long_k_mlp():
    # A stale lock hangs the GPU on replay two. Bound the wait and isolate
    # the CUDA context so the rest of the test suite can continue.
    process = multiprocessing.get_context("spawn").Process(target=_replay_long_k_mlp)
    process.start()
    process.join(timeout=60)
    if process.is_alive():
        process.kill()
        process.join()
        pytest.fail("FP32 split-K graph replay timed out")
    assert process.exitcode == 0


@pytest.mark.parametrize("optimizer", ["sgd", "adam"])
def test_replay_after_the_model_is_gone(optimizer):
    """A graph shares the memory of the tensors that its step uses. A replay
    is right after the model, the optimizer and the tape are gone, and it
    does not write into tensors made after the capture."""
    batches = [(rand(8, 20), RNG.integers(0, 5, 8)) for _ in range(4)]

    def run(keep_model):
        x = ember.Tensor.zeros((8, 20), device="gpu")
        y = ember.Tensor.zeros((8,), dtype="int32", device="gpu")
        out = ember.Tensor.zeros((), device="gpu")

        def build():
            model = mlp("gpu")
            if optimizer == "sgd":
                opt = ember.optim.SGD(model.parameters(), lr=0.1)
            else:
                opt = ember.optim.Adam(model.parameters(), lr=1e-2)
            tape = ember.autograd.Tape()

            def step():
                opt.zero_grad()
                loss = F.cross_entropy(model(tape.input(x)), y)
                tape.backward(loss)
                opt.step()
                out.copy_from(loss)
                tape.reset()

            graph = ember.capture(step)
            return graph, ((model, opt, tape) if keep_model else None)

        graph, kept = build()
        gc.collect()
        # New tensors of many sizes: they get the memory that is free now.
        sizes = [n + extra for n in (2**k for k in range(15)) for extra in (0, n // 2)]
        later = [
            ember.Tensor(np.full(n, 1000, dtype=np.float32), device="gpu")
            for n in sizes
        ]
        losses = []
        for xb, yb in batches:
            x.copy_from(xb)
            y.copy_from(yb)
            graph.replay()
            losses.append(out.item())
        for t in later:
            assert (t.numpy() == 1000).all()
        del kept
        return losses

    np.testing.assert_allclose(run(False), run(True), rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("captured", [False, True])
def test_run_on_the_gpu(captured):
    """GPU steps inside `ember.run` give the same losses as outside it, also
    for a model from outside and for a captured step."""
    batches = [(rand(8, 20), RNG.integers(0, 5, 8)) for _ in range(4)]

    def steps(model):
        opt = ember.optim.Adam(model.parameters(), lr=1e-2)
        tape = ember.autograd.Tape()
        x = ember.Tensor.zeros((8, 20), device="gpu")
        y = ember.Tensor.zeros((8,), dtype="int32", device="gpu")
        out = ember.Tensor.zeros((), device="gpu")

        def step():
            opt.zero_grad()
            loss = F.cross_entropy(model(tape.input(x)), y)
            tape.backward(loss)
            opt.step()
            out.copy_from(loss)
            tape.reset()

        graph = ember.capture(step) if captured else None
        losses = []
        for xb, yb in batches:
            x.copy_from(xb)
            y.copy_from(yb)
            if captured:
                graph.replay()
            else:
                step()
            losses.append(out.item())
        return losses

    ember.seed(3)
    outside = steps(mlp("gpu"))
    ember.seed(3)
    made_outside = mlp("gpu")
    inside = ember.run(steps, made_outside)
    assert inside == outside
    assert np.isfinite(outside).all()
    # The model is valid after `run`, on the thread of the caller.
    again = steps(made_outside)
    assert np.isfinite(again).all() and again != outside


def test_capture_rejects_host_copies():
    model = mlp("gpu")
    tape = ember.autograd.Tape()
    x = ember.Tensor.zeros((2, 20), device="gpu")

    def reads_loss():
        loss = model(tape.input(x)).sum()
        loss.item()

    with pytest.raises(Exception, match="captured step"):
        ember.capture(reads_loss)
    tape.reset()

    def array_input():
        model(tape.input(rand(2, 20)))

    with pytest.raises(Exception, match="cpu"):
        ember.capture(array_input)
    tape.reset()


def test_capture_needs_a_gpu_device():
    with pytest.raises(ValueError):
        ember.capture(lambda: None, device="cpu")


def test_capture_raises_what_step_raises():
    def fails():
        raise RuntimeError("boom")

    with pytest.raises(Exception, match="boom"):
        ember.capture(fails)
    # A failed capture leaves nothing recording: the next one works.
    t = ember.Tensor.zeros((3,), device="gpu")
    graph = ember.capture(lambda: t.copy_from(t))
    graph.replay()


def test_failed_adam_capture_preserves_state():
    torch = pytest.importorskip("torch")
    from branch_reference import UPDATE

    def train(fail):
        p, q = (ember.nn.Parameter([v], device="gpu") for v in (2.0, -1.0))
        opt = ember.optim.Adam([p, q], lr=0.1)
        x = ember.Tensor.zeros((1,), device="gpu")

        def snapshot():
            ember.gpu.Stream().synchronize()
            return {"p": p.numpy(), "q": q.numpy(), **opt.state_dict()}

        def step():
            tape = ember.autograd.Tape()
            opt.zero_grad()
            batch = tape.input(x)
            (tape.param(p) * batch + tape.param(q) * (batch * batch)).sum().backward()
            opt.step()

        x.copy_from([3])
        step()
        if fail:
            before = snapshot()
            for i in range(2):
                assert before[f"step.{i}"] == 1
                assert before[f"exp_avg.{i}"].item() != 0
                assert before[f"exp_avg_sq.{i}"].item() > 0

            def abort():
                step()
                raise RuntimeError("after Adam step")

            x.copy_from([5])
            with pytest.raises(Exception, match="after Adam step"):
                ember.capture(abort)
            after = snapshot()
            for key in before:
                assert after[key].tobytes() == before[key].tobytes(), key
            # Recording can mark a gradient present without computing it.
            opt.zero_grad()
            assert p.grad is None and q.grad is None

        graph = ember.capture(step)
        x.copy_from([-2])
        graph.replay()
        return snapshot()

    actual, control = train(True), train(False)
    for key in control:
        assert actual[key].tobytes() == control[key].tobytes(), key
    p, q = (torch.nn.Parameter(torch.tensor([v])) for v in (2.0, -1.0))
    opt = torch.optim.Adam([p, q], lr=0.1)
    for x in (3, -2):
        opt.zero_grad()
        (p * x + q * x**2).sum().backward()
        opt.step()
    for i, (name, param) in enumerate((("p", p), ("q", q))):
        np.testing.assert_allclose(actual[name], param.detach().numpy(), **UPDATE)
        assert actual[f"step.{i}"] == opt.state[param]["step"].item() == 2
        for key in ("exp_avg", "exp_avg_sq"):
            np.testing.assert_allclose(actual[f"{key}.{i}"], opt.state[param][key].numpy(), **UPDATE)


def test_float32_matmul_precision():
    assert ember.get_float32_matmul_precision() == "highest"
    with pytest.raises(Exception, match="highest"):
        ember.set_float32_matmul_precision("low")
    ember.set_float32_matmul_precision("high")
    try:
        assert ember.get_float32_matmul_precision() == "high"
        # A layer on the GPU now multiplies in TF32: inputs with 10 bits of
        # mantissa, so about 1e-3 from the float32 result instead of 1e-6.
        model = mlp("gpu")
        x = rand(64, 20)
        tape = ember.autograd.Tape()
        h = model[0](tape.input(ember.Tensor(x, device="gpu")))
        w = model[0].weight.numpy()
        b = model[0].bias.numpy()
        np.testing.assert_allclose(h.numpy(), x @ w.T + b, rtol=1e-2, atol=5e-3)
    finally:
        ember.set_float32_matmul_precision("highest")
