"""Absolute error and the shared two-operand contract for L1, Huber and KL."""

import numpy as np
import pytest

import ember
from ember.autograd import Tape, gradcheck
from ember.nn import Parameter, functional as F


def test_l1_loss_gradients():
    x = np.array([[-1, 2, 0], [3, 1, -2]], np.float32)
    t = np.array([[2, 2, -1], [0, 2, -2]], np.float32)
    seed = np.array([[2, -3, -0.5], [7, 1.5, -1]], np.float32)
    expected = np.abs(x - t)
    loss = F.l1_loss(input=x, target=t, reduction="none")
    assert loss.dtype == np.float32 and loss.shape == x.shape
    np.testing.assert_array_equal(loss, expected)
    assert isinstance(F.l1_loss(x, t), float)
    assert F.l1_loss(x, t) == pytest.approx(expected.mean())
    assert F.l1_loss(x, t, reduction="sum") == expected.sum()
    tape = Tape()
    a, b = tape.leaf(x), tape.leaf(t)
    (F.l1_loss(a, b, reduction="none") * tape.input(seed)).sum().backward()
    np.testing.assert_array_equal(a.grad, seed * np.sign(x - t))
    np.testing.assert_array_equal(b.grad, -a.grad)
    assert gradcheck(F.l1_loss, (x + 0.25, t))


# Use the same inputs across losses to catch differences in the adapters.
LOSSES = [F.l1_loss, F.huber_loss, F.kl_div]


@pytest.mark.parametrize("loss", LOSSES)
def test_elementwise_operands(loss):
    x = np.full((2, 3), -1.25, np.float32)
    t = np.full_like(x, 0.5)
    scalar = loss(x[0, 0], t[0, 0], reduction="none")
    assert isinstance(scalar, np.ndarray) and scalar.shape == ()
    assert scalar.item() == pytest.approx(loss(x, t))
    tape = Tape()
    old = tape.input(x)
    tape.reset()
    a = tape.leaf(x)
    with pytest.raises(ValueError, match="reset"):
        loss(old, a)
    with pytest.raises(ValueError, match="different tapes"):
        loss(a, Tape().input(t))
    with pytest.raises(Exception, match="reduction"):
        loss(a, t, reduction="bad")
    with pytest.raises(Exception, match="shape"):
        loss(a, t[:, :1].copy())
    with pytest.raises(Exception, match="contiguous"):
        strided = a.permute(1, 0)
        loss(strided, strided)
    with pytest.raises(Exception, match="empty"):
        loss(x[:0], t[:0])
    with pytest.raises(Exception, match="float32"):
        loss(a, ember.Tensor.zeros(t.shape, dtype="int32"))
    with pytest.raises(TypeError):
        loss(ember.Tensor(x), t)
    with pytest.raises(TypeError):
        loss(x, Parameter(t))
    with pytest.raises(TypeError):
        loss(x, t, "sum")
    target = ember.Tensor(t)
    saved = loss(a, target)
    good = loss(a, t)
    assert good.item() == pytest.approx(loss(x, t))
    target.copy_from(t + 0.25)
    with pytest.raises(Exception, match="modified after"):
        saved.backward()
    assert a.grad is None
    good.backward()
    assert np.isfinite(a.grad).all()


@pytest.mark.parametrize("device", ["cpu", "gpu"])
@pytest.mark.parametrize("loss", [*LOSSES, F.mse_loss])
def test_elementwise_target_only_and_update(device, loss):
    torch = pytest.importorskip("torch")
    if device == "gpu" and not ember.gpu_count():
        pytest.skip("requires a GPU")
    x = np.array([[-1.25, -0.5, -2]], np.float32)
    t = np.array([[0.25, 0.125, 0.625]], np.float32)
    p = Parameter(x, device=device).requires_grad_(False)
    q = Parameter(t, device=device)
    tape = Tape()
    target = tape.param(q)
    if device == "gpu":
        with pytest.raises(Exception, match="device"):
            loss(ember.Tensor(x), target)
    assert loss(x, target).item() == pytest.approx(loss(x, t))
    loss(p, target, reduction="sum").backward()
    a, b = (torch.tensor(v, requires_grad=True) for v in (x, t))
    getattr(torch.nn.functional, loss.__name__)(a, b, reduction="sum").backward()
    assert p.grad is None
    np.testing.assert_allclose(q.grad, b.grad.numpy(), atol=1e-6)
    tape.reset()
    p.requires_grad_(True)
    opt = ember.optim.SGD([p, q], lr=0.125)
    opt.zero_grad()
    loss(tape.param(p), q, reduction="sum").backward()
    opt.step()
    for actual, ref in ((p, a), (q, b)):
        expected = ref.detach() - 0.125 * ref.grad
        np.testing.assert_allclose(actual.numpy(), expected.numpy(), atol=1e-6)


@pytest.mark.parametrize("loss", [F.l1_loss, F.huber_loss])
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_difference_loss_accumulates_after_replay(loss, dtype):
    if not ember.gpu_count():
        pytest.skip("requires a GPU")
    x = np.array([-2, -1, -0.5, 0, 1, 2], np.float32)
    slope = np.sign(x) if loss == F.l1_loss else np.clip(x, -1, 1)
    p, q = (Parameter(a, device="gpu") for a in (x, np.zeros_like(x)))
    seed = ember.Tensor(np.array(3, np.float32), "gpu")
    tape = Tape(dtype)

    def step():
        value = loss(tape.param(p), tape.param(q))
        (value * tape.input(seed)).backward()

    graph = ember.capture(step)
    for scale in (3, -6):
        seed.copy_from(ember.Tensor(np.array(scale, np.float32), "gpu"))
        graph.replay()
        np.testing.assert_array_equal(p.grad, slope * (scale / x.size))
        np.testing.assert_array_equal(q.grad, -p.grad)

    # A new tape must add to both buffers, even when only one was cleared.
    ember.optim.SGD([p], lr=0.125).zero_grad()
    tape.reset()
    loss(tape.param(p), tape.param(q), reduction="sum").backward()
    np.testing.assert_array_equal(p.grad, slope)
    np.testing.assert_array_equal(q.grad, np.zeros_like(x))


@pytest.mark.parametrize(
    "loss,options",
    [
        (F.l1_loss, {}),
        (F.mse_loss, {}),
        (F.huber_loss, {"delta": 1.5}),
        (F.kl_div, {}),
        (F.kl_div, {"log_target": True}),
    ],
)
def test_elementwise_replay_changes_operands_and_seed(loss, options):
    if not ember.gpu_count():
        pytest.skip("requires a GPU")
    torch = pytest.importorskip("torch")
    assert torch.cuda.is_available()
    x = np.array([[-2, -1, -0.5], [-1, -2, -0.25]], np.float32)
    t = np.array([[0.25, 0.25, 0.5], [0.5, 0.375, 0.125]], np.float32)
    g = np.array([[2, -3, -0.5], [7, 1.5, -1]], np.float32)
    other = np.array([[0, 0.5, 0.5], [0.25, 0.25, 0.5]], np.float32)
    if options.get("log_target"):
        with np.errstate(divide="ignore"):
            t, other = np.log(t), np.log(other)
    batches = [(x, t, g), (-x, other, -g)]
    sources = [[ember.Tensor(v, "gpu") for v in batch] for batch in batches]
    data, target, seed = buffers = [v.clone() for v in sources[0]]
    output = ember.Tensor.zeros(x.shape, device="gpu")
    p, q = (Parameter(np.zeros_like(x), device="gpu") for _ in range(2))
    opt = ember.optim.SGD([p, q], lr=0.125)

    def step():
        opt.zero_grad()
        tape = Tape()
        a = tape.param(p) + tape.input(data)
        b = tape.param(q) + tape.input(target)
        y = loss(a, b, reduction="none", **options)
        output.copy_from(y)
        (y * tape.input(seed)).sum().backward()

    graph = ember.capture(step)
    snapshots = []
    for i in (0, 1, 0):
        for dst, src in zip(buffers, sources[i]):
            dst.copy_from(src)
        graph.replay()
        snapshots.append(
            (i, output.clone(), p.grad_tensor().clone(), q.grad_tensor().clone())
        )
    for i, value, dx, dt in snapshots:
        a, b, upstream = (torch.tensor(v, device="cuda") for v in batches[i])
        expected = getattr(torch.nn.functional, loss.__name__)(
            a.requires_grad_(), b.requires_grad_(), reduction="none", **options
        )
        expected.backward(upstream)
        for actual, ref in zip((value, dx, dt), (expected.detach(), a.grad, b.grad)):
            np.testing.assert_allclose(
                actual.numpy(), ref.cpu().numpy(), atol=2e-6, rtol=1e-5, equal_nan=True
            )
