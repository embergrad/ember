"""Binary cross-entropy from logits on arrays, tapes and captured steps."""

import numpy as np
import pytest

import ember
from ember.autograd import Tape, gradcheck
from ember.nn import Parameter
from ember.nn.functional import binary_cross_entropy_with_logits as bce


@pytest.fixture(params=["cpu", "gpu"])
def device(request):
    if request.param == "gpu" and not ember.gpu_count():
        pytest.skip("requires a GPU")
    return request.param


def test_arrays_and_small_tails():
    # Correct, opposite and fractional targets at each margin. Float32 torch
    # can round the loss at -20 and the logit gradient at +20 to zero.
    x = np.repeat([0, 20, -20, 100, -100, 1000, -1000], 3).reshape(-1, 3)
    x = x.astype(np.float32)
    t = np.tile(np.array([0, 1, 0.25], np.float32), (len(x), 1))
    z = x.astype(np.float64)
    expected = (1 - t) * np.logaddexp(0, z) + t * np.logaddexp(0, -z)
    loss = bce(input=x, target=t, reduction="none")
    assert loss.shape == x.shape and loss.dtype == np.float32
    np.testing.assert_allclose(loss, expected.astype(np.float32), rtol=2e-6, atol=0)
    assert isinstance(bce(x, t), float)
    assert bce(x, t) == pytest.approx(expected.mean())
    assert bce(x, t, reduction="sum") == pytest.approx(expected.sum())
    scalar = bce(np.float32(0), np.float32(0.5), reduction="none")
    assert isinstance(scalar, np.ndarray) and scalar.shape == ()
    assert scalar.item() == pytest.approx(np.log(2))


def test_bfloat16_accumulates_before_rounding():
    tape = Tape(dtype="bfloat16")
    x = tape.input(np.zeros(5, np.float32))
    # 5 * log(2) rounds to 3.46875. Summing five BF16 losses gives 3.453125.
    assert bce(x, x, reduction="sum").item() == 3.46875


def _reference(batch, reduction, dtype, device):
    torch = pytest.importorskip("torch")
    backend = "cuda" if device == "gpu" and torch.cuda.is_available() else "cpu"

    def rounded(v):
        return v.bfloat16().float() if dtype == "bfloat16" else v

    x, t, seed = (rounded(torch.tensor(a, device=backend)) for a in batch)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(
        x.requires_grad_(), t.requires_grad_(), reduction=reduction
    )
    loss.backward(seed)
    return [rounded(v).cpu().numpy() for v in (loss.detach(), x.grad, t.grad)]


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
@pytest.mark.parametrize("reduction", ["none", "sum", "mean"])
def test_binary_cross_entropy_with_logits_gradients(device, dtype, reduction):
    x = np.array([[0.31, -1.5, 2.75], [0, -0.7, 1.2]], np.float32)
    t = np.array([[0.2, 1, 0.75], [0.25, 0, 0.6]], np.float32)
    seed = np.array([[2, -3, -0.5], [7, 1.5, -1]], np.float32)
    if reduction != "none":
        seed = np.array(-1.5, np.float32)
    a = (x, t, seed)
    b = (
        np.array([[20, 100, 1000], [-20, -100, -1000]], np.float32),
        np.array([[1, 0.25, 0], [0, 0.75, 1]], np.float32),
        -seed,
    )
    batches = [a, b, a]
    expected = [_reference(batch, reduction, dtype, device) for batch in batches]
    sources = [[ember.Tensor(v, device) for v in batch] for batch in batches]
    data, target, upstream = (v.clone() for v in sources[0])
    loss_out = ember.Tensor.zeros(seed.shape, device=device)
    # Differentiable zero offsets let us replace both operands by device copy
    # between replays, without a host write to either parameter.
    p, q = (Parameter(np.zeros_like(x), device=device) for _ in range(2))
    opt = ember.optim.SGD([p, q], lr=0.125)

    def step():
        opt.zero_grad()
        tape = Tape(dtype=dtype)
        logits = tape.param(p) + tape.input(data)
        labels = tape.param(q) + tape.input(target)
        loss = bce(logits, labels, reduction=reduction)
        assert loss.shape == seed.shape and loss.device == data.device
        loss_out.copy_from(loss)
        (loss * tape.input(upstream)).sum().backward()

    def check(run):
        snapshots = []
        for batch in sources:
            for dst, src in zip((data, target, upstream), batch):
                dst.copy_from(src)
            run()
            snapshots.append(
                (loss_out.clone(), p.grad_tensor().clone(), q.grad_tensor().clone())
            )
        # No tape or intermediate needs to survive the capture. Read only
        # after all replays, so a host wait cannot hide scratch reuse.
        for snapshot, reference in zip(snapshots, expected):
            for value, want in zip(snapshot, reference):
                np.testing.assert_allclose(value.numpy(), want, rtol=1e-5, atol=2e-6)

    check(step)
    if device == "gpu":
        check(ember.capture(step).replay)


def test_target_only_and_parameter_step(device):
    x = np.array([[-1.5, 0, 2.0]], np.float32)
    t = np.array([[0.25, 0.75, 0.5]], np.float32)
    p = Parameter(x, device=device).requires_grad_(False)
    q = Parameter(t, device=device)
    tape = Tape()
    bce(p, tape.param(q)).backward()
    assert p.grad is None
    np.testing.assert_allclose(q.grad, -x / x.size)

    tape.reset()
    p.requires_grad_(True)
    opt = ember.optim.SGD([p, q], lr=0.125)
    opt.zero_grad()
    bce(tape.param(p), q, reduction="sum").backward()
    opt.step()
    np.testing.assert_allclose(p.numpy(), x - 0.125 * (1 / (1 + np.exp(-x)) - t))
    np.testing.assert_allclose(q.numpy(), t + 0.125 * x)
    if device == "cpu":
        assert gradcheck(bce, (x, t))


def test_saved_tensor_alias(device):
    tape = Tape()
    p = Parameter([1.0, -1.0], device=device)
    labels = ember.Tensor([0.25, 0.75], device)
    loss = bce(tape.param(p), labels)
    labels.copy_from([1.0, 0.0])
    with pytest.raises(Exception, match="modified after binary_cross_entropy"):
        loss.backward()
    assert p.grad is None


def test_invalid_calls_leave_tape_usable(device):
    raw = np.full((2, 3), 0.25, np.float32)
    data = ember.Tensor(raw, device)
    tape = Tape()
    old = tape.input(data)
    tape.reset()
    x = tape.input(data)
    with pytest.raises(ValueError, match="reset"):
        bce(x, old)
    with pytest.raises(ValueError, match="different tapes"):
        bce(Tape().input(data), x)
    with pytest.raises(Exception, match="reduction"):
        bce(x, x, reduction="batchmean")
    with pytest.raises(Exception, match="shape"):
        bce(x, raw[:, :1].copy())
    with pytest.raises(Exception, match="contiguous"):
        strided = x.permute(1, 0)
        bce(strided, strided)
    with pytest.raises(Exception, match="float32"):
        bce(x, ember.Tensor.zeros(raw.shape, dtype="int32", device=device))
    with pytest.raises(TypeError):
        bce(data, raw)
    with pytest.raises(TypeError):
        bce(x, x, pos_weight=raw)
    if device == "gpu":
        with pytest.raises(Exception, match="device"):
            bce(x, ember.Tensor(raw))
    assert bce(x, raw).item() == pytest.approx(bce(raw, raw))
    assert bce(raw, x).item() == pytest.approx(bce(raw, raw))
