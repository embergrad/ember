"""Step lifetime, saved storage, gradient controls and numerical checks."""

import numpy as np
import pytest

import ember
from ember.autograd import Tape, gradcheck


@pytest.fixture(params=["cpu", "gpu"])
def device(request):
    if request.param == "gpu" and not ember.gpu_count():
        pytest.skip("GPU unavailable")
    return request.param


def test_accumulate_and_reset(device):
    p = ember.nn.Parameter(np.array([2.0, 3.0]), device=device)
    tape = Tape()
    for step in (1, 2):
        x = tape.param(p)
        loss = (x * x + x).sum()
        loss.backward()
        with pytest.raises(Exception, match="already ran"):
            loss.backward()
        np.testing.assert_array_equal(p.grad, np.array([5, 7]) * step)
        tape.reset()
        tape.param(p)
        with pytest.raises(ValueError, match="reset"):
            x.sum()
        with pytest.raises(ValueError, match="different tapes"):
            Tape().backward(tape.param(p))


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_dense_product_retains_rounded_seed_and_accumulates(device, dtype):
    torch = pytest.importorskip("torch")
    a = np.array([1.25, -3, 7, 0, 2.5, -0.5], np.float32)
    b = np.array([-2, 4, 0.5, 3, -1.5, 8], np.float32)
    p, q = (ember.nn.Parameter(x, device=device) for x in (a, b))
    tape = Tape(dtype)
    for step in (1, 2):
        y = (tape.param(p) * tape.param(q)).retain()
        y.mean().backward()
        # Round the sixth to the tape type *before* each multiplication.
        seed = torch.full((6,), 1 / 6, dtype=getattr(torch, dtype))
        np.testing.assert_array_equal(y.grad, seed.float().numpy())
        for param, other in ((p, b), (q, a)):
            grad = seed * torch.tensor(other, dtype=seed.dtype)
            np.testing.assert_array_equal(param.grad, step * grad.float().numpy())
        tape.reset()


def test_saved_alias_and_unreachable_branch(device):
    data = ember.Tensor(np.ones((3, 4), dtype=np.float32), device=device)
    p = ember.nn.Parameter(np.ones((2, 2)), device=device)
    tape = Tape()
    x = tape.param(p)
    y = tape.input(data).slice(1, 1, 2, 2)
    loss = (x * y).sum()
    other = x.sum()
    data.permute(1, 0).copy_from(np.zeros((4, 3), dtype=np.float32))
    with pytest.raises(Exception, match="modified"):
        loss.backward()
    assert p.grad is None and loss.grad is None
    other.backward()
    np.testing.assert_array_equal(p.grad, np.ones((2, 2)))


def test_views_against_torch(device):
    torch = pytest.importorskip("torch")
    a = np.arange(20, dtype=np.float32).reshape(4, 5) / 10
    tape = Tape()
    p = ember.nn.Parameter(a, device=device)
    x = tape.param(p)
    y = x.slice(1, 1, 3, 3).unsqueeze(-1).permute(-1, 1, 0).squeeze(0)
    z = y.contiguous().view(1, -1).clone().reshape(3, 3).T
    ((y * z).sum() + y.mean()).backward()
    ref = torch.tensor(a, requires_grad=True)
    v = ref[1:, 1:4].T
    ((v * v.T).sum() + v.mean()).backward()
    np.testing.assert_allclose(p.grad, ref.grad.numpy(), atol=1e-6)


def test_overlapping_slices_and_empty(device):
    tape = Tape()
    p = ember.nn.Parameter(np.ones((3, 3)), device=device)
    x = tape.param(p)
    loss = x.slice(0, 0, 2, 3).sum() + x.slice(1, 0, 2, 3).sum()
    (loss + x.slice(3, 0, 0, 3).sum()).backward()
    np.testing.assert_array_equal(p.grad, np.array([[1] * 3, [2] * 3, [1] * 3]))


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
@pytest.mark.parametrize(
    "rows,cols", [(257, 1), (33, 64), (31, 1025), (32, 16384), (32, 16385)]
)
def test_slice_gradient_scatter(device, dtype, rows, cols):
    base = np.ones((rows + 3, cols + 4), np.float32)
    p = ember.nn.Parameter(base, device=device)
    opt = ember.optim.SGD([p], lr=0.125)
    tape = Tape(dtype)
    weights = np.arange(rows * cols, dtype=np.float32).reshape(cols, rows) % 97 - 48
    seed = ember.Tensor(weights, device=device)

    def step():
        tape.reset()
        opt.zero_grad()
        x = tape.param(p)
        y = x.slice(2, 1, rows, cols).permute(1, 0)
        other = x.slice(1, 2, rows, cols)
        ((y * tape.input(seed)).sum() + other.sum()).backward()

    def check(w):
        seed.copy_from(w)
        run()
        expected = np.zeros_like(base)
        expected[2 : rows + 2, 1 : cols + 1] = w.T
        expected[1 : rows + 1, 2 : cols + 2] += 1
        np.testing.assert_array_equal(p.grad.view(np.uint32), expected.view(np.uint32))

    run = step
    check(weights)
    if device == "gpu":
        run = ember.capture(step).replay
        check(-weights + 1)
        check(weights)


def test_detach_and_no_grad(device):
    tape = Tape()
    p = ember.nn.Parameter(np.array([2.0, 3.0]), device=device)
    x = tape.param(p)
    with pytest.raises(LookupError):
        with ember.no_grad():
            with ember.no_grad():
                y = x * x
            assert not y.requires_grad and not y.sum().requires_grad
            raise LookupError
    assert x.requires_grad and not x.detach().requires_grad
    (x * x.detach() + y).sum().backward()
    np.testing.assert_array_equal(p.grad, [2, 3])


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_frozen_layer_still_propagates(device, dtype):
    layer = ember.nn.Linear(3, 2, device=device)
    layer.weight.assign(np.ones((2, 3)))
    layer.requires_grad_(False)
    tape = Tape(dtype=dtype)
    p = ember.nn.Parameter(np.ones((1, 3)), device=device)
    layer(tape.param(p)).sum().backward()
    np.testing.assert_array_equal(p.grad, [[2, 2, 2]])
    assert all(not q.requires_grad and q.grad is None for q in layer.parameters())
    tape.reset()
    layer.requires_grad_()
    layer(tape.param(p)).sum().backward()
    assert layer.weight.grad is not None
    layer.requires_grad_(False)
    assert layer.weight.grad is None


def test_gradcheck():
    a = np.array([[0.2, 0.3], [0.4, -0.5]], dtype=np.float32)
    assert gradcheck(lambda x, y: (x.T * y).tanh().mean(), (a, a))
    assert gradcheck(lambda x: x.permute(1, 0).sum(), a)

    def wrong(x):
        return (x * x.detach()).sum()

    assert not gradcheck(wrong, a, raise_exception=False)
    with pytest.raises(AssertionError, match="input 0"):
        gradcheck(wrong, a)
    with pytest.raises(ValueError, match="scalar"):
        gradcheck(lambda x: x, a)
    with pytest.raises(ValueError, match="eps"):
        gradcheck(lambda x: x.sum(), a, eps=0)


def test_assign_rejected_before_gradient_writes(device):
    p = ember.nn.Parameter(np.array([1.0, 2.0]), device=device)
    tape = Tape()
    x = tape.param(p)
    loss = (x * x).sum()
    p.assign(np.array([2.0, 4.0]))
    with pytest.raises(Exception, match="modified"):
        loss.backward()
    assert p.grad is None


def test_strided_alias_and_asymmetric_permutation(device):
    a = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    p = ember.nn.Parameter(a, device=device)
    tape = Tape()
    y = tape.param(p).permute(2, 0, 1).view()
    weights = np.arange(24, dtype=np.float32).reshape(4, 2, 3)
    (y * tape.input(ember.Tensor(weights, device=device))).sum().backward()
    np.testing.assert_array_equal(p.grad, weights.transpose(1, 2, 0))
