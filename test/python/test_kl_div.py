"""KL divergence from probabilities and log-probabilities."""

import numpy as np
import pytest

import ember
from ember.autograd import Tape, gradcheck
from ember.nn import functional as F


@pytest.mark.parametrize("log_target", [False, True])
def test_kl_div_gradients(log_target):
    x = np.log(np.array([[0.5, 0.25, 0.25], [0.2, 0.5, 0.3]], np.float32))
    p = np.array([[0.25, 0.25, 0.5], [0.125, 0.25, 0.625]], np.float32)
    t = np.log(p) if log_target else p
    seed = np.array([[2, -3, -0.5], [7, 1.5, -1]], np.float32)
    gap = np.log(p.astype(np.float64)) - x
    expected = p * gap
    values = F.kl_div(input=x, target=t, log_target=log_target, reduction="none")
    assert values.dtype == np.float32 and values.shape == x.shape
    np.testing.assert_allclose(values, expected, atol=1e-7)
    total = F.kl_div(x, t, log_target=log_target, reduction="sum")
    assert isinstance(total, float) and total == pytest.approx(expected.sum())
    assert F.kl_div(x, t, log_target=log_target) == pytest.approx(total / 6)
    batch = F.kl_div(x, t, log_target=log_target, reduction="batchmean")
    assert batch == pytest.approx(total / 2)
    tape = Tape()
    a, b = tape.leaf(x), tape.leaf(t)
    y = F.kl_div(a, b, log_target=log_target, reduction="none")
    (y * tape.input(seed)).sum().backward()
    np.testing.assert_allclose(a.grad, -seed * p, atol=1e-7)
    dt = seed * (gap + 1) * (p if log_target else 1)
    np.testing.assert_allclose(b.grad, dt, atol=1e-6)
    assert gradcheck(lambda u, v: F.kl_div(u, v, log_target=log_target), (x, t))


@pytest.mark.parametrize("log_target", [False, True])
def test_kl_div_zero_mass(log_target):
    torch = pytest.importorskip("torch")
    x = np.array([-2.1, -0.25], np.float32)
    t = np.array([-np.inf, 0] if log_target else [0, 1], np.float32)
    seed = np.array([2, -3], np.float32)
    a, b = (torch.tensor(v, requires_grad=True) for v in (x, t))
    ref = torch.nn.functional.kl_div(a, b, reduction="none", log_target=log_target)
    ref.backward(torch.tensor(seed))
    tape = Tape()
    u, v = tape.leaf(x), tape.leaf(t)
    loss = F.kl_div(u, v, reduction="none", log_target=log_target)
    values = loss.numpy()
    (loss * tape.input(seed)).sum().backward()
    for actual, want in zip((values, u.grad, v.grad), (ref.detach(), a.grad, b.grad)):
        np.testing.assert_array_equal(actual, want.numpy())
    assert np.isnan(values[0]) if log_target else values[0] == 0
    assert u.grad[0] == 0 and np.isnan(v.grad[0])


@pytest.mark.parametrize("device", ["cpu", "gpu"])
@pytest.mark.parametrize("offset", [0, 1000])
def test_kl_div_from_logits(device, offset):
    torch = pytest.importorskip("torch")
    if device == "gpu" and not ember.gpu_count():
        pytest.skip("requires a GPU")
    logits = np.array([[1.25, -1, 0], [0, 1, 0.25]], np.float32)
    logits += np.array([[offset], [-offset]], np.float32)
    p = np.array([[0, 0.5, 0.5], [0.25, 0.5, 0.25]], np.float32)
    param = ember.nn.Parameter(logits, device=device)
    tape = Tape()
    x = tape.param(param)
    z = x - x.max(1, keepdim=True)
    log_p = z - z.exp().sum(1, keepdim=True).log()
    loss = F.kl_div(log_p, p, reduction="batchmean")
    loss.backward()
    ref = torch.tensor(logits, requires_grad=True)
    expected = torch.nn.functional.kl_div(
        ref.log_softmax(1), torch.tensor(p), reduction="batchmean"
    )
    expected.backward()
    assert loss.item() == pytest.approx(expected.item(), abs=1e-6)
    np.testing.assert_allclose(param.grad, ref.grad.numpy(), atol=1e-6)
