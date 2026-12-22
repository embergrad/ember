"""Check Huber's two transition points and the runtime delta."""

import numpy as np
import pytest

from ember.autograd import Tape, gradcheck
from ember.nn.functional import huber_loss


@pytest.mark.parametrize("delta", [1.0, 1.5, 0.25])
def test_huber_loss_gradients(delta):
    # Samples just inside, on and just outside each transition.
    r = delta * np.array([[-1.125, -1, -0.875], [0.875, 1, 1.125]], np.float32)
    t = np.array([[1, -2, 0.5], [0, 3, -1]], np.float32)
    x = t + r
    seed = np.array([[2, -3, -0.5], [7, 1.5, -1]], np.float32)
    clipped = np.clip(r, -delta, delta)
    expected = clipped * (r - 0.5 * clipped)
    values = huber_loss(input=x, target=t, reduction="none", delta=delta)
    assert values.dtype == np.float32 and values.shape == x.shape
    np.testing.assert_array_equal(values, expected)
    assert huber_loss(x, t, reduction="sum", delta=delta) == expected.sum()
    assert huber_loss(x, t, delta=delta) == pytest.approx(expected.mean())
    if delta == 1:
        assert huber_loss(x, t) == huber_loss(x, t, delta=delta)
    tape = Tape()
    a, b = tape.leaf(x), tape.leaf(t)
    y = huber_loss(a, b, reduction="none", delta=delta)
    (y * tape.input(seed)).sum().backward()
    np.testing.assert_array_equal(a.grad, clipped * seed)
    np.testing.assert_array_equal(b.grad, -clipped * seed)
    assert gradcheck(lambda u, v: huber_loss(u, v, delta=delta), (x[:, ::2], t[:, ::2]))


@pytest.mark.parametrize("delta", [0, -1, np.nan, np.inf, -np.inf, 1e-60, 1e60])
def test_invalid_delta_leaves_tape_usable(delta):
    tape = Tape()
    x, t = tape.leaf(2.0), tape.input(0.5)
    with pytest.raises(Exception, match="delta"):
        huber_loss(x, t, delta=delta)
    with pytest.raises(Exception, match="delta"):
        huber_loss(2.0, 0.5, delta=delta)
    loss = huber_loss(x, t)
    assert loss.shape == () and loss.item() == 1.0
    loss.backward()
    assert x.grad.item() == 1.0
