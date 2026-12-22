"""GELU in both forms, on a view and in a replayed step. Checks each result."""

import math

import numpy as np

import ember
import ember.nn.functional as F
from ember import nn


@np.vectorize
def gelu_slope(x):
    """The derivative of exact GELU in double precision."""
    density = math.exp(-x * x / 2) / math.sqrt(2 * math.pi)
    return math.erfc(-x / math.sqrt(2)) / 2 + x * density


def gelu_forms():
    # --8<-- [start:gelu]
    x = np.array([-2, -1, 0, 1, 2], dtype=np.float32)
    exact = F.gelu(x)
    approximate = F.gelu(x, approximate="tanh")
    np.testing.assert_allclose(
        exact, [-0.0455003, -0.1586553, 0, 0.8413447, 1.9544997], rtol=1e-5
    )
    np.testing.assert_allclose(
        approximate, [-0.0454023, -0.1588080, 0, 0.8411920, 1.9545977], rtol=1e-5
    )
    # --8<-- [end:gelu]


def layers():
    # --8<-- [start:layer]
    model = nn.Sequential(
        nn.Linear(6, 16),
        nn.GELU(approximate="tanh"),
        nn.Linear(16, 1),
    )
    # --8<-- [end:layer]
    x = np.random.default_rng(0).random((4, 6), dtype=np.float32) - 0.5
    expected = model[2](F.gelu(model[0](x), approximate="tanh"))
    np.testing.assert_array_equal(model(x), expected)
    assert len(model.parameters()) == 4  # GELU adds none


def view():
    # --8<-- [start:view]
    data = (np.arange(24, dtype=np.float32).reshape(4, 6) - 11) / 4
    factors = np.array([[2, -3], [-0.5, 0.25], [7, 1.5]], dtype=np.float32)

    tape = ember.autograd.Tape()
    x = tape.leaf(data)
    window = x.slice(1, 1, 2, 3).permute(1, 0)  # rows 1-2, columns 1-3, transposed
    y = F.gelu(window)
    (y * tape.input(factors)).sum().backward()

    expected = np.zeros((4, 6))
    expected[1:3, 1:4] = gelu_slope(data[1:3, 1:4]) * factors.T
    np.testing.assert_allclose(x.grad, expected, rtol=1e-5, atol=2e-6)
    assert (x.grad[expected == 0] == 0).all()  # exact zeros outside the window
    # --8<-- [end:view]
    assert (expected == 0).sum() == 18


def small_values():
    # --8<-- [start:tail]
    tape = ember.autograd.Tape()
    x = tape.leaf([-6, -5])
    y = F.gelu(x)
    np.testing.assert_allclose(y.numpy(), [-5.919526e-9, -1.433258e-6], rtol=1e-5)
    y.sum().backward()
    np.testing.assert_allclose(x.grad, [-3.546871e-8, -7.146946e-6], rtol=1e-5)

    y = F.gelu([-6, -5], approximate="tanh")
    np.testing.assert_allclose(y, [-8.439647e-11, -2.291796e-7], rtol=1e-5)
    # --8<-- [end:tail]


def replayed():
    batches = np.random.default_rng(0).random((3, 4, 8), dtype=np.float32) * 4 - 2

    def build(device):
        ember.seed(42)
        model = nn.Sequential(
            nn.Linear(8, 16, device=device), nn.GELU(), nn.Linear(16, 1, device=device)
        )
        return model, ember.optim.SGD(model.parameters(), lr=0.1)

    model, opt = build("gpu")
    losses = []

    # --8<-- [start:capture]
    x = ember.Tensor.zeros((4, 8), device="gpu")
    loss_out = ember.Tensor.zeros((), device="gpu")
    tape = ember.autograd.Tape()

    def step():
        opt.zero_grad()
        y = model(tape.input(x))  # Linear, GELU, Linear
        loss = (y * y).mean()
        loss.backward()
        opt.step()
        loss_out.copy_from(loss)
        tape.reset()

    graph = ember.capture(step)
    for batch in batches:
        x.copy_from(batch)
        graph.replay()
        losses.append(loss_out.item())
    # --8<-- [end:capture]

    # The same steps, eager on the CPU.
    model, opt = build("cpu")
    expected = []
    for batch in batches:
        opt.zero_grad()
        y = model(tape.input(batch))
        loss = (y * y).mean()
        loss.backward()
        opt.step()
        expected.append(loss.item())
        tape.reset()
    np.testing.assert_allclose(losses, expected, rtol=1e-4)
    assert len(set(losses)) == 3  # each replay read its own batch


if __name__ == "__main__":
    examples = [gelu_forms, layers, view, small_values]
    if ember.gpu_count():
        examples.append(replayed)
    for example in examples:
        example()
        print("ok", example.__name__)
    if not ember.gpu_count():
        print("no GPU: skipped replayed")
