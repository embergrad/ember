"""Activations with options, on views and in a replayed step. Checks each result."""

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


def silu():
    # --8<-- [start:silu]
    tape = ember.autograd.Tape()
    x = tape.leaf([-2, 0, 2])
    y = F.silu(x)
    np.testing.assert_allclose(y.numpy(), [-0.2384058, 0, 1.7615942], rtol=1e-5)
    y.sum().backward()
    np.testing.assert_allclose(x.grad, [-0.0907842, 0.5, 1.0907842], rtol=1e-5)
    # --8<-- [end:silu]


def leaky_relu():
    # --8<-- [start:leaky_relu]
    tape = ember.autograd.Tape()
    x = tape.leaf([-2, 0, 3])
    y = F.leaky_relu(x, negative_slope=0.1)
    np.testing.assert_allclose(y.numpy(), [-0.2, 0, 3], rtol=1e-6)
    y.sum().backward()
    np.testing.assert_allclose(x.grad, [0.1, 0.1, 1], rtol=1e-6)
    # --8<-- [end:leaky_relu]


def elu():
    # --8<-- [start:elu]
    tape = ember.autograd.Tape()
    x = tape.leaf([-20, -1, 0, 3])
    y = F.elu(x, alpha=2)
    np.testing.assert_allclose(y.numpy(), [-2, -1.264241, 0, 3], rtol=1e-5)
    y.sum().backward()
    np.testing.assert_allclose(x.grad, [4.122307e-9, 0.7357589, 2, 1], rtol=1e-5)
    # --8<-- [end:elu]


def softplus():
    # --8<-- [start:softplus]
    tape = ember.autograd.Tape()
    x = tape.leaf([-1, 0, 1, 2])
    y = F.softplus(x, beta=2, threshold=2)
    np.testing.assert_allclose(
        y.numpy(), [0.0634640, 0.3465736, 1.0634640, 2], rtol=1e-5
    )
    y.sum().backward()
    np.testing.assert_allclose(x.grad, [0.1192029, 0.5, 0.8807971, 1], rtol=1e-5)
    # --8<-- [end:softplus]
    np.testing.assert_array_equal(F.softplus([100], threshold=100), [100])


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
    for layer, function in [
        (nn.SiLU(), F.silu),
        (
            nn.LeakyReLU(negative_slope=0.1),
            lambda x: F.leaky_relu(x, negative_slope=0.1),
        ),
        (nn.ELU(alpha=2), lambda x: F.elu(x, alpha=2)),
        (nn.Softplus(beta=2), lambda x: F.softplus(x, beta=2)),
    ]:
        np.testing.assert_array_equal(layer(x), function(x))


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


def other_views():
    """The window of view() for the other activations, against their slopes."""
    data = (np.arange(24, dtype=np.float32).reshape(4, 6) - 11) / 4
    factors = np.array([[2, -3], [-0.5, 0.25], [7, 1.5]], dtype=np.float32)
    inside = data[1:3, 1:4].astype(np.float64)
    sigmoid = 1 / (1 + np.exp(-inside))
    slopes = {
        "silu": sigmoid * (1 + inside * (1 - sigmoid)),
        "leaky_relu": np.where(inside > 0, 1, 0.01),
        "elu": np.where(inside > 0, 1, np.exp(inside)),
        "softplus": sigmoid,
    }
    for name, slope in slopes.items():
        tape = ember.autograd.Tape()
        x = tape.leaf(data)
        y = getattr(F, name)(x.slice(1, 1, 2, 3).permute(1, 0))
        (y * tape.input(factors)).sum().backward()
        expected = np.zeros((4, 6))
        expected[1:3, 1:4] = slope * factors.T
        np.testing.assert_allclose(x.grad, expected, rtol=1e-5, atol=2e-6)
        assert (x.grad[expected == 0] == 0).all(), name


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

    # --8<-- [start:silu_tail]
    np.testing.assert_allclose(F.silu([-20]), [-4.122307e-8], rtol=1e-5)
    np.testing.assert_allclose(F.softplus([-20]), [2.061154e-9], rtol=1e-5)
    # --8<-- [end:silu_tail]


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
    examples = [
        gelu_forms,
        silu,
        leaky_relu,
        elu,
        softplus,
        layers,
        view,
        other_views,
        small_values,
    ]
    if ember.gpu_count():
        examples.append(replayed)
    for example in examples:
        example()
        print("ok", example.__name__)
    if not ember.gpu_count():
        print("no GPU: skipped replayed")
