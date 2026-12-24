"""Shared fixture for branch parity, checkpoint and grouped-step tests."""

import numpy as np

import ember
import ember.nn.functional as F


WEIGHTS = (
    np.array([[3, -5, 2], [4, 1, -6], [-2, 3, 5], [1, -4, -3]], np.float32) / 8,
    np.array([[1, -1, 2, -2]], np.float32) / 8,
    np.array([[3, 2, -1, -5], [-3, 5, 2, 1], [1, -4, 6, -2]], np.float32) / 8,
    np.array([[2, -1, 1]], np.float32) / 8,
)
LEFT = np.array([[1, -0.5, 1.5, -1], [-1, 0.5, 1, 2]], np.float32)
RIGHT = np.array([[-0.25, 1.5, -1, 0.5], [1.5, -1, -0.5, -1]], np.float32)


def batches(count):
    """Return prefixes of one deterministic sequence, independent of model RNG."""
    rng = np.random.default_rng(57)
    xs = rng.integers(-8, 9, (count, 2, 3)).astype(np.float32) / 8
    ys = (np.arange(count, dtype=np.int32)[:, None] + [1, 0]) % 3
    return xs, ys.astype(np.int32)


class Classifier(ember.nn.Module):
    def __init__(self, device):
        self.hidden = ember.nn.Linear(3, 4, device=device)
        self.output = ember.nn.Linear(4, 3, device=device)
        self.register_buffer("left", ember.Tensor(LEFT, device=device))
        self.register_buffer("right", ember.Tensor(RIGHT, device=device))
        self.detach = None
        for p, w in zip(self.parameters(), WEIGHTS, strict=True):
            p.assign(w)

    def forward(self, inputs):
        x, left, right = inputs
        h = F.silu(self.hidden(x))
        a = h.detach() if self.detach == "left" else h
        b = h.detach() if self.detach == "right" else h
        return self.output(a * left + b * right)


def build(kind, device="cpu", dtype="float32"):
    """Pass ember.optim.SGD or Adam. Tick StepLR(2, 0.5) every two updates."""
    model = Classifier(device)
    opt = kind(
        [{"params": model.hidden.parameters()}, {"params": model.output.parameters(), "lr": 0.02}],
        lr=0.1,
        **({"momentum": 0.9} if kind is ember.optim.SGD else {}),
    )

    def make_step(x, y, loss, *, scores=None):
        tape = ember.autograd.Tape(dtype)

        def step():
            opt.zero_grad()
            logits = model((tape.input(x), tape.input(model.left), tape.input(model.right)))
            if scores is not None:
                scores.copy_from(logits)
            value = F.cross_entropy(logits, y)
            loss.copy_from(value)
            tape.backward(value)
            opt.step()
            tape.reset()

        return step

    return model, opt, make_step
