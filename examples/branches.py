"""Use one value in two branches, detach one, and train in mixed precision."""

import numpy as np

import ember
import ember.nn.functional as F


def scalar():
    # --8<-- [start:scalar]
    def gradient(detach_first=False, detach_second=False):
        p = ember.nn.Parameter([2.0])
        tape = ember.autograd.Tape()
        h = tape.param(p) * tape.input([3.0])  # shared by both branches
        first = h.detach() if detach_first else h
        second = h.detach() if detach_second else h
        loss = (2 * first - 5 * second).sum()
        loss.backward()
        assert loss.item() == -18  # detach never changes the loss
        return p.grad.item()

    assert gradient() == -9  # 2 * 3 - 5 * 3
    assert gradient(detach_second=True) == 6  # 2 * 3
    assert gradient(detach_first=True) == -15  # -5 * 3
    # --8<-- [end:scalar]


# --8<-- [start:model]
class Probed(ember.nn.Module):
    """A classifier with a second head that only observes the encoder."""

    def __init__(self, device):
        self.encoder = ember.nn.Linear(8, 16, device=device)
        self.head = ember.nn.Linear(16, 3, device=device)
        self.probe = ember.nn.Linear(16, 2, device=device)

    def forward(self, x):
        h = F.silu(self.encoder(x))
        return self.head(h), self.probe(h.detach())


# --8<-- [end:model]


def batches(count):
    rng = np.random.default_rng(1)
    images = rng.standard_normal((count, 32, 8), dtype=np.float32)
    classes = rng.integers(0, 3, (count, 32), dtype=np.int32)
    return images, classes, (images.sum(2) > 0).astype(np.int32)


def encoder_gradient():
    """The probe's loss leaves the encoder's gradient unchanged."""
    images, classes, signs = (a[0] for a in batches(1))
    grads = []
    for with_probe in (True, False):
        ember.seed(42)
        model = Probed("cpu")
        tape = ember.autograd.Tape()
        scores, probe = model(tape.input(images))
        loss = F.cross_entropy(scores, classes)
        if with_probe:
            loss = loss + F.cross_entropy(probe, signs)
        loss.backward()
        grads.append(model.encoder.weight.grad)
        assert (model.probe.weight.grad is not None) == with_probe
    np.testing.assert_array_equal(grads[0], grads[1])
    assert np.abs(grads[0]).max() > 0


def train(device, dtype, captured=False, count=20):
    images, classes, signs = batches(count)
    ember.seed(42)
    # --8<-- [start:train]
    model = Probed(device)
    opt = ember.optim.Adam(model.parameters(), lr=0.01)
    x = ember.Tensor.zeros((32, 8), device=device)
    y = ember.Tensor.zeros((32,), dtype="int32", device=device)
    sign = ember.Tensor.zeros((32,), dtype="int32", device=device)
    loss_out = ember.Tensor.zeros((), device=device)
    tape = ember.autograd.Tape(dtype)  # "float32" or "bfloat16"

    def step():
        opt.zero_grad()
        scores, probe = model(tape.input(x))
        loss = F.cross_entropy(scores, y) + F.cross_entropy(probe, sign)
        loss_out.copy_from(loss)
        tape.backward(loss)
        opt.step()
        tape.reset()

    # --8<-- [end:train]
    update = ember.capture(step).replay if captured else step
    losses = []
    for i in range(count):
        x.copy_from(images[i])
        y.copy_from(classes[i])
        sign.copy_from(signs[i])
        update()
        losses.append(loss_out.item())
    weights = model.state_dict(named=True)
    assert all(w.dtype == np.float32 for w in weights.values())
    return np.array(losses), weights


def mixed_precision():
    full, _ = train("cpu", "float32")
    mixed, _ = train("cpu", "bfloat16")
    assert np.isfinite(mixed).all() and not np.array_equal(full, mixed)
    np.testing.assert_allclose(mixed, full, rtol=0.03)


def replayed():
    for dtype in ("float32", "bfloat16"):
        eager, eager_weights = train("gpu", dtype)
        replay, replay_weights = train("gpu", dtype, captured=True)
        np.testing.assert_array_equal(replay, eager)
        for name, weight in eager_weights.items():
            np.testing.assert_array_equal(replay_weights[name], weight)


if __name__ == "__main__":
    examples = [scalar, encoder_gradient, mixed_precision]
    if ember.gpu_count():
        examples.append(replayed)
    for example in examples:
        example()
        print("ok", example.__name__)
    if not ember.gpu_count():
        print("no GPU: skipped replayed")
