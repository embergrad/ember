"""Padding, class weights, seeded rows and extreme scores. Checks each result."""

import numpy as np

import ember
import ember.nn.functional as F


def padding():
    # --8<-- [start:padding]
    logits = np.array(
        [[0.31, -1, 2], [-2, 3, 1], [1, 0.7, -1.2], [4, 1, -1]], dtype=np.float32
    )
    labels = np.array([2, -100, 0, -100])  # rows 1 and 3 are padding

    loss = F.cross_entropy(logits, labels, ignore_index=-100)
    kept = F.cross_entropy(logits[[0, 2]], labels[[0, 2]])
    np.testing.assert_allclose(loss, kept, rtol=1e-5)
    # --8<-- [end:padding]


def weights():
    # --8<-- [start:weights]
    logits = np.zeros((4, 3), dtype=np.float32)
    labels = np.array([2, -100, 0, -100])
    options = dict(weight=[1, 2, 4], ignore_index=-100, label_smoothing=0.2)

    rows = F.cross_entropy(logits, labels, reduction="none", **options)
    mean = F.cross_entropy(logits, labels, **options)
    np.testing.assert_allclose(
        rows, np.array([55, 0, 19, 0]) / 15 * np.log(3), rtol=1e-5
    )
    np.testing.assert_allclose(mean, rows.sum() / (4 + 1), rtol=1e-5)
    # --8<-- [end:weights]


def criterion_beside_model():
    images = np.random.default_rng(0).random((4, 8), dtype=np.float32)
    labels = [2, -100, 0, 1]
    ember.seed(0)
    # --8<-- [start:criterion]
    model = ember.nn.Linear(8, 3)
    criterion = ember.nn.CrossEntropyLoss(
        weight=ember.Tensor([1, 2, 4], dtype="float32"),
        ignore_index=-100,
        label_smoothing=0.1,
    )
    opt = ember.optim.SGD(model.parameters(), lr=0.1)
    tape = ember.autograd.Tape()
    losses = []
    for _ in range(3):
        opt.zero_grad()
        loss = criterion(model(tape.input(images)), labels)
        loss.backward()
        opt.step()
        losses.append(loss.item())
        tape.reset()
    # --8<-- [end:criterion]
    assert losses[0] > losses[1] > losses[2]
    assert set(model.state_dict(named=True)) == {"weight", "bias"}


def seeded_rows():
    # --8<-- [start:rows]
    tape = ember.autograd.Tape()
    x = tape.leaf(np.zeros((4, 3), dtype=np.float32))
    rows = F.cross_entropy(
        x,
        [2, -100, 0, -100],
        weight=ember.Tensor([1, 2, 4], dtype="float32"),
        ignore_index=-100,
        reduction="none",
        label_smoothing=0.2,
    )
    seeds = tape.input([2, -3, -0.5, 7])  # one factor per row
    (rows * seeds).sum().backward()

    expected = np.array([[104, 98, -202], [0, 0, 0], [10, -6.5, -3.5], [0, 0, 0]]) / 45
    np.testing.assert_allclose(x.grad, expected, rtol=1e-5)
    # --8<-- [end:rows]


def extreme_logits():
    # --8<-- [start:extreme]
    logits = [[1000, -1000], [20, 0]]
    rows = F.cross_entropy(logits, [1, 0], reduction="none")
    np.testing.assert_allclose(rows, [2000, np.log1p(np.exp(-20))], rtol=1e-5)
    # --8<-- [end:extreme]


def binary():
    # --8<-- [start:binary]
    tape = ember.autograd.Tape()
    x = tape.leaf([1000, -1000, 0])
    targets = tape.input([0, 1, 0.25])
    loss = F.binary_cross_entropy_with_logits(x, targets, reduction="none")
    np.testing.assert_allclose(loss.numpy(), [1000, 1000, np.log(2)], rtol=1e-6)
    loss.sum().backward()
    np.testing.assert_allclose(x.grad, [1, -1, 0.25], rtol=1e-6)
    # --8<-- [end:binary]


# --8<-- [start:log_softmax]
def log_softmax(x):
    """Log-probabilities of a tape value with scores [batch, classes]."""
    z = x - x.max(1, keepdim=True)
    return z - z.exp().sum(1, keepdim=True).log()


# --8<-- [end:log_softmax]


def nll():
    # --8<-- [start:nll]
    scores = np.array([[0.31, -1, 2], [1000, 999, -1000]], dtype=np.float32)
    results = []
    for loss_of in (lambda x, y: F.nll_loss(log_softmax(x), y), F.cross_entropy):
        tape = ember.autograd.Tape()
        x = tape.leaf(scores)
        loss = loss_of(x, [0, 1])
        loss.backward()
        results.append((loss.item(), x.grad))
    np.testing.assert_allclose(results[0][0], results[1][0], rtol=1e-5)
    np.testing.assert_allclose(results[0][1], results[1][1], atol=1e-6)
    # --8<-- [end:nll]


def nll_class():
    scores = np.array([[0.31, -1, 2], [-2, 3, 1]], dtype=np.float32)
    tape = ember.autograd.Tape()
    x = tape.input(scores)
    # --8<-- [start:nllloss]
    weight = ember.Tensor([1, 2, 4], dtype="float32")
    criterion = ember.nn.NLLLoss(weight=weight, ignore_index=-100)
    loss = criterion(log_softmax(x), [2, -100])
    # --8<-- [end:nllloss]
    expected = F.cross_entropy(scores[:1], [2])  # one row: its weight cancels
    np.testing.assert_allclose(loss.item(), expected, rtol=1e-5)


def huber():
    # --8<-- [start:huber]
    tape = ember.autograd.Tape()
    prediction = tape.leaf([0.5, 1.5, 3])
    target = tape.input([0, 0, 0])
    loss = F.huber_loss(prediction, target, reduction="none", delta=1.5)
    np.testing.assert_allclose(loss.numpy(), [0.125, 1.125, 3.375], rtol=1e-6)
    loss.sum().backward()
    np.testing.assert_allclose(prediction.grad, [0.5, 1.5, 1.5], rtol=1e-6)
    # --8<-- [end:huber]
    np.testing.assert_allclose(F.l1_loss([0.5, 1.5, 3], [0, 0, 5]), 4 / 3, rtol=1e-6)


def kl():
    # --8<-- [start:kl]
    target = np.array([[0, 0.5, 0.5], [0.125, 0.25, 0.625]], dtype=np.float32)
    tape = ember.autograd.Tape()
    x = tape.leaf(np.zeros((2, 3), dtype=np.float32))
    log_q = log_softmax(x)
    per_row = F.kl_div(log_q, tape.input(target), reduction="batchmean")
    per_element = F.kl_div(log_q, tape.input(target))
    np.testing.assert_allclose(per_row.item(), 3 * per_element.item(), rtol=1e-5)
    per_row.backward()
    np.testing.assert_allclose(x.grad, (1 / 3 - target) / 2, atol=1e-6)
    # --8<-- [end:kl]
    # The model gives each class 1/3, so each row costs ln(3) minus its entropy.
    p = target[target > 0].astype(np.float64)
    expected = (2 * np.log(3) + (p * np.log(p)).sum()) / 2
    np.testing.assert_allclose(per_row.item(), expected, rtol=1e-5)


def replayed():
    images = np.random.default_rng(0).random((4, 8), dtype=np.float32)
    batches = [[2, -100, 0, -100], [1, 2, -100, 0], [-100] * 4, [2, -100, 0, -100]]
    ember.seed(42)
    model = ember.nn.Linear(8, 3, device="gpu")
    opt = ember.optim.SGD(model.parameters(), lr=0.1)
    losses = []

    # --8<-- [start:capture]
    x = ember.Tensor(images, device="gpu")
    labels = ember.Tensor.zeros((4,), dtype="int64", device="gpu")
    weight = ember.Tensor([1, 2, 4], device="gpu", dtype="float32")
    loss_out = ember.Tensor.zeros((), device="gpu")
    tape = ember.autograd.Tape()

    def step():
        opt.zero_grad()
        loss = F.cross_entropy(
            model(tape.input(x)), labels, weight=weight, ignore_index=-100
        )
        loss.backward()
        opt.step()
        loss_out.copy_from(loss)
        tape.reset()

    graph = ember.capture(step)
    for batch in batches:  # the number of padded rows can change
        labels.copy_from(batch)
        graph.replay()
        losses.append(loss_out.item())
    # --8<-- [end:capture]

    # The same steps, eager on the CPU.
    ember.seed(42)
    model = ember.nn.Linear(8, 3)
    opt = ember.optim.SGD(model.parameters(), lr=0.1)
    weight = ember.Tensor([1, 2, 4], dtype="float32")
    expected = []
    for batch in batches:
        opt.zero_grad()
        loss = F.cross_entropy(
            model(tape.input(images)), batch, weight=weight, ignore_index=-100
        )
        loss.backward()
        opt.step()
        expected.append(loss.item())
        tape.reset()
    np.testing.assert_allclose(losses, expected, rtol=1e-5)
    assert np.isnan(losses[2])  # nothing to average, and no update


if __name__ == "__main__":
    examples = [
        padding,
        weights,
        criterion_beside_model,
        seeded_rows,
        extreme_logits,
        binary,
        nll,
        nll_class,
        huber,
        kl,
    ]
    if ember.gpu_count():
        examples.append(replayed)
    for example in examples:
        example()
        print("ok", example.__name__)
    if not ember.gpu_count():
        print("no GPU: skipped replayed")
