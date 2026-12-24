"""Upload mini-batches in groups and read their losses together. Needs a GPU.

Checks the losses, weights and optimizer state against groups of one, and
handles a learning-rate change, a partial mini-batch and a failed group.
"""

import numpy as np

import ember
import ember.nn.functional as F
from ember.optim.lr_scheduler import StepLR

BATCH = 32
data = np.random.default_rng(0)
images = data.random((5 * BATCH + 7, 8), dtype=np.float32)
labels = data.integers(0, 3, len(images), dtype=np.int32)


def build():
    ember.seed(42)
    model = ember.nn.Linear(8, 3, device="gpu")
    return model, ember.optim.Adam(model.parameters(), lr=0.01)


# --8<-- [start:step]
def make_grouped(model, opt, group_size):
    def make_step(x, y, loss_out):
        tape = ember.autograd.Tape()

        def step():
            opt.zero_grad()
            loss = F.cross_entropy(model(tape.input(x)), y)
            loss_out.copy_from(loss)
            tape.backward(loss)
            opt.step()
            tape.reset()

        return step

    inputs = [((8,), "float32"), ((), "int32")]
    return ember.data.GroupedStep(BATCH, inputs, make_step, group_size=group_size)


# --8<-- [end:step]


def epoch(group_size):
    model, opt = build()
    # --8<-- [start:run]
    grouped = make_grouped(model, opt, group_size)
    grouped.prepare()  # allocate and capture before timing starts

    count = len(images) // BATCH  # 5 whole mini-batches, 7 examples left over
    x = images[: count * BATCH].reshape(count, BATCH, 8)
    y = labels[: count * BATCH].reshape(count, BATCH)
    losses = []
    for start in range(0, count, group_size):
        stop = start + group_size
        losses.extend(grouped.run(x[start:stop], y[start:stop]))
    # --8<-- [end:run]

    # --8<-- [start:partial]
    tape = ember.autograd.Tape()
    opt.zero_grad()
    rest = ember.Tensor(images[count * BATCH :], device="gpu")
    loss = F.cross_entropy(model(tape.input(rest)), labels[count * BATCH :])
    losses.append(loss.item())
    tape.backward(loss)
    opt.step()
    tape.reset()
    # --8<-- [end:partial]
    return losses, model.state_dict(named=True), opt.state_dict()


def groups():
    single = epoch(1)
    pairs = epoch(2)
    assert len(pairs[0]) == 6
    np.testing.assert_array_equal(pairs[0], single[0])
    for actual, expected in zip(pairs[1:], single[1:]):
        for key, value in expected.items():
            np.testing.assert_array_equal(actual[key], value, err_msg=key)


def scheduled():
    x = images[: 5 * BATCH].reshape(5, BATCH, 8)
    y = labels[: 5 * BATCH].reshape(5, BATCH)
    results = []
    for group_size in (1, 2):
        model, opt = build()
        grouped = make_grouped(model, opt, group_size)
        # --8<-- [start:schedule]
        schedule = StepLR(opt, step_size=1, gamma=0.5)
        losses = []
        for first, last in [(0, 3), (3, 5)]:  # halve the rate after update 3
            for start in range(first, last, group_size):
                stop = min(start + group_size, last)
                losses.extend(grouped.run(x[start:stop], y[start:stop]))
            schedule.step()
        # --8<-- [end:schedule]
        assert opt.param_groups[0]["lr"] == 0.0025
        results.append((losses, model.state_dict(named=True)))
    np.testing.assert_array_equal(results[0][0], results[1][0])
    for key, value in results[0][1].items():
        np.testing.assert_array_equal(results[1][1][key], value)


def stale():
    """Restoring the optimizer invalidates the captured update."""
    model, opt = build()
    grouped = make_grouped(model, opt, 2)
    x = images[: 2 * BATCH].reshape(2, BATCH, 8)
    y = labels[: 2 * BATCH].reshape(2, BATCH)
    grouped.run(x, y)
    opt.load_state_dict(opt.state_dict())
    before = model.weight.numpy()
    # --8<-- [start:error]
    try:
        losses = grouped.run(x, y)
    except ember.data.GroupedStepError as error:
        print(error.submitted, "updates submitted, losses:", error.losses)
        print("cause:", error.__cause__)
        # --8<-- [end:error]
        assert error.submitted == 0 and len(error.losses) == 0
    else:
        raise AssertionError(f"replayed a stale update: {losses}")
    np.testing.assert_array_equal(model.weight.numpy(), before)
    make_grouped(model, opt, 2).run(x, y)


if __name__ == "__main__":
    if ember.gpu_count():
        for example in (groups, scheduled, stale):
            example()
            print("ok", example.__name__)
    else:
        print("no GPU: skipped every example")
