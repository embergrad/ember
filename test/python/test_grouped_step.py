"""Grouped uploads must preserve every individual Adam update."""

import numpy as np
import pytest

import ember
from ember.data import GroupedStep

GPU = pytest.mark.skipif(not ember.gpu_count(), reason="requires a GPU")
SPECS = [((3,), "float32"), ((), "int32")]


def batches(count):
    rng = np.random.default_rng(42)
    return (
        rng.standard_normal((count, 4, 3)).astype(np.float32),
        rng.integers(2, size=(count, 4), dtype=np.int32),
    )


def training(**kwargs):
    model = ember.nn.Linear(3, 2, device="gpu")
    model.weight.assign(np.arange(6, dtype=np.float32).reshape(2, 3) / 8)
    model.bias.assign(np.array([[0.25, -0.5]], np.float32))
    opt = ember.optim.Adam(model.parameters(), lr=0.02)

    def make_step(x, y, out):
        tape = ember.autograd.Tape()

        def update():
            opt.zero_grad()
            loss = ember.nn.functional.cross_entropy(model(tape.input(x)), y)
            tape.backward(loss)
            opt.step()
            out.copy_from(loss)
            tape.reset()

        return update

    return model, opt, GroupedStep(4, SPECS, make_step, **kwargs)


def run(step, x, y, size):
    groups = [step.run(x[i : i + size], y[i : i + size]) for i in range(0, len(x), size)]
    for losses in groups:
        assert losses.dtype == np.float32 and losses.flags.owndata
    return np.concatenate(groups)


def same(left, right):
    assert left.keys() == right.keys()
    for key, value in left.items():
        assert value.dtype == right[key].dtype and value.shape == right[key].shape
        assert value.tobytes() == right[key].tobytes(), key


def test_empty_and_invalid_groups_do_not_prepare():
    step = GroupedStep(4, SPECS, lambda *_: pytest.fail("unexpected capture"))
    empty = step.run(*batches(0))
    assert empty.shape == (0,) and empty.dtype == np.float32 and empty.flags.owndata
    x, y = batches(1)
    for args in [(), (x,), (x, y, y), batches(2), (x, y[:0]), (x, y[:, :-1])]:
        with pytest.raises(ValueError):
            step.run(*args)
    with pytest.raises(TypeError):
        step.run(x, y.astype(np.int64))


@GPU
def test_two_two_one(monkeypatch):
    x, y = batches(5)
    baseline, control, direct = training()
    expected = run(direct, x, y, 1)
    model, opt, grouped = training(group_size=2)
    grouped.prepare()
    assert int(opt.state_dict()["step.0"]) == 0
    calls = []

    def track(method):
        def counted(obj, *args):
            calls.append((method.__name__, getattr(obj, "shape", None)))
            return method(obj, *args)

        return counted

    with monkeypatch.context() as patch:
        patch.setattr(ember.StepGraph, "replay", track(ember.StepGraph.replay))
        patch.setattr(ember.Tensor, "numpy", track(ember.Tensor.numpy))
        patch.setattr(ember.Tensor, "item", track(ember.Tensor.item))
        patch.setattr("ember.data._grouped.capture", track(ember.capture))
        grouped.prepare()
        actual = run(grouped, x, y, 2)
    replay = [("replay", None)]
    assert calls == (replay * 2 + [("numpy", (2,))]) * 2 + replay + [("numpy", (1,))]
    assert actual.shape == (5,) and actual.tobytes() == expected.tobytes()
    assert int(opt.state_dict()["step.0"]) == int(opt.state_dict()["step.1"]) == 5
    same(model.state_dict(), baseline.state_dict())
    same(opt.state_dict(), control.state_dict())
