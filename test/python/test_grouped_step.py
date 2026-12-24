"""Grouped uploads must preserve every individual Adam update."""

import numpy as np
import pytest

import ember
from ember.data import GroupedStep, GroupedStepError
from ember.optim.lr_scheduler import StepLR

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
    return model, opt, build_step(model, opt, **kwargs)


def build_step(model, opt, **kwargs):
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

    return GroupedStep(4, SPECS, make_step, **kwargs)


def run(step, x, y, size):
    groups = [
        step.run(x[i : i + size], y[i : i + size]) for i in range(0, len(x), size)
    ]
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


def test_invalid_configuration():
    for size in (0, -1, True, 1.5, 2**62):
        with pytest.raises((TypeError, ValueError)):
            GroupedStep(size, SPECS, None)
        with pytest.raises((TypeError, ValueError)):
            GroupedStep(4, SPECS, None, group_size=size)
    for inputs in ([], [((0,), "float32")], [((), "float64")]):
        with pytest.raises(ValueError):
            GroupedStep(4, inputs, None)
    with pytest.raises(ValueError, match="GPU"):
        GroupedStep(4, SPECS, None, device="cpu")


@GPU
@pytest.mark.parametrize("count", [1, 2, 16, 17])
def test_prefix_and_reuse(count):
    x, y = batches(count)
    baseline, control, direct = training()
    model, opt, grouped = training(group_size=16, device="cuda:0")
    for a, b in ((x, y), (x[::-1], 1 - y[::-1])):
        expected = run(direct, a, b, 1)
        actual = run(grouped, a, b, 16)
        assert actual.tobytes() == expected.tobytes()
        same(model.state_dict(), baseline.state_dict())
        same(opt.state_dict(), control.state_dict())
    assert int(opt.state_dict()["step.0"]) == count * 2


@GPU
def test_reentry_and_validation_before_copy(monkeypatch):
    x, y = batches(2)

    def make_step(a, b, out):
        with pytest.raises(RuntimeError, match="active"):
            step.prepare()
        with pytest.raises(RuntimeError, match="active"):
            step.run(x, y)
        return lambda: out.copy_from(a[0, 0])

    step = GroupedStep(4, SPECS, make_step, group_size=2)
    step.prepare()
    with monkeypatch.context() as patch:
        patch.setattr(ember.Tensor, "copy_from", lambda *_: pytest.fail("early copy"))
        with pytest.raises(TypeError):
            step.run(x, y.astype(np.float32))
        with pytest.raises(ValueError):
            step.run(x, y[:1])
    np.testing.assert_array_equal(step.run(x, y), x[:, 0, 0])


@GPU
@pytest.mark.parametrize("drain_fails", [False, True])
def test_failure_after_second_submission(monkeypatch, drain_fails):
    x, y = batches(5)
    baseline, control, direct = training()
    expected = run(direct, x[:2], y[:2], 1)
    model, opt, grouped = training(group_size=5)
    grouped.prepare()
    copy = ember.Tensor.copy_from
    saves = 0
    fault = RuntimeError("failed to save scalar")

    def fail_second_save(dst, src):
        nonlocal saves
        if dst.shape == ():
            saves += 1
            if saves == 2:
                raise fault
        copy(dst, src)

    def fail_drain(stream):
        raise RuntimeError("unknown completion")

    with monkeypatch.context() as patch:
        patch.setattr(ember.Tensor, "copy_from", fail_second_save)
        if drain_fails:
            patch.setattr(ember.gpu.Stream, "synchronize", fail_drain)
        with pytest.raises(GroupedStepError) as caught:
            grouped.run(x, y)
    error = caught.value
    assert error.__cause__ is fault
    assert error.submitted == int(opt.state_dict()["step.0"]) == 2
    same(model.state_dict(), baseline.state_dict())
    same(opt.state_dict(), control.state_dict())
    if drain_fails:
        assert error.losses is None
        with pytest.raises(RuntimeError, match="restore"):
            grouped.run(x, y)
    else:
        # The caller, not the helper, decides whether to run the remainder.
        rest = grouped.run(x[2:], y[2:])
        assert error.losses.flags.owndata
        assert error.losses.tobytes() == expected.tobytes()
        assert rest.tobytes() == run(direct, x[2:], y[2:], 1).tobytes()
        same(opt.state_dict(), control.state_dict())


@GPU
@pytest.mark.parametrize("interrupt", [None, "replay", "drain"])
def test_third_replay_rejected(monkeypatch, interrupt):
    x, y = batches(5)
    _, _, direct = training()
    expected = run(direct, x[:2], y[:2], 1)
    _, opt, grouped = training(group_size=5)
    replay = ember.StepGraph.replay
    attempts = 0

    def reject_third(graph):
        nonlocal attempts
        attempts += 1
        if attempts == 3:
            if interrupt == "replay":
                raise KeyboardInterrupt
            raise RuntimeError("launch rejected")
        replay(graph)

    def interrupted(stream):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(ember.StepGraph, "replay", reject_third)
        if interrupt == "drain":
            patch.setattr(ember.gpu.Stream, "synchronize", interrupted)
        failure = KeyboardInterrupt if interrupt else GroupedStepError
        with pytest.raises(failure) as caught:
            grouped.run(x, y)
    assert attempts == 3 and int(opt.state_dict()["step.0"]) == 2
    if interrupt:
        with pytest.raises(RuntimeError, match="restore"):
            grouped.run(x, y)
    else:
        assert caught.value.submitted == 2
        assert caught.value.losses.tobytes() == expected.tobytes()


@GPU
def test_split_at_tick_and_restore(tmp_path):
    x, y = batches(5)
    baseline, control, direct = training()
    schedule = StepLR(control, 2, 0.5)
    model, opt, grouped = training(group_size=4)
    ticks = StepLR(opt, 2, 0.5)
    for start in (0, 2, 4):
        a, b = x[start : start + 2], y[start : start + 2]
        assert grouped.run(a, b).tobytes() == run(direct, a, b, 1).tobytes()
        k = start + len(a)
        if k % 2 == 0:
            ticks.step()
            schedule.step()
        same(model.state_dict(), baseline.state_dict())
        same(opt.state_dict(), control.state_dict())
        same(ticks.state_dict(step=k), schedule.state_dict(step=k))
        if k == 4:
            assert ticks.get_last_lr() == [0.01]
            ember.checkpoint.save(tmp_path / "model.npz", model, opt, step=k)
            np.savez(tmp_path / "lr.npz", **ticks.state_dict(step=k))
            model, opt, grouped = training(group_size=4)
            ticks = StepLR(opt, 2, 0.5)
            grouped.prepare()
            assert ember.checkpoint.load(tmp_path / "model.npz", model, opt) == k
            with np.load(tmp_path / "lr.npz", allow_pickle=False) as state:
                ticks.load_state_dict(state, step=k)
            with pytest.raises(GroupedStepError) as caught:
                grouped.run(x[4:], y[4:])
            assert "recapture" in str(caught.value.__cause__)
            assert caught.value.submitted == 0 and not caught.value.losses.size
            grouped = build_step(model, opt, group_size=4)
