"""Two-group scheduler parity and paired checkpoint tests."""

import math

import numpy as np
import pytest

import ember
from ember.optim import SGD
from ember.optim.lr_scheduler.lr_decay import ExponentialLR, MultiStepLR
from test_lr_scheduler import _build, _same

MODES = [("cpu", False), ("gpu", False), ("gpu", True)]


def _bits(actual, expected):
    np.testing.assert_array_equal(
        np.array(actual, np.float64).view(np.uint64),
        np.array(expected, np.float64).view(np.uint64),
    )


def _reference(cls, kwargs):
    torch = pytest.importorskip("torch")
    opt = torch.optim.SGD(
        [{"params": [torch.zeros(1)], "lr": lr} for lr in (0.1, 0.25)]
    )
    return getattr(torch.optim.lr_scheduler, cls.__name__)(opt, **kwargs)


def _live(cls, kwargs, device, replay, ticks=(None,) * 15):
    if device == "gpu" and not ember.gpu_count():
        pytest.skip("GPU")
    ref = _reference(cls, kwargs)
    model, opt, update = _build(SGD, device)
    s = cls(opt, **kwargs)
    run = ember.capture(update).replay if replay else update
    expected = [p.numpy().copy() for p in model.parameters()]
    for i, epoch in enumerate(ticks):
        assert s.last_epoch == ref.last_epoch
        s.get_last_lr().clear()
        _bits(s.get_last_lr(), ref.get_last_lr())
        _bits(opt._opt.rates(), ref.get_last_lr())
        if hasattr(ref, "T_cur"):
            assert s.T_i == ref.T_i
            _bits(s.T_cur, ref.T_cur)
        if i in (1, 3):
            opt.param_groups[1]["lr"] = ref.optimizer.param_groups[1]["lr"] = (
                0.123456789
            )
        run()
        for p, value, group in zip(
            model.parameters(), expected, ref.optimizer.param_groups
        ):
            value -= np.float32(group["lr"])
            np.testing.assert_array_equal(p.numpy(), value)
        ref.optimizer.step()
        if epoch is None:
            ref.step()
            s.step()
        else:
            ref.step(epoch)
            s.step(epoch)
    _bits(s.get_last_lr(), ref.get_last_lr())
    if not hasattr(ref, "T_cur"):
        for epoch in (0, 1, 3, 6, 9):
            with pytest.warns(UserWarning, match="epoch"):
                ref.step(epoch)
            calls = s._progress.calls
            s._advance(epoch, explicit=True)
            assert s._progress.calls == calls
            _bits(s.get_last_lr(), ref.get_last_lr())


def _resume(tmp_path, cls, kwargs, device, replay, ticks, kind):
    if device == "gpu" and not ember.gpu_count():
        pytest.skip("GPU")
    model, opt, update = _build(SGD, device, momentum=0.5)
    s = cls(opt, **kwargs)
    run = ember.capture(update).replay if replay else update
    for epoch in ticks:
        run()
        if epoch is None:
            s.step()
        else:
            s.step(epoch)
    opt.param_groups[1]["lr"] = 0.123456789
    state = s.state_dict(step=17)
    assert state["kind"] == kind
    checkpoint, sidecar = tmp_path / "run.npz", tmp_path / "lr.npz"
    ember.checkpoint.save(checkpoint, model, opt, step=17)
    np.savez(sidecar, **state)
    other, fresh, update = _build(SGD, device, momentum=0.5)
    resumed = cls(fresh, **kwargs)
    k = ember.checkpoint.load(checkpoint, other, fresh)
    with np.load(sidecar, allow_pickle=False) as saved:
        with pytest.raises(ValueError):
            resumed.load_state_dict(saved, step=k + 1)
        with pytest.raises(ValueError):
            resumed.load_state_dict({**saved, "calls": np.array(0, np.int64)}, step=k)
        resumed.load_state_dict(saved, step=k)
    after = ember.capture(update).replay if replay else update
    for _ in range(2):
        _bits(opt._opt.rates(), fresh._opt.rates())
        _bits(s.get_last_lr(), resumed.get_last_lr())
        run()
        after()
        _same(model.state_dict(), other.state_dict())
        _same(opt.state_dict(), fresh.state_dict())
        s.step()
        resumed.step()
        k += 1
        _same(s.state_dict(step=k), resumed.state_dict(step=k))


@pytest.mark.parametrize("device,replay", MODES)
@pytest.mark.parametrize(
    "cls,kwargs,kind",
    [
        (MultiStepLR, dict(milestones=[0, 3, 3, 0, 6, 3], gamma=0.9), 2),
        (ExponentialLR, dict(gamma=0.9), 3),
    ],
)
def test_decay(tmp_path, device, replay, cls, kwargs, kind):
    _live(cls, kwargs, device, replay)
    for count in (2, 3):
        _resume(tmp_path, cls, kwargs, device, replay, [None] * count, kind)


def test_milestone_order_round_trip_preserves_multiplicity():
    _, opt, _ = _build(SGD)
    original = MultiStepLR(opt, [6, 3, 3], gamma=0.5)
    original.step()
    original.step()
    state = original.state_dict(step=2)
    np.testing.assert_array_equal(state["milestones"], [3, 3, 6])
    with pytest.raises(ValueError, match="milestones"):
        MultiStepLR(opt, [3, 6, 6], gamma=0.5).load_state_dict(state, step=2)
    resumed = MultiStepLR(opt, [3, 3, 6], gamma=0.5)
    resumed.load_state_dict(state, step=2)
    resumed.step()
    assert resumed.last_epoch == 3
    assert opt._opt.rates() == [0.025, 0.0625]


def test_decay_validation_and_empty_milestones():
    _, opt, _ = _build(SGD)
    for bad in (-1, math.inf, math.nan, True):
        with pytest.raises(ValueError):
            MultiStepLR(opt, [0], bad)
        with pytest.raises(ValueError):
            ExponentialLR(opt, bad)
    for bad in (-1, 1.5, True, 2**63):
        with pytest.raises(ValueError):
            MultiStepLR(opt, [0, bad])
    s = MultiStepLR(opt, [], 0.0)
    s.step()
    assert s.get_last_lr() == [0.1, 0.25]
    s = ExponentialLR(opt, 0.9)
    for _ in range(3):
        s.step()
    assert s.get_last_lr()[0] == 0.07290000000000002
    with pytest.raises(ValueError):
        ExponentialLR(opt, 0.8).load_state_dict(s.state_dict(step=8), step=8)


def test_last_representable_call_does_not_wrap():
    _, opt, _ = _build(SGD)
    s = ExponentialLR(opt, 0.9)
    state = s.state_dict(step=8)
    state["calls"] = np.array(2**63 - 1, np.int64)
    state["last_epoch"] = np.array(2**63 - 2, np.int64)
    s.load_state_dict(state, step=8)
    with pytest.raises(ValueError, match="call count"):
        s.step()
    _same(state, s.state_dict(step=8))
