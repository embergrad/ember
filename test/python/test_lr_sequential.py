"""SequentialLR boundary rates, child selection and paired checkpoint resume."""

import numpy as np
import pytest

import ember
from ember.optim import SGD, lr_scheduler
from test_lr_scheduler import FAULT_INJECTION, _build, _same


def _warmup(api, opt, restart=False):
    first = api.LinearLR(opt, start_factor=0.2, total_iters=3)
    if restart:
        second = api.CosineAnnealingWarmRestarts(opt, T_0=2, T_mult=2, eta_min=0.003)
    else:
        second = api.CosineAnnealingLR(opt, T_max=3, eta_min=0.003)
    return api.SequentialLR(opt, schedulers=[first, second], milestones=[3])


@pytest.mark.parametrize(
    "device,replay", [("cpu", False), ("gpu", False), ("gpu", True)]
)
@pytest.mark.parametrize("restart", [False, True])
def test_warmup_boundaries(device, replay, restart):
    if device == "gpu" and not ember.gpu_count():
        pytest.skip("GPU")
    torch = pytest.importorskip("torch")
    model, opt, update = _build(SGD, device)
    ref = torch.optim.SGD([{"params": [torch.zeros(1)], "lr": r} for r in (0.1, 0.25)])
    s = _warmup(lr_scheduler, opt, restart)
    reference = _warmup(torch.optim.lr_scheduler, ref, restart)
    run = ember.capture(update).replay if replay else update
    expected = [p.numpy().copy() for p in model.parameters()]
    for t in range(12):
        rates = reference.get_last_lr()
        s.get_last_lr().clear()
        assert s.last_epoch == t
        assert np.array(s.get_last_lr()).tobytes() == np.array(rates).tobytes()
        assert opt._opt.rates() == rates
        for child, ref_child in zip(s._schedulers, reference._schedulers):
            assert child.last_epoch == ref_child.last_epoch
            assert child.get_last_lr() == ref_child.get_last_lr()
            if not restart:
                assert child._progress.calls == ref_child._step_count
        run()
        for p, value, rate in zip(model.parameters(), expected, rates):
            value -= np.float32(rate)
            np.testing.assert_array_equal(p.numpy(), value)
        ref.step()
        reference.step()
        s.step()


def test_zero_and_repeated_milestones():
    _, opt, _ = _build(SGD)
    calls = []

    def callback(index):
        def factor(epoch):
            calls.append((index, epoch))
            return 1 + index + epoch

        return lr_scheduler.LambdaLR(opt, [factor, lambda t: 1 + index + t])

    children = [callback(i) for i in range(4)]
    calls.clear()
    s = lr_scheduler.SequentialLR(opt, children, [0, 2, 2])
    assert calls == [(1, 0)]
    assert [c.last_epoch for c in children] == [-1, 0, -1, -1]
    assert s.get_last_lr() == [0.2, 0.5]
    s.step()
    opt.lr = 0.75
    s.step()
    assert s.get_last_lr() == [0.4, 1.0]
    assert [c.last_epoch for c in children] == [-1, 1, -1, 0]
    assert children[3]._progress.calls == 1
    assert calls == [(1, 0), (1, 1), (3, 0)]


def test_reject_invalid_composition_before_reset():
    _, opt, _ = _build(SGD)
    _, other, _ = _build(SGD)
    first = lr_scheduler.LambdaLR(opt, lambda t: 0.5)
    second = lr_scheduler.StepLR(opt, 1)
    wrong = lr_scheduler.StepLR(other, 1)
    plateau = lr_scheduler.ReduceLROnPlateau(opt)
    cycle = lr_scheduler.OneCycleLR(opt, 0.2, total_steps=10, cycle_momentum=False)
    before = opt._opt.rates()
    for children, milestones in [
        ([], []),
        ([first, wrong], [1]),
        ([first, plateau], [1]),
        ([first, cycle], [1]),
        ([first, first], [1]),
        ([first, second], []),
        ([first, second], [-1]),
        ([first, second], [1.5]),
        ([first, second, lr_scheduler.StepLR(opt, 2)], [2, 1]),
    ]:
        with pytest.raises((TypeError, ValueError)):
            lr_scheduler.SequentialLR(opt, children, milestones)
        assert opt._opt.rates() == before
        assert first.last_epoch == second.last_epoch == 0


def test_validate_every_child_before_restoring():
    _, opt, _ = _build(SGD)
    s = _warmup(lr_scheduler, opt)
    s.step()
    state = s.state_dict(step=12)
    for key, bad in [
        ("active", 1),
        ("milestones", [2]),
        ("child.1.T_max", 4),
        ("child.1.last_epoch", 0),
        ("child.1.initialized", np.uint8(1)),
        ("child.1.bases", [0.1, 0.5]),
        ("child.0.last", [0.1, 0.5]),
        ("child.0.calls", 1),
        ("child.2.kind", 1),
    ]:
        with pytest.raises(ValueError):
            s.load_state_dict({**state, key: np.array(bad)}, step=12)
        _same(state, s.state_dict(step=12))


@pytest.mark.parametrize("epoch", [1, 6])
def test_restart_position_matches_local_epoch(epoch):
    _, opt, _ = _build(SGD)
    s = _warmup(lr_scheduler, opt, restart=True)
    for _ in range(epoch):
        s.step()
    state = s.state_dict(step=epoch)
    for key in ("child.1.T_i", "child.1.T_cur"):
        with pytest.raises(ValueError, match="phase"):
            s.load_state_dict({**state, key: np.array(state[key] + 1)}, step=epoch)
        _same(state, s.state_dict(step=epoch))


def _callback_switch():
    _, opt, _ = _build(SGD, "gpu")
    calls = []
    first = lr_scheduler.StepLR(opt, 1)
    second = lr_scheduler.LambdaLR(opt, lambda t: calls.append(t) or 0.5)
    s = lr_scheduler.SequentialLR(opt, [first, second], [1])
    calls.clear()
    return opt, s, first, second, calls


@pytest.mark.skipif(not ember.gpu_count(), reason="GPU")
def test_capture_rejected_before_switch():
    _, s, _, _, calls = _callback_switch()
    before = s.state_dict(step=0)
    with pytest.raises(Exception, match="capture"):
        ember.capture(s.step)
    assert calls == []
    _same(before, s.state_dict(step=0))


@FAULT_INJECTION
@pytest.mark.skipif(not ember.gpu_count(), reason="GPU")
def test_failed_switch_preserves_both_children():
    opt, s, first, second, calls = _callback_switch()
    opt._opt._fail_after(1)
    with pytest.raises(Exception, match="injected"):
        s.step()
    assert (s.last_epoch, first.last_epoch, second.last_epoch) == (0, 0, -1)
    s.recover()
    assert (s.last_epoch, first.last_epoch, second.last_epoch) == (1, 0, 0)
    assert s.get_last_lr() == second.get_last_lr() == [0.05, 0.125]
    assert calls == [0, 0]


@pytest.mark.parametrize("ticks", [2, 3, 6])
@pytest.mark.parametrize(
    "device,replay", [("cpu", False), ("gpu", False), ("gpu", True)]
)
@pytest.mark.parametrize("restart", [False, True])
def test_resume_on_both_sides(tmp_path, ticks, device, replay, restart):
    if device == "gpu" and not ember.gpu_count():
        pytest.skip("GPU")
    model, opt, update = _build(SGD, device, momentum=0.75)
    s = _warmup(lr_scheduler, opt, restart)
    run = ember.capture(update).replay if replay else update
    for _ in range(ticks):
        run()
        s.step()
    path, sidecar = tmp_path / "run.npz", tmp_path / "schedule.npz"
    ember.checkpoint.save(path, model, opt, step=ticks)
    np.savez(sidecar, **s.state_dict(step=ticks))
    clone, fresh, next_update = _build(SGD, device, momentum=0.75)
    resumed = _warmup(lr_scheduler, fresh, restart)
    k = ember.checkpoint.load(path, clone, fresh)
    with np.load(sidecar, allow_pickle=False) as data:
        resumed.load_state_dict(data, step=k)
    if replay:
        next_update = ember.capture(next_update).replay
    for _ in range(4):
        assert s.get_last_lr() == resumed.get_last_lr()
        assert opt._opt.rates() == fresh._opt.rates()
        run()
        next_update()
        _same(model.state_dict(), clone.state_dict())
        _same(opt.state_dict(), fresh.state_dict())
        s.step()
        resumed.step()
        k += 1
        _same(s.state_dict(step=k), resumed.state_dict(step=k))
