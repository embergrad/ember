"""Warm restarts at fractional and rounded boundaries against live torch."""

from std.python import Python
from std.testing import assert_equal, assert_raises, assert_true

from ember import gpu_count
from ember.optim.lr_restarts import CosineAnnealingWarmRestarts
from ember.optim.state import _OPTIM_TEST
from ember.tensor import Device
from test.mojo.lr_decay_test import _bits, _graph, _optimizer, _torch_opt
from test.mojo.lr_scheduler_test import _parameter
from test.utils.test_results import TensorTestResults


def _restarts(
    device: Device,
    replay: Bool,
    first: Int,
    mult: Int,
    ticks: List[Float64],
    mut results: TensorTestResults,
) raises:
    var p = _parameter(device)
    var q = _parameter(device)
    var opt = _optimizer(p, q)
    with assert_raises():
        _ = CosineAnnealingWarmRestarts(opt, 0)
    with assert_raises():
        _ = CosineAnnealingWarmRestarts(opt, 1, 0)
    var s = CosineAnnealingWarmRestarts(opt, first, mult, 0.0123)
    var other = _torch_opt()
    var api = Python.import_module("torch.optim.lr_scheduler")
    var reference = api.CosineAnnealingWarmRestarts(other, first, mult, 0.0123)
    var graph = _graph(opt, replay)
    var x = Float32(0)
    var y = Float32(0)
    with assert_raises():
        s.step(opt, Float64(-1))
    for i in range(len(ticks)):
        _bits(s.get_last_lr(), reference)
        _bits(opt._rates(), reference)
        if i == 1:
            opt.set_group_lr_exact(1, 0.123456789)
            other.param_groups[1]["lr"] = 0.123456789
        if replay:
            graph.value().replay()
        else:
            opt.step()
        x -= Float32(Float64(py=other.param_groups[0]["lr"]))
        y -= Float32(Float64(py=other.param_groups[1]["lr"]))
        results.assert_close(
            Float64(p.value.cpu().load(0)), Float64(x), "first", 0, 0
        )
        results.assert_close(
            Float64(q.value.cpu().load(0)), Float64(y), "second", 0, 0
        )
        _ = other.step()
        if ticks[i] < 0:
            s.step(opt)
            _ = reference.step()
        else:
            s.step(opt, ticks[i])
            _ = reference.step(ticks[i])
        assert_equal(s.last_epoch, Int(py=reference.last_epoch))
        assert_equal(s.T_i, Int(py=reference.T_i))
        var state = s.state_dict(opt, step=i + 1)
        assert_equal(state.floats[1], Float64(py=reference.T_cur))
        if i == 1 or i == 5:
            var saved = opt.state_dict()
            state.integers[2] = 0
            with assert_raises():
                s.load_state_dict(opt, state, step=i + 1)
            state.integers[2] = Int(py=reference.T_i)
            s.step(opt, Float64(0))
            opt.load_state_dict(saved)
            s.load_state_dict(opt, state, step=i + 1)
            graph = _graph(opt, replay)
    _bits(s.get_last_lr(), reference)


def _recovery() raises:
    var p = _parameter(Device.gpu())
    var q = _parameter(Device.gpu())
    var opt = _optimizer(p, q)
    var s = CosineAnnealingWarmRestarts(opt, 3, 2)
    s.step(opt, Float64(2.5))
    var before = s.get_last_lr()
    opt._groups._fail_after = 1
    with assert_raises(contains="injected"):
        s.step(opt)
    assert_equal(s.last_epoch, 2)
    assert_equal(s.T_i, 3)
    assert_true(s.get_last_lr() == before)
    s.recover(opt)
    assert_equal(s.last_epoch, 3)
    assert_equal(s.T_i, 6)
    assert_equal(s.state_dict(opt, step=8).floats[1], Float64(0.5))


def _cycles(
    device: Device, replay: Bool, mut results: TensorTestResults
) raises:
    _restarts(
        device, replay, 1, 10, [-1, 1.5, -1, 11, 110.5, 111, -1, -1], results
    )
    _restarts(device, replay, 1, 10, [-1, 111.00000000000001, -1], results)
    _restarts(device, replay, 1, 2, [-1, 2.9999999999999996, -1], results)
    _restarts(
        device, replay, 3, 1, [-1, 2.75, -1, 6, 7.125, -1, 0.5, -1], results
    )
    _restarts(
        device, replay, 3, 2, [-1, 2.5, -1, 8.5, -1, 9, 1.25, -1], results
    )


def lr_restarts_test() raises:
    var results = TensorTestResults()
    _cycles(Device.cpu(), False, results)
    if gpu_count():
        _cycles(Device.gpu(), False, results)
        _cycles(Device.gpu(), True, results)
        comptime if _OPTIM_TEST:
            _recovery()
            print("Passed restart enqueue failure recovery")
        else:
            print("Skipped restart enqueue failure (requires -D EMBER_OPTIM_TEST=1)")
    else:
        print("Skipped restart eager GPU and replay (no GPU)")
    results.print_summary()
    assert_true(results.failed == 0)


def main() raises:
    lr_restarts_test()
