"""Compare plateau history and rates against live torch on the host."""

from std.math import nan
from std.memory import bitcast
from std.python import Python
from std.testing import assert_equal, assert_raises, assert_true

from ember import gpu_count
from ember.nn import ParamRef
from ember.optim import SGD
from ember.optim.lr_plateau import ReduceLROnPlateau
from ember.optim.state import _OPTIM_TEST
from ember.tensor import Device, StepGraph
from test.mojo.lr_scheduler_test import _capture, _parameter
from test.utils.test_results import TensorTestResults


def _check(device: Device, replay: Bool, mut results: TensorTestResults) raises:
    var p = _parameter(device)
    var q = _parameter(device)
    var opt = SGD[DType.float32]([ParamRef(p), ParamRef(q)], lr=0.1)
    opt.set_groups([1, 1], [Float32(0.1), Float32(0.25)])
    opt.set_group_lr_exact(0, 0.1)
    var floors: List[Float64] = [0.02, 0.1]
    var s = ReduceLROnPlateau(
        opt, patience=1, cooldown=2, factor=0.4, min_lr=floors.copy()
    )
    var reference = Python.evaluate(
        "lambda t: t.optim.lr_scheduler.ReduceLROnPlateau(t.optim.SGD("
        "[dict(params=[t.zeros(1)], lr=r) for r in (0.1, 0.25)]), "
        "patience=1, cooldown=2, factor=0.4, min_lr=[0.02, 0.1])"
    )(Python.import_module("torch"))
    var graph = Optional[StepGraph]()
    if replay:
        graph = _capture(opt)
    var x = Float32(0)
    var y = Float32(0)
    var metrics: List[Float64] = [
        1,
        1,
        nan[DType.float64](),
        0.5,
        0.5,
        0.6,
        0.6,
        0.6,
    ]
    for metric in metrics:
        var rates = reference.get_last_lr()
        for i in range(2):
            assert_equal(
                bitcast[DType.uint64](opt.group_lr_exact(i)),
                bitcast[DType.uint64](Float64(py=rates[i])),
            )
        if replay:
            graph.value().replay()
        else:
            opt.step()
        x -= Float32(Float64(py=rates[0]))
        y -= Float32(Float64(py=rates[1]))
        results.assert_close(
            Float64(p.value.cpu().load(0)), Float64(x), "first", rtol=0, atol=0
        )
        results.assert_close(
            Float64(q.value.cpu().load(0)), Float64(y), "second", rtol=0, atol=0
        )
        if _OPTIM_TEST and replay and s.last_epoch == 2:
            opt._groups._fail_after = 1
            with assert_raises(contains="injected"):
                s.step(opt, metric)
            assert_equal(s.num_bad_epochs, 1)
            assert_equal(s.cooldown_counter, 0)
            s.recover(opt)
        else:
            s.step(opt, metric)
        _ = reference.step(metric)
        assert_equal(s.best(), Float64(py=reference.best))
        assert_equal(s.num_bad_epochs, Int(py=reference.num_bad_epochs))
        assert_equal(s.cooldown_counter, Int(py=reference.cooldown_counter))
    assert_true(s.get_last_lr() == floors)
    var saved = opt.state_dict()
    var state = s.state_dict(opt, step=19)
    var resumed = ReduceLROnPlateau(
        opt, patience=1, cooldown=2, factor=0.4, min_lr=floors^
    )
    opt.load_state_dict(saved)
    resumed.load_state_dict(opt, state, step=19)
    assert_equal(resumed.cooldown_counter, 1)
    resumed.step(opt, 0.7)
    assert_equal(resumed.num_bad_epochs, 0)
    assert_equal(resumed.best(), Float64(0.5))
    state.integers[4] = 2
    with assert_raises():
        resumed.load_state_dict(opt, state, step=19)
    assert_equal(resumed.last_epoch, 9)
    opt.set_group_lr_exact(0, 0.25)
    var high = ReduceLROnPlateau(
        opt,
        mode="max",
        factor=0.5,
        patience=0,
        threshold=0.5,
        threshold_mode="abs",
        eps=0.125,
    )
    high.step(opt, 1)
    high.step(opt, 1.5)
    assert_equal(high.best(), Float64(1))
    assert_equal(opt.group_lr_exact(0), Float64(0.25))


def lr_plateau_test() raises:
    _ = Python.import_module("builtins").exec(
        "import sys; sys.modules['triton'] = None", Python.dict()
    )
    print(
        "Plateau GPU count:",
        gpu_count(),
        "torch",
        Python.import_module("torch").__version__,
    )
    var results = TensorTestResults()
    _check(Device.cpu(), False, results)
    if gpu_count():
        _check(Device.gpu(), False, results)
        _check(Device.gpu(), True, results)
        comptime if _OPTIM_TEST:
            print("Passed plateau enqueue failure recovery")
        else:
            print("Skipped plateau enqueue failure (requires -D EMBER_OPTIM_TEST=1)")
    else:
        print("Skipped plateau replay (no GPU)")
    results.print_summary()
    if results.failed:
        raise Error("unexpected ReduceLROnPlateau update")


def main() raises:
    lr_plateau_test()
