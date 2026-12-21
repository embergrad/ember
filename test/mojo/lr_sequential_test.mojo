"""Composition on two unequal groups, including the handoff update."""

from std.memory import bitcast
from std.python import Python
from std.testing import assert_equal, assert_raises, assert_true

from ember import gpu_count
from ember.nn import ParamRef
from ember.optim import (
    CosineAnnealingLR,
    CosineAnnealingWarmRestarts,
    LambdaLR,
    LinearLR,
    LRScheduler,
    SequentialLR,
    SGD,
    StepLR,
)
from ember.optim.state import _OPTIM_TEST
from ember.tensor import Device, StepGraph
from test.mojo.lr_scheduler_test import _capture, _parameter
from test.utils.test_results import TensorTestResults


def _warmup(mut opt: SGD[DType.float32], restart: Bool) raises -> SequentialLR:
    var children = List[LRScheduler]()
    children.append(LRScheduler(LinearLR(opt, start_factor=0.2, total_iters=3)))
    if restart:
        children.append(
            LRScheduler(CosineAnnealingWarmRestarts(opt, 2, 2, 0.003))
        )
    else:
        children.append(
            LRScheduler(CosineAnnealingLR(opt, T_max=3, eta_min=0.003))
        )
    return SequentialLR(opt, children^, [3])


def _check(
    device: Device, replay: Bool, restart: Bool, mut results: TensorTestResults
) raises:
    var p = _parameter(device)
    var q = _parameter(device)
    var opt = SGD[DType.float32]([ParamRef(p), ParamRef(q)], lr=0.1)
    opt.set_groups([1, 1], [Float32(0.1), Float32(0.25)])
    opt.set_group_lr_exact(0, 0.1)
    var s = _warmup(opt, restart)
    var torch = Python.import_module("torch")
    var reference = Python.evaluate(
        "lambda t,r: (lambda o,lr: lr.SequentialLR(o, ["
        "lr.LinearLR(o, start_factor=0.2, total_iters=3), "
        "lr.CosineAnnealingWarmRestarts(o, 2, 2, 0.003) if r else "
        "lr.CosineAnnealingLR(o, T_max=3, eta_min=0.003)], [3]))("
        "t.optim.SGD([dict(params=[t.zeros(1)], lr=r) for r in (0.1, 0.25)]), "
        "t.optim.lr_scheduler)"
    )(torch, restart)
    var graph = Optional[StepGraph]()
    if replay:
        graph = _capture(opt)
    var x = Float32(0)
    var y = Float32(0)
    for epoch in range(12):
        if epoch == 2 or epoch == 3 or epoch == 6:
            var saved = opt.state_dict()
            var snapshot = s.state_dict(opt, step=epoch)
            s = _warmup(opt, restart)
            opt.load_state_dict(saved)
            s.load_state_dict(opt, snapshot, step=epoch)
            if restart:
                snapshot.children[1][].floats[1] += 1
                with assert_raises():
                    s.load_state_dict(opt, snapshot, step=epoch)
            if replay:
                graph = _capture(opt)
        var rates = reference.get_last_lr()
        assert_equal(s.last_epoch, epoch)
        assert_true(s.get_last_lr() == opt._rates())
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
        if _OPTIM_TEST and replay and (epoch == 2 or (restart and epoch == 4)):
            opt._groups._fail_after = 1
            with assert_raises(contains="injected"):
                s.step(opt)
            assert_equal(s.last_epoch, epoch)
            s.recover(opt)
        else:
            s.step(opt)
        _ = reference.optimizer.step()
        _ = reference.step()


def _half(epoch: Int) raises -> Float64:
    return 0.5 + Float64(epoch)


def _zero() raises:
    var p = _parameter(Device.cpu())
    var opt = SGD[DType.float32]([ParamRef(p)], lr=0.25)
    var other = SGD[DType.float32]([ParamRef(p)], lr=0.25)
    var wrong = List[LRScheduler]()
    wrong.append(LRScheduler(StepLR(other, 1)))
    with assert_raises():
        _ = SequentialLR(opt, wrong^, [])
    var children = List[LRScheduler]()
    children.append(LRScheduler(StepLR(opt, 1)))
    children.append(LRScheduler(LambdaLR(opt, _half)))
    children.append(LRScheduler(StepLR(opt, 1, 0.5)))
    var s = SequentialLR(opt, children^, [0, 2])
    assert_equal(opt.group_lr_exact(0), Float64(0.125))
    s.step(opt)
    assert_equal(opt.group_lr_exact(0), Float64(0.375))
    var saved = opt.state_dict()
    var before = s.state_dict(opt, step=7)
    assert_equal(before.children[0][].last_epoch, -1)
    assert_equal(before.children[1][].last_epoch, 1)
    s.step(opt)
    assert_equal(opt.group_lr_exact(0), Float64(0.25))
    var after = s.state_dict(opt, step=8)
    assert_equal(after.children[2][].calls, 1)
    opt.load_state_dict(saved)
    s.load_state_dict(opt, before, step=7)
    s.step(opt)
    assert_equal(opt.group_lr_exact(0), Float64(0.25))
    s.load_state_dict(opt, after, step=8)
    after.children[2][].calls = 2
    with assert_raises():
        s.load_state_dict(opt, after, step=8)
    s.step(opt)
    assert_equal(opt.group_lr_exact(0), Float64(0.125))


def lr_sequential_test() raises:
    _ = Python.import_module("builtins").exec(
        "import sys; sys.modules['triton'] = None", Python.dict()
    )
    var results = TensorTestResults()
    _zero()
    print(
        "SequentialLR GPU count:",
        gpu_count(),
        "torch",
        Python.import_module("torch").__version__,
    )
    for restart in [False, True]:
        _check(Device.cpu(), False, restart, results)
        if gpu_count():
            _check(Device.gpu(), False, restart, results)
            _check(Device.gpu(), True, restart, results)
    if not gpu_count():
        print("Skipped SequentialLR replay (no GPU)")
    else:
        comptime if _OPTIM_TEST:
            print("Passed SequentialLR enqueue failure recovery")
        else:
            print("Skipped SequentialLR enqueue failure (requires -D EMBER_OPTIM_TEST=1)")
    results.print_summary()
    if results.failed:
        raise Error("unexpected SequentialLR update")


def main() raises:
    lr_sequential_test()
