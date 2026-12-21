"""Two-group scheduler parity against live torch on this host."""

from std.memory import bitcast
from std.python import Python, PythonObject
from std.testing import assert_equal, assert_raises, assert_true

from ember import gpu_count
from ember.nn import Parameter, ParamRef
from ember.optim import SGD
from ember.optim.lr_decay import ExponentialLR, MultiStepLR, _Chain
from ember.tensor import Device, StepGraph, capture
from test.mojo.lr_scheduler_test import _parameter
from test.utils.test_results import TensorTestResults

comptime F32 = DType.float32


def _torch_opt() raises -> PythonObject:
    # Avoid loading triton's second LLVM into the Mojo 1.3 process.
    var builtins = Python.import_module("builtins")
    _ = builtins.exec(
        "import sys; sys.modules['triton'] = None", builtins.dict()
    )
    var torch = Python.import_module("torch")
    print("torch", torch.__version__, "GPU count:", gpu_count())
    return Python.evaluate(
        "lambda t: t.optim.SGD([{'params': [t.zeros(1)], 'lr': x} for x in"
        " (0.1, 0.25)])"
    )(torch)


def _optimizer(p: Parameter[F32], q: Parameter[F32]) raises -> SGD[F32]:
    var opt = SGD[F32]([ParamRef(p), ParamRef(q)], lr=0.1)
    opt.set_groups([1, 1], [Float32(0.1), Float32(0.25)])
    opt.set_group_lr_exact(0, 0.1)
    return opt^


def _bits(rates: List[Float64], reference: PythonObject) raises:
    var expected = reference.get_last_lr()
    for i in range(2):
        assert_equal(
            bitcast[DType.uint64](rates[i]),
            bitcast[DType.uint64](Float64(py=expected[i])),
        )


def _graph(mut opt: SGD[F32], replay: Bool) raises -> Optional[StepGraph]:
    if replay:

        def update() raises {mut opt}:
            opt.step()

        return capture(Device.gpu(), update)
    return None


def _check_chain(
    mut s: Some[_Chain],
    mut opt: SGD[F32],
    p: Parameter[F32],
    q: Parameter[F32],
    reference: PythonObject,
    replay: Bool,
    mut results: TensorTestResults,
) raises:
    var graph = _graph(opt, replay)
    var x = Float32(0)
    var y = Float32(0)
    for t in range(15):
        assert_equal(s.last_epoch, t)
        var copy = s.get_last_lr()
        copy[0] = 99
        _bits(s.get_last_lr(), reference)
        _bits(opt._rates(), reference)
        if t == 1 or t == 3:
            opt.set_group_lr_exact(1, 0.123456789)
            reference.optimizer.param_groups[1]["lr"] = 0.123456789
        if t == 2:
            var saved = opt.state_dict()
            var state = s.state_dict(opt, step=17)
            with assert_raises():
                s.load_state_dict(opt, state, step=18)
            state.calls += 1
            with assert_raises():
                s.load_state_dict(opt, state, step=17)
            state.calls -= 1
            opt.load_state_dict(saved)
            s.load_state_dict(opt, state, step=17)
            graph = _graph(opt, replay)
        if replay:
            graph.value().replay()
        else:
            opt.step()
        var groups = reference.optimizer.param_groups
        x -= Float32(Float64(py=groups[0]["lr"]))
        y -= Float32(Float64(py=groups[1]["lr"]))
        results.assert_close(
            Float64(p.value.cpu().load(0)), Float64(x), "first", 0, 0
        )
        results.assert_close(
            Float64(q.value.cpu().load(0)), Float64(y), "second", 0, 0
        )
        _ = reference.optimizer.step()
        _ = reference.step()
        s.step(opt)
    _bits(s.get_last_lr(), reference)
    for epoch in [0, 1, 3, 6, 9]:
        var calls = s._core().progress.calls
        s._advance(opt, epoch, True)
        _ = reference.step(epoch)
        _bits(s.get_last_lr(), reference)
        assert_equal(s._core().progress.calls, calls)


def _decay(device: Device, replay: Bool, mut results: TensorTestResults) raises:
    var p = _parameter(device)
    var q = _parameter(device)
    var opt = _optimizer(p, q)
    with assert_raises():
        _ = MultiStepLR(opt, [-1])
    with assert_raises():
        _ = ExponentialLR(opt, -1)
    var multi = MultiStepLR(opt, [0, 0, 3, 3, 3, 6], 0.9)
    var other = _torch_opt()
    var api = Python.import_module("torch.optim.lr_scheduler")
    var reference = api.MultiStepLR(other, Python.list(0, 0, 3, 3, 3, 6), 0.9)
    _check_chain(multi, opt, p, q, reference, replay, results)
    var a = _parameter(device)
    var b = _parameter(device)
    var fresh = _optimizer(a, b)
    var exp = ExponentialLR(fresh, 0.9)
    with assert_raises():
        exp.step(opt)
    _check_chain(
        exp, fresh, a, b, api.ExponentialLR(_torch_opt(), 0.9), replay, results
    )
    var state = exp.state_dict(fresh, step=8)
    state.calls = Int.max
    state.last_epoch = Int.max - 1
    exp.load_state_dict(fresh, state, step=8)
    with assert_raises(contains="call count"):
        exp.step(fresh)
    assert_equal(exp.last_epoch, Int.max - 1)
    assert_true(fresh._rates() == state.current)


def _milestone_order() raises:
    var p = _parameter(Device.cpu())
    var q = _parameter(Device.cpu())
    var opt = _optimizer(p, q)
    var original = MultiStepLR(opt, [6, 3, 3], 0.5)
    original.step(opt)
    original.step(opt)
    var state = original.state_dict(opt, step=2)
    assert_true(state.integers == [3, 3, 6])
    var wrong = MultiStepLR(opt, [3, 6, 6], 0.5)
    with assert_raises():
        wrong.load_state_dict(opt, state, step=2)
    var resumed = MultiStepLR(opt, [3, 3, 6], 0.5)
    resumed.load_state_dict(opt, state, step=2)
    resumed.step(opt)
    assert_equal(resumed.last_epoch, 3)
    assert_equal(opt.group_lr_exact(1), Float64(0.0625))


def lr_decay_test() raises:
    var results = TensorTestResults()
    _milestone_order()
    _decay(Device.cpu(), False, results)
    if gpu_count():
        _decay(Device.gpu(), False, results)
        _decay(Device.gpu(), True, results)
    else:
        print("Skipped decay eager GPU and replay (no GPU)")
    results.print_summary()
    assert_true(results.failed == 0)


def main() raises:
    lr_decay_test()
