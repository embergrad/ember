"""Host functions, failed transitions and paired LambdaLR restore."""

from std.memory import bitcast
from std.python import Python
from std.sys.defines import get_defined_int
from std.testing import assert_equal, assert_raises, assert_true

from ember import gpu_count
from ember.nn import ParamRef
from ember.optim import SGD
from ember.optim.lr_lambda import LambdaLR
from ember.tensor import Device, StepGraph
from test.mojo.lr_scheduler_test import _capture, _parameter
from test.utils.test_results import TensorTestResults


def _first(t: Int) raises -> Float64:
    return 1 / Float64(t + 2)


def _second(t: Int) raises -> Float64:
    return Float64(t + 1) / 3


def _bad(t: Int) raises -> Float64:
    if t:
        raise Error("bad callback")
    return 1


def _negative(t: Int) raises -> Float64:
    return -1 if t else 1


def _check(device: Device, replay: Bool, mut results: TensorTestResults) raises:
    var p = _parameter(device)
    var q = _parameter(device)
    var opt = SGD[DType.float32]([ParamRef(p), ParamRef(q)], lr=0.1)
    opt.set_groups([1, 1], [Float32(0.1), Float32(0.25)])
    opt.set_group_lr_exact(0, 0.1)
    var s = LambdaLR(opt, [_first, _second])
    var torch = Python.import_module("torch")
    var reference = Python.evaluate(
        "lambda t: t.optim.lr_scheduler.LambdaLR(t.optim.SGD("
        "[dict(params=[t.zeros(1)], lr=r) for r in (0.1, 0.25)]), "
        "[lambda i: 1/(i+2), lambda i: (i+1)/3])"
    )(torch)
    var graph = Optional[StepGraph]()
    if replay:
        graph = _capture(opt)
    var x = Float32(0)
    var y = Float32(0)
    for t in range(5):
        assert_equal(s.last_epoch, t)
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
        opt.lr = 0.7
        s.step(opt)
        _ = reference.optimizer.step()
        _ = reference.step()
    var saved = opt.state_dict()
    var snapshot = s.state_dict(opt, step=17)
    var resumed = LambdaLR(opt, [_first, _second])
    opt.load_state_dict(saved)
    resumed.load_state_dict(opt, snapshot, step=17)
    assert_true(resumed.get_last_lr() == s.get_last_lr())
    resumed.step(opt)
    assert_equal(opt.group_lr_exact(0), Float64(0.0125))
    var failing = LambdaLR(opt, [_first, _bad])
    with assert_raises(contains="bad callback"):
        failing.step(opt)
    assert_equal(failing.last_epoch, 0)
    assert_true(opt._rates() == failing.get_last_lr())
    var invalid = LambdaLR(opt, [_first, _negative])
    with assert_raises():
        invalid.step(opt)
    assert_equal(invalid.last_epoch, 0)
    assert_true(opt._rates() == invalid.get_last_lr())
    var shared = LambdaLR(opt, _first)
    if replay and get_defined_int["EMBER_OPTIM_TEST", 0]() == 1:
        opt._groups._fail_after = 1
        with assert_raises(contains="injected"):
            shared.step(opt)
        assert_equal(shared.last_epoch, 0)
        shared.recover(opt)
    else:
        shared.step(opt)
    assert_equal(shared.last_epoch, 1)
    assert_equal(opt.group_lr_exact(1), Float64(0.25) / 3)
    var limit = shared.state_dict(opt, step=23)
    limit.calls = Int.MAX
    limit.last_epoch = Int.MAX - 1
    shared.load_state_dict(opt, limit, step=23)
    with assert_raises(contains="call count"):
        shared.step(opt)
    assert_true(opt._rates() == limit.current)


def lr_lambda_test() raises:
    # Avoid registering a second LLVM through torch._dynamo (see nn_test).
    _ = Python.import_module("builtins").exec(
        "import sys; sys.modules['triton'] = None", Python.dict()
    )
    print(
        "LambdaLR GPU count:",
        gpu_count(),
        "torch",
        Python.import_module("torch").__version__,
    )
    var results = TensorTestResults()
    _check(Device.cpu(), False, results)
    if gpu_count():
        _check(Device.gpu(), False, results)
        _check(Device.gpu(), True, results)
    else:
        print("Skipped LambdaLR replay (no GPU)")
    results.print_summary()
    if results.failed:
        raise Error("unexpected LambdaLR update")


def main() raises:
    lr_lambda_test()
