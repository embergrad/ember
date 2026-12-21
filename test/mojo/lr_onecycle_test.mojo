"""OneCycleLR boundaries, inverse momentum and captured optimizer updates."""

from std.memory import bitcast
from std.python import Python
from std.testing import assert_equal, assert_raises, assert_true

from ember import gpu_count
from ember.nn import ParamRef
from ember.optim import Adagrad, Adam, AdamW, RMSprop, SGD, StepLR
from ember.optim.lr_onecycle import OneCycleLR
from ember.optim.state import _OPTIM_TEST
from ember.tensor import Device, StepGraph
from test.mojo.lr_scheduler_test import _capture, _parameter
from test.utils.test_results import TensorTestResults

comptime F32 = DType.float32


def _torch(strategy: String, three: Bool) raises:
    var p = _parameter(Device.cpu())
    var q = _parameter(Device.cpu())
    var opt = Adam[F32]([ParamRef(p), ParamRef(q)])
    opt.set_groups([1, 1], [Float32(0.3), Float32(0.4)])
    var peaks: List[Float64] = [0.1, 0.037]
    var s = OneCycleLR(
        opt,
        peaks^,
        total_steps=11,
        anneal_strategy=strategy,
        three_phase=three,
        div_factor=3.1,
        final_div_factor=1.25,
    )
    # Compare the Float64 beta1 column with torch's inverse momentum curve.
    var reference = Python.evaluate(
        "lambda t, strategy, three: t.optim.lr_scheduler.OneCycleLR("
        "t.optim.SGD([dict(params=[t.zeros(1)]) for _ in range(2)]), "
        "max_lr=[0.1, 0.037], total_steps=11, anneal_strategy=strategy, "
        "three_phase=three, div_factor=3.1, final_div_factor=1.25)"
    )(Python.import_module("torch"), strategy, three)
    for t in range(12):
        var groups = reference.optimizer.param_groups
        for i in range(2):
            assert_equal(
                bitcast[DType.uint64](opt.group_lr_exact(i)),
                bitcast[DType.uint64](Float64(py=groups[i]["lr"])),
            )
            assert_equal(
                bitcast[DType.uint64](opt._groups.exact_value(i, 1)),
                bitcast[DType.uint64](Float64(py=groups[i]["momentum"])),
            )
        if t < 11:
            opt.step()
            s.step(opt)
            _ = reference.optimizer.step()
            _ = reference.step()


def _adam(device: Device, replay: Bool, mut results: TensorTestResults) raises:
    var p = _parameter(device)
    var q = _parameter(device)
    var opt = AdamW[F32]([ParamRef(p), ParamRef(q)], beta2=0.875)
    opt.set_groups([1, 1], [Float32(0.3), Float32(0.4)])
    var peaks: List[Float64] = [1.0, 0.5]
    var low: List[Float64] = [0.0, 0.25]
    var s = OneCycleLR(
        opt,
        peaks^,
        epochs=3,
        steps_per_epoch=3,
        pct_start=1.0 / 3.0,
        anneal_strategy="linear",
        three_phase=True,
        base_momentum=low^,
        max_momentum=0.75,
        div_factor=4,
        final_div_factor=2,
    )
    var graph = Optional[StepGraph]()
    if replay:
        graph = _capture(opt)

    # Independent dyadic rows, including the valid extrapolation at tick 9.
    var rates: List[Float64] = [
        0.25, 0.625, 1, 0.625, 0.25, 0.21875, 0.1875, 0.15625, 0.125, 0.09375
    ]
    var beta: List[Float64] = [0.75, 0.375, 0, 0.375, 0.75]
    var r = _parameter(device)
    var control = AdamW[F32]([ParamRef(r)], beta2=0.875)
    for t in range(10):
        var b = beta[min(t, 4)]
        assert_equal(s.last_epoch, t)
        assert_true(s.get_last_lr() == [rates[t], rates[t] / 2])
        assert_equal(opt.group_lr_exact(1), rates[t] / 2)
        assert_equal(opt.group(0).beta1, Float32(b))
        assert_equal(opt.group(1).beta1, Float32(0.25 + b * 2 / 3))
        assert_equal(opt.group(1).beta2, Float32(0.875))
        if t == 9:
            break
        var group = control.group(0)
        group.lr = Float32(rates[t])
        group.beta1 = Float32(b)
        control.set_group(0, group)
        control.step()
        if replay:
            graph.value().replay()
        else:
            opt.step()
        results.assert_close(
            Float64(p.value.cpu().load(0)),
            Float64(r.value.cpu().load(0)),
            "AdamW beta1 and rate used",
            rtol=0,
            atol=0,
        )
        if _OPTIM_TEST and replay and t == 1:
            opt._groups._fail_after = 3
            with assert_raises(contains="injected"):
                s.step(opt)
            assert_equal(s.last_epoch, 1)
            with assert_raises(contains="incomplete"):
                graph.value().replay()
            s.recover(opt)
            print("Recovered OneCycleLR joint enqueue failure")
        else:
            s.step(opt)
    with assert_raises():
        s.step(opt)
    assert_equal(s.last_epoch, 9)


def _momentum(device: Device) raises:
    var p = _parameter(device)
    var opt = SGD[F32]([ParamRef(p)], lr=0.25)
    # Peaks just below tick 28 and just above tick 6 both round to zero.
    for pct in [Float64(0.29), Float64(0.07)]:
        with assert_raises(contains="momentum cannot switch"):
            _ = OneCycleLR(opt, 0.1, 100, pct_start=pct, base_momentum=0.0)
    assert_equal(opt.group_lr_exact(0), Float64(0.25))
    assert_equal(len(opt._groups.bases), 0)
    assert_true(not opt.state_dict().has_buffer("momentum_buffer", 0))
    _ = StepLR(opt, 2)
    var s = OneCycleLR(opt, 0.1, total_steps=10, anneal_strategy="linear")
    assert_equal(opt._groups.bases[0], Float64(0.004))
    assert_true(opt.state_dict().has_buffer("momentum_buffer", 0))
    for _ in range(9):
        opt.step()
        s.step(opt)
    var before = s.get_last_lr()
    var momentum = opt.group(0).momentum
    opt.step()
    s.step(opt)
    assert_equal(s.last_epoch, 10)
    assert_true(s.get_last_lr() == before)
    assert_equal(opt.group(0).momentum, momentum)
    var rms = RMSprop[F32]([ParamRef(p)])
    var rate = rms.group_lr_exact(0)
    with assert_raises(contains="momentum"):
        _ = OneCycleLR(rms, 0.15, 10, base_momentum=0.0)
    with assert_raises(contains="momentum"):
        _ = OneCycleLR(rms, 0.15, 11, max_momentum=0.0)
    assert_equal(rms.group_lr_exact(0), rate)
    assert_equal(len(rms._groups.bases), 0)
    assert_true(not rms.state_dict().has_buffer("momentum_buffer", 0))
    var other = OneCycleLR(rms, 0.15, 11, base_momentum=0.0)
    assert_true(rms.state_dict().has_buffer("momentum_buffer", 0))
    with assert_raises():
        s.step(rms)
    for _ in range(11):
        rms.step()
        other.step(rms)
        assert_true(rms.group(0).momentum > 0)


def _resume(device: Device, tick: Int) raises:
    var p = _parameter(device)
    var opt = SGD[F32]([ParamRef(p)], lr=0.2)
    var s = OneCycleLR(opt, 0.1, 10, three_phase=True)
    for _ in range(tick):
        opt.step()
        s.step(opt)
    var saved = opt.state_dict()
    var state = s.state_dict(opt, step=17)
    assert_equal(state.kind, 10)
    var q = _parameter(device)
    q.value.copy_from(p.value)
    var fresh = SGD[F32]([ParamRef(q)], lr=0.3)
    var resumed = OneCycleLR(fresh, 0.1, 10, three_phase=True)
    fresh.load_state_dict(saved)
    with assert_raises():
        resumed.load_state_dict(fresh, state, step=18)
    var live = len(state.floats) - 2
    var momentum = state.floats[live]
    state.floats[live] = 0.1
    with assert_raises():
        resumed.load_state_dict(fresh, state, step=17)
    assert_equal(resumed.last_epoch, 0)
    state.floats[live] = momentum
    resumed.load_state_dict(fresh, state, step=17)
    assert_true(resumed.state_dict(fresh, step=17).floats == state.floats)
    for _ in range(2):
        assert_equal(fresh.group_lr_exact(0), opt.group_lr_exact(0))
        opt.step()
        fresh.step()
        assert_equal(p.value.cpu().load(0), q.value.cpu().load(0))
        assert_equal(
            opt.state_dict().buffer("momentum_buffer", 0).load(0),
            fresh.state_dict().buffer("momentum_buffer", 0).load(0),
        )
        s.step(opt)
        resumed.step(fresh)
        assert_true(s.get_last_lr() == resumed.get_last_lr())


def _validate() raises:
    var p = _parameter(Device.cpu())
    var opt = Adam[F32]([ParamRef(p)])
    with assert_raises():
        _ = OneCycleLR(opt, 0.1, total_steps=0)
    with assert_raises():
        _ = OneCycleLR(opt, 0.1, epochs=Int.max, steps_per_epoch=2)
    with assert_raises():
        _ = OneCycleLR(opt, 0.1, 10, pct_start=0.1)
    with assert_raises():
        _ = OneCycleLR(opt, 0.1, 10, pct_start=1.0)
    with assert_raises():
        _ = OneCycleLR(opt, 0.1, 10, pct_start=1.0, three_phase=True)
    with assert_raises():
        _ = OneCycleLR(opt, 0.1, 10, pct_start=0.55, three_phase=True)
    with assert_raises():
        _ = OneCycleLR(opt, 0.1, 10, max_momentum=1.0)
    assert_equal(len(opt._groups.bases), 0)
    var ada = Adagrad[F32]([ParamRef(p)])
    with assert_raises():
        _ = OneCycleLR(ada, 0.1, 7)
    var s = OneCycleLR(ada, 0.1, 7, cycle_momentum=False)
    for _ in range(6):
        ada.step()
        s.step(ada)
    var floor = ada.group_lr_exact(0)
    ada.step()
    s.step(ada)
    assert_true(ada.group_lr_exact(0) > floor)


def lr_onecycle_test() raises:
    print("OneCycleLR GPU count:", gpu_count())
    # Keep triton's LLVM out of the Mojo 1.3 process, as in nn_test.
    _ = Python.import_module("builtins").exec(
        "import sys; sys.modules['triton'] = None", Python.dict()
    )
    for three in [False, True]:
        _torch("linear", three)
        _torch("cos", three)
    var results = TensorTestResults()
    _validate()
    for tick in range(2, 6):
        _resume(Device.cpu(), tick)
    _momentum(Device.cpu())
    _adam(Device.cpu(), False, results)
    if gpu_count():
        for tick in range(2, 6):
            _resume(Device.gpu(), tick)
        _momentum(Device.gpu())
        _adam(Device.gpu(), False, results)
        _adam(Device.gpu(), True, results)
        comptime if not _OPTIM_TEST:
            print("Skipped enqueue failure (requires -D EMBER_OPTIM_TEST=1)")
    else:
        print("Skipped OneCycleLR replay (no GPU)")
    results.print_summary()
    if results.failed:
        raise Error("unexpected OneCycleLR update")


def main() raises:
    lr_onecycle_test()
