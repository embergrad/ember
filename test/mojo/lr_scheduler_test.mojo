"""Scheduler transitions, paired resume and optimizer graph lifetime."""

from std.math import inf, nan, sqrt
from std.sys import size_of
from std.testing import assert_equal, assert_raises, assert_true

import ember.autograd as ag
from ember import gpu_count
from ember.nn import (
    Linear,
    ModuleState,
    Parameter,
    ParamRef,
    get_rng_state,
    seed,
    set_rng_state,
)
from ember.optim import (
    Adagrad,
    Adam,
    AdamW,
    LRScheduler,
    Optimizer,
    RMSprop,
    SGD,
    SchedulerState,
    StepLR,
)
from ember.optim.lr_lambda import LambdaLR
from ember.optim.lr_scheduler import _Progress, _Schedule, _step_rates
from ember.optim.state import _FillFailure, _OPTIM_TEST, _Schedulable
from ember.tensor import Device, StepGraph, Tensor, capture
from test.utils.test_results import TensorTestResults

comptime F32 = DType.float32
comptime BF16 = DType.bfloat16


def _parameter(device: Device) raises -> Parameter[F32]:
    var p = Parameter[F32](Tensor[F32].zeros([1], device))
    p.grad.fill(1)
    ParamRef(p).set_has_grad(True)
    return p^


def _children() raises:
    var p = _parameter(Device.cpu())
    var opt = SGD[F32]([ParamRef(p)], lr=0.25)
    var children = List[LRScheduler]()
    children.append(LRScheduler(StepLR(opt, 1, 0.5)))
    children.append(LRScheduler(StepLR(opt, 2)))
    assert_true(children[0].isa[StepLR]())
    children[0][StepLR].step(opt)
    assert_equal(children[0][StepLR].last_epoch, 1)
    assert_equal(children[1][StepLR].last_epoch, 0)
    assert_equal(opt.group_lr_exact(0), Float64(0.125))


def _chain(device: Device, replay: Bool, mut results: TensorTestResults) raises:
    var p = _parameter(device)
    var q = _parameter(device)
    var opt = SGD[F32]([ParamRef(p), ParamRef(q)], lr=0.1)
    assert_equal(opt.group_lr_exact(0), Float64(Float32(0.1)))
    opt.set_groups([1, 1], [Float32(0.1), Float32(0.25)])
    opt.set_group_lr_exact(0, 0.1)
    var s = StepLR(opt, step_size=2, gamma=0.9)
    var other = SGD[F32]([ParamRef(p), ParamRef(q)], lr=0.1)
    other.set_groups([1, 1], [Float32(0.1), Float32(0.25)])
    with assert_raises():
        s.step(other)
    var copy = s.get_last_lr()
    copy[0] = 42
    assert_equal(s.get_last_lr()[0], Float64(0.1))
    var graph = Optional[StepGraph]()
    if replay:

        def update() raises {mut opt}:
            opt.step()

        graph = capture(device, update)
    var a = Float64(0.1)
    var b = Float64(0.25)
    var x = Float32(0)
    var y = Float32(0)
    for t in range(7):
        if t == 1:
            opt.set_group_lr_exact(1, 0.123456789)
            b = 0.123456789
        if replay:
            graph.value().replay()
        else:
            opt.step()
        x -= Float32(a)
        y -= Float32(b)
        results.assert_close(
            Float64(p.value.cpu().load(0)),
            Float64(x),
            "first rate",
            rtol=0,
            atol=0,
        )
        results.assert_close(
            Float64(q.value.cpu().load(0)),
            Float64(y),
            "second rate",
            rtol=0,
            atol=0,
        )
        s.step(opt)
        if t % 2:
            a *= 0.9
            b *= 0.9
        assert_equal(s.last_epoch, t + 1)
        assert_true(s.get_last_lr() == [a, b])
    assert_equal(a, Float64(0.07290000000000002))
    opt.lr = 0.5
    s.step(opt)
    assert_equal(opt.group_lr_exact(0), Float64(0.45))
    var current = s.get_last_lr()
    var bases = opt._groups.bases.copy()
    var proposed = _step_rates(6, 2, 0.9, bases, current, explicit=True)
    assert_true(
        proposed == _step_rates(6, 2, 0.9, bases, current, explicit=True)
    )
    assert_true(s.get_last_lr() == current)
    s._advance(opt, 6, True)
    assert_true(s.get_last_lr() == proposed)
    assert_equal(proposed[0], Float64(0.0729))
    var group = opt.group(0)
    group.weight_decay = 0.125
    opt.set_group(0, group)
    assert_equal(opt.group_lr_exact(0), proposed[0])
    var zero = StepLR(opt, 1, 0.0)
    opt.lr = -1
    with assert_raises():
        zero.step(opt)
    assert_equal(zero.last_epoch, 0)
    assert_true(zero.get_last_lr() == proposed)


def _resume(device: Device) raises:
    var p = _parameter(device)
    var opt = SGD[F32]([ParamRef(p)], lr=0.1, momentum=0.5)
    opt.set_group_lr_exact(0, 0.1)
    var s = StepLR(opt, 2, 0.9)
    opt.step()
    s.step(opt)
    opt.set_group_lr_exact(0, 0.10000000000000002)
    var saved = opt.state_dict()
    var state = s.state_dict(opt, step=17)
    var q = _parameter(device)
    q.value.copy_from(p.value)
    var fresh = SGD[F32]([ParamRef(q)], lr=0.2)
    var resumed = StepLR(fresh, 2, 0.9)
    fresh.load_state_dict(saved)
    with assert_raises():
        resumed.load_state_dict(fresh, state, step=18)
    assert_equal(resumed.last_epoch, 0)
    resumed.load_state_dict(fresh, state, step=17)
    assert_equal(fresh.group_lr_exact(0), Float64(0.10000000000000002))
    assert_equal(resumed.get_last_lr()[0], Float64(0.1))
    for _ in range(2):
        opt.step()
        fresh.step()
        s.step(opt)
        resumed.step(fresh)
        assert_equal(p.value.cpu().load(0), q.value.cpu().load(0))
        assert_true(s.get_last_lr() == resumed.get_last_lr())
        assert_equal(
            opt.state_dict().buffer("momentum_buffer", 0).load(0),
            fresh.state_dict().buffer("momentum_buffer", 0).load(0),
        )


def _bf16_update(
    model: Linear[BF16], mut opt: SGD[BF16], x: Tensor[F32]
) raises:
    var tape = ag.Tape[BF16]()
    opt.zero_grad()
    var h = model(tape, tape.input(x.cast[BF16]()))
    tape.backward(ag.sum(tape, ag.silu(tape, h)))
    opt.step()


def _bf16_resume(device: Device, k: Int) raises:
    """BF16 storage has an extra FP32 master, independent of the RNG and rates.
    """
    seed(57)
    var model = Linear[F32](1, 1).to[BF16](device)
    var opt = SGD[BF16](model.parameters(), lr=0.1, momentum=0.9)
    opt.set_groups([1, 1], [Float32(0.1), Float32(0.02)])
    opt.set_group_lr_exact(0, 0.1)
    opt.set_group_lr_exact(1, 0.02)
    var schedule = StepLR(opt, 2, 0.5)
    var x = Tensor[F32].zeros([1, 1], device)

    def step() raises {imm model, mut opt, imm x}:
        _bf16_update(model, opt, x)

    var graph = Optional[StepGraph]()
    if device.is_gpu():
        graph = capture(device, step)
    var batch = Tensor[F32](1, 1)
    for n in range(1, k + 1):
        batch.rand()
        x.copy_from(batch)
        if graph:
            graph.value().replay()
        else:
            step()
        if n % 2 == 0:
            schedule.step(opt)

    var weights = ModuleState[BF16](model.named_parameters(), [])
    var saved = opt.state_dict()
    var history = schedule.state_dict(opt, step=k)
    var rng = get_rng_state()
    var draws = List[Float32]()
    for _ in range(2):
        batch.rand()
        draws.append(batch.item())
    var after_draws = get_rng_state()
    # At least one master must distinguish restoration from widening BF16.
    assert_true(
        saved.master[1].load(0) != Float32(model.bias.value.cpu().item())
    )
    var other = Linear[F32](1, 1).to[BF16](device)
    var fresh = SGD[BF16](other.parameters(), lr=1)
    fresh.set_groups([1, 1], [Float32(1), Float32(2)])
    var resumed = StepLR(fresh, 2, 0.5)
    weights.restore(other.named_parameters(), [])
    fresh.load_state_dict(saved)
    resumed.load_state_dict(fresh, history, step=k)
    set_rng_state(rng)
    assert_true(get_rng_state() == rng)
    for i in range(2):
        assert_equal(
            model.parameters()[i].tensor().cpu().item(),
            other.parameters()[i].tensor().cpu().item(),
        )
        assert_equal(
            saved.master[i].item(), fresh.state_dict().master[i].item()
        )

    def again() raises {imm other, mut fresh, imm x}:
        _bf16_update(other, fresh, x)

    var recaptured = Optional[StepGraph]()
    if device.is_gpu():
        recaptured = capture(device, again)
    for n in range(k + 1, k + 3):
        for i in range(2):
            var rate = Float64(0.1) if i == 0 else Float64(0.02)
            if n > 4:
                rate *= 0.5
            assert_equal(opt.group_lr_exact(i), rate)
            assert_equal(fresh.group_lr_exact(i), rate)
        batch.rand()
        assert_equal(draws[n - k - 1], batch.item())
        x.copy_from(batch)
        if device.is_gpu():
            graph.value().replay()
            recaptured.value().replay()
        else:
            step()
            again()
        if n % 2 == 0:
            schedule.step(opt)
            resumed.step(fresh)
        assert_equal(resumed.last_epoch, schedule.last_epoch)
        assert_true(resumed.get_last_lr() == schedule.get_last_lr())
        var a = opt.state_dict()
        var b = fresh.state_dict()
        for i in range(2):
            assert_equal(a.steps[i], n)
            assert_equal(b.steps[i], n)
            assert_equal(a.master[i].item(), b.master[i].item())
            assert_equal(
                a.buffer("momentum_buffer", i).item(),
                b.buffer("momentum_buffer", i).item(),
            )
            assert_equal(
                model.parameters()[i].tensor().cpu().item(),
                other.parameters()[i].tensor().cpu().item(),
            )
    assert_true(get_rng_state() == after_draws)


def _validate(device: Device) raises:
    var p = _parameter(device)
    var q = _parameter(device)
    var opt = Adam[F32]([ParamRef(p), ParamRef(q)])
    opt.set_groups([1, 1], [Float32(0.1), Float32(0.25)])
    var before = opt._groups.exact.copy()
    opt.lr = 0.125
    comptime if _OPTIM_TEST:
        opt._groups._fail_after = 1
    with assert_raises(contains="betas"):
        _ = _Schedule(opt, [0.4, 0.3], [0.7, 1.0], [0.2, 0.15])
    assert_true(before == opt._groups.exact)
    assert_equal(opt.lr, Float32(0.125))
    assert_equal(len(opt._groups.bases), 0)
    comptime if _OPTIM_TEST:
        assert_equal(opt._groups._fail_after.count[0], 1)
        opt._groups._fail_after = -1
    var initial = _Schedule(opt, [0.4, 0.3], [0.7, 0.0], [0.2, 0.15])
    assert_true(initial.progress.rates == [Float64(0.4), Float64(0.3)])
    assert_true(opt._groups.bases == [Float64(0.2), Float64(0.15)])
    assert_equal(opt._groups.exact[1], Float64(0.7))
    assert_equal(opt._groups.exact[2], before[2])
    assert_equal(opt._groups.values[5], Float32(0.3))
    before = opt._groups.exact.copy()
    with assert_raises():
        _ = _Schedule(opt, [0.5, -0.2], [], [0.15, 0.1])
    assert_true(before == opt._groups.exact)
    assert_true(opt._groups.bases == [Float64(0.2), Float64(0.15)])
    var sgd = SGD[F32]([ParamRef(p), ParamRef(q)], lr=0.1)
    sgd.set_groups([1, 1], [Float32(0.1), Float32(0.25)])
    sgd._set_rates([0.1, 0.2], [0.8, 0.9])
    sgd.step()
    with assert_raises():
        sgd._set_rates([0.4, 0.3], [0.7, 0.0])
    assert_equal(sgd.group_lr_exact(0), Float64(0.1))
    assert_equal(sgd.group(0).momentum, Float32(0.8))


def _other_group(device: Device) raises:
    var p = _parameter(device)
    var q = _parameter(device)
    var opt = SGD[F32]([ParamRef(p), ParamRef(q)], lr=0.25)
    opt.set_groups([1, 1], [Float32(0.25), Float32(0.125)])
    opt.lr = -1
    opt.set_group_lr(1, 0.5)
    var group = opt.group(1)
    group.momentum = 0.5
    opt.set_group(1, group)
    assert_equal(opt.lr, Float32(-1))
    assert_equal(opt._groups.rate(0), Float64(0.25))
    with assert_raises():
        opt.step()
    opt.lr = 0.25
    if device == Device.gpu():
        var graph = _capture(opt)
        opt.lr = 0.75
        comptime if _OPTIM_TEST:
            opt._groups._fail_after = 1
            with assert_raises(contains="injected"):
                opt.set_group_lr_exact(1, 0.125)
            opt.recover()
        else:
            opt.set_group_lr_exact(1, 0.125)
        assert_equal(opt.lr, Float32(0.75))
        graph.replay()
        assert_equal(p.value.cpu().load(0), Float32(-0.25))
        opt.step()
        assert_equal(p.value.cpu().load(0), Float32(-1))


def _history_and_restore(device: Device) raises:
    var p = _parameter(device)
    var opt = SGD[F32]([ParamRef(p)], lr=0.25)
    var schedule = _Schedule(opt)
    if _OPTIM_TEST and device.is_gpu():
        opt._groups._fail_after = 1
        with assert_raises(contains="injected"):
            schedule.apply(opt, _Progress(1, 2, [0.5], [3, 4], [0.875]))
        assert_equal(len(schedule.progress.integers), 0)
        assert_equal(len(schedule.progress.floats), 0)
        schedule.recover(opt)
    else:
        schedule.apply(opt, _Progress(1, 2, [0.5], [3, 4], [0.875]))
    var history = schedule.snapshot(
        opt,
        9,
        SchedulerState.PLATEAU,
        schedule.progress.integers.copy(),
        schedule.progress.floats.copy(),
    )
    var q = _parameter(device)
    var fresh = SGD[F32]([ParamRef(q)], lr=0.125)
    var resumed = _Schedule(fresh)
    fresh.load_state_dict(opt.state_dict())
    history._check(fresh, 9, SchedulerState.PLATEAU)
    resumed.restore(
        fresh,
        history,
        _Progress(
            history.last_epoch,
            history.calls,
            history.last.copy(),
            history.integers.copy(),
            history.floats.copy(),
        ),
    )
    history.integers[0] = 0
    assert_true(resumed.progress.integers == [3, 4])
    assert_equal(resumed.progress.floats[0], Float64(0.875))
    assert_equal(resumed.progress.epoch, 1)
    assert_equal(fresh.group_lr_exact(0), Float64(0.5))
    if not _OPTIM_TEST or not device.is_gpu():
        return

    var s = StepLR(opt, 1, 0.5)
    var saved = opt.state_dict()
    opt.lr = 0.75
    var state = s.state_dict(opt, step=3)
    opt._groups._fail_after = 1
    with assert_raises(contains="injected"):
        s.step(opt)
    opt.load_state_dict(saved)
    # The direct edit matches the snapshot but differs from the device row.
    opt.lr = 0.75
    opt._groups._fail_after = 1
    with assert_raises(contains="injected"):
        s.load_state_dict(opt, state, step=3)
    with assert_raises():
        s.recover(opt)
    opt.recover()
    assert_equal(s.last_epoch, 0)
    assert_equal(opt._groups.rate(0), Float64(0.75))
    s.load_state_dict(opt, state, step=3)
    s.step(opt)
    assert_equal(opt.group_lr_exact(0), Float64(0.375))


def _failure(after: Int) raises:
    var device = Device.gpu()
    var p = _parameter(device)
    var q = _parameter(device)
    var opt = Adam[F32]([ParamRef(p), ParamRef(q)])
    opt.set_groups([1, 1], [Float32(0.5), Float32(0.25)])
    var s = StepLR(opt, 1, 0.5)

    def step() raises {mut opt}:
        opt.step()

    var graph = capture(device, step)
    opt._groups._fail_after = after
    with assert_raises(contains="injected"):
        _ = _Schedule(opt, [0.2, 0.1], [], [0.2, 0.1])
    assert_true(opt._groups.bases == [Float64(0.5), Float64(0.25)])
    assert_equal(opt.lr, Float32(0.5))
    with assert_raises(contains="incomplete"):
        graph.replay()
    opt.recover()
    assert_equal(opt.group_lr_exact(1), Float64(0.1))
    opt._set_rates([0.5, 0.25], [])
    opt._groups._fail_after = after
    with assert_raises(contains="injected"):
        s.step(opt)
    assert_equal(s.last_epoch, 0)
    assert_equal(opt.lr, Float32(0.5))
    with assert_raises():
        opt.step()
    with assert_raises():
        opt.set_lr(0.3)
    with assert_raises():
        opt.recover()
    with assert_raises():
        _ = opt.state_dict()
    with assert_raises():
        _ = s.state_dict(opt, step=0)
    with assert_raises():
        s.step(opt)
    with assert_raises(contains="incomplete"):
        graph.replay()
    s.recover(opt)
    assert_equal(s.last_epoch, 1)
    assert_true(s.get_last_lr() == [Float64(0.25), Float64(0.125)])
    graph.replay()
    assert_true(abs(p.value.cpu().load(0) + 0.25) < 1e-6)
    assert_true(abs(q.value.cpu().load(0) + 0.125) < 1e-6)


def _inverse(t: Int) raises -> Float64:
    return 1 / Float64(t + 1)


def _scale_groups(mut opt: Some[_Schedulable]) raises:
    """Scale groups of 0.10 and 0.02 without touching the scheduler bases."""
    opt.set_group_lr_exact(0, 0.10)
    opt.set_group_lr_exact(1, 0.02)
    var chained = StepLR(opt, 1, 0.5)
    var bases: List[Float64] = [0.10, 0.02]
    opt.scale_lr(0.5)
    assert_true(opt._rates() == [Float64(0.05), Float64(0.01)])
    assert_equal(Float64(opt._mirror()), Float64(Float32(0.05)))
    assert_true(opt._table().bases == bases)
    chained.step(opt)
    assert_true(opt._rates() == [Float64(0.025), Float64(0.005)])
    for factor in [
        Float64(0),
        -0.5,
        inf[DType.float64](),
        nan[DType.float64](),
    ]:
        with assert_raises(contains="scale_lr: expected"):
            opt.scale_lr(factor)
    assert_true(opt._rates() == [Float64(0.025), Float64(0.005)])
    # A schedule computed from the bases replaces the scaled rates.
    var closed = LambdaLR(opt, _inverse)
    opt.scale_lr(0.25)
    assert_true(opt._rates() == [Float64(0.025), Float64(0.005)])
    closed.step(opt)
    assert_true(opt._rates() == [Float64(0.05), Float64(0.01)])
    # A pending direct edit is the current rate of the first group.
    opt._mirror() = 0.75
    opt.scale_lr(2)
    assert_true(opt._rates() == [Float64(1.5), Float64(0.02)])
    opt._mirror() = -1
    with assert_raises():
        opt.scale_lr(2)
    assert_equal(opt._table().rate(0), Float64(1.5))
    assert_equal(opt._table().rate(1), Float64(0.02))
    opt._mirror() = 1.5
    # Only the second group overflows: Float32, then Float64.
    opt.set_group_lr_exact(1, 1e30)
    comptime if _OPTIM_TEST:
        opt._table()._fail_after = 1
    for factor in [Float64(1e20), 1e300]:
        with assert_raises():
            opt.scale_lr(factor)
    comptime if _OPTIM_TEST:
        # Neither attempt reached a device write.
        assert_equal(opt._table()._fail_after.count[0], 1)
        opt._table()._fail_after = -1
    assert_true(opt._rates() == [Float64(1.5), Float64(1e30)])
    assert_equal(Float64(opt._mirror()), Float64(1.5))
    opt._set_rates([0.25, 0.25], [])
    opt.scale_lr(0.5)
    assert_true(opt._rates() == [Float64(0.125), Float64(0.125)])


def _scale(device: Device) raises:
    var p = _parameter(device)
    var q = _parameter(device)
    var rates: List[Float32] = [0.5, 0.25]
    var sgd = SGD[F32]([ParamRef(p), ParamRef(q)], lr=0.5)
    sgd.set_groups([1, 1], rates)
    _scale_groups(sgd)
    var rms = RMSprop[F32]([ParamRef(p), ParamRef(q)])
    rms.set_groups([1, 1], rates)
    _scale_groups(rms)
    var adam = Adam[F32]([ParamRef(p), ParamRef(q)])
    adam.set_groups([1, 1], rates)
    _scale_groups(adam)
    var ada = Adagrad[F32]([ParamRef(p), ParamRef(q)])
    ada.set_groups([1, 1], rates)
    _scale_groups(ada)


def _scale_replay(
    mut opt: Some[_Schedulable],
    p: Parameter[F32],
    q: Parameter[F32],
    replay: Bool,
    first: Float64,
    second: Float64,
) raises:
    """Halve the rates before each of two updates. `first` and `second` are
    the updates that a rate of 1 gives for a constant gradient of 1."""
    var graph = Optional[StepGraph]()
    if replay:
        graph = _capture(opt)
    for _ in range(2):
        opt.scale_lr(0.5)
        if replay:
            graph.value().replay()
        else:
            opt.step()
    # Rates of 0.5 and 0.125 become 0.25 and 0.0625, then 0.125 and 0.03125.
    var expected = 0.25 * first + 0.125 * second
    var x = Float64(p.value.cpu().load(0))
    var y = Float64(q.value.cpu().load(0))
    assert_true(abs(x + expected) < 1e-5)
    assert_true(abs(y + expected / 4) < 1e-5)


def _scale_updates(device: Device, replay: Bool) raises:
    var rates: List[Float32] = [0.5, 0.125]
    var p = _parameter(device)
    var q = _parameter(device)
    var sgd = SGD[F32]([ParamRef(p), ParamRef(q)], lr=0.5)
    sgd.set_groups([1, 1], rates)
    _scale_replay(sgd, p, q, replay, 1, 1)
    p = _parameter(device)
    q = _parameter(device)
    var rms = RMSprop[F32]([ParamRef(p), ParamRef(q)])
    rms.set_groups([1, 1], rates)
    # The mean square is 0.01, then 0.0199, with the default alpha of 0.99.
    _scale_replay(rms, p, q, replay, 10, 1 / sqrt(Float64(0.0199)))
    p = _parameter(device)
    q = _parameter(device)
    var adam = Adam[F32]([ParamRef(p), ParamRef(q)])
    adam.set_groups([1, 1], rates)
    _scale_replay(adam, p, q, replay, 1, 1)
    p = _parameter(device)
    q = _parameter(device)
    var ada = Adagrad[F32]([ParamRef(p), ParamRef(q)])
    ada.set_groups([1, 1], rates)
    # The sum of squares is 1, then 2.
    _scale_replay(ada, p, q, replay, 1, 1 / sqrt(Float64(2)))


def _scale_failure(after: Int) raises:
    var device = Device.gpu()
    var p = _parameter(device)
    var q = _parameter(device)
    var opt = Adam[F32]([ParamRef(p), ParamRef(q)])
    opt.set_groups([1, 1], [Float32(0.5), Float32(0.125)])
    var graph = _capture(opt)
    opt._groups._fail_after = after
    with assert_raises(contains="injected"):
        opt.scale_lr(0.5)
    assert_equal(opt.lr, Float32(0.5))
    with assert_raises(contains="incomplete"):
        opt.scale_lr(0.5)
    with assert_raises(contains="incomplete"):
        graph.replay()
    opt.recover()
    # Recovery applies the factor once.
    assert_equal(opt.lr, Float32(0.25))
    assert_true(opt._rates() == [Float64(0.25), Float64(0.0625)])
    graph.replay()
    assert_true(abs(p.value.cpu().load(0) + 0.25) < 1e-6)
    assert_true(abs(q.value.cpu().load(0) + 0.0625) < 1e-6)


def _capture(mut opt: Some[Optimizer]) raises -> StepGraph:
    def step() raises {mut opt}:
        opt.step()

    return capture(Device.gpu(), step)


def _dropped(p: Parameter[F32]) raises -> StepGraph:
    var opt = SGD[F32]([ParamRef(p)], lr=0.25)
    return _capture(opt)


def _graphs() raises:
    var device = Device.gpu()
    var p = _parameter(device)
    var result = Tensor[F32].zeros([1], device)

    def infer() raises {imm p, mut result}:
        result.copy_from(p.value)

    var inference = capture(device, infer)
    var sgd = SGD[F32]([ParamRef(p)], lr=0.25)
    var rms = RMSprop[F32]([ParamRef(p)])
    var adam = Adam[F32]([ParamRef(p)])
    var adamw = AdamW[F32]([ParamRef(p)])
    var ada = Adagrad[F32]([ParamRef(p)])
    var graphs = [
        _capture(sgd),
        _capture(rms),
        _capture(adam),
        _capture(adamw),
        _capture(ada),
    ]
    var saved = sgd.state_dict()
    sgd.load_state_dict(saved)
    sgd.set_lr(0.125)
    saved = rms.state_dict()
    rms.load_state_dict(saved)
    rms.set_lr(0.125)
    saved = adam.state_dict()
    adam.load_state_dict(saved)
    adam.set_lr(0.125)
    saved = adamw.state_dict()
    adamw.load_state_dict(saved)
    adamw.set_lr(0.125)
    saved = ada.state_dict()
    ada.load_state_dict(saved)
    ada.set_lr(0.125)
    for i in range(len(graphs)):
        with assert_raises(contains="recapture"):
            graphs[i].replay()
    var held = _dropped(p)
    held.replay()
    inference.replay()
    assert_equal(result.cpu().load(0), Float32(-0.25))


def lr_scheduler_test() raises:
    comptime assert size_of[_FillFailure]() == Int(_OPTIM_TEST) * size_of[Int]()
    print("scheduler GPU count:", gpu_count())
    var results = TensorTestResults()
    _children()
    for k in [3, 4]:
        _bf16_resume(Device.cpu(), k)
        if gpu_count():
            _bf16_resume(Device.gpu(), k)
    _chain(Device.cpu(), False, results)
    _resume(Device.cpu())
    _validate(Device.cpu())
    _other_group(Device.cpu())
    _history_and_restore(Device.cpu())
    _scale(Device.cpu())
    _scale_updates(Device.cpu(), False)
    if gpu_count():
        _chain(Device.gpu(), False, results)
        _chain(Device.gpu(), True, results)
        _resume(Device.gpu())
        _validate(Device.gpu())
        _other_group(Device.gpu())
        _history_and_restore(Device.gpu())
        _scale(Device.gpu())
        _scale_updates(Device.gpu(), False)
        _scale_updates(Device.gpu(), True)
        comptime if _OPTIM_TEST:
            _failure(1)
            _failure(2)
            for after in range(1, 5):
                _scale_failure(after)
        else:
            print("Skipped enqueue failures (requires -D EMBER_OPTIM_TEST=1)")
        _graphs()
    else:
        print("Skipped scheduler replay and enqueue failures (no GPU)")
    results.print_summary()
    if results.failed:
        raise Error("unexpected StepLR update")


def main() raises:
    lr_scheduler_test()
