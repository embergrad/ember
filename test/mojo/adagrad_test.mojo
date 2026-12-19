"""Adagrad: per-group settings, steps, graph replay and state."""

from std.math import inf, sqrt
from std.testing import assert_equal, assert_false, assert_raises, assert_true

from ember import gpu_count
from ember.nn import Parameter, ParamRef
from ember.optim import Adagrad, AdagradGroup
from ember.optim.state import _LR, _LR_DECAY
from ember.tensor import Device, Tensor, capture
from test.utils.test_results import TensorTestResults

comptime F32 = DType.float32


def _ref(
    mut x: List[Float64], g_in: Float64, group: AdagradGroup, t: Int
) raises:
    """Step `t` of Adagrad of [param, sum] in Float64."""
    var d = g_in
    var wd = Float64(group.weight_decay)
    if wd != 0:
        d += wd * x[0]
    x[1] += d * d
    var clr = Float64(group.lr) / (1 + Float64(t - 1) * Float64(group.lr_decay))
    x[0] -= clr * d / (sqrt(x[1]) + Float64(group.eps))


def _settings[
    dtype: DType
](mut results: TensorTestResults, dp: Device, dq: Device) raises:
    """Per-group settings against a Float64 reference, eagerly and in
    replays, the initial sums until the first step, the steps of a
    parameter without elements, then malformed states and an exact
    resume."""
    comptime S = Adagrad[dtype].state_dtype
    comptime tol = 1e-12 if dtype == DType.float64 else 2e-6
    var p = Parameter[dtype](Tensor[dtype].zeros([3], dp))
    var s = Parameter[dtype](Tensor[dtype].zeros([2], dp))
    var q = Parameter[dtype](Tensor[dtype].zeros([2], dq))
    var r = Parameter[dtype](Tensor[dtype].zeros([2], dq))
    var z = Parameter[dtype](Tensor[dtype].zeros([0], dq))
    p.value.fill(1)
    s.value.fill(0.5)
    q.value.fill(-2)
    r.value.fill(3)
    p.grad.fill(0.5)
    s.grad.fill(0.25)
    q.grad.fill(-1)
    r.grad.fill(1)
    for ref x in [ParamRef(p), ParamRef(q), ParamRef(r), ParamRef(z)]:
        x.set_has_grad(True)
    for bad in [
        AdagradGroup[S](lr_decay=-0.5),
        AdagradGroup[S](eps=-1),
        AdagradGroup[S](weight_decay=inf[S]()),
        AdagradGroup[S](initial_accumulator_value=-1),
        AdagradGroup[S](initial_accumulator_value=inf[S]()),
        AdagradGroup[S](lr=-1),
    ]:
        with assert_raises():
            _ = Adagrad[dtype](
                [ParamRef(p)],
                lr=bad.lr,
                lr_decay=bad.lr_decay,
                weight_decay=bad.weight_decay,
                eps=bad.eps,
                initial_accumulator_value=bad.initial_accumulator_value,
            )
    var params: List[ParamRef[dtype]] = [
        ParamRef(p),
        ParamRef(s),
        ParamRef(q),
        ParamRef(r),
        ParamRef(z),
    ]
    var opt = Adagrad[dtype](
        params.copy(),
        lr=0.01,
        lr_decay=0.1,
        weight_decay=0.05,
        initial_accumulator_value=0.5,
    )
    opt.set_groups([2, 3], [Scalar[S](0.01), Scalar[S](0.02)])
    assert_equal(opt.group(1).lr_decay, Scalar[S](0.1))
    assert_equal(opt.group(1).weight_decay, Scalar[S](0.05))
    assert_equal(opt.group(1).initial_accumulator_value, Scalar[S](0.5))
    assert_equal(opt.group(1).eps, Scalar[S](1e-10))
    opt.set_groups(
        [2, 2, 1],
        [
            AdagradGroup[S](
                lr=0.1,
                lr_decay=0.5,
                weight_decay=0.1,
                initial_accumulator_value=0.25,
            ),
            AdagradGroup[S](lr=0.2, eps=1e-3, initial_accumulator_value=1),
            AdagradGroup[S](lr=0.05, lr_decay=0.01, weight_decay=0.2),
        ],
    )
    for bad in [
        AdagradGroup[S](lr=0.2, lr_decay=-1),
        AdagradGroup[S](lr=0.2, lr_decay=inf[S]()),
        AdagradGroup[S](lr=0.2, eps=-1e-3),
        AdagradGroup[S](lr=0.2, weight_decay=-1),
        AdagradGroup[S](lr=0.2, initial_accumulator_value=-1),
        AdagradGroup[S](lr=-1),
    ]:
        with assert_raises():
            opt.set_group(1, bad)
    with assert_raises():
        opt.set_group(3, AdagradGroup[S]())
    assert_equal(opt.group(1).eps, Scalar[S](1e-3))
    # initial_accumulator_value refills the sums until the first step.
    opt.set_group(
        1, AdagradGroup[S](lr=0.2, eps=1e-3, initial_accumulator_value=2)
    )
    var changed = opt.state_dict()
    assert_equal(changed.buffer("sum", 2).load(1), Scalar[S](2))
    assert_equal(changed.buffer("sum", 0).load(2), Scalar[S](0.25))
    assert_equal(changed.host[1], Scalar[S](2))
    opt.set_group(
        1, AdagradGroup[S](lr=0.2, eps=1e-3, initial_accumulator_value=1)
    )
    var initial = opt.state_dict()
    assert_equal(initial.buffer("sum", 3).load(0), Scalar[S](1))
    assert_equal(initial.buffer("sum", 1).load(0), Scalar[S](0.25))
    var xp: List[Float64] = [1, 0.25]
    var xs: List[Float64] = [0.5, 0.25]
    var xq: List[Float64] = [-2, 1]
    var xr: List[Float64] = [3, 1]
    var gp = Float64(Scalar[dtype](0.5))
    var gs = Float64(Scalar[dtype](0.25))
    var gq = Float64(Scalar[dtype](-1))
    var gr = Float64(Scalar[dtype](1))
    var graphed = dp.is_gpu() and dq.is_gpu()

    def run() raises {mut opt}:
        opt.step()

    # Steps 1 and 2: s has no gradient yet, q has none in step 2.
    opt.step()
    _ref(xp, gp, opt.group(0), 1)
    _ref(xq, gq, opt.group(1), 1)
    _ref(xr, gr, opt.group(1), 1)
    ParamRef(q).set_has_grad(False)
    opt.step()
    _ref(xp, gp, opt.group(0), 2)
    _ref(xr, gr, opt.group(1), 2)
    ParamRef(q).set_has_grad(True)
    var saved = opt.state_dict()
    assert_equal(saved.steps[0], 2)
    assert_equal(saved.steps[1], 0)
    assert_equal(saved.steps[2], 1)
    assert_equal(saved.steps[3], 2)
    assert_equal(saved.steps[4], 2)
    # After the first step, initial_accumulator_value is fixed.
    with assert_raises():
        opt.set_group(
            1, AdagradGroup[S](lr=0.2, eps=1e-3, initial_accumulator_value=2)
        )
    with assert_raises():
        opt.set_groups([5], [Scalar[S](1)])
    assert_equal(opt.group(1).initial_accumulator_value, Scalar[S](1))
    # Steps 3 and 4 with new settings, replayed without recapture on a GPU.
    # s first gets a gradient in step 3.
    ParamRef(s).set_has_grad(True)
    opt.set_group(
        0,
        AdagradGroup[S](
            lr=0.15,
            lr_decay=0.25,
            eps=1e-6,
            weight_decay=0,
            initial_accumulator_value=0.25,
        ),
    )
    opt.set_group(
        1,
        AdagradGroup[S](
            lr=0.3, lr_decay=1, eps=1e-4, initial_accumulator_value=1
        ),
    )

    def changes() raises {mut opt}:
        opt.set_group(
            0,
            AdagradGroup[S](
                lr=0.1,
                lr_decay=0.75,
                eps=1e-5,
                weight_decay=0.4,
                initial_accumulator_value=0.25,
            ),
        )
        opt.set_group_lr(1, 0.05)
        opt.set_group(2, AdagradGroup[S](lr=0.1, lr_decay=0, weight_decay=0))

    if graphed:
        # One capture, replayed after each change without recapture.
        var graph = capture(dp, run)
        graph.replay()
        _ref(xp, gp, opt.group(0), 3)
        _ref(xs, gs, opt.group(0), 1)
        _ref(xq, gq, opt.group(1), 2)
        _ref(xr, gr, opt.group(1), 3)
        changes()
        graph.replay()
        _ref(xp, gp, opt.group(0), 4)
        _ref(xs, gs, opt.group(0), 2)
        _ref(xq, gq, opt.group(1), 3)
        _ref(xr, gr, opt.group(1), 4)
        opt.set_group_lr(1, 0.07)
        graph.replay()
        _ref(xp, gp, opt.group(0), 5)
        _ref(xs, gs, opt.group(0), 3)
        _ref(xq, gq, opt.group(1), 4)
        _ref(xr, gr, opt.group(1), 5)
    else:
        opt.step()
        _ref(xp, gp, opt.group(0), 3)
        _ref(xs, gs, opt.group(0), 1)
        _ref(xq, gq, opt.group(1), 2)
        _ref(xr, gr, opt.group(1), 3)
        changes()
        opt.step()
        _ref(xp, gp, opt.group(0), 4)
        _ref(xs, gs, opt.group(0), 2)
        _ref(xq, gq, opt.group(1), 3)
        _ref(xr, gr, opt.group(1), 4)
    var t = 5 if graphed else 4
    var state = opt.state_dict()
    assert_equal(state.steps[0], t)
    assert_equal(state.steps[1], t - 2)
    assert_equal(state.steps[2], t - 1)
    assert_equal(state.steps[3], t)
    assert_equal(state.steps[4], t)
    assert_equal(len(state.settings), 12)
    assert_equal(len(state.host), 3)
    assert_equal(len(state.exact), 6)
    assert_equal(len(state.flags), 0)
    assert_equal(state.adagrad_group(0).lr_decay, Scalar[S](0.75))
    assert_equal(state.adagrad_group(1).initial_accumulator_value, Scalar[S](1))
    assert_equal(state.adagrad_group(2).weight_decay, Scalar[S](0))
    assert_equal(state.exact[2 + _LR], Float64(opt.group_lr(1)))
    with assert_raises():
        _ = state.rmsprop_group(0)
    var tag = String(dtype) + " " + String(dp) + "/" + String(dq)
    var refs = [xp^, xs^, xq^, xr^]
    for k in range(4):
        var host = params[k].tensor().cpu()
        for i in range(host.size):
            var actual: Float64
            comptime if dtype == DType.bfloat16:
                actual = Float64(state.master[k].load(i))
                assert_equal(
                    host.load(i), state.master[k].load(i).cast[dtype]()
                )
            else:
                actual = Float64(host.load(i))
            results.assert_close(
                actual, refs[k][0], "Adagrad p " + tag, atol=tol
            )
            results.assert_close(
                Float64(state.buffer("sum", k).load(i)),
                refs[k][1],
                "Adagrad sum " + tag,
                atol=tol,
            )
    # A fresh optimizer takes the saved groups, steps and sums, and
    # continues exactly. Malformed states change nothing.
    var p2 = Parameter[dtype](p.value.clone())
    var s2 = Parameter[dtype](s.value.clone())
    var q2 = Parameter[dtype](q.value.clone())
    var r2 = Parameter[dtype](r.value.clone())
    var z2 = Parameter[dtype](Tensor[dtype].zeros([0], dq))
    p2.grad.fill(0.5)
    s2.grad.fill(0.25)
    q2.grad.fill(-1)
    r2.grad.fill(1)
    var fresh_params: List[ParamRef[dtype]] = [
        ParamRef(p2),
        ParamRef(s2),
        ParamRef(q2),
        ParamRef(r2),
        ParamRef(z2),
    ]
    for ref x in fresh_params:
        x.set_has_grad(True)
    var fresh = Adagrad[dtype](fresh_params.copy(), lr=1)
    with assert_raises():
        fresh.load_state_dict(state)
    fresh.set_groups([2, 2, 1], [Scalar[S](1), Scalar[S](1), Scalar[S](1)])
    var bad = opt.state_dict()
    bad.buffers[0][1] = None
    with assert_raises():
        fresh.load_state_dict(bad)
    bad = opt.state_dict()
    bad.set_buffer("sum", 4, Tensor[S].zeros([1], Device.cpu()))
    with assert_raises():
        fresh.load_state_dict(bad)
    bad = opt.state_dict()
    var negative = bad.buffer("sum", 1)
    negative.store(0, -1)
    with assert_raises():
        fresh.load_state_dict(bad)
    bad = opt.state_dict()
    var broken = bad.buffer("sum", 0)
    broken.store(1, inf[S]())
    with assert_raises():
        fresh.load_state_dict(bad)
    bad = opt.state_dict()
    bad.exact[_LR_DECAY] += 1
    with assert_raises(contains="Float64"):
        fresh.load_state_dict(bad)
    bad = opt.state_dict()
    bad.exact.append(0)
    with assert_raises():
        fresh.load_state_dict(bad)
    bad = opt.state_dict()
    bad.settings[4 + _LR_DECAY] = -0.5
    bad.exact[2 + _LR_DECAY] = -0.5
    with assert_raises():
        fresh.load_state_dict(bad)
    bad = opt.state_dict()
    bad.host[2] = -1
    with assert_raises(contains="initial_accumulator_value"):
        fresh.load_state_dict(bad)
    bad = opt.state_dict()
    bad.steps[4] = -1
    with assert_raises():
        fresh.load_state_dict(bad)
    assert_equal(fresh.group(0).lr_decay, Scalar[S](0))
    fresh.load_state_dict(state)
    assert_equal(fresh.group(0).lr_decay, Scalar[S](0.75))
    assert_equal(fresh.group(1).initial_accumulator_value, Scalar[S](1))
    with assert_raises():
        fresh.set_group(2, AdagradGroup[S](initial_accumulator_value=1))
    opt.step()
    fresh.step()
    var after = fresh.state_dict()
    assert_equal(after.steps[0], t + 1)
    assert_equal(after.steps[1], t - 1)
    assert_equal(after.steps[4], t + 1)
    var whole = opt.state_dict()
    for i in range(4):
        var a = params[i].tensor().cpu()
        var b = fresh_params[i].tensor().cpu()
        for j in range(a.size):
            assert_equal(b.load(j), a.load(j))
        var sa = whole.buffer("sum", i)
        var sb = after.buffer("sum", i)
        for j in range(sa.size):
            assert_equal(sb.load(j), sa.load(j))


def _large[dtype: DType](device: Device) raises:
    """Weight decay on the vector path, its scalar tail and unaligned
    views, eagerly on the CPU and replayed with a new rate on a GPU. Every
    value here is exact in bfloat16."""
    comptime n = 1048579
    # p = 1 and g = 0 with weight decay 2. Step 1: g = 2, sum = 4 and
    # p = 1 - 0.5 * 2 / 2 = 0.5. Step 2, at lr 1.5 halved by lr_decay 1:
    # g = 1, sum = 5 and p = 0.5 - 0.75 / sqrt(5), rounded from float32.
    for offset in range(2):
        var data = Tensor[dtype].zeros([n + 2, 1], device)
        data.fill(1)
        var p = Parameter[dtype](data.slice(offset, 0, n, 1))
        p.grad.fill(0)
        ParamRef(p).set_has_grad(True)
        var opt = Adagrad[dtype](
            [ParamRef(p)], lr=0.5, lr_decay=1, eps=0, weight_decay=2
        )

        def step() raises {mut opt}:
            opt.step()

        if device.is_gpu():
            var graph = capture(device, step)
            graph.replay()
            var host = data.cpu()
            for i in [0, 1, n - 4, n - 3, n - 2, n - 1]:
                assert_equal(host.load(i + offset), Scalar[dtype](0.5))
            opt.set_lr(1.5)
            graph.replay()
        else:
            opt.step()
            var host = data.cpu()
            for i in [0, 1, n - 4, n - 3, n - 2, n - 1]:
                assert_equal(host.load(i + offset), Scalar[dtype](0.5))
            opt.set_lr(1.5)
            opt.step()
        var host = data.cpu()
        var expected = Float32(0.5) - Float32(0.75) / sqrt(Float32(5))
        for i in [0, 1, n - 4, n - 3, n - 2, n - 1]:
            assert_equal(host.load(i + offset), expected.cast[dtype]())
        assert_equal(host.load(n + offset), Scalar[dtype](1))
        if offset:
            assert_equal(host.load(0), Scalar[dtype](1))
        var state = opt.state_dict()
        assert_equal(state.steps[0], 2)
        assert_equal(state.buffer("sum", 0).load(n - 1), 5)


def _exact_rates(device: Device) raises:
    """Python's floats reach the step's learning rate unrounded: 0.1, a
    rate float32 cannot hold, gives lr / (1 + (t - 1) * lr_decay) of the
    Float64 rate, rounded once, and a resume keeps it."""
    var p = Parameter[F32](Tensor[F32].zeros([1], device))
    p.grad.fill(1)
    ParamRef(p).set_has_grad(True)
    var row = AdagradGroup[F32](lr=0.1, lr_decay=0.1, eps=0)._row()
    var host: List[Float32] = [0]
    var exact: List[Float64] = [0.1, 0.1]
    var opt = Adagrad[F32]._from_rows([ParamRef(p)], [1], row, host, exact)
    var expected = Float32(0)
    var differs = False
    for t in range(1, 51):
        opt.step()
        var clr = Float32(0.1 / (1 + Float64(t - 1) * 0.1))
        expected = expected + (-clr * 1) / sqrt(Float32(t))
        assert_equal(p.value.cpu().load(0), expected)
        # The float32 settings give another rate at some steps.
        var lr32 = Float64(Float32(0.1))
        differs |= clr != Float32(lr32 / (1 + Float64(t - 1) * lr32))
    assert_true(differs)
    var state = opt.state_dict()
    assert_equal(state.exact[_LR], 0.1)
    assert_equal(state.exact[_LR_DECAY], 0.1)
    var q = Parameter[F32](p.value.clone())
    q.grad.fill(1)
    ParamRef(q).set_has_grad(True)
    var fresh = Adagrad[F32]([ParamRef(q)])
    fresh.load_state_dict(state)
    opt.step()
    fresh.step()
    assert_equal(q.value.cpu().load(0), p.value.cpu().load(0))
    assert_equal(fresh.state_dict().exact[_LR], 0.1)
    # A direct write to lr is its own Float64 rate.
    fresh.lr = 0.5
    assert_equal(fresh.state_dict().exact[_LR], 0.5)
    fresh.step()
    assert_equal(fresh.state_dict().exact[_LR], 0.5)


def _failed_fill(device: Device) raises:
    """A change of initial_accumulator_value whose new sums fail part way
    changes nothing: the settings and the sums stay, and a retry refills
    every sum of the group."""
    var p = Parameter[F32](Tensor[F32].zeros([3], device))
    var q = Parameter[F32](Tensor[F32].zeros([2], device))
    p.value.fill(1)
    q.value.fill(1)
    p.grad.fill(2)
    q.grad.fill(2)
    for ref x in [ParamRef(p), ParamRef(q)]:
        x.set_has_grad(True)
    var opt = Adagrad[F32]([ParamRef(p), ParamRef(q)], lr=0.5, eps=0)
    var three = AdagradGroup[F32](lr=0.5, eps=0, initial_accumulator_value=3)
    # Fail at the second new sum, after the first one is filled.
    opt._fail_at = 2
    with assert_raises(contains="injected"):
        opt.set_group(0, three)
    with assert_raises(contains="injected"):
        opt.set_groups([1, 1], [three.copy(), three.copy()])
    with assert_raises():
        _ = opt.group(1)
    assert_equal(opt.group(0).initial_accumulator_value, 0)
    var before = opt.state_dict()
    assert_equal(before.host[0], 0)
    for i in range(2):
        var sum = before.buffer("sum", i)
        for j in range(sum.size):
            assert_equal(sum.load(j), 0)
    opt._fail_at = -1
    opt.set_group(0, three)
    assert_equal(opt.group(0).initial_accumulator_value, 3)
    opt.step()
    # sum = 3 + 2 * 2 = 7 and p = 1 - 0.5 * 2 / sqrt(7) everywhere.
    var expected = Float32(1) + Float32(-0.5 * 2) / sqrt(Float32(7))
    var state = opt.state_dict()
    for ref x in [ParamRef(p), ParamRef(q)]:
        var host = x.tensor().cpu()
        for j in range(host.size):
            assert_equal(host.load(j), expected)
    for i in range(2):
        var sum = state.buffer("sum", i)
        for j in range(sum.size):
            assert_equal(sum.load(j), 7)


def adagrad_test() raises:
    var results = TensorTestResults()
    var cpu = Device.cpu()
    for device in [cpu, Device.gpu()]:
        if device.is_gpu() and gpu_count() == 0:
            continue
        _large[F32](device)
        _large[DType.bfloat16](device)
        _exact_rates(device)
        _failed_fill(device)
    _settings[F32](results, cpu, cpu)
    _settings[DType.bfloat16](results, cpu, cpu)
    _settings[DType.float64](results, cpu, cpu)
    if gpu_count():
        var gpu = Device.gpu()
        _settings[F32](results, gpu, gpu)
        _settings[DType.bfloat16](results, gpu, gpu)
        _settings[F32](results, cpu, gpu)
    results.print_summary()
    if results.failed:
        raise Error("Adagrad tests failed")


def main() raises:
    adagrad_test()
