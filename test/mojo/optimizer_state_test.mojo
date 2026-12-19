"""Independent optimizer snapshots, including low precision master weights."""

from std.math import sqrt
from std.memory import bitcast
from std.testing import assert_equal, assert_false, assert_raises, assert_true

import ember.autograd as ag
from ember import gpu_count
from ember.nn import (
    Buffers,
    Linear,
    ModuleState,
    Parameter,
    ParamRef,
    get_rng_state,
    set_rng_state,
)
from ember.optim import Adam, AdamGroup, OptimizerState, SGD
from ember.tensor import Device, Tensor, capture
from test.utils.test_results import TensorTestResults

comptime F32 = DType.float32


def _update(model: Linear[F32], mut opt: Adam[F32]) raises:
    var tape = ag.Tape[F32]()
    var x = Tensor[F32].zeros([3, 2], Device.cpu())
    x.rand()
    opt.zero_grad()
    var y = model(tape, tape.input(x.view()))
    tape.backward(ag.sum(tape, y))
    opt.step()


def _resume(mut results: TensorTestResults) raises:
    var model = Linear[F32](2, 1)
    var opt = Adam[F32](model.parameters())
    var buf = Buffers[F32]()
    var count = Tensor[F32].zeros([1], Device.cpu())
    buf.register_buffer("count", count)
    _update(model, opt)
    count.fill(1)
    var saved = ModuleState[F32](model.named_parameters(), buf.named_buffers())
    var moments = opt.state_dict()
    var rng = get_rng_state()
    count.fill(2)
    _update(model, opt)
    var resumed = Linear[F32](2, 1)
    var restored = Buffers[F32]()
    var step = Tensor[F32].zeros([1], Device.cpu())
    restored.register_buffer("count", step)
    saved.restore(resumed.named_parameters(), restored.named_buffers())
    assert_equal(step.load(0), Float32(1))
    var fresh = Adam[F32](resumed.parameters(), lr=1)
    fresh.load_state_dict(moments)
    set_rng_state(rng)
    _update(resumed, fresh)
    for i in range(2):
        results.assert_close(
            Float64(resumed.weight.value.load(i)),
            Float64(model.weight.value.load(i)),
            "exact resumed weight",
            atol=0,
            rtol=0,
        )
    assert_equal(resumed.bias.value.load(0), model.bias.value.load(0))
    assert_equal(
        fresh.state_dict().buffer("exp_avg", 0).load(0),
        opt.state_dict().buffer("exp_avg", 0).load(0),
    )


def _check[dtype: DType](mut results: TensorTestResults) raises:
    var p = Parameter[dtype](Tensor[dtype].zeros([2], Device.cpu()))
    p.value.fill(1)
    p.grad.fill(1)
    ParamRef(p).set_has_grad(True)
    var a = Adam[dtype]([ParamRef(p)], lr=0.001)
    a.step()
    var state = a.state_dict()
    var q = Parameter[dtype](p.value.clone())
    q.grad.fill(1)
    ParamRef(q).set_has_grad(True)
    var b = Adam[dtype]([ParamRef(q)], lr=0.5)
    b.load_state_dict(state)
    a.step()
    b.step()
    assert_equal(a.state_dict().steps[0], 2)
    results.assert_close(Float64(b.state_dict().steps[0]), 2, "resume step")
    results.assert_close(
        Float64(p.value.load(0)),
        Float64(q.value.load(0)),
        "resumed weight",
        atol=0,
        rtol=0,
    )
    assert_equal(state.steps[0], 1)
    assert_equal(
        a.state_dict().buffer("exp_avg", 0).load(0),
        b.state_dict().buffer("exp_avg", 0).load(0),
    )
    assert_equal(state.kind, OptimizerState[dtype].ADAM)
    assert_true(state.names == ["exp_avg", "exp_avg_sq"])
    assert_equal(state.adam_group(0).lr, a.group(0).lr)
    var variance = state.buffer("exp_avg_sq", 0)
    variance.store(0, -1)
    with assert_raises():
        b.load_state_dict(state)
    assert_equal(b.state_dict().steps[0], 2)
    var s = SGD[dtype]([ParamRef(p)], lr=0.001)
    s.step()
    var snapshot = s.state_dict()
    var t = SGD[dtype]([ParamRef(p)], lr=1)
    t.load_state_dict(snapshot)
    assert_equal(t.lr, s.lr)
    # SGD without momentum has no buffers and counts no steps.
    assert_equal(snapshot.kind, OptimizerState[dtype].SGD)
    assert_equal(len(snapshot.names), 0)
    assert_equal(snapshot.steps[0], 0)
    with assert_raises():
        _ = snapshot.adam_group(0)
    snapshot.steps[0] = 1
    with assert_raises():
        t.load_state_dict(snapshot)
    snapshot.steps[0] = 0
    comptime if dtype == DType.bfloat16:
        assert_equal(
            t.state_dict().master[0].load(0), snapshot.master[0].load(0)
        )
        assert_equal(
            a.state_dict().master[0].load(0), b.state_dict().master[0].load(0)
        )
    with assert_raises():
        t.load_state_dict(state)


def _groups[dtype: DType](device: Device) raises:
    var p = Parameter[dtype](Tensor[dtype].zeros([3], device))
    var q = Parameter[dtype](Tensor[dtype].zeros([3], device))
    p.grad.fill(1)
    q.grad.fill(1)
    ParamRef(p).set_has_grad(True)
    ParamRef(q).set_has_grad(True)
    with assert_raises():
        _ = SGD[dtype]([ParamRef(p), ParamRef(p)], lr=1)
    var opt = SGD[dtype]([ParamRef(p), ParamRef(q)], lr=1)
    with assert_raises():
        opt.set_groups([1, 2], [1, 1])
    with assert_raises():
        opt.set_groups([1, 1], [1, -1])
    opt.set_groups([1, 1], [0.125, 0.25])
    with assert_raises():
        opt.set_group_lr(-1, 1)
    with assert_raises():
        opt.set_group_lr(2, 1)
    with assert_raises():
        opt.set_lr(-1)
    if device.is_gpu():

        def step() raises {mut opt}:
            opt.step()

        var graph = capture(device, step)
        graph.replay()
        opt.set_group_lr(1, 0)
        graph.replay()
        opt.set_lr(0.25)
        graph.replay()
    else:
        opt.step()
        opt.set_group_lr(1, 0)
        opt.step()
        opt.set_lr(0.25)
        opt.step()
    assert_equal(p.value.cpu().load(0), Scalar[dtype](-0.5))
    assert_equal(q.value.cpu().load(0), Scalar[dtype](-0.5))
    with assert_raises():
        opt.set_groups([2], [1])
    opt.lr = 0
    opt.step()
    assert_equal(p.value.cpu().load(0), Scalar[dtype](-0.5))
    assert_equal(q.value.cpu().load(0), Scalar[dtype](-0.75))
    var state = opt.state_dict()
    var fresh = SGD[dtype]([ParamRef(p), ParamRef(q)], lr=1)
    with assert_raises():
        fresh.load_state_dict(state)
    fresh.set_groups([1, 1], [1, 1])
    state.settings[1] = -1
    with assert_raises():
        fresh.load_state_dict(state)
    assert_equal(Float32(fresh.group_lr(0)), Float32(1))
    state.settings[1] = 0.25
    fresh.load_state_dict(state)
    fresh.step()
    assert_equal(p.value.cpu().load(0), Scalar[dtype](-0.5))
    assert_equal(q.value.cpu().load(0), Scalar[dtype](-1))

    var adam = Adam[dtype]([ParamRef(p), ParamRef(q)])
    adam.set_groups([1, 1], [0.125, 0.25])
    if device.is_gpu():

        def update() raises {mut adam}:
            adam.step()

        var replay = capture(device, update)
        replay.replay()
        adam.set_group_lr(0, 0)
        replay.replay()
        adam.set_lr(0.125)
        replay.replay()
    else:
        adam.step()
        adam.set_group_lr(0, 0)
        adam.step()
        adam.set_lr(0.125)
        adam.step()
    assert_equal(p.value.cpu().load(0), Scalar[dtype](-0.75))
    assert_equal(q.value.cpu().load(0), Scalar[dtype](-1.625))
    adam.set_group_lr(1, 0)
    var moments = adam.state_dict()
    assert_equal(moments.steps[0], 3)
    assert_equal(moments.steps[1], 3)
    var restored = Adam[dtype]([ParamRef(p), ParamRef(q)])
    restored.set_groups([1, 1], [1, 1])
    restored.load_state_dict(moments)
    restored.step()
    assert_equal(restored.state_dict().steps[0], 4)
    assert_equal(p.value.cpu().load(0), Scalar[dtype](-0.875))
    assert_equal(q.value.cpu().load(0), Scalar[dtype](-1.625))


def _structural[dtype: DType](device: Device) raises:
    """decoupled_weight_decay takes effect until the first step, a capture
    or a loaded state, and is fixed after it."""
    var p = Parameter[dtype](Tensor[dtype].zeros([5], device))
    var q = Parameter[dtype](Tensor[dtype].zeros([5], device))
    var r = Parameter[dtype](Tensor[dtype].zeros([5], device))
    p.value.fill(1.5)
    q.value.fill(1.5)
    r.value.fill(1.5)
    p.grad.fill(0.25)
    q.grad.fill(0.25)
    ParamRef(p).set_has_grad(True)
    ParamRef(q).set_has_grad(True)
    var changed = Adam[dtype]([ParamRef(p)], lr=0.1, weight_decay=0.2)
    var direct = Adam[dtype](
        [ParamRef(q)], lr=0.1, weight_decay=0.2, decoupled_weight_decay=True
    )
    var group = changed.group(0)
    for flag in [True, False, True]:
        group.decoupled_weight_decay = flag
        changed.set_group(0, group)
    changed.step()
    direct.step()
    for i in range(5):
        assert_equal(p.value.cpu().load(i), q.value.cpu().load(i))
    group.decoupled_weight_decay = False
    with assert_raises():
        changed.set_group(0, group)
    var loaded = Adam[dtype]([ParamRef(r)])
    loaded.load_state_dict(direct.state_dict())
    assert_true(loaded.group(0).decoupled_weight_decay)
    with assert_raises():
        loaded.set_group(0, group)
    if device.is_gpu():
        var captured = Adam[dtype]([ParamRef(r)])

        def update() raises {mut captured}:
            captured.step()

        _ = capture(device, update)
        group = captured.group(0)
        group.decoupled_weight_decay = True
        with assert_raises():
            captured.set_group(0, group)


def _ref_step(
    mut x: List[Float64], g_in: Float64, t: Int, group: AdamGroup
) raises:
    """One Adam step of [param, exp_avg, exp_avg_sq] in Float64."""
    var g = g_in
    var lr = Float64(group.lr)
    var wd = Float64(group.weight_decay)
    var b1 = Float64(group.beta1)
    var b2 = Float64(group.beta2)
    if wd != 0:
        if group.decoupled_weight_decay:
            x[0] *= 1 - lr * wd
        else:
            g += wd * x[0]
    x[1] += (1 - b1) * (g - x[1])
    x[2] = b2 * x[2] + (1 - b2) * g * g
    var c2 = sqrt(1 - b2 ** Float64(t))
    x[0] -= (
        lr
        / (1 - b1 ** Float64(t))
        * x[1]
        / (sqrt(x[2]) / c2 + Float64(group.eps))
    )


def _adam_settings[
    dtype: DType
](mut results: TensorTestResults, dp: Device, dq: Device) raises:
    """Per-parameter steps, weight decay and group settings against a
    Float64 reference, eagerly and in replays, then an exact resume."""
    comptime S = Adam[dtype].state_dtype
    comptime tol = 1e-12 if dtype == DType.float64 else 2e-6
    var p = Parameter[dtype](Tensor[dtype].zeros([3], dp))
    var q = Parameter[dtype](Tensor[dtype].zeros([2], dq))
    p.value.fill(1)
    q.value.fill(-2)
    p.grad.fill(0.5)
    q.grad.fill(-1)
    ParamRef(p).set_has_grad(True)
    ParamRef(q).set_has_grad(True)
    var opt = Adam[dtype]([ParamRef(p), ParamRef(q)])
    opt.set_groups(
        [1, 1],
        [
            AdamGroup[S](
                lr=0.1, beta1=0.8, beta2=0.99, eps=1e-6, weight_decay=0.1
            ),
            AdamGroup[S](
                lr=0.05, weight_decay=0.2, decoupled_weight_decay=True
            ),
        ],
    )
    assert_true(opt.group(1).decoupled_weight_decay)
    assert_equal(opt.group(0).beta1, Scalar[S](0.8))
    for bad in [
        AdamGroup[S](beta1=1),
        AdamGroup[S](beta2=-0.5),
        AdamGroup[S](eps=0),
        AdamGroup[S](weight_decay=-1),
        AdamGroup[S](lr=-1),
    ]:
        with assert_raises():
            opt.set_group(0, bad)
    with assert_raises():
        opt.set_group(2, AdamGroup[S]())
    assert_equal(opt.group(0).beta1, Scalar[S](0.8))
    assert_equal(opt.group(0).weight_decay, Scalar[S](0.1))
    var xp: List[Float64] = [1, 0, 0]
    var xq: List[Float64] = [-2, 0, 0]
    var gp = Float64(Scalar[dtype](0.5))
    var gq = Float64(Scalar[dtype](-1))
    var graphed = dp.is_gpu() and dq.is_gpu()

    def run() raises {mut opt}:
        opt.step()

    # Step 1, then step 2 without a gradient for q: q keeps step 1.
    opt.step()
    _ref_step(xp, gp, 1, opt.group(0))
    _ref_step(xq, gq, 1, opt.group(1))
    ParamRef(q).set_has_grad(False)
    opt.step()
    _ref_step(xp, gp, 2, opt.group(0))
    ParamRef(q).set_has_grad(True)
    with assert_raises():
        opt.set_groups([2], [Scalar[S](1)])
    var flipped = opt.group(1)
    flipped.decoupled_weight_decay = False
    with assert_raises():
        opt.set_group(1, flipped)
    assert_true(opt.group(1).decoupled_weight_decay)
    # Steps 3 and 4 with new settings, replayed without recapture on a GPU.
    opt.set_group(
        0,
        AdamGroup[S](lr=0.2, beta1=0.7, beta2=0.95, eps=1e-5, weight_decay=0.3),
    )
    if graphed:
        var graph = capture(dp, run)
        graph.replay()
        _ref_step(xp, gp, 3, opt.group(0))
        _ref_step(xq, gq, 2, opt.group(1))
        opt.set_group(
            1,
            AdamGroup[S](
                lr=0.02,
                beta1=0.85,
                beta2=0.9,
                eps=1e-4,
                weight_decay=0.4,
                decoupled_weight_decay=True,
            ),
        )
        opt.set_group_lr(0, 0.15)
        graph.replay()
    else:
        opt.step()
        _ref_step(xp, gp, 3, opt.group(0))
        _ref_step(xq, gq, 2, opt.group(1))
        opt.set_group(
            1,
            AdamGroup[S](
                lr=0.02,
                beta1=0.85,
                beta2=0.9,
                eps=1e-4,
                weight_decay=0.4,
                decoupled_weight_decay=True,
            ),
        )
        opt.set_group_lr(0, 0.15)
        opt.step()
    _ref_step(xp, gp, 4, opt.group(0))
    _ref_step(xq, gq, 3, opt.group(1))
    var state = opt.state_dict()
    assert_equal(state.steps[0], 4)
    assert_equal(state.steps[1], 3)
    assert_equal(len(state.settings), 10)
    assert_false(state.flags[0])
    assert_true(state.flags[1])
    var tag = String(dtype) + " " + String(dp) + "/" + String(dq)
    for i in range(3):
        var actual: Float64
        comptime if dtype == DType.bfloat16:
            actual = Float64(state.master[0].load(i))
            assert_equal(
                p.value.cpu().load(i), state.master[0].load(i).cast[dtype]()
            )
        else:
            actual = Float64(p.value.cpu().load(i))
        results.assert_close(actual, xp[0], "Adam p " + tag, atol=tol)
        results.assert_close(
            Float64(state.buffer("exp_avg_sq", 0).load(i)),
            xp[2],
            "Adam v " + tag,
            atol=tol,
        )
    for i in range(2):
        var actual: Float64
        comptime if dtype == DType.bfloat16:
            actual = Float64(state.master[1].load(i))
        else:
            actual = Float64(q.value.cpu().load(i))
        results.assert_close(actual, xq[0], "Adam q " + tag, atol=tol)
        results.assert_close(
            Float64(state.buffer("exp_avg", 1).load(i)),
            xq[1],
            "Adam m " + tag,
            atol=tol,
        )
    # A fresh optimizer resumes per-parameter steps and flags exactly.
    var p2 = Parameter[dtype](p.value.clone())
    var q2 = Parameter[dtype](q.value.clone())
    p2.grad.fill(0.5)
    q2.grad.fill(-1)
    ParamRef(p2).set_has_grad(True)
    ParamRef(q2).set_has_grad(True)
    var fresh = Adam[dtype]([ParamRef(p2), ParamRef(q2)], lr=1)
    with assert_raises():
        fresh.load_state_dict(state)
    fresh.set_groups([1, 1], [Scalar[S](1), Scalar[S](1)])
    var bad = opt.state_dict()
    bad.steps[1] = -1
    with assert_raises():
        fresh.load_state_dict(bad)
    bad.steps[1] = 3
    bad.settings[9] = -1
    with assert_raises():
        fresh.load_state_dict(bad)
    assert_false(fresh.group(1).decoupled_weight_decay)
    fresh.load_state_dict(state)
    assert_true(fresh.group(1).decoupled_weight_decay)
    assert_equal(fresh.group(1).weight_decay, Scalar[S](0.4))
    opt.step()
    fresh.step()
    var after = fresh.state_dict()
    assert_equal(after.steps[0], 5)
    assert_equal(after.steps[1], 4)
    for i in range(3):
        assert_equal(p2.value.cpu().load(i), p.value.cpu().load(i))
    for i in range(2):
        assert_equal(q2.value.cpu().load(i), q.value.cpu().load(i))


def _adam_count_rows(group_size: Int) raises:
    # 133 parameters span three mask words and leave a partial block.
    # Seven groups use register bounds; nineteen require device slots.
    comptime n = 133
    var gpu = Device.gpu()
    var params = List[ParamRef[F32]]()
    for i in range(n):
        var p = Parameter[F32](Tensor[F32].zeros([1], gpu))
        ParamRef(p).set_has_grad(i % 2 == 0)
        params.append(ParamRef(p))
    var opt = Adam[F32](params^)
    var sizes = List[Int]()
    var groups = List[AdamGroup[F32]]()
    for k in range(n // group_size):
        sizes.append(group_size)
        # Short powers of these binary fractions are exact in Float64.
        groups.append(
            AdamGroup[F32](
                lr=Float32(k + 1) / 128,
                beta1=Float32(k + 2) / 32,
                beta2=Float32(k + 40) / 64,
                weight_decay=0.125,
            )
        )
    opt.set_groups(sizes, groups)
    opt.step()
    for i in range(n):
        opt.params[i].set_has_grad(i % 5 != 1)

    def step() raises {mut opt}:
        opt.step()

    var graph = capture(gpu, step)
    opt.zero_grad()
    for replay in range(1, 3):
        graph.replay()
        var rows = opt._counts[0].cpu()
        for i in range(n):
            var t = Float64(Int(i % 2 == 0) + (replay if i % 5 != 1 else 0))
            ref g = groups[i // group_size]
            var lr = Float64(g.lr)
            var expected = SIMD[DType.float64, 4](0)
            if t != 0:
                expected = SIMD[DType.float64, 4](
                    t,
                    lr / (1 - Float64(g.beta1) ** t),
                    sqrt(1 - Float64(g.beta2) ** t),
                    1 - lr * Float64(g.weight_decay),
                )
            for j in range(4):
                assert_equal(
                    bitcast[DType.uint64](rows.load(4 * i + j)),
                    bitcast[DType.uint64](expected[j]),
                )


def _large_sgd[dtype: DType]() raises:
    # Cover the aligned vector path, its scalar tail and unaligned views.
    comptime n = 1048579
    for offset in range(2):
        var buf = Tensor[dtype].zeros([n + 2, 1], Device.gpu())
        var p = Parameter[dtype](buf.slice(offset, 0, n, 1))
        p.grad.fill(2)
        ParamRef(p).set_has_grad(True)
        var opt = SGD[dtype]([ParamRef(p)], lr=0.25)

        def step() raises {mut opt}:
            opt.step()

        var graph = capture(Device.gpu(), step)
        graph.replay()
        opt.set_lr(0.5)
        graph.replay()
        var host = buf.cpu()
        for i in [0, 1, n - 4, n - 3, n - 2, n - 1]:
            assert_equal(host.load(i + offset), Scalar[dtype](-1.5))
        assert_equal(host.load(n + offset), Scalar[dtype](0))
        if offset:
            assert_equal(host.load(0), Scalar[dtype](0))


def optimizer_state_test() raises:
    var results = TensorTestResults()
    if gpu_count():
        _large_sgd[F32]()
        _large_sgd[DType.bfloat16]()
    _resume(results)
    _check[DType.float32](results)
    _check[DType.bfloat16](results)
    for device in [Device.cpu(), Device.gpu()]:
        if device.is_gpu() and gpu_count() == 0:
            continue
        _groups[F32](device)
        _groups[DType.bfloat16](device)
        _structural[F32](device)
        _structural[DType.bfloat16](device)
    var cpu = Device.cpu()
    _adam_settings[F32](results, cpu, cpu)
    _adam_settings[DType.bfloat16](results, cpu, cpu)
    _adam_settings[DType.float64](results, cpu, cpu)
    if gpu_count():
        var gpu = Device.gpu()
        _adam_count_rows(19)
        _adam_count_rows(7)
        _adam_settings[F32](results, gpu, gpu)
        _adam_settings[DType.bfloat16](results, gpu, gpu)
        _adam_settings[F32](results, cpu, gpu)
    results.print_summary()
    if results.failed:
        raise Error("optimizer state tests failed")


def main() raises:
    optimizer_state_test()
