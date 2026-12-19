"""Independent optimizer snapshots, including low precision master weights."""

from std.math import inf, sqrt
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
from ember.optim import (
    Adam,
    AdamGroup,
    OptimizerState,
    RMSprop,
    RMSpropGroup,
    SGD,
    SGDGroup,
)
from ember.optim.state import (
    _ALPHA,
    _RMS_KEEP,
    _SGD_KEEP,
    _dampening_range,
    _from_key,
    _keep_matches,
    _key,
    _next_up32,
    _next_up64,
)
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
    assert_true(snapshot.names == ["momentum_buffer"])
    assert_false(snapshot.has_buffer("momentum_buffer", 0))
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
    # The learning rate of the second group, after the first row.
    var second = len(state.settings) // 2
    state.settings[second] = -1
    with assert_raises():
        fresh.load_state_dict(state)
    assert_equal(Float32(fresh.group_lr(0)), Float32(1))
    state.settings[second] = 0.25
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


def _sgd_ref(mut x: List[Float64], g_in: Float64, group: SGDGroup) raises:
    """One SGD step of [param, buffer, started] in Float64."""
    var d = g_in
    var m = Float64(group.momentum)
    var wd = Float64(group.weight_decay)
    if wd != 0:
        d += wd * x[0]
    if m != 0:
        if x[2] == 0:
            x[1] = d
            x[2] = 1
        else:
            x[1] = m * x[1] + (1 - Float64(group.dampening)) * d
        d = d + m * x[1] if group.nesterov else x[1]
    x[0] -= Float64(group.lr) * d


def _sgd_settings[
    dtype: DType
](mut results: TensorTestResults, dp: Device, dq: Device) raises:
    """Momentum, dampening, Nesterov and weight decay per group against a
    Float64 reference, eagerly and in replays, then an exact resume."""
    comptime S = SGD[dtype].state_dtype
    comptime tol = 1e-12 if dtype == DType.float64 else 2e-6
    var p = Parameter[dtype](Tensor[dtype].zeros([3], dp))
    var s = Parameter[dtype](Tensor[dtype].zeros([2], dp))
    var q = Parameter[dtype](Tensor[dtype].zeros([2], dq))
    var r = Parameter[dtype](Tensor[dtype].zeros([2], dq))
    p.value.fill(1)
    s.value.fill(0.5)
    q.value.fill(-2)
    r.value.fill(3)
    p.grad.fill(0.5)
    s.grad.fill(0.25)
    q.grad.fill(-1)
    r.grad.fill(1)
    for ref x in [ParamRef(p), ParamRef(q), ParamRef(r)]:
        x.set_has_grad(True)
    with assert_raises():
        _ = SGD[dtype]([ParamRef(p)], lr=0.1, nesterov=True)
    with assert_raises():
        _ = SGD[dtype](
            [ParamRef(p)], lr=0.1, momentum=0.9, dampening=0.1, nesterov=True
        )
    with assert_raises():
        _ = SGD[dtype]([ParamRef(p)], lr=0.1, momentum=-0.5)
    var params: List[ParamRef[dtype]] = [
        ParamRef(p),
        ParamRef(s),
        ParamRef(q),
        ParamRef(r),
    ]
    var opt = SGD[dtype](params.copy(), lr=0.1, momentum=0.9, weight_decay=0.05)
    with assert_raises():
        opt.set_groups(
            [2, 1, 1],
            [
                SGDGroup[S](lr=0.1),
                SGDGroup[S](lr=0.1, nesterov=True),
                SGDGroup[S](lr=0.1),
            ],
        )
    opt.set_groups([3, 1], [Scalar[S](0.1), Scalar[S](0.2)])
    assert_equal(opt.group(1).momentum, Scalar[S](0.9))
    assert_equal(opt.group(1).weight_decay, Scalar[S](0.05))
    opt.set_groups(
        [2, 1, 1],
        [
            SGDGroup[S](lr=0.1, momentum=0.9, dampening=0.5, weight_decay=0.1),
            SGDGroup[S](lr=0.05, momentum=0.8, weight_decay=0.2, nesterov=True),
            SGDGroup[S](lr=0.2, weight_decay=0.3),
        ],
    )
    assert_true(opt.group(1).nesterov)
    assert_equal(opt.group(0).dampening, Scalar[S](0.5))
    for bad in [
        SGDGroup[S](lr=0.05, momentum=0, nesterov=True),
        SGDGroup[S](lr=0.05, momentum=0.8, dampening=0.1, nesterov=True),
        SGDGroup[S](lr=0.05, momentum=-0.8, nesterov=True),
        SGDGroup[S](lr=0.05, momentum=0.8, weight_decay=-1, nesterov=True),
        SGDGroup[S](lr=-1, momentum=0.8, nesterov=True),
    ]:
        with assert_raises():
            opt.set_group(1, bad)
    with assert_raises():
        opt.set_group(0, SGDGroup[S](lr=0.1, momentum=0.9, dampening=inf[S]()))
    with assert_raises():
        opt.set_group(3, SGDGroup[S](lr=0.1))
    assert_equal(opt.group(1).momentum, Scalar[S](0.8))
    assert_equal(opt.group(1).weight_decay, Scalar[S](0.2))
    assert_equal(opt.group(0).dampening, Scalar[S](0.5))
    # Structural settings change until the first step, with buffers.
    opt.set_group(2, SGDGroup[S](lr=0.2, momentum=0.5, weight_decay=0.3))
    assert_true(opt.state_dict().has_buffer("momentum_buffer", 3))
    opt.set_group(1, SGDGroup[S](lr=0.05, momentum=0.8, weight_decay=0.2))
    assert_false(opt.group(1).nesterov)
    opt.set_group(2, SGDGroup[S](lr=0.2, weight_decay=0.3))
    opt.set_group(
        1, SGDGroup[S](lr=0.05, momentum=0.8, weight_decay=0.2, nesterov=True)
    )
    var fresh_state = opt.state_dict()
    assert_false(fresh_state.has_buffer("momentum_buffer", 3))
    assert_true(fresh_state.has_buffer("momentum_buffer", 2))
    var xp: List[Float64] = [1, 0, 0]
    var xs: List[Float64] = [0.5, 0, 0]
    var xq: List[Float64] = [-2, 0, 0]
    var xr: List[Float64] = [3, 0, 0]
    var gp = Float64(Scalar[dtype](0.5))
    var gs = Float64(Scalar[dtype](0.25))
    var gq = Float64(Scalar[dtype](-1))
    var gr = Float64(Scalar[dtype](1))
    var graphed = dp.is_gpu() and dq.is_gpu()

    def run() raises {mut opt}:
        opt.step()

    # Steps 1 and 2: s has no gradient yet, q has none in step 2.
    opt.step()
    _sgd_ref(xp, gp, opt.group(0))
    _sgd_ref(xq, gq, opt.group(1))
    _sgd_ref(xr, gr, opt.group(2))
    ParamRef(q).set_has_grad(False)
    opt.step()
    _sgd_ref(xp, gp, opt.group(0))
    _sgd_ref(xr, gr, opt.group(2))
    ParamRef(q).set_has_grad(True)
    var saved = opt.state_dict()
    assert_equal(saved.steps[0], 2)
    assert_equal(saved.steps[1], 0)
    assert_equal(saved.steps[2], 1)
    assert_equal(saved.steps[3], 0)
    assert_true(saved.has_buffer("momentum_buffer", 1))
    assert_false(saved.has_buffer("momentum_buffer", 3))
    var unstarted = saved.buffer("momentum_buffer", 1)
    for j in range(unstarted.size):
        assert_equal(unstarted.load(j), Scalar[S](0))
    # After the first step, nesterov and whether momentum is 0 are fixed.
    with assert_raises():
        opt.set_group(1, SGDGroup[S](lr=0.05, momentum=0.8, weight_decay=0.2))
    with assert_raises():
        opt.set_group(2, SGDGroup[S](lr=0.2, momentum=0.5))
    with assert_raises():
        opt.set_group(0, SGDGroup[S](lr=0.1))
    assert_true(opt.group(1).nesterov)
    assert_equal(opt.group(2).momentum, Scalar[S](0))
    # Steps 3 and 4 with new settings, replayed without recapture on a GPU.
    # s first gets a gradient in step 3, so its buffer starts there.
    ParamRef(s).set_has_grad(True)
    with assert_raises():
        opt.set_groups([4], [Scalar[S](1)])
    opt.set_group(
        0, SGDGroup[S](lr=0.15, momentum=0.7, dampening=0.25, weight_decay=0)
    )
    opt.set_group(2, SGDGroup[S](lr=0.1, weight_decay=0))
    if graphed:
        var graph = capture(dp, run)
        graph.replay()
        _sgd_ref(xp, gp, opt.group(0))
        _sgd_ref(xs, gs, opt.group(0))
        _sgd_ref(xq, gq, opt.group(1))
        _sgd_ref(xr, gr, opt.group(2))
        opt.set_group(
            1, SGDGroup[S](lr=0.02, momentum=0.6, weight_decay=0, nesterov=True)
        )
        opt.set_group(0, SGDGroup[S](lr=0.1, momentum=0.95, weight_decay=0.4))
        opt.set_group(2, SGDGroup[S](lr=0.1, weight_decay=0.5))
        graph.replay()
    else:
        opt.step()
        _sgd_ref(xp, gp, opt.group(0))
        _sgd_ref(xs, gs, opt.group(0))
        _sgd_ref(xq, gq, opt.group(1))
        _sgd_ref(xr, gr, opt.group(2))
        opt.set_group(
            1, SGDGroup[S](lr=0.02, momentum=0.6, weight_decay=0, nesterov=True)
        )
        opt.set_group(0, SGDGroup[S](lr=0.1, momentum=0.95, weight_decay=0.4))
        opt.set_group(2, SGDGroup[S](lr=0.1, weight_decay=0.5))
        opt.step()
    _sgd_ref(xp, gp, opt.group(0))
    _sgd_ref(xs, gs, opt.group(0))
    _sgd_ref(xq, gq, opt.group(1))
    _sgd_ref(xr, gr, opt.group(2))
    var state = opt.state_dict()
    assert_equal(state.steps[0], 4)
    assert_equal(state.steps[1], 2)
    assert_equal(state.steps[2], 3)
    assert_equal(state.steps[3], 0)
    assert_equal(len(state.settings), 15)
    assert_true(state.flags[1])
    assert_true(state.sgd_group(1).nesterov)
    assert_equal(state.sgd_group(0).momentum, Scalar[S](0.95))
    with assert_raises():
        _ = state.adam_group(0)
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
            results.assert_close(actual, refs[k][0], "SGD p " + tag, atol=tol)
            if k != 3:
                results.assert_close(
                    Float64(state.buffer("momentum_buffer", k).load(i)),
                    refs[k][1],
                    "SGD buffer " + tag,
                    atol=tol,
                )
    # A fresh optimizer without momentum takes the saved groups, flags,
    # steps and buffers, and continues exactly.
    var p2 = Parameter[dtype](p.value.clone())
    var s2 = Parameter[dtype](s.value.clone())
    var q2 = Parameter[dtype](q.value.clone())
    var r2 = Parameter[dtype](r.value.clone())
    p2.grad.fill(0.5)
    s2.grad.fill(0.25)
    q2.grad.fill(-1)
    r2.grad.fill(1)
    var fresh_params: List[ParamRef[dtype]] = [
        ParamRef(p2),
        ParamRef(s2),
        ParamRef(q2),
        ParamRef(r2),
    ]
    for ref x in fresh_params:
        x.set_has_grad(True)
    var fresh = SGD[dtype](fresh_params.copy(), lr=1)
    with assert_raises():
        fresh.load_state_dict(state)
    fresh.set_groups([2, 1, 1], [Scalar[S](1), Scalar[S](1), Scalar[S](1)])
    var bad = opt.state_dict()
    bad.set_buffer("momentum_buffer", 3, Tensor[S].zeros([2], Device.cpu()))
    with assert_raises():
        fresh.load_state_dict(bad)
    bad = opt.state_dict()
    bad.steps[3] = 1
    with assert_raises():
        fresh.load_state_dict(bad)
    bad = opt.state_dict()
    bad.steps[1] = 0
    with assert_raises():
        fresh.load_state_dict(bad)
    bad = opt.state_dict()
    bad.settings[7] = 0.5
    with assert_raises():
        fresh.load_state_dict(bad)
    # 1 - dampening must match the dampening.
    bad = opt.state_dict()
    bad.settings[4] += 0.125
    with assert_raises():
        fresh.load_state_dict(bad)
    bad = opt.state_dict()
    var broken = bad.buffer("momentum_buffer", 0)
    broken.store(1, inf[S]())
    with assert_raises():
        fresh.load_state_dict(bad)
    assert_equal(fresh.group(0).momentum, Scalar[S](0))
    fresh.load_state_dict(state)
    assert_true(fresh.group(1).nesterov)
    assert_equal(fresh.group(0).weight_decay, Scalar[S](0.4))
    with assert_raises():
        fresh.set_group(2, SGDGroup[S](lr=0.1, momentum=0.5))
    opt.step()
    fresh.step()
    var after = fresh.state_dict()
    assert_equal(after.steps[0], 5)
    assert_equal(after.steps[1], 3)
    assert_equal(after.steps[2], 4)
    assert_equal(after.steps[3], 0)
    for i in range(4):
        var a = params[i].tensor().cpu()
        var b = fresh_params[i].tensor().cpu()
        for j in range(a.size):
            assert_equal(b.load(j), a.load(j))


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


def _large_sgd_decay[
    dtype: DType
](weight_decay: Float64, momentum: Float64) raises:
    # Weight decay, also with momentum, on the vector path, its scalar
    # tail and unaligned views. Every value here is exact in bfloat16.
    comptime S = SGD[dtype].state_dtype
    comptime n = 1048579
    var x: Float64 = 1
    var buf: Float64 = 0
    for k in range(2):
        var d = 2 + weight_decay * x
        buf = d if k == 0 else momentum * buf + d
        x -= (0.25 if k == 0 else 0.5) * (buf if momentum != 0 else d)
    for offset in range(2):
        var data = Tensor[dtype].zeros([n + 2, 1], Device.gpu())
        data.fill(1)
        var p = Parameter[dtype](data.slice(offset, 0, n, 1))
        p.grad.fill(2)
        ParamRef(p).set_has_grad(True)
        var opt = SGD[dtype](
            [ParamRef(p)],
            lr=0.25,
            momentum=Scalar[S](momentum),
            weight_decay=Scalar[S](weight_decay),
        )

        def step() raises {mut opt}:
            opt.step()

        var graph = capture(Device.gpu(), step)
        graph.replay()
        opt.set_lr(0.5)
        graph.replay()
        var host = data.cpu()
        for i in [0, 1, n - 4, n - 3, n - 2, n - 1]:
            assert_equal(host.load(i + offset), Scalar[dtype](x))
        assert_equal(host.load(n + offset), Scalar[dtype](1))
        if offset:
            assert_equal(host.load(0), Scalar[dtype](1))


def _p32(k: Int) -> Float32:
    """2^k for a normal float32 exponent, from its bits."""
    return bitcast[DType.float32](UInt32(127 + k) << 23)


def _p64(k: Int) -> Float64:
    """2^k for a normal float64 exponent, from its bits."""
    return bitcast[DType.float64](UInt64(1023 + k) << 52)


def _down32(x: Float32) -> Float32:
    return -_next_up32(-x)


def _accepts(d: Float32, low: Float32, high: Float32) raises:
    """1 - dampening in [low, high] matches dampening `d`, and one float32
    step beyond does not."""
    assert_true(_keep_matches(d, low))
    assert_true(_keep_matches(d, high))
    assert_false(_keep_matches(d, _down32(low)))
    assert_false(_keep_matches(d, _next_up32(high)))


def _dampening_bounds() raises:
    """The float64 dampenings that round to a float32 one, and the
    coefficients 1 - dampening they give, at the exact bounds."""
    # d = 1: the midpoints round to 1 (ties to even), so they are the
    # bounds. 1 - 2^-26 gives 2^-26; the review's 2^-23 is out of range.
    var r = _dampening_range(1)
    assert_equal(r[0], 1 - _p64(-25))
    assert_equal(r[1], 1 + _p64(-24))
    _accepts(1, -_p32(-24), _p32(-25))
    assert_true(_keep_matches(Float32(1), _p32(-26)))
    assert_false(_keep_matches(Float32(1), _p32(-23)))
    # Mid-range, even mantissa.
    r = _dampening_range(0.75)
    assert_equal(r[0], 0.75 - _p64(-25))
    assert_equal(r[1], 0.75 + _p64(-25))
    _accepts(0.75, 0.25 - _p32(-25), 0.25 + _p32(-25))
    # Odd mantissa: both midpoints round to the neighbours, so the bounds
    # are one float64 step inside them.
    var odd = 1 + _p32(-23)
    r = _dampening_range(odd)
    assert_equal(r[0], 1 + _p64(-24) + _p64(-52))
    assert_equal(r[1], 1 + 3 * _p64(-24) - _p64(-52))
    _accepts(odd, -3 * _p32(-24), -_p32(-24))
    # The largest float32: above it, a float64 rounds to infinity.
    var top = bitcast[DType.float32](UInt32(0x7F7FFFFF))
    r = _dampening_range(top)
    assert_equal(r[0], Float64(top) - _p64(103) + _p64(75))
    assert_equal(r[1], _p64(128) - _p64(103) - _p64(75))
    _accepts(top, -top, -top)
    # Zero and a negative dampening.
    r = _dampening_range(0)
    assert_equal(r[0], -_p64(-150))
    assert_equal(r[1], _p64(-150))
    _accepts(0, 1, 1)
    r = _dampening_range(-0.5)
    assert_equal(r[0], -0.5 - _p64(-25))
    assert_equal(r[1], -0.5 + _p64(-26))
    _accepts(-0.5, 1.5, 1.5)
    # Float64 settings hold the dampening itself.
    var d = Float64(0.3)
    assert_true(_keep_matches(d, 1 - d))
    assert_false(_keep_matches(d, _next_up64(1 - d)))
    assert_false(_keep_matches(d, -_next_up64(-(1 - d))))


def _key32(x: Float32) -> Int:
    """Orders float32 values as `_key` orders float64 ones."""
    var bits = bitcast[DType.uint32](x)
    if bits >> 31 == 0:
        return Int(bits)
    return -Int(bits & 0x7FFFFFFF) - 1


def _from_key32(key: Int) -> Float32:
    if key >= 0:
        return bitcast[DType.float32](UInt32(key))
    return bitcast[DType.float32](UInt32(-(key + 1)) | (UInt32(1) << 31))


def _coefficient(key: Int) -> Int:
    """The float32 key of 1 - D, computed as the binding does, for the
    float64 D with this key."""
    return _key32(Float32(1 - _from_key(key)))


def _attained(name: String, d: Float32, center: Float32, half: Int) raises:
    """For every float32 coefficient within `half` steps of `center`,
    `_keep_matches` holds exactly when some float64 D that rounds to `d`
    gives it. The coefficients of D fall as D grows, so the D that give
    coefficients in the window are consecutive. They are enumerated with
    16 more on each side, which must fall outside the window.
    """
    var r = _dampening_range(d)
    var lo = _key(r[0])
    var hi = _key(r[1])
    var first = _key32(center) - half
    var last = _key32(center) + half
    # The first D whose coefficient is at most `last`.
    var a = lo
    var b = hi + 1
    while a < b:
        var mid = a + (b - a) // 2
        if _coefficient(mid) <= last:
            b = mid
        else:
            a = mid + 1
    var start = a
    # The last D whose coefficient is at least `first`.
    a = lo - 1
    b = hi
    while a < b:
        var mid = b - (b - a) // 2
        if _coefficient(mid) >= first:
            a = mid
        else:
            b = mid - 1
    var end = a
    var attained = List[Bool](length=last - first + 1, fill=False)
    var count = max(end - start + 1, 0)
    if _coefficient(lo) == _coefficient(hi):
        # Every D gives the same coefficient.
        var c = _coefficient(lo)
        if first <= c and c <= last:
            attained[c - first] = True
    else:
        assert_true(count < 1 << 21)
        for key in range(max(start - 16, lo), min(end + 16, hi) + 1):
            var c = _coefficient(key)
            var inside = first <= c and c <= last
            assert_equal(inside, start <= key and key <= end)
            if inside:
                attained[c - first] = True
    var accepted = 0
    for key in range(first, last + 1):
        var want = attained[key - first]
        if _keep_matches(d, _from_key32(key)) != want:
            raise Error(
                name, ": coefficient ", _from_key32(key), " expected ", want
            )
        if want:
            accepted += 1
    print(
        "dampening bounds,",
        name,
        ":",
        count,
        "D values,",
        last - first + 1,
        "coefficients,",
        accepted,
        "attained",
    )


def _attainable_coefficients() raises:
    """Exact cross-checks of `_keep_matches` where 1 - D cannot take every
    float64 value near the coefficients."""
    var one = Float32(1)
    var odd = 1 + _p32(-23)
    _attained("d=1 k~0", one, 0, 2048)
    _attained("d=1 k~2^-54", one, _p32(-54), 2048)
    _attained("d=1 k~2^-53", one, _p32(-53), 2048)
    _attained("d=1 k~-2^-52", one, -_p32(-52), 2048)
    _attained("d=1 k~2^-30", one, _p32(-30), 4096)
    _attained("d=1 k~-2^-30", one, -_p32(-30), 4096)
    _attained("d=1 k~2^-25 (upper end)", one, _p32(-25), 2048)
    _attained("d=1 k~-2^-24 (lower end)", one, -_p32(-24), 2048)
    _attained("d=1+2^-23 k~-2^-24 (upper end)", odd, -_p32(-24), 2048)
    _attained("d=1+2^-23 k~-3*2^-24 (lower end)", odd, -3 * _p32(-24), 2048)
    _attained("d=0 k~1", 0, 1, 2048)


def _tiny_coefficient[dtype: DType](device: Device) raises:
    """With dampening 1, 1 - D is 0, 2^-53, 2^-52 and so on, never 2^-54.
    A state with 2^-54 is rejected before any change; 2^-53 and 0
    restore and continue exactly."""
    comptime S = SGD[dtype].state_dtype
    for which in range(2):
        var keep = Scalar[S](_p32(-53)) if which == 0 else Scalar[S](0)
        var expected = Scalar[dtype](-2) if which == 0 else Scalar[dtype](0)
        var q = Parameter[dtype](Tensor[dtype].zeros([2], device))
        q.grad.fill(0)
        ParamRef(q).set_has_grad(True)
        var row = SGDGroup[S](lr=1, momentum=0.5, dampening=1)._row()
        row[_SGD_KEEP] = keep
        var a = SGD[dtype]._from_rows([ParamRef(q)], [1], row, [False])
        a.step()
        var state = a.state_dict()
        var bad = a.state_dict()
        bad.settings[_SGD_KEEP] = Scalar[S](_p32(-54))
        with assert_raises(contains="1 - dampening"):
            a.load_state_dict(bad)
        var kept = a.state_dict()
        assert_equal(kept.settings[_SGD_KEEP], keep)
        assert_equal(kept.steps[0], 1)
        var r = Parameter[dtype](q.value.clone())
        r.grad.fill(0)
        ParamRef(r).set_has_grad(True)
        var b = SGD[dtype]([ParamRef(r)], lr=0.5)
        b.load_state_dict(state)
        assert_equal(b.state_dict().settings[_SGD_KEEP], keep)
        q.grad.fill(Scalar[dtype](_p32(54)))
        r.grad.fill(Scalar[dtype](_p32(54)))
        a.step()
        b.step()
        for j in range(2):
            assert_equal(q.value.cpu().load(j), expected)
            assert_equal(r.value.cpu().load(j), expected)
            assert_equal(
                b.state_dict().buffer("momentum_buffer", 0).load(j),
                Scalar[S](-expected.cast[S]()),
            )


def _dampening_restore[dtype: DType](device: Device) raises:
    """A state whose 1 - dampening no dampening rounding to the stored one
    gives is rejected before any change. The coefficient of a dampening
    that rounds to float32 1 restores and continues exactly."""
    comptime S = SGD[dtype].state_dtype
    var p = Parameter[dtype](Tensor[dtype].zeros([2], device))
    p.grad.fill(0)
    ParamRef(p).set_has_grad(True)
    var damp = Scalar[S](1 - _p32(-23))
    var opt = SGD[dtype]([ParamRef(p)], lr=1, momentum=0.5, dampening=damp)
    opt.step()
    var state = opt.state_dict()
    assert_equal(state.settings[_SGD_KEEP], Scalar[S](_p32(-23)))
    state.settings[2] = 1
    with assert_raises(contains="1 - dampening"):
        opt.load_state_dict(state)
    assert_equal(opt.group(0).dampening, damp)
    assert_equal(opt.state_dict().steps[0], 1)
    # Dampening 1 would leave the parameter at 0.
    p.grad.fill(8388608)
    opt.step()
    var after = opt.state_dict()
    for j in range(2):
        assert_equal(p.value.cpu().load(j), Scalar[dtype](-1))
        assert_equal(after.buffer("momentum_buffer", 0).load(j), 1)
    # As Python passes 1 - 2^-26: dampening 1 in float32, 2^-26 the
    # coefficient.
    var q = Parameter[dtype](Tensor[dtype].zeros([2], device))
    q.grad.fill(0)
    ParamRef(q).set_has_grad(True)
    var row = SGDGroup[S](lr=1, momentum=0.5, dampening=1)._row()
    row[_SGD_KEEP] = Scalar[S](_p32(-26))
    var a = SGD[dtype]._from_rows([ParamRef(q)], [1], row, [False])
    a.step()
    var r = Parameter[dtype](q.value.clone())
    r.grad.fill(0)
    ParamRef(r).set_has_grad(True)
    var b = SGD[dtype]([ParamRef(r)], lr=0.5)
    b.load_state_dict(a.state_dict())
    assert_equal(b.state_dict().settings[_SGD_KEEP], Scalar[S](_p32(-26)))
    q.grad.fill(67108864)
    r.grad.fill(67108864)
    a.step()
    b.step()
    for j in range(2):
        assert_equal(q.value.cpu().load(j), Scalar[dtype](-1))
        assert_equal(r.value.cpu().load(j), Scalar[dtype](-1))
    assert_equal(b.state_dict().buffer("momentum_buffer", 0).load(1), 1)


def _failed_configuration[dtype: DType](device: Device) raises:
    """A configuration whose allocation fails part way changes nothing: the
    optimizer steps with its old settings, and a retry takes effect."""
    comptime S = SGD[dtype].state_dtype
    for retry in [False, True]:
        var p = Parameter[dtype](Tensor[dtype].zeros([3], device))
        var q = Parameter[dtype](Tensor[dtype].zeros([2], device))
        p.value.fill(1)
        q.value.fill(1)
        for ref x in [ParamRef(p), ParamRef(q)]:
            x.set_has_grad(True)
        p.grad.fill(1)
        q.grad.fill(1)
        var opt = SGD[dtype]([ParamRef(p), ParamRef(q)], lr=0.25)
        assert_equal(opt._allocations, 0)
        # Fail after the first new buffer.
        opt._fail_at = opt._allocations + 1
        with assert_raises(contains="injected"):
            opt.set_groups(
                [1, 1],
                [
                    SGDGroup[S](lr=0.5, momentum=0.5),
                    SGDGroup[S](lr=0.5, momentum=0.5),
                ],
            )
        with assert_raises():
            _ = opt.group(1)
        var change = SGDGroup[S](lr=0.5, momentum=0.5, weight_decay=0.5)
        with assert_raises(contains="injected"):
            opt.set_group(0, change)
        opt._fail_at = -1
        var group = opt.group(0)
        assert_equal(group.lr, Scalar[S](0.25))
        assert_equal(group.momentum, Scalar[S](0))
        assert_equal(group.weight_decay, Scalar[S](0))
        assert_equal(opt._allocations, 0)
        assert_equal(len(opt._counts), 0)
        assert_false(opt.state_dict().has_buffer("momentum_buffer", 0))
        var expected: List[Float64]
        var steps: Int
        if retry:
            opt.set_group(0, change)
            # The buffers start with d = 1 + 0.5 * p, then p -= 0.5 * buf.
            expected = [0.25, -0.6875]
            steps = 2
        else:
            # The device settings are unchanged too.
            expected = [0.75, 0.5]
            steps = 0
        for k in range(2):
            opt.step()
            for ref x in [ParamRef(p), ParamRef(q)]:
                var host = x.tensor().cpu()
                for j in range(host.size):
                    assert_equal(host.load(j), Scalar[dtype](expected[k]))
        var state = opt.state_dict()
        assert_equal(state.steps[0], steps)
        assert_equal(state.steps[1], steps)
        assert_equal(state.has_buffer("momentum_buffer", 1), retry)


def _buffer_reuse[dtype: DType](device: Device) raises:
    """Changes before the first step reuse the zero buffers of parameters
    that keep needing one, and allocate each buffer once."""
    comptime S = SGD[dtype].state_dtype
    var p = Parameter[dtype](Tensor[dtype].zeros([3], device))
    var q = Parameter[dtype](Tensor[dtype].zeros([2], device))
    var r = Parameter[dtype](Tensor[dtype].zeros([4], device))
    var params: List[ParamRef[dtype]] = [ParamRef(p), ParamRef(q), ParamRef(r)]
    var counts = 1 if device.is_gpu() else 0
    var opt = SGD[dtype](params.copy(), lr=0.1, momentum=0.9)
    assert_equal(opt._allocations, 3 + counts)
    var data = List[Int]()
    for i in range(3):
        data.append(Int(opt._buffers[i]._data))
    var steps = Int(opt._counts[0]._data) if counts else 0
    opt.set_group(0, SGDGroup[S](lr=0.1, momentum=0.9, nesterov=True))
    opt.set_group(0, SGDGroup[S](lr=0.1, momentum=0.8, nesterov=False))
    opt.set_groups(
        [2, 1], [SGDGroup[S](lr=0.1, momentum=0.9), SGDGroup[S](lr=0.2)]
    )
    assert_equal(opt._allocations, 3 + counts)
    assert_equal(opt._buffers[2].size, 0)
    opt.set_group(1, SGDGroup[S](lr=0.2, momentum=0.5))
    assert_equal(opt._allocations, 4 + counts)
    for i in range(2):
        assert_equal(Int(opt._buffers[i]._data), data[i])
    if counts:
        assert_equal(Int(opt._counts[0]._data), steps)
    # Grouped construction, as from Python, allocates each buffer once.
    var values = SGDGroup[S](lr=0.1)._row()
    values.extend(SGDGroup[S](lr=0.1, momentum=0.9)._row())
    var grouped = SGD[dtype]._from_rows(
        params.copy(), [1, 2], values, [False, False]
    )
    assert_equal(grouped._allocations, 2 + counts)
    assert_equal(grouped._buffers[0].size, 0)
    assert_equal(grouped.group(1).momentum, Scalar[S](0.9))


def _rms_ref(mut x: List[Float64], g_in: Float64, group: RMSpropGroup) raises:
    """One RMSprop step of [param, square_avg, grad_avg, buffer] in
    Float64."""
    var d = g_in
    var alpha = Float64(group.alpha)
    var wd = Float64(group.weight_decay)
    if wd != 0:
        d += wd * x[0]
    x[1] = alpha * x[1] + (1 - alpha) * d * d
    var avg: Float64
    if group.centered:
        x[2] = x[2] + (1 - alpha) * (d - x[2])
        avg = sqrt(x[1] - x[2] * x[2])
    else:
        avg = sqrt(x[1])
    avg += Float64(group.eps)
    if group.momentum != 0:
        x[3] = Float64(group.momentum) * x[3] + d / avg
        x[0] -= Float64(group.lr) * x[3]
    else:
        x[0] -= Float64(group.lr) * d / avg


def _rmsprop_settings[
    dtype: DType
](mut results: TensorTestResults, dp: Device, dq: Device) raises:
    """Per-group settings against a Float64 reference, eagerly and in
    replays, structural changes, the steps of a parameter without
    elements, then malformed states and an exact resume."""
    comptime S = RMSprop[dtype].state_dtype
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
        RMSpropGroup[S](alpha=-0.5),
        RMSpropGroup[S](eps=-1),
        RMSpropGroup[S](momentum=-1),
        RMSpropGroup[S](weight_decay=inf[S]()),
        RMSpropGroup[S](lr=-1),
    ]:
        with assert_raises():
            _ = RMSprop[dtype](
                [ParamRef(p)],
                lr=bad.lr,
                alpha=bad.alpha,
                eps=bad.eps,
                weight_decay=bad.weight_decay,
                momentum=bad.momentum,
            )
    var params: List[ParamRef[dtype]] = [
        ParamRef(p),
        ParamRef(s),
        ParamRef(q),
        ParamRef(r),
        ParamRef(z),
    ]
    var opt = RMSprop[dtype](
        params.copy(), lr=0.01, momentum=0.9, weight_decay=0.05
    )
    opt.set_groups([2, 3], [Scalar[S](0.01), Scalar[S](0.02)])
    assert_equal(opt.group(1).momentum, Scalar[S](0.9))
    assert_equal(opt.group(1).weight_decay, Scalar[S](0.05))
    assert_equal(opt.group(1).alpha, Scalar[S](0.99))
    opt.set_groups(
        [2, 2, 1],
        [
            RMSpropGroup[S](
                lr=0.01,
                alpha=0.9,
                momentum=0.9,
                weight_decay=0.1,
                centered=True,
            ),
            RMSpropGroup[S](lr=0.02, alpha=0.8, eps=1e-3, momentum=0.5),
            RMSpropGroup[S](lr=0.05, weight_decay=0.2),
        ],
    )
    assert_true(opt.group(0).centered)
    assert_equal(opt.group(1).eps, Scalar[S](1e-3))
    for bad in [
        RMSpropGroup[S](lr=0.02, alpha=-0.8, eps=1e-3, momentum=0.5),
        RMSpropGroup[S](lr=0.02, alpha=inf[S](), eps=1e-3, momentum=0.5),
        RMSpropGroup[S](lr=0.02, alpha=0.8, eps=-1e-3, momentum=0.5),
        RMSpropGroup[S](lr=0.02, alpha=0.8, eps=1e-3, momentum=-0.5),
        RMSpropGroup[S](lr=0.02, alpha=0.8, weight_decay=-1, momentum=0.5),
        RMSpropGroup[S](lr=-1, alpha=0.8, eps=1e-3, momentum=0.5),
    ]:
        with assert_raises():
            opt.set_group(1, bad)
    with assert_raises():
        opt.set_group(3, RMSpropGroup[S]())
    assert_equal(opt.group(1).alpha, Scalar[S](0.8))
    assert_equal(opt.group(1).momentum, Scalar[S](0.5))
    # Structural settings change until the first step, with the buffers.
    opt.set_group(
        1, RMSpropGroup[S](lr=0.02, alpha=0.8, eps=1e-3, centered=True)
    )
    var changed = opt.state_dict()
    assert_true(changed.has_buffer("grad_avg", 2))
    assert_false(changed.has_buffer("momentum_buffer", 2))
    opt.set_group(
        1, RMSpropGroup[S](lr=0.02, alpha=0.8, eps=1e-3, momentum=0.5)
    )
    var fresh_state = opt.state_dict()
    assert_false(fresh_state.has_buffer("grad_avg", 2))
    assert_true(fresh_state.has_buffer("momentum_buffer", 2))
    assert_true(fresh_state.has_buffer("grad_avg", 0))
    assert_false(fresh_state.has_buffer("momentum_buffer", 4))
    assert_true(fresh_state.has_buffer("square_avg", 4))
    var xp: List[Float64] = [1, 0, 0, 0]
    var xs: List[Float64] = [0.5, 0, 0, 0]
    var xq: List[Float64] = [-2, 0, 0, 0]
    var xr: List[Float64] = [3, 0, 0, 0]
    var gp = Float64(Scalar[dtype](0.5))
    var gs = Float64(Scalar[dtype](0.25))
    var gq = Float64(Scalar[dtype](-1))
    var gr = Float64(Scalar[dtype](1))
    var graphed = dp.is_gpu() and dq.is_gpu()

    def run() raises {mut opt}:
        opt.step()

    # Steps 1 and 2: s has no gradient yet, q has none in step 2.
    opt.step()
    _rms_ref(xp, gp, opt.group(0))
    _rms_ref(xq, gq, opt.group(1))
    _rms_ref(xr, gr, opt.group(1))
    ParamRef(q).set_has_grad(False)
    opt.step()
    _rms_ref(xp, gp, opt.group(0))
    _rms_ref(xr, gr, opt.group(1))
    ParamRef(q).set_has_grad(True)
    var saved = opt.state_dict()
    assert_equal(saved.steps[0], 2)
    assert_equal(saved.steps[1], 0)
    assert_equal(saved.steps[2], 1)
    assert_equal(saved.steps[3], 2)
    assert_equal(saved.steps[4], 2)
    # After the first step, centered and whether momentum is 0 are fixed.
    with assert_raises():
        opt.set_group(
            1,
            RMSpropGroup[S](
                lr=0.02, alpha=0.8, eps=1e-3, momentum=0.5, centered=True
            ),
        )
    with assert_raises():
        opt.set_group(1, RMSpropGroup[S](lr=0.02, alpha=0.8, eps=1e-3))
    with assert_raises():
        opt.set_group(2, RMSpropGroup[S](lr=0.05, momentum=0.5))
    assert_false(opt.group(1).centered)
    assert_equal(opt.group(1).momentum, Scalar[S](0.5))
    # Steps 3 and 4 with new settings, replayed without recapture on a GPU.
    # s first gets a gradient in step 3.
    ParamRef(s).set_has_grad(True)
    with assert_raises():
        opt.set_groups([5], [Scalar[S](1)])
    opt.set_group(
        0,
        RMSpropGroup[S](
            lr=0.015,
            alpha=0.7,
            eps=1e-6,
            momentum=0.8,
            weight_decay=0,
            centered=True,
        ),
    )
    opt.set_group(
        1, RMSpropGroup[S](lr=0.03, alpha=0.95, eps=1e-4, momentum=0.6)
    )

    def changes() raises {mut opt}:
        opt.set_group(
            0,
            RMSpropGroup[S](
                lr=0.01,
                alpha=0.85,
                eps=1e-5,
                momentum=0.95,
                weight_decay=0.4,
                centered=True,
            ),
        )
        opt.set_group(
            1,
            RMSpropGroup[S](
                lr=0.02, alpha=0.6, eps=1e-2, momentum=0.3, weight_decay=0.2
            ),
        )
        opt.set_group(2, RMSpropGroup[S](lr=0.1, alpha=0.5, weight_decay=0))

    if graphed:
        var graph = capture(dp, run)
        graph.replay()
        _rms_ref(xp, gp, opt.group(0))
        _rms_ref(xs, gs, opt.group(0))
        _rms_ref(xq, gq, opt.group(1))
        _rms_ref(xr, gr, opt.group(1))
        changes()
        graph.replay()
    else:
        opt.step()
        _rms_ref(xp, gp, opt.group(0))
        _rms_ref(xs, gs, opt.group(0))
        _rms_ref(xq, gq, opt.group(1))
        _rms_ref(xr, gr, opt.group(1))
        changes()
        opt.step()
    _rms_ref(xp, gp, opt.group(0))
    _rms_ref(xs, gs, opt.group(0))
    _rms_ref(xq, gq, opt.group(1))
    _rms_ref(xr, gr, opt.group(1))
    var state = opt.state_dict()
    assert_equal(state.steps[0], 4)
    assert_equal(state.steps[1], 2)
    assert_equal(state.steps[2], 3)
    assert_equal(state.steps[3], 4)
    assert_equal(state.steps[4], 4)
    assert_equal(len(state.settings), 18)
    assert_true(state.flags[0])
    assert_true(state.rmsprop_group(0).centered)
    assert_equal(state.rmsprop_group(1).momentum, Scalar[S](0.3))
    assert_equal(state.rmsprop_group(2).alpha, Scalar[S](0.5))
    with assert_raises():
        _ = state.sgd_group(0)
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
                actual, refs[k][0], "RMSprop p " + tag, atol=tol
            )
            results.assert_close(
                Float64(state.buffer("square_avg", k).load(i)),
                refs[k][1],
                "RMSprop square_avg " + tag,
                atol=tol,
            )
            if k < 2:
                results.assert_close(
                    Float64(state.buffer("grad_avg", k).load(i)),
                    refs[k][2],
                    "RMSprop grad_avg " + tag,
                    atol=tol,
                )
            results.assert_close(
                Float64(state.buffer("momentum_buffer", k).load(i)),
                refs[k][3],
                "RMSprop momentum_buffer " + tag,
                atol=tol,
            )
    # A fresh optimizer takes the saved groups, flags, steps and buffers,
    # and continues exactly. Malformed states change nothing.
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
    var fresh = RMSprop[dtype](fresh_params.copy(), lr=1)
    with assert_raises():
        fresh.load_state_dict(state)
    fresh.set_groups([2, 2, 1], [Scalar[S](1), Scalar[S](1), Scalar[S](1)])
    var bad = opt.state_dict()
    bad.set_buffer("grad_avg", 2, Tensor[S].zeros([2], Device.cpu()))
    with assert_raises():
        fresh.load_state_dict(bad)
    bad = opt.state_dict()
    bad.buffers[2][0] = None
    with assert_raises():
        fresh.load_state_dict(bad)
    bad = opt.state_dict()
    bad.set_buffer("momentum_buffer", 4, Tensor[S].zeros([0], Device.cpu()))
    with assert_raises():
        fresh.load_state_dict(bad)
    bad = opt.state_dict()
    var negative = bad.buffer("square_avg", 1)
    negative.store(0, -1)
    with assert_raises():
        fresh.load_state_dict(bad)
    bad = opt.state_dict()
    var broken = bad.buffer("momentum_buffer", 0)
    broken.store(1, inf[S]())
    with assert_raises():
        fresh.load_state_dict(bad)
    bad = opt.state_dict()
    bad.settings[_RMS_KEEP] += 0.125
    with assert_raises(contains="1 - alpha"):
        fresh.load_state_dict(bad)
    bad = opt.state_dict()
    bad.settings[6 + _ALPHA] = -0.5
    with assert_raises():
        fresh.load_state_dict(bad)
    bad = opt.state_dict()
    bad.steps[4] = -1
    with assert_raises():
        fresh.load_state_dict(bad)
    assert_equal(fresh.group(0).momentum, Scalar[S](0))
    assert_false(fresh.group(0).centered)
    fresh.load_state_dict(state)
    assert_true(fresh.group(0).centered)
    assert_equal(fresh.group(1).momentum, Scalar[S](0.3))
    with assert_raises():
        fresh.set_group(2, RMSpropGroup[S](lr=0.1, momentum=0.5))
    opt.step()
    fresh.step()
    var after = fresh.state_dict()
    assert_equal(after.steps[0], 5)
    assert_equal(after.steps[1], 3)
    assert_equal(after.steps[2], 4)
    assert_equal(after.steps[4], 5)
    for i in range(4):
        var a = params[i].tensor().cpu()
        var b = fresh_params[i].tensor().cpu()
        for j in range(a.size):
            assert_equal(b.load(j), a.load(j))
    var whole = opt.state_dict()
    for i in range(4):
        for ref name in ["square_avg", "momentum_buffer", "grad_avg"]:
            if whole.has_buffer(name, i):
                var a = whole.buffer(name, i)
                var b = after.buffer(name, i)
                for j in range(a.size):
                    assert_equal(b.load(j), a.load(j))


def _large_rmsprop[dtype: DType](device: Device, momentum: Bool) raises:
    """Weight decay on the vector path, its scalar tail and unaligned
    views, eagerly on the CPU and replayed with a new rate on a GPU. Every
    value here is exact in bfloat16."""
    comptime S = RMSprop[dtype].state_dtype
    comptime n = 1048579
    # p = 1, g = 0, weight decay 2, alpha 0.75: the mean square is 1 at
    # both steps, so p moves by lr * d, or lr * buf with momentum 0.5.
    var expected = Scalar[dtype](0.25) if momentum else Scalar[dtype](0.375)
    for offset in range(2):
        var data = Tensor[dtype].zeros([n + 2, 1], device)
        data.fill(1)
        var p = Parameter[dtype](data.slice(offset, 0, n, 1))
        p.grad.fill(0)
        ParamRef(p).set_has_grad(True)
        var opt = RMSprop[dtype](
            [ParamRef(p)],
            lr=0.25,
            alpha=0.75,
            eps=0,
            weight_decay=2,
            momentum=Scalar[S](0.5) if momentum else Scalar[S](0),
        )

        def step() raises {mut opt}:
            opt.step()

        if device.is_gpu():
            var graph = capture(device, step)
            graph.replay()
            opt.set_lr(0.125)
            graph.replay()
        else:
            opt.step()
            opt.set_lr(0.125)
            opt.step()
        var host = data.cpu()
        for i in [0, 1, n - 4, n - 3, n - 2, n - 1]:
            assert_equal(host.load(i + offset), expected)
        assert_equal(host.load(n + offset), Scalar[dtype](1))
        if offset:
            assert_equal(host.load(0), Scalar[dtype](1))
        assert_equal(opt.state_dict().steps[0], 2)


def _failed_rmsprop[dtype: DType](device: Device) raises:
    """A configuration whose allocation fails part way changes nothing: the
    optimizer steps with its old settings, and a retry takes effect."""
    comptime S = RMSprop[dtype].state_dtype
    for retry in [False, True]:
        var p = Parameter[dtype](Tensor[dtype].zeros([3], device))
        var q = Parameter[dtype](Tensor[dtype].zeros([2], device))
        p.value.fill(1)
        q.value.fill(1)
        for ref x in [ParamRef(p), ParamRef(q)]:
            x.set_has_grad(True)
        p.grad.fill(2)
        q.grad.fill(2)
        # With alpha 0 the mean square is the squared gradient, so each
        # step moves p by lr * g / |g| = 0.25, or by 0.25 * buf.
        var opt = RMSprop[dtype](
            [ParamRef(p), ParamRef(q)], lr=0.25, alpha=0, eps=0
        )
        var counts = 1 if device.is_gpu() else 0
        assert_equal(opt._allocations, 2 + counts)
        # Fail after the first new buffer.
        opt._fail_at = opt._allocations + 1
        var change = RMSpropGroup[S](lr=0.25, alpha=0, eps=0, momentum=0.5)
        with assert_raises(contains="injected"):
            opt.set_groups([1, 1], [change.copy(), change.copy()])
        with assert_raises():
            _ = opt.group(1)
        with assert_raises(contains="injected"):
            opt.set_group(0, change)
        var centered = RMSpropGroup[S](lr=0.25, alpha=0, eps=0, centered=True)
        with assert_raises(contains="injected"):
            opt.set_group(0, centered)
        opt._fail_at = -1
        var group = opt.group(0)
        assert_equal(group.momentum, Scalar[S](0))
        assert_false(group.centered)
        assert_equal(opt._allocations, 2 + counts)
        var before = opt.state_dict()
        assert_false(before.has_buffer("momentum_buffer", 0))
        assert_false(before.has_buffer("grad_avg", 1))
        var expected: List[Float64]
        if retry:
            opt.set_group(0, change)
            expected = [0.75, 0.375]
        else:
            # The device settings are unchanged too.
            expected = [0.75, 0.5]
        for k in range(2):
            opt.step()
            for ref x in [ParamRef(p), ParamRef(q)]:
                var host = x.tensor().cpu()
                for j in range(host.size):
                    assert_equal(host.load(j), Scalar[dtype](expected[k]))
        var state = opt.state_dict()
        assert_equal(state.steps[0], 2)
        assert_equal(state.steps[1], 2)
        assert_equal(state.has_buffer("momentum_buffer", 1), retry)


def _rmsprop_reuse[dtype: DType](device: Device) raises:
    """Changes before the first step reuse the zero buffers that the new
    groups still need, and allocate each buffer once."""
    comptime S = RMSprop[dtype].state_dtype
    var p = Parameter[dtype](Tensor[dtype].zeros([3], device))
    var q = Parameter[dtype](Tensor[dtype].zeros([2], device))
    var r = Parameter[dtype](Tensor[dtype].zeros([4], device))
    var params: List[ParamRef[dtype]] = [ParamRef(p), ParamRef(q), ParamRef(r)]
    var counts = 1 if device.is_gpu() else 0
    var opt = RMSprop[dtype](params.copy(), lr=0.1, momentum=0.9)
    assert_equal(opt._allocations, 6 + counts)
    var square = List[Int]()
    var momentum = List[Int]()
    for i in range(3):
        square.append(Int(opt._square[i]._data))
        momentum.append(Int(opt._momentum[i]._data))
    var steps = Int(opt._counts[0]._data) if counts else 0
    # Centering adds grad_avg only; dropping it allocates nothing.
    opt.set_group(0, RMSpropGroup[S](lr=0.1, momentum=0.9, centered=True))
    assert_equal(opt._allocations, 9 + counts)
    var grad_avg = Int(opt._grad_avg[1]._data)
    opt.set_group(0, RMSpropGroup[S](lr=0.1, momentum=0.8, centered=True))
    assert_equal(Int(opt._grad_avg[1]._data), grad_avg)
    opt.set_group(0, RMSpropGroup[S](lr=0.1, momentum=0.9))
    opt.set_groups(
        [2, 1], [RMSpropGroup[S](lr=0.1, momentum=0.9), RMSpropGroup[S]()]
    )
    assert_equal(opt._allocations, 9 + counts)
    assert_equal(opt._momentum[2].size, 0)
    assert_equal(opt._grad_avg[0].size, 0)
    opt.set_group(1, RMSpropGroup[S](momentum=0.5))
    assert_equal(opt._allocations, 10 + counts)
    for i in range(3):
        assert_equal(Int(opt._square[i]._data), square[i])
    for i in range(2):
        assert_equal(Int(opt._momentum[i]._data), momentum[i])
    if counts:
        assert_equal(Int(opt._counts[0]._data), steps)
    # Grouped construction, as from Python, allocates each buffer once.
    var values = RMSpropGroup[S](lr=0.1, centered=True)._row()
    values.extend(RMSpropGroup[S](lr=0.1, momentum=0.9)._row())
    var grouped = RMSprop[dtype]._from_rows(
        params.copy(), [1, 2], values, [True, False]
    )
    assert_equal(grouped._allocations, 3 + 1 + 2 + counts)
    assert_equal(grouped._momentum[0].size, 0)
    assert_equal(grouped._grad_avg[1].size, 0)
    assert_true(grouped.group(0).centered)
    assert_equal(grouped.group(1).momentum, Scalar[S](0.9))


def _rmsprop_coefficient() raises:
    """The settings take 1 - alpha as given, and restore it only when an
    alpha that rounds to the stored one gives it, as for SGD's
    dampening."""
    comptime S = DType.float32
    var p = Parameter[S](Tensor[S].zeros([1], Device.cpu()))
    p.grad.fill(8192)
    ParamRef(p).set_has_grad(True)
    # alpha = 1 - 2^-26, which is 1 in float32: the coefficient is 2^-26.
    var row = RMSpropGroup[S](lr=_p32(-13), alpha=1)._row()
    row[_RMS_KEEP] = _p32(-26)
    var opt = RMSprop[S]._from_rows([ParamRef(p)], [1], row, [False])
    opt.step()
    var state = opt.state_dict()
    assert_equal(state.buffer("square_avg", 0).load(0), 1)
    assert_equal(p.value.load(0), -1)
    var bad = opt.state_dict()
    bad.settings[_RMS_KEEP] = _p32(-23)
    with assert_raises(contains="1 - alpha"):
        opt.load_state_dict(bad)
    var q = Parameter[S](p.value.clone())
    q.grad.fill(8192)
    ParamRef(q).set_has_grad(True)
    var fresh = RMSprop[S]([ParamRef(q)])
    fresh.load_state_dict(state)
    assert_equal(fresh.state_dict().settings[_RMS_KEEP], _p32(-26))
    opt.step()
    fresh.step()
    assert_equal(q.value.load(0), p.value.load(0))


def optimizer_state_test() raises:
    var results = TensorTestResults()
    if gpu_count():
        _large_sgd[F32]()
        _large_sgd[DType.bfloat16]()
        _large_sgd_decay[F32](0.5, 0)
        _large_sgd_decay[DType.bfloat16](0.5, 0)
        _large_sgd_decay[DType.bfloat16](0.5, 0.5)
    _resume(results)
    _dampening_bounds()
    _attainable_coefficients()
    _check[DType.float32](results)
    _check[DType.bfloat16](results)
    for device in [Device.cpu(), Device.gpu()]:
        if device.is_gpu() and gpu_count() == 0:
            continue
        _groups[F32](device)
        _groups[DType.bfloat16](device)
        _structural[F32](device)
        _structural[DType.bfloat16](device)
        _failed_configuration[F32](device)
        _failed_configuration[DType.bfloat16](device)
        _dampening_restore[F32](device)
        _dampening_restore[DType.bfloat16](device)
        _tiny_coefficient[F32](device)
        _tiny_coefficient[DType.bfloat16](device)
        _buffer_reuse[F32](device)
        _failed_rmsprop[F32](device)
        _failed_rmsprop[DType.bfloat16](device)
        _rmsprop_reuse[F32](device)
        _large_rmsprop[F32](device, False)
        _large_rmsprop[DType.bfloat16](device, False)
        _large_rmsprop[DType.bfloat16](device, True)
    var cpu = Device.cpu()
    _adam_settings[F32](results, cpu, cpu)
    _adam_settings[DType.bfloat16](results, cpu, cpu)
    _adam_settings[DType.float64](results, cpu, cpu)
    _sgd_settings[F32](results, cpu, cpu)
    _sgd_settings[DType.bfloat16](results, cpu, cpu)
    _sgd_settings[DType.float64](results, cpu, cpu)
    _rmsprop_settings[F32](results, cpu, cpu)
    _rmsprop_settings[DType.bfloat16](results, cpu, cpu)
    _rmsprop_settings[DType.float64](results, cpu, cpu)
    _rmsprop_coefficient()
    if gpu_count():
        var gpu = Device.gpu()
        _adam_count_rows(19)
        _adam_count_rows(7)
        _sgd_settings[F32](results, gpu, gpu)
        _sgd_settings[DType.bfloat16](results, gpu, gpu)
        _sgd_settings[F32](results, cpu, gpu)
        _rmsprop_settings[F32](results, gpu, gpu)
        _rmsprop_settings[DType.bfloat16](results, gpu, gpu)
        _rmsprop_settings[F32](results, cpu, gpu)
        _adam_settings[F32](results, gpu, gpu)
        _adam_settings[DType.bfloat16](results, gpu, gpu)
        _adam_settings[F32](results, cpu, gpu)
    results.print_summary()
    if results.failed:
        raise Error("optimizer state tests failed")


def main() raises:
    optimizer_state_test()
