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
    AdamW,
    OptimizerState,
    RMSprop,
    RMSpropGroup,
    SGD,
    SGDGroup,
)
from ember.optim.state import (
    _ADAM_KEEP1,
    _ADAM_KEEP2,
    _ALPHA,
    _BETA2,
    _LR,
    _WEIGHT_DECAY,
    _RMS_KEEP,
    _SGD_KEEP,
    _dampening_range,
    _from_key,
    _keep_matches,
    _key,
    _next_up32,
    _next_up64,
)
from ember.kernels.cpu.optim import (
    _bias_correction,
    _pow_bounds,
    _pow_odd_exact,
    _pow_rn,
    _pow_slow,
)
import ember.kernels.gpu.train as gpu_train
from ember.tensor import Device, Stream, Tensor, capture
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
    assert_equal(len(state.settings), 14)
    assert_equal(len(state.exact), 10)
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
    bad.settings[7 + _WEIGHT_DECAY] = -1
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
                    bitcast[DType.uint64](
                        rows.load(gpu_train.ADAM_COUNT_COLUMNS * i + j)
                    ),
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


def _adamw[dtype: DType](device: Device) raises:
    """AdamW is Adam with decoupled weight decay 0.01, with the Adam kind."""
    comptime S = Adam[dtype].state_dtype
    var host = Tensor[dtype].zeros([5], Device.cpu())
    for i in range(5):
        host.store(i, Scalar[dtype](1.5 - Float64(i)))
    var p = Parameter[dtype](host.clone().to(device))
    var q = Parameter[dtype](host.clone().to(device))
    var adamw = AdamW[dtype]([ParamRef(p)], lr=0.1)
    var adam = Adam[dtype](
        [ParamRef(q)], lr=0.1, weight_decay=0.01, decoupled_weight_decay=True
    )
    assert_equal(adamw.group(0).weight_decay, Scalar[S](0.01))
    assert_true(adamw.group(0).decoupled_weight_decay)
    ParamRef(p).set_has_grad(True)
    ParamRef(q).set_has_grad(True)
    for step in range(4):
        var g = Scalar[dtype](0.25 * Float64(step) - 0.5)
        p.grad.fill(g)
        q.grad.fill(g)
        adamw.step()
        adam.step()
    var a = adamw.state_dict()
    var b = adam.state_dict()
    assert_equal(a.kind, OptimizerState[dtype].ADAM)
    assert_equal(a.steps[0], 4)
    for i in range(5):
        assert_equal(p.value.cpu().load(i), q.value.cpu().load(i))
        for ref name in ["exp_avg", "exp_avg_sq"]:
            assert_equal(a.buffer(name, 0).load(i), b.buffer(name, 0).load(i))


def _adam_exact[dtype: DType](device: Device) raises:
    """Adam computes 1 - beta, the bias corrections and the step size from
    its Float64 settings, which a state keeps: beta2 = 1 - 2^-26 is 1 in
    float32 but keeps the weight 2^-26. A Float64 row that disagrees with
    its columns is rejected and changes nothing."""
    comptime S = Adam[dtype].state_dtype
    var p = Parameter[dtype](Tensor[dtype].zeros([5], device))
    p.value.fill(1)
    p.grad.fill(1)
    ParamRef(p).set_has_grad(True)
    var tiny = _p64(-26)
    # lr, beta1, beta2, eps and weight_decay.
    var exact: List[Float64] = [0.25, 0.5, 1 - tiny, _p64(-40), 0]
    var opt = Adam[dtype]._from_exact([ParamRef(p)], [1], exact, [False])
    assert_equal(opt.group(0).beta2, Scalar[S](1))
    opt.step()
    # exp_avg = 1 - 0.5 * 1 (torch's lerp at weight 0.5), exp_avg_sq =
    # 2^-26 and its bias correction 2^-26, so p moves by
    # 0.25 / (1 - 0.5) * 0.5 / (1 + 2^-40), which is 0.25 in float32.
    var state = opt.state_dict()
    assert_equal(state.buffer("exp_avg", 0).load(0), Scalar[S](0.5))
    assert_equal(state.buffer("exp_avg_sq", 0).load(0), Scalar[S](_p32(-26)))
    assert_equal(p.value.cpu().load(0), Scalar[dtype](0.75))
    assert_equal(state.exact[_BETA2], 1 - tiny)
    assert_equal(state.settings[_ADAM_KEEP1], Scalar[S](0.5))
    assert_equal(state.settings[_ADAM_KEEP2], Scalar[S](_p32(-26)))
    # A direct write to lr reaches the state's Float64 row too.
    opt.lr = 0.125
    assert_equal(opt.state_dict().exact[_LR], 0.125)
    opt.lr = 0.25
    var q = Parameter[dtype](p.value.clone())
    q.grad.fill(1)
    ParamRef(q).set_has_grad(True)
    var fresh = Adam[dtype]([ParamRef(q)])
    var bad = opt.state_dict()
    bad.exact[_LR] = 0.3
    with assert_raises():
        fresh.load_state_dict(bad)
    # 1 - beta2 rounded after beta2.
    bad = opt.state_dict()
    bad.settings[_ADAM_KEEP2] = 0
    with assert_raises():
        fresh.load_state_dict(bad)
    bad = opt.state_dict()
    bad.exact[_BETA2] = 1
    with assert_raises():
        fresh.load_state_dict(bad)
    # A weight decay that is 0 in float32 only.
    bad = opt.state_dict()
    bad.exact[_WEIGHT_DECAY] = _p64(-160)
    with assert_raises():
        fresh.load_state_dict(bad)
    bad = opt.state_dict()
    bad.exact = List[Float64]()
    with assert_raises():
        fresh.load_state_dict(bad)
    with assert_raises():
        fresh.set_group(0, AdamGroup[S](beta2=1))
    assert_equal(fresh.group(0).beta2, Scalar[S](0.999))
    fresh.load_state_dict(state)
    assert_equal(fresh.state_dict().exact[_BETA2], 1 - tiny)
    for _ in range(3):
        opt.step()
        fresh.step()
    var a = opt.state_dict()
    var b = fresh.state_dict()
    assert_equal(b.steps[0], 4)
    for i in range(5):
        assert_equal(q.value.cpu().load(i), p.value.cpu().load(i))
        for ref name in ["exp_avg", "exp_avg_sq"]:
            assert_equal(b.buffer(name, 0).load(i), a.buffer(name, 0).load(i))


def _adam_devices() raises:
    """The CPU loop and the GPU kernels give the same bits for 300 steps,
    with betas close to 1, beta1 below 0.5 and both kinds of decay: both
    round as torch does, with a correctly rounded square root, and the
    GPU's double-double powers agree with the C library's here."""
    comptime n = 37
    var gpu = Device.gpu()
    var host = Tensor[F32].zeros([n], Device.cpu())
    for i in range(n):
        host.store(i, Float32((i * 37) % 29) / 7 - 2)
    var params = List[Parameter[F32]]()
    for d in [Device.cpu(), gpu]:
        for _ in range(2):
            params.append(Parameter[F32](host.clone().to(d)))
    # lr, beta1, beta2, eps and weight_decay of two groups.
    var exact: List[Float64] = [1e-3, 0.3, 1 - _p64(-26), 1e-8, 0.05]
    exact.extend([0.0123, 0.9, 0.999, 1e-6, 0.1])
    var flags: List[Bool] = [False, True]
    var cpu = Adam[F32]._from_exact(
        [ParamRef(params[0]), ParamRef(params[1])], [1, 1], exact, flags
    )
    var dev = Adam[F32]._from_exact(
        [ParamRef(params[2]), ParamRef(params[3])], [1, 1], exact, flags
    )
    for ref p in params:
        ParamRef(p).set_has_grad(True)
    for step in range(300):
        var g = Float32((step * 13) % 11) / 4 - 1.25
        for ref p in params:
            p.grad.fill(g)
        cpu.step()
        dev.step()
        if step % 25 != 24:
            continue
        var a = cpu.state_dict()
        var b = dev.state_dict()
        for k in range(2):
            var x = params[k].value.cpu()
            var y = params[k + 2].value.cpu()
            for i in range(n):
                assert_equal(y.load(i), x.load(i))
                for ref name in ["exp_avg", "exp_avg_sq"]:
                    assert_equal(
                        b.buffer(name, k).load(i), a.buffer(name, k).load(i)
                    )


def _adam_powers() raises:
    """beta**t correctly rounded, ties to even, against exact values from
    Python's fractions, by both paths, and the bias correction rounded
    after it."""
    # beta, t and beta**t, as bits.
    var betas: List[UInt64] = [
        0x3FEFFFFFFC000000,  # 1 - 2**-27: a tie, to the even 1 - 2**-26
        0x3FEFFFFFF4000000,  # a tie
        0x3FEFFFF800000000,  # (2**18 - 1) / 2**18: a tie, rounded up
        0x3FEFFFEB074A771D,  # 0.99999: glibc's pow is one step lower
        0x3FEFFFFFFF000000,  # 1 - 2**-29
        0x3FECCCCCCCCCCCCD,  # 0.9
        0x3FEFF7CED916872B,  # 0.999
        0x3FEFF7CED916872B,
        0x3FEFFFFFFFFFFFFF,  # 1 - 2**-53 at the largest count
        0x3FEFFFFDE7210BE9,  # 0.999999, underflows to 0
        0x3FE0000000000000,  # 0.5: the smallest subnormal
        0x3FE0000000000000,  # a tie between 0 and 2**-1074
        0x3FE8000000000000,  # 0.75: a subnormal
        0x3FEFFFFFFFFFE000,  # 1 - 2**-40
        0x0000000000000000,
    ]
    var steps: List[UInt64] = [
        2,
        2,
        3,
        75,
        19,
        2,
        1000,
        1000000,
        9007199254740991,
        9007199254740991,
        1074,
        1075,
        2580,
        123456789,
        5,
    ]
    var powers: List[UInt64] = [
        0x3FEFFFFFF8000000,
        0x3FEFFFFFE8000004,
        0x3FEFFFE800060000,
        0x3FEFF9DBB7C2ED5B,
        0x3FEFFFFFED000005,
        0x3FE9EB851EB851EC,
        0x3FD788526411ED72,
        0x0000000000000000,
        0x3FD78B56362CEF38,
        0x0000000000000000,
        0x0000000000000001,
        0x0000000000000000,
        0x0000000000000009,
        0x3FEFFF1489BFB9DC,
        0x0000000000000000,
    ]
    for k in range(len(betas)):
        var beta = bitcast[DType.float64](betas[k])
        var power = bitcast[DType.float64](powers[k])
        assert_equal(bitcast[DType.uint64](_pow_rn(beta, steps[k])), powers[k])
        assert_equal(
            bitcast[DType.uint64](_pow_slow(beta, steps[k])), powers[k]
        )
        assert_equal(_bias_correction(beta, steps[k]), 1 - power)


def _u64(x: Float64) -> UInt64:
    return bitcast[DType.uint64](x)


def _adam_power_refinement() raises:
    """`_pow_slow` refines its bounds until they round alike, rounds the
    powers whose odd part fits in 64 bits exactly, and otherwise makes a
    final choice at its ceiling: the lower bound's rounding. Exact values
    from Python's integers (`exact_pow.py`)."""
    # beta, t and beta**t as bits, whose 64-bit bounds round apart: from
    # the corpus of exact powers, with t from 7 to 2**53 - 1.
    var shallow: List[UInt64] = [
        0x3FE999999999999A,
        858,
        0x2EAB952F57E79054,
        0x3FD6851F261E7110,
        665,
        0x014E971D9C50E94F,
        0x3FEFFFFFFFFFFFFE,
        9007199254112383,
        0x3FC152AAA3C9E452,
        0x3FEFFFFFFF000000,
        203952820,
        0x3FE5E2CC9AFA8D76,
        0x3FEFFFFFFFFEFFFF,
        1179579705912,
        0x3F288D5948D56E25,
        0x3FEFFFDF5A6FAC1B,
        2524,
        0x3FEEC45CD9FC4C8C,
        0x3FEF7FF89F986A51,
        738,
        0x3EE2BFDE3DA6902D,
        0x3FE0000002400000,
        194,
        0x33D00001B4801723,
        0x3FEFFFFFFF7FF7AE,
        15247,
        0x3FEFFFE2369E50F9,
        0x3FEFFFFFFFFE0000,
        257758197887,
        0x3F980FA4246F1DF3,
        0x3FEFFFFFFFFFFFBB,
        16782860133,
        0x3FEFFEF265395D3F,
        0x3FEFFFFFFFFFFFCF,
        9007199253729174,
        0x3B83CE9B9FBBCF9D,
        0x3FEFFFFFFEE6C27D,
        41088,
        0x3FEFFF4FAED52144,
        0x3FEFFFFFFFFFFFF8,
        9007199253961647,
        0x3F35FC21045183D2,
        0x3FEFFFEB074A771D,
        70277247,
        0x00914026317B48EA,
        0x3FD3333333333333,
        421,
        0x123AAD1FCB523C00,
        0x3FEFFFFFFFEFFFF1,
        725696440277,
        0x385157A459729E71,
        0x3FEFFFFFFF000000,
        384249574058,
        0x000002B36D1451F3,
        0x3FEC78D1A7716602,
        969,
        0x35B9E17280E73F15,
        0x3FEFFFFFFFFFE1C3,
        1297838821759,
        0x3FD4FA73713D6BA7,
        0x3FEFFFFFFFF80000,
        6302785100,
        0x3FE62C3B79F30BE4,
        0x3FEFFFEFB068DA39,
        236801,
        0x3FC44AF9471CDD5D,
        0x3FE80000000001A5,
        81,
        0x3DD4D98D5CEA8857,
        0x3FEFFFFFEFFFEF63,
        22619339007,
        0x0325DF97C643E9D4,
    ]
    # Whose 128-bit bounds round apart too: three of 2 * 10**7 random
    # pairs with beta within 2**-52 of 1 and t above 2**52.
    var deep: List[UInt64] = [
        0x3FEFFFFFFFFFFFFF,
        6273437383775831,
        0x3FDFE4A63F1848AC,
        0x3FEFFFFFFFFFFFFF,
        6840393752346769,
        0x3FDDF29143D31899,
        0x3FEFFFFFFFFFFFFE,
        6570110928099656,
        0x3FCDC29DBB3F3F7C,
    ]
    var cases = 0
    for k in range(0, len(shallow) + len(deep), 3):
        var deeper = k >= len(shallow)
        var j = k - len(shallow) if deeper else k
        var beta = bitcast[DType.float64](deep[j] if deeper else shallow[j])
        var t = deep[j + 1] if deeper else shallow[j + 1]
        var want = deep[j + 2] if deeper else shallow[j + 2]
        var b64 = _pow_bounds(beta, t, 2)
        assert_true(b64[0] != b64[1])
        assert_false(_pow_odd_exact(beta, t)[0])
        assert_equal(_u64(_pow_slow[64](beta, t)), want)
        # A ceiling of 96 bits: the bits double from 64 but stop at 96.
        var b96 = _pow_bounds(beta, t, 3)
        assert_equal(
            _u64(_pow_slow[64, 96](beta, t)),
            want if b96[0] == b96[1] else _u64(b96[0]),
        )
        assert_equal(_u64(_pow_slow[128](beta, t)), want)
        assert_equal(_u64(_pow_slow(beta, t)), want)
        assert_equal(_u64(_pow_rn(beta, t)), want)
        # At a 64-bit ceiling the result is the lower bound's rounding, at
        # most the correct one.
        var final = _u64(_pow_slow[64, 64](beta, t))
        assert_equal(final, _u64(b64[0]))
        assert_true(final <= want)
        if deeper:
            var b128 = _pow_bounds(beta, t, 4)
            assert_true(b128[0] != b128[1])
            # 128-bit bounds are within a factor 1 + 2**-73 of beta**t, so
            # their lower one rounds to it or one step below.
            final = _u64(_pow_slow[64, 128](beta, t))
            assert_equal(final, _u64(b128[0]))
            assert_true(final == want or final + 1 == want)
        cases += 1
    assert_equal(cases, 27)
    # Ties are rounded exactly, to even, whatever the ceiling.
    var ties: List[UInt64] = [
        0x3FDA200000000000,
        7,
        0x3F5EF142265B6958,  # rounded down
        0x3FCF800000000000,
        9,
        0x3ECBC56F81A6E120,  # rounded up
        0x3FD74C291C000000,
        2,
        0x3FC0F6305BB9CFD8,  # rounded down
        0x3FDFFFF800000000,
        3,
        0x3FBFFFE800060000,  # rounded up
        0x3FDDF1D784000000,
        2,
        0x3FCC057A5B1FB7E0,  # rounded down
        0x3FEFFFFFFC000000,
        2,
        0x3FEFFFFFF8000000,  # 1 - 2**-27
        0x331CA80000000000,
        5,
        0x000126DC553AB582,  # subnormal, down
        0x3D58000000000000,
        25,
        0x00000062A32B1552,  # subnormal, up
        0x3326AC0000000000,
        5,
        0x000B6CDFE0E6579E,  # subnormal, up
        0x3FE0000000000000,
        1075,
        0x0000000000000000,  # 2**-1075, to 0
    ]
    for k in range(0, len(ties), 3):
        var beta = bitcast[DType.float64](ties[k])
        var t = ties[k + 1]
        var exact = _pow_odd_exact(beta, t)
        assert_true(exact[0])
        assert_equal(_u64(exact[1]), ties[k + 2])
        assert_equal(_u64(_pow_slow[64, 64](beta, t)), ties[k + 2])
        assert_equal(_u64(_pow_rn(beta, t)), ties[k + 2])


def _adam_power_devices() raises:
    """The GPU's running powers give the CPU's corrections, step after
    step: from restored counts up to 2**53 - 1 with betas close to 1,
    with a beta changed between steps, and at step 75 with beta1 = 0.99999,
    where the step size rounds to float32 apart with glibc's `pow`."""
    comptime n = 3
    var exact: List[Float64] = [5.8572079077846824e-06, 0.99999, 0, 1e-8, 0]
    exact.extend([1e-3, 1 - _p64(-29), 1 - _p64(-53), 1e-8, 0])
    exact.extend([2e-3, 0.999999, 1 - _p64(-26), 1e-8, 0])
    var starts: List[Int] = [74, 18, 2**53 - 41]
    var params = List[Parameter[F32]]()
    for d in [Device.cpu(), Device.gpu()]:
        for _ in range(3):
            params.append(Parameter[F32](Tensor[F32].zeros([n], d)))
    var opts = List[Adam[F32]]()
    for first in [0, 3]:
        var refs = List[ParamRef[F32]]()
        for k in range(first, first + 3):
            refs.append(ParamRef(params[k]))
        var opt = Adam[F32]._from_exact(
            refs^, [1, 1, 1], exact, [False, False, False]
        )
        var state = opt.state_dict()
        var ones = Tensor[F32].zeros([n], Device.cpu())
        ones.fill(1)
        for i in range(3):
            state.steps[i] = starts[i]
        state.set_buffer("exp_avg", 0, ones^)
        opt.load_state_dict(state)
        opts.append(opt^)
    for step in range(40):
        if step == 20:
            # A changed beta1 restarts the GPU's power of group 1.
            var row: List[Float64] = [1e-3, 0.9999, 1 - _p64(-53), 1e-8, 0]
            for o in range(2):
                opts[o]._set_group_exact(1, row, False)
        for k in range(6):
            params[k].grad.fill(1 if k % 3 == 0 else Float32(1 + step % 5) / 4)
            ParamRef(params[k]).set_has_grad(True)
        for o in range(2):
            opts[o].step()
        if step == 0:
            # m = 1, v = 1 and no decay: the parameter is minus the step
            # size, lr / (1 - 0.99999**75) rounded to float32.
            for k in [0, 3]:
                assert_equal(
                    params[k].value.cpu().load(0), -(_p32(-7) + _p32(-30))
                )
        var a = opts[0].state_dict()
        var b = opts[1].state_dict()
        var rows = opts[1]._counts[0].cpu()
        comptime C = gpu_train.ADAM_COUNT_COLUMNS
        for i in range(3):
            var x = params[i].value.cpu()
            var y = params[i + 3].value.cpu()
            assert_equal(b.steps[i], a.steps[i])
            for j in range(n):
                assert_equal(y.load(j), x.load(j))
                for ref name in ["exp_avg", "exp_avg_sq"]:
                    assert_equal(
                        b.buffer(name, i).load(j), a.buffer(name, i).load(j)
                    )
            var t = UInt64(a.steps[i])
            var lr = a.exact[5 * i]
            var beta1 = a.exact[5 * i + 1]
            var beta2 = a.exact[5 * i + 2]
            assert_equal(rows.load(C * i + 1), lr / _bias_correction(beta1, t))
            assert_equal(rows.load(C * i + 2), sqrt(_bias_correction(beta2, t)))
    assert_equal(opts[1].state_dict().steps[2], 2**53 - 1)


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


def _pending_lr[dtype: DType](beta1: Float64, large: Float64) raises:
    """A direct write to `lr` that no step applied yet goes into the
    snapshot only if the step would accept it: `large` / (1 - beta1)
    overflows the state type, so `state_dict` raises instead of saving a
    state that cannot load."""
    comptime S = Adam[dtype].state_dtype
    var p = Parameter[dtype](Tensor[dtype].zeros([2], Device.cpu()))
    p.value.fill(1)
    p.grad.fill(1)
    ParamRef(p).set_has_grad(True)
    var opt = Adam[dtype]([ParamRef(p)], lr=1e-3, beta1=Scalar[S](beta1))
    opt.step()
    opt.lr = Scalar[S](large)
    with assert_raises(contains="lr / (1 - beta1)"):
        _ = opt.state_dict()
    # The step that would apply it raises too.
    with assert_raises(contains="lr / (1 - beta1)"):
        opt.step()
    assert_equal(opt._groups.exact_value(0, _LR), Float64(Scalar[S](1e-3)))
    opt.lr = Scalar[S](1e-3)
    opt.load_state_dict(opt.state_dict())
    # A valid pending write lands in the snapshot without being applied.
    opt.lr = 0.5
    var state = opt.state_dict()
    assert_equal(state.settings[_LR], Scalar[S](0.5))
    assert_equal(state.exact[_LR], 0.5)
    assert_equal(opt._groups.value(0, _LR), Scalar[S](1e-3))
    var q = Parameter[dtype](p.value.clone())
    var other = Adam[dtype]([ParamRef(q)])
    other.load_state_dict(state)
    assert_equal(other.lr, Scalar[S](0.5))
    assert_equal(other.group(0).beta1, Scalar[S](beta1))
    assert_equal(other.state_dict().steps[0], 1)


def _adam_capture(fail: Bool) raises -> List[Float32]:
    """Same signed gradients as test_failed_adam_capture_preserves_state."""
    var gpu = Device.gpu()
    var p = Parameter(Tensor[F32]([1], 2).to(gpu))
    var q = Parameter(Tensor[F32]([1], -1).to(gpu))
    var opt = Adam[F32]([ParamRef(p), ParamRef(q)], lr=0.1)
    var x = Tensor[F32]([1], 3).to(gpu)
    var abort = False

    def step() raises {mut opt, imm p, imm q, imm x, imm abort}:
        var tape = ag.Tape[F32]()
        opt.zero_grad()
        var batch = tape.input(x.view())
        var a = ag.mul(tape, tape.param(ParamRef(p)), batch)
        var square = ag.mul(tape, batch, batch)
        var b = ag.mul(tape, tape.param(ParamRef(q)), square)
        tape.backward(ag.sum(tape, ag.add(tape, a, b)))
        opt.step()
        if abort:
            raise Error("after Adam step")

    step()
    if fail:
        var before = opt.state_dict()
        var w = p.value.cpu().item()
        var bias = q.value.cpu().item()
        x.fill(5)
        abort = True
        with assert_raises(contains="after Adam step"):
            _ = capture(gpu, step)
        abort = False
        Stream(gpu).synchronize()
        assert_equal(p.value.cpu().item(), w)
        assert_equal(q.value.cpu().item(), bias)
        var after = opt.state_dict()
        for i in range(2):
            assert_equal(before.steps[i], 1)
            assert_equal(after.steps[i], 1)
            for name in [String("exp_avg"), String("exp_avg_sq")]:
                var old = before.buffer(name, i).item()
                assert_true(old != 0)
                assert_equal(after.buffer(name, i).item(), old)
        opt.zero_grad()
        assert_false(p.has_grad())
        assert_false(q.has_grad())

    var graph = capture(gpu, step)
    x.fill(-2)
    graph.replay()
    Stream(gpu).synchronize()
    var state = opt.state_dict()
    var values: List[Float32] = [p.value.cpu().item(), q.value.cpu().item()]
    for i in range(2):
        assert_equal(state.steps[i], 2)
        values.append(state.buffer("exp_avg", i).item())
        values.append(state.buffer("exp_avg_sq", i).item())
    return values^


def optimizer_state_test() raises:
    var results = TensorTestResults()
    if gpu_count():
        var recovered = _adam_capture(True)
        assert_true(recovered == _adam_capture(False))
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
    # lr * 2**24 and lr * 2 reach 2**128 and twice the largest float64.
    _pending_lr[F32](1 - 2.0**-24, 2.0**104)
    _pending_lr[DType.bfloat16](1 - 2.0**-24, 2.0**104)
    _pending_lr[DType.float64](0.5, 1.7976931348623157e308)
    for device in [Device.cpu(), Device.gpu()]:
        if device.is_gpu() and gpu_count() == 0:
            continue
        _groups[F32](device)
        _groups[DType.bfloat16](device)
        _structural[F32](device)
        _structural[DType.bfloat16](device)
        _adamw[F32](device)
        _adamw[DType.bfloat16](device)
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
    for device in [cpu, Device.gpu()]:
        if device.is_gpu() and gpu_count() == 0:
            continue
        _adam_exact[F32](device)
        _adam_exact[DType.bfloat16](device)
    _adam_powers()
    _adam_power_refinement()
    if gpu_count():
        _adam_devices()
        _adam_power_devices()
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
