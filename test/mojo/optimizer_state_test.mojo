"""Independent optimizer snapshots, including low precision master weights."""

from std.testing import assert_equal, assert_raises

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
from ember.optim import Adam, SGD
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
    assert_equal(fresh.state_dict().m[0].load(0), opt.state_dict().m[0].load(0))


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
    assert_equal(a.steps, 2)
    results.assert_close(Float64(b.steps), 2, "resume step")
    results.assert_close(
        Float64(p.value.load(0)),
        Float64(q.value.load(0)),
        "resumed weight",
        atol=0,
        rtol=0,
    )
    assert_equal(state.steps, 1)
    assert_equal(a.state_dict().m[0].load(0), b.state_dict().m[0].load(0))
    state.v[0].store(0, -1)
    with assert_raises():
        b.load_state_dict(state)
    assert_equal(b.steps, 2)
    var s = SGD[dtype]([ParamRef(p)], lr=0.001)
    s.step()
    var snapshot = s.state_dict()
    var t = SGD[dtype]([ParamRef(p)], lr=1)
    t.load_state_dict(snapshot)
    assert_equal(t.lr, s.lr)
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
    state.group_lrs[1] = -1
    with assert_raises():
        fresh.load_state_dict(state)
    assert_equal(Float32(fresh.group_lr(0)), Float32(1))
    state.group_lrs[1] = 0.25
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
    assert_equal(moments.steps, 3)
    var restored = Adam[dtype]([ParamRef(p), ParamRef(q)])
    restored.set_groups([1, 1], [1, 1])
    restored.load_state_dict(moments)
    restored.step()
    assert_equal(restored.state_dict().steps, 4)
    assert_equal(p.value.cpu().load(0), Scalar[dtype](-0.875))
    assert_equal(q.value.cpu().load(0), Scalar[dtype](-1.625))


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
    results.print_summary()
    if results.failed:
        raise Error("optimizer state tests failed")


def main() raises:
    optimizer_state_test()
