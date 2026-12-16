"""Independent optimizer snapshots, including low precision master weights."""

from std.testing import assert_equal, assert_raises

import ember.autograd as ag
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
from ember.tensor import Device, Tensor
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


def optimizer_state_test() raises:
    var results = TensorTestResults()
    _resume(results)
    _check[DType.float32](results)
    _check[DType.bfloat16](results)
    results.print_summary()
    if results.failed:
        raise Error("optimizer state tests failed")


def main() raises:
    optimizer_state_test()
