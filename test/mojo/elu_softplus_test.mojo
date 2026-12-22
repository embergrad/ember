"""ELU and Softplus at their branches and through a strided tape input."""

from std.ffi import external_call
from std.math import inf, isnan, nan
from std.testing import assert_equal, assert_raises, assert_true

from ember import Device, Tensor, gpu_count
from ember.autograd import Tape, add, permute, slice, sum
from ember.autograd.elu import elu
from ember.autograd.softplus import softplus
from ember.nn import Parameter, ParamRef
from ember.ops.elu import elu as eager_elu
from ember.ops.softplus import softplus as eager_softplus
from ember.tensor import capture
from test.utils.test_results import TensorTestResults

comptime F = DType.float32
comptime BF = DType.bfloat16


def _limits[d: DType](device: Device, mut results: TensorTestResults) raises:
    # Include a NaN in a full vector and again in the scalar tail.
    var samples = [
        Float32(-20), -1e-8, -0.0, 0.0, 1e-8, -1000, 1000, -inf[F](), inf[F](), nan[F]()
    ]
    var data = Tensor[d]([33])
    for j in range(32):
        data.store(j, Scalar[d](samples[j % 10]))
    data.store(32, nan[d]())
    for is_elu in [True, False]:
        var tape = Tape[d]()
        var x = tape.leaf(data.to(device))
        var y = elu(tape, x, alpha=2) if is_elu else softplus(tape, x)
        tape.retain(y)
        tape.backward(sum(tape, y))
        var values = tape[y].cpu()
        var dx = tape.grad(x).cpu()
        for j in [9, 32]:
            assert_true(isnan(values.load(j)) and isnan(dx.load(j)))
        for j in [5, 7]:
            assert_equal(values.load(j), Scalar[d](-2 if is_elu else 0))
            assert_equal(dx.load(j), Scalar[d](0))
        for j in [6, 8]:
            assert_equal(values.load(j), data.load(j))
            assert_equal(dx.load(j), Scalar[d](1))
        for j in [2, 3]:
            assert_equal(dx.load(j), Scalar[d](2.0 if is_elu else 0.5))
        var tail = external_call["exp", Float64](Float64(-20))
        if is_elu:
            assert_equal(values.load(0), Scalar[d](-2))
            assert_equal(values.load(1), 2 * data.load(1))
            assert_equal(values.load(4), data.load(4))
            assert_equal(dx.load(4), Scalar[d](1))
        else:
            results.assert_close(
                Float64(values.load(0)), external_call["log1p", Float64](tail),
                "Softplus(-20)", atol=0,
                rtol=0.008 if d == BF else 1e-5,
            )
        results.assert_close(
            Float64(dx.load(0)), 2 * tail if is_elu else tail / (1 + tail),
            "ELU slope at -20" if is_elu else "Softplus slope at -20",
            atol=0, rtol=0.008 if d == BF else 1e-5,
        )

    var tape = Tape[d]()
    var one = tape.leaf(Tensor[d].scalar(1).to(device))
    # Rounding beta to BF16 first would take the curved branch.
    var linear = softplus(tape, one, beta=1.001, threshold=1)
    assert_equal(tape[linear].cpu().item(), Scalar[d](1))
    tape.backward(linear)
    assert_equal(tape.grad(one).cpu().item(), Scalar[d](1))

    tape.reset()
    var large = tape.leaf(Tensor[d].scalar(100).to(device))
    var curved = softplus(tape, large, threshold=100)
    assert_equal(tape[curved].cpu().item(), Scalar[d](100))
    tape.backward(curved)
    assert_equal(tape.grad(large).cpu().item(), Scalar[d](1))


def _rectangle[d: DType](
    device: Device, is_elu: Bool, mut results: TensorTestResults
) raises:
    var data = Tensor[d].zeros([4, 6], device)
    var seed = Tensor[d].zeros([3, 2], device)
    var output = Tensor[d].zeros([3, 2], device)
    var grad = Tensor[d].zeros([4, 6], device)

    def step() raises {imm data, imm seed, imm output, imm grad, imm is_elu}:
        var tape = Tape[d]()
        var x = tape.leaf(data.view())
        var region = slice(tape, x, 1, 1, 2, 3)
        var v = permute(tape, region, [1, 0])
        assert_true(not tape[v].is_contiguous())
        assert_equal(tape[v].layout.strides, [1, 6])
        assert_equal(tape[v].storage_offset(), 7)
        var count = len(tape.nodes)
        var y = (
            elu(tape, v, alpha=0.2) if is_elu
            else softplus(tape, v, beta=2, threshold=2)
        )
        assert_equal(len(tape.nodes), count + 2)
        assert_equal(tape[y].device(), data.device())
        tape.backward(y, seed.view())
        var values = output.view()
        var gradient = grad.view()
        values.copy_from(tape[y])
        gradient.copy_from(tape.grad(x))

    var indices = [7, 13, 8, 14, 9, 15]
    var below = Float32(0.9999999403953552) if d == F else Float32(0.99609375)
    var above = Float32(1.0000001192092896) if d == F else Float32(1.0078125)
    var xs = [Float32(0), -2, -0.25, below, 1, above]
    var weights = [9, -3, 2, -4, 5, -1]

    def load_batch(b: Int) raises {imm data, imm seed, imm indices, imm xs, imm weights}:
        var host = Tensor[d]([4, 6], fill=3)
        var w = Tensor[d]([3, 2])
        for j in range(6):
            host.store(indices[j], Scalar[d](xs[(j + b) % 6]))
            w.store(j, Scalar[d](weights[(j + 2 * b) % 6]))
        var destination = data.view()
        var seeds = seed.view()
        destination.copy_from(host.to(data.device()))
        seeds.copy_from(w.to(seed.device()))

    def check(b: Int, y: Tensor[d], dx: Tensor[d]) raises {
        imm indices, imm xs, imm weights, imm is_elu, mut results
    }:
        for k in range(24):
            if k not in indices:
                assert_equal(dx.load(k), Scalar[d](0))
        for j in range(6):
            var x = Float64(xs[(j + b) % 6])
            var value = x
            var slope = Float64(1)
            if is_elu and x <= 0:
                value = 0.2 * external_call["expm1", Float64](x)
                slope = 0.2 * external_call["exp", Float64](x)
            elif not is_elu and x <= 1:
                var e = external_call["exp", Float64](2 * x)
                value = external_call["log1p", Float64](e) / 2
                slope = e / (1 + e)
            var expected = slope * Float64(weights[(j + 2 * b) % 6])
            comptime if d == BF:
                assert_equal(y.load(j), Scalar[d](Float32(value)))
                assert_equal(dx.load(indices[j]), Scalar[d](Float32(expected)))
            else:
                results.assert_close(Float64(y.load(j)), value, "rectangle value", atol=0)
                results.assert_close(
                    Float64(dx.load(indices[j])), expected, "seeded gradient", atol=0
                )

    load_batch(0)
    step()
    check(0, output.cpu(), grad.cpu())
    var view = data.slice(1, 1, 2, 3).permute([1, 0])
    var direct = (
        eager_elu(view, alpha=0.2) if is_elu
        else eager_softplus(view, beta=2, threshold=2)
    ).cpu()
    var recorded = output.cpu()
    for j in range(6):
        assert_equal(direct.load(j), recorded.load(j))
    if device.is_gpu():
        var graph = capture(device, step)
        var values = List[Tensor[d]]()
        var gradients = List[Tensor[d]]()
        for b in [0, 1, 0]:
            load_batch(b)
            graph.replay()
            values.append(output.clone())
            gradients.append(grad.clone())
        for i in range(3):
            check(i % 2, values[i].cpu(), gradients[i].cpu())


def _validation(device: Device) raises:
    var data = Tensor[F].zeros([4, 6], device)
    var tape = Tape[F]()
    var x = tape.leaf(data.view())
    var v = slice(tape, x, 1, 1, 2, 3)
    for bad in [nan[DType.float64](), inf[DType.float64](), 1e60]:
        with assert_raises(contains="alpha"):
            _ = elu(tape, v, alpha=bad)
        with assert_raises(contains="alpha"):
            _ = eager_elu(tape[v], alpha=bad)
        with assert_raises(contains="threshold"):
            _ = softplus(tape, v, threshold=bad)
        with assert_raises(contains="threshold"):
            _ = eager_softplus(tape[v], threshold=bad)
    for bad in [Float64(0), -1, 1e-60, 1e60, nan[DType.float64]()]:
        with assert_raises(contains="beta"):
            _ = softplus(tape, v, beta=bad)
        with assert_raises(contains="beta"):
            _ = eager_softplus(tape[v], beta=bad)
    assert_equal(len(tape.nodes), 1)
    var other = Tape[F]()
    _ = other.leaf(data.view())
    with assert_raises(contains="another tape"):
        _ = elu(other, v)
    with assert_raises(contains="another tape"):
        _ = softplus(other, v)
    var left = elu(tape, v, alpha=2)
    var right = softplus(tape, v)
    var y = add(tape, left, right)
    with assert_raises(contains="gradient shape"):
        tape.backward(y, Tensor[F].zeros([3, 2], device))
    if device.is_gpu():
        with assert_raises(contains="device mismatch"):
            tape.backward(y, Tensor[F]([2, 3]))
    data.fill(2)
    tape.backward(y, Tensor[F]([2, 3], fill=1).to(device))
    assert_equal(tape.grad(x).cpu().load(7), Float32(2.5))
    tape.reset()
    var fresh = tape.leaf(data.view())
    with assert_raises(contains="before reset"):
        _ = elu(tape, x)
    with assert_raises(contains="before reset"):
        _ = softplus(tape, x)
    var a = elu(tape, fresh)
    var b = softplus(tape, fresh)
    assert_equal(len(tape.nodes), 2)
    data.fill(0)
    with assert_raises(contains="modified after elu"):
        tape.backward(a, data.view())
    with assert_raises(contains="modified after softplus"):
        tape.backward(b, data.view())
    assert_true(not tape.has_grad(fresh) and not tape.has_grad(a) and not tape.has_grad(b))

    var wide = Tape[DType.float64]()
    var w = wide.leaf(Tensor[DType.float64]([2, 3]).permute([1, 0]))
    with assert_raises(contains="float32 or bfloat16"):
        _ = elu(wide, w)
    with assert_raises(contains="float32 or bfloat16"):
        _ = eager_elu(wide[w])
    with assert_raises(contains="float32 or bfloat16"):
        _ = softplus(wide, w)
    with assert_raises(contains="float32 or bfloat16"):
        _ = eager_softplus(wide[w])
    assert_equal(len(wide.nodes), 0)


def _shapes[d: DType](device: Device) raises:
    var tape = Tape[d]()
    var frozen = tape.input(Tensor[d].scalar(0).to(device))
    var constant = softplus(tape, elu(tape, frozen))
    assert_equal(tape[constant].rank(), 0)
    assert_true(not tape.needs_grad(constant))
    var weight = Parameter[d](Tensor[d].scalar(0).to(device))
    var p = tape.param(ParamRef[d](weight))
    var a = elu(tape, p, alpha=-2)
    var b = softplus(tape, p)
    tape.backward(add(tape, a, b))
    assert_equal(weight.grad.cpu().item(), Scalar[d](-1.5))
    tape.reset()
    var base = tape.leaf(Tensor[d].zeros([4, 6], device))
    var empty = slice(tape, base, 1, 1, 0, 3)
    var output = elu(tape, softplus(tape, empty))
    assert_equal(tape.shape(output), [0, 3])
    tape.backward(output, Tensor[d].zeros([0, 3], device))
    var dx = tape.grad(base).cpu()
    for j in range(24):
        assert_equal(dx.load(j), Scalar[d](0))


def elu_softplus_test() raises:
    var results = TensorTestResults()
    for i in range(2 if gpu_count() else 1):
        var device = Device.cpu() if i == 0 else Device.gpu()
        _validation(device)
        _limits[F](device, results)
        _limits[BF](device, results)
        _shapes[F](device)
        _shapes[BF](device)
        for is_elu in [True, False]:
            _rectangle[F](device, is_elu, results)
            _rectangle[BF](device, is_elu, results)
        print("ELU and Softplus float32 and bfloat16 values and gradients", device)
    if not gpu_count():
        print("Skipped ELU and Softplus replay (no GPU)")
    results.print_summary()
    assert_equal(results.failed, 0)
