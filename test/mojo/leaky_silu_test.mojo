"""Check SiLU tails and LeakyReLU branches, seeded views and replay."""

from std.ffi import external_call
from std.math import inf, nan
from std.testing import assert_equal, assert_raises, assert_true

from ember import Device, Tensor, gpu_count
from ember.autograd import Tape, Value, add, permute, slice, sum, transpose
from ember.autograd.leaky_relu import leaky_relu
from ember.autograd.silu import silu
from ember.nn import Parameter, ParamRef
from ember.ops.leaky_relu import leaky_relu as eager_leaky
from ember.ops.silu import silu as eager_silu
from ember.tensor import capture
from test.mojo.gelu_test import _base_index, _check
from test.utils.test_results import TensorTestResults

comptime F = DType.float32
comptime BF = DType.bfloat16


def _apply[d: DType, //](
    mut tape: Tape[d], x: Value, name: String, slope: Float64
) raises -> Value:
    if name == "silu":
        return silu(tape, x)
    return leaky_relu(tape, x, negative_slope=slope)


def _reference(x: Float64, name: String, slope: Float64) -> Tuple[Float64, Float64]:
    if name == "silu":
        var s = 1 / (1 + external_call["exp", Float64](-x))
        return (x * s, s + x * s * (1 - s))
    var m = Float64(1) if x > 0 else Float64(Float32(slope))
    return (x * m, m)


def _branches[d: DType](
    device: Device, name: String, slope: Float64, mut results: TensorTestResults
) raises:
    var values: List[Float32] = [
        -90, -20, -7, -2, -1e-8, -0.0, 0.0, 1e-8, 5, 17, 20
    ]
    var data = Tensor[d]([35])
    for j in range(data.size):
        data.store(j, Scalar[d](values[j % len(values)]))
    var tape = Tape[d]()
    var x = tape.leaf(data.to(device))
    var y = _apply(tape, x, name, slope)
    tape.retain(y)
    tape.backward(sum(tape, y))
    var output = tape[y].cpu()
    var grad = tape.grad(x).cpu()
    for j in range(data.size):
        var z = Float64(data.load(j))
        var pair = _reference(z, name, slope)
        _check(results, output.load(j), pair[0], String(name, " value at ", z))
        _check(results, grad.load(j), pair[1], String(name, " slope at ", z))
    comptime if d == F:
        if name == "silu":
            # sigmoid(17) rounds to 1, but the derivative is still above 1.
            assert_true(grad.load(9) > 1)


def _views[d: DType](
    device: Device,
    name: String,
    slope: Float64,
    layout: String,
    mut results: TensorTestResults,
) raises:
    var shape: List[Int] = [4, 6]
    if layout == "rectangle":
        shape = [3, 2]
    elif layout == "slice":
        shape = [2, 3]
    elif layout == "offset":
        shape = [1, 6]
    elif layout == "permute" or layout == "transpose":
        shape = [6, 4]
    var data = Tensor[d].zeros([4, 6], device)
    var seed = Tensor[d].zeros(shape, device)
    var output = Tensor[d].zeros(shape, device)
    var grad = Tensor[d].zeros([4, 6], device)

    def step() raises {
        imm data, imm seed, imm output, imm grad, imm layout, imm name, imm slope
    }:
        var tape = Tape[d]()
        var x = tape.leaf(data.view())
        var v = x
        if layout == "rectangle" or layout == "slice":
            v = slice(tape, x, 1, 1, 2, 3)
        elif layout == "offset":
            v = slice(tape, x, 1, 0, 1, 6)
        elif layout == "transpose":
            v = transpose(tape, x, 0, 1)
        if layout == "rectangle" or layout == "permute":
            v = permute(tape, v, [1, 0])
        if layout == "rectangle":
            assert_true(not tape[v].is_contiguous())
            assert_equal(tape[v].layout.strides, [1, 6])
            assert_equal(tape[v].storage_offset(), 7)
        var nodes = len(tape.nodes)
        var pack = not tape[v].is_contiguous()
        var y = _apply(tape, v, name, slope)
        assert_equal(len(tape.nodes), nodes + 1 + Int(pack))
        assert_equal(tape[y].device(), data.device())
        tape.backward(y, seed.view())
        var result = output.view()
        var gradient = grad.view()
        result.copy_from(tape[y])
        gradient.copy_from(tape.grad(x))

    var values: List[Float32] = [-7, -2, 0, 1, 2, -0.25]
    var inputs = List[Tensor[d]]()
    var weights = List[Tensor[d]]()
    for b in range(2):
        var host = Tensor[d]([4, 6], fill=3)
        var w = Tensor[d](shape)
        for j in range(w.size):
            var z = values[(j + b) % len(values)]
            host.store(_base_index(layout, j), Scalar[d](z))
            w.store(j, Scalar[d]((9 + j) * (-1 if (j + b) % 2 else 1)))
        inputs.append(host.to(device))
        weights.append(w.to(device))

    def check(b: Int, y: Tensor[d], dx: Tensor[d]) raises {
        imm inputs, imm weights, imm layout, imm name, imm slope, mut results
    }:
        var x = inputs[b].cpu()
        var w = weights[b].cpu()
        var used = List[Bool](length=24, fill=False)
        for j in range(w.size):
            var k = _base_index(layout, j)
            var pair = _reference(Float64(x.load(k)), name, slope)
            var label = String(name, " ", layout, " at ", k)
            _check(results, y.load(j), pair[0], label + " value")
            _check(
                results, dx.load(k), pair[1] * Float64(w.load(j)), label + " gradient"
            )
            used[k] = True
        for k in range(24):
            if not used[k]:
                assert_equal(dx.load(k), Scalar[d](0))

    for b in range(2):
        data.copy_from(inputs[b])
        seed.copy_from(weights[b])
        step()
        check(b, output.cpu(), grad.cpu())
        if layout == "rectangle":
            var view = data.slice(1, 1, 2, 3).permute([1, 0])
            var direct: Tensor[d]
            if name == "silu":
                direct = eager_silu(view).cpu()
            else:
                direct = eager_leaky(view, negative_slope=slope).cpu()
            var recorded = output.cpu()
            assert_equal(direct.layout.shape, [3, 2])
            for j in range(6):
                assert_equal(direct.load(j), recorded.load(j))
    if device.is_gpu():
        var graph = capture(device, step)
        var ys = List[Tensor[d]]()
        var grads = List[Tensor[d]]()
        for b in [0, 1, 0]:
            data.copy_from(inputs[b])
            seed.copy_from(weights[b])
            graph.replay()
            ys.append(output.clone())
            grads.append(grad.clone())
        for i in range(3):
            check(i % 2, ys[i].cpu(), grads[i].cpu())


def _saved(device: Device, name: String) raises:
    var data = Tensor[F].zeros([4, 6], device)
    var tape = Tape[F]()
    var x = tape.leaf(data.view())
    var v = slice(tape, x, 1, 1, 2, 3)
    for bad in [nan[DType.float64](), inf[DType.float64](), 1e60]:
        with assert_raises(contains="negative_slope"):
            _ = eager_leaky(tape[v], negative_slope=bad)
    var other = Tape[F]()
    _ = other.leaf(data.view())
    with assert_raises(contains="another tape"):
        _ = _apply(other, x, name, -0.25)
    var y = _apply(tape, v, name, -0.25)
    with assert_raises(contains="gradient shape"):
        tape.backward(y, Tensor[F].zeros([3, 2], device))
    if device.is_gpu():
        with assert_raises(contains="device mismatch"):
            tape.backward(y, Tensor[F]([2, 3]))
    assert_true(not tape.has_grad(y))
    data.fill(2)
    tape.backward(y, Tensor[F]([2, 3], fill=1).to(device))
    var expected = Float32(0.5) if name == "silu" else Float32(-0.25)
    assert_equal(tape.grad(x).cpu().load(7), expected)
    with assert_raises(contains="reset"):
        _ = _apply(tape, x, name, -0.25)
    tape.reset()
    var fresh = tape.leaf(data.view())
    with assert_raises(contains="before reset"):
        _ = _apply(tape, x, name, -0.25)
    var saved = _apply(tape, fresh, name, -0.25)
    data.fill(0)
    with assert_raises(contains="modified after"):
        tape.backward(saved, data.view())
    assert_true(not tape.has_grad(fresh) and not tape.has_grad(saved))


def _small[d: DType](device: Device, name: String) raises:
    var tape = Tape[d]()
    var frozen = tape.input(Tensor[d].scalar(0).to(device))
    var constant = _apply(tape, frozen, name, -0.25)
    assert_equal(tape[constant].rank(), 0)
    assert_true(not tape.needs_grad(constant))
    var weight = Parameter[d](Tensor[d].scalar(0).to(device))
    var p = tape.param(ParamRef[d](weight))
    var a = _apply(tape, p, name, -0.25)
    var b = _apply(tape, p, name, -0.25)
    tape.backward(add(tape, a, b))
    var expected = Scalar[d](1) if name == "silu" else Scalar[d](-0.5)
    assert_equal(weight.grad.cpu().item(), expected)
    tape.reset()
    var base = tape.leaf(Tensor[d].zeros([4, 6], device))
    var empty = slice(tape, base, 1, 1, 0, 3)
    var output = _apply(tape, empty, name, -0.25)
    assert_equal(tape.shape(output), [0, 3])
    tape.backward(output, Tensor[d].zeros([0, 3], device))
    var dx = tape.grad(base).cpu()
    for j in range(24):
        assert_equal(dx.load(j), Scalar[d](0))


def leaky_silu_test() raises:
    var results = TensorTestResults()
    var wide = Tape[DType.float64]()
    var w = wide.leaf(Tensor[DType.float64]([2, 3]).permute([1, 0]))
    with assert_raises(contains="float32 or bfloat16"):
        _ = silu(wide, w)
    with assert_raises(contains="float32 or bfloat16"):
        _ = eager_silu(wide[w])
    assert_equal(len(wide.nodes), 0)
    for i in range(2 if gpu_count() else 1):
        var device = Device.cpu() if i == 0 else Device.gpu()
        for name in [String("silu"), "leaky_relu"]:
            _saved(device, name)
            _small[F](device, name)
            _small[BF](device, name)
            for slope in [Float64(0.01), 0.0, 0.2, -0.25]:
                _branches[F](device, name, slope, results)
                _branches[BF](device, name, slope, results)
                for layout in [
                    String("dense"), "offset", "slice", "permute", "transpose", "rectangle"
                ]:
                    _views[F](device, name, slope, layout, results)
                    _views[BF](device, name, slope, layout, results)
                print(name, slope, "branches, six layouts and seeded gradients", device)
                if name == "silu":
                    break
    if not gpu_count():
        print("Skipped LeakyReLU and SiLU GPU replay (no GPU)")
    results.print_summary()
    assert_equal(results.failed, 0)


def main() raises:
    leaky_silu_test()
