"""GELU on views, saved inputs and activation rounding on both devices."""

from std.ffi import external_call
from std.math import inf, isnan, nan
from std.testing import assert_equal, assert_raises, assert_true

from ember import Device, Tensor, gpu_count
from ember.autograd import Tape, add, mean, permute, slice, sum, transpose
from ember.autograd.gelu import gelu
from ember.autograd.leaky_relu import leaky_relu
from ember.nn import Parameter, ParamRef
from ember.ops.gelu import gelu as eager
from ember.ops.leaky_relu import leaky_relu as eager_leaky
from ember.tensor import capture
from test.utils.test_results import TensorTestResults

comptime F = DType.float32
comptime BF = DType.bfloat16


def _reference(x: Float64, mode: String) -> Tuple[Float64, Float64]:
    # Use host libm doubles, independent of the SIMD maps and their sigmoid.
    if mode == "tanh":
        var u = 0.7978845608028654 * (x + 0.044715 * x * x * x)
        var t = external_call["tanh", Float64](u)
        var p = (1 + t) / 2
        var du = 0.7978845608028654 * (1 + 0.134145 * x * x)
        return (x * p, p + x * (1 - t * t) * du / 2)
    var cdf = external_call["erfc", Float64](-x * 0.7071067811865476) / 2
    var pdf = external_call["exp", Float64](-x * x / 2) * 0.3989422804014327
    return (x * cdf, cdf + x * pdf)


def _check[d: DType](
    mut results: TensorTestResults, got: Scalar[d], want: Float64, name: String
):
    comptime if d == BF:
        results.assert_close(
            Float64(got), Float64(Scalar[d](Float32(want))), name, rtol=0, atol=0
        )
    else:
        results.assert_close(Float64(got), want, name, rtol=1e-5, atol=0)


def _base_index(layout: String, j: Int) -> Int:
    if layout == "rectangle":
        return 7 + 6 * (j % 2) + j // 2
    if layout == "slice":
        return 7 + 6 * (j // 3) + j % 3
    if layout == "permute" or layout == "transpose":
        return 6 * (j % 4) + j // 4
    return j + (6 if layout == "offset" else 0)


def _view[d: DType](
    device: Device, mode: String, layout: String, mut results: TensorTestResults
) raises:
    var shape: List[Int] = [4, 6]
    if layout == "rectangle":
        shape = [3, 2]
    elif layout == "slice":
        shape = [2, 3]
    elif layout == "permute" or layout == "transpose":
        shape = [6, 4]
    elif layout == "offset":
        shape = [1, 6]
    var data = Tensor[d].zeros([4, 6], device)
    var seeds = Tensor[d].zeros(shape, device)
    var output = Tensor[d].zeros(shape, device)
    var grad = Tensor[d].zeros([4, 6], device)

    def step() raises {
        imm data, imm seeds, imm output, imm grad, imm mode, imm layout
    }:
        var tape = Tape[d]()
        var x = tape.leaf(data.view())
        var v = x
        if layout == "slice" or layout == "rectangle":
            v = slice(tape, x, 1, 1, 2, 3)
        elif layout == "offset":
            v = slice(tape, x, 1, 0, 1, 6)
        elif layout == "transpose":
            v = transpose(tape, x, 0, 1)
        if layout == "permute" or layout == "rectangle":
            v = permute(tape, v, [1, 0])
        if layout == "rectangle":
            assert_true(not tape[v].is_contiguous())
            assert_equal(tape[v].layout.strides, [1, 6])
            assert_equal(tape[v].storage_offset(), 7)
        var nodes = len(tape.nodes)
        var packed = not tape[v].is_contiguous()
        var y = gelu(tape, v, approximate=mode)
        assert_equal(len(tape.nodes), nodes + 1 + Int(packed))
        assert_equal(tape[y].device(), data.device())
        tape.backward(y, seeds.view())
        var result = output.view()
        var gradient = grad.view()
        result.copy_from(tape[y])
        gradient.copy_from(tape.grad(x))

    var inputs = List[Tensor[d]]()
    var weights = List[Tensor[d]]()
    var values: List[Float64] = [-6, -5, -2, -1, 0, 1, 2]
    for b in range(2):
        var host = Tensor[d]([4, 6], fill=3)
        var seed = Tensor[d](shape)
        for j in range(seed.size):
            host.store(_base_index(layout, j), Scalar[d](values[(j + b) % 7]))
            seed.store(j, Scalar[d]((j + 1) * (1 if (j + b) % 2 else -1)))
        inputs.append(host.to(device))
        weights.append(seed.to(device))

    def check(b: Int, y: Tensor[d], dx: Tensor[d]) raises {
        imm inputs, imm weights, imm layout, imm mode, mut results
    }:
        var host = inputs[b].cpu()
        var seed = weights[b].cpu()
        var visited = List[Bool](length=24, fill=False)
        for j in range(seed.size):
            var k = _base_index(layout, j)
            var pair = _reference(Float64(host.load(k)), mode)
            var label = String(mode, " ", layout, " at ", k)
            _check(results, y.load(j), pair[0], label + " value")
            _check(
                results, dx.load(k), pair[1] * Float64(seed.load(j)), label + " gradient"
            )
            visited[k] = True
        for k in range(24):
            if not visited[k]:
                assert_equal(dx.load(k), Scalar[d](0))

    for b in range(2):
        data.copy_from(inputs[b])
        seeds.copy_from(weights[b])
        step()
        check(b, output.cpu(), grad.cpu())
        if layout == "rectangle":
            var view = data.slice(1, 1, 2, 3).permute([1, 0])
            var direct = eager(view, approximate=mode).cpu()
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
            seeds.copy_from(weights[b])
            graph.replay()
            ys.append(output.clone())
            grads.append(grad.clone())
        for i in range(3):
            check(i % 2, ys[i].cpu(), grads[i].cpu())


def _rounding(device: Device) raises:
    var data = Tensor[BF]([4, 6], fill=-7).to(device)
    var tape = Tape[BF]()
    var x = tape.leaf(data.view())
    var region = slice(tape, x, 1, 1, 2, 3)
    var v = permute(tape, region, [1, 0])
    var a = eager_leaky(tape[v]).cpu()
    var b = leaky_relu(tape, v)
    assert_equal(a.load(0), Scalar[BF](-0.06982421875))
    assert_equal(tape[b].cpu().load(0), a.load(0))
    var y = leaky_relu(tape, v, negative_slope=0.2)
    var seed = Tensor[BF]([3, 2], fill=9)
    seed.store(1, -9)
    tape.backward(y, seed.to(device))
    var dx = tape.grad(x).cpu()
    assert_equal(dx.load(7), Scalar[BF](1.796875))
    assert_equal(dx.load(13), Scalar[BF](-1.796875))
    assert_equal(dx.load(6), Scalar[BF](0))

    # A uniform 1/13 has to round just like a dense BF16 seed before
    # multiplying it by the Float32 slope. A sum's seed of 1 hides this.
    var negatives = Tensor[BF]([13], fill=-1).to(device)
    tape.reset()
    var leaf = tape.leaf(negatives.view())
    var uniform = leaky_relu(tape, leaf, negative_slope=0.2)
    tape.backward(mean(tape, uniform))
    var actual = tape.grad(leaf).cpu()
    tape.reset()
    leaf = tape.leaf(negatives.view())
    var dense = leaky_relu(tape, leaf, negative_slope=0.2)
    var weights = Tensor[BF]([13], fill=Scalar[BF](Float64(1) / 13))
    tape.backward(dense, weights.to(device))
    var expected = tape.grad(leaf).cpu()
    for i in range(13):
        assert_equal(expected.load(i), Scalar[BF](0.01544189453125))
        assert_equal(actual.load(i), expected.load(i))
    print("BF16 LeakyReLU -7, signed seeds +/-9 and mean over 13", device)


def _validation(device: Device) raises:
    var tape = Tape[F]()
    var data = Tensor[F].zeros([4, 6], device)
    var x = tape.leaf(data.view())
    var v = slice(tape, x, 1, 1, 2, 3)
    with assert_raises(contains="approximate"):
        _ = gelu(tape, v, approximate="fast")
    with assert_raises(contains="approximate"):
        _ = eager(tape[v], approximate="")
    for bad in [nan[DType.float64](), inf[DType.float64](), 1e60]:
        with assert_raises(contains="negative_slope"):
            _ = leaky_relu(tape, v, negative_slope=bad)
    assert_equal(len(tape.nodes), 1)
    var other = Tape[F]()
    _ = other.leaf(data.view())
    with assert_raises(contains="another tape"):
        _ = gelu(other, x)
    var y = gelu(tape, v)
    with assert_raises(contains="gradient shape"):
        tape.backward(y, Tensor[F].zeros([3, 2], device))
    if device.is_gpu():
        with assert_raises(contains="device mismatch"):
            tape.backward(y, Tensor[F]([2, 3]))
    # The non-contiguous path saved the packed zeros, not the modified base.
    data.fill(2)
    tape.backward(y, Tensor[F]([2, 3], fill=1).to(device))
    assert_equal(tape.grad(x).cpu().load(7), Float32(0.5))
    with assert_raises(contains="reset"):
        _ = gelu(tape, x)
    tape.reset()
    var fresh = tape.leaf(data.view())
    with assert_raises(contains="before reset"):
        _ = gelu(tape, x)
    var saved = gelu(tape, fresh)
    data.fill(0)
    with assert_raises(contains="modified after gelu"):
        tape.backward(saved, data.view())
    assert_true(not tape.has_grad(fresh) and not tape.has_grad(saved))

    var wide = Tape[DType.float64]()
    var w = wide.leaf(Tensor[DType.float64]([2, 3]).permute([1, 0]))
    with assert_raises(contains="float32 or bfloat16"):
        _ = gelu(wide, w)
    with assert_raises(contains="float32 or bfloat16"):
        _ = eager(wide[w])
    with assert_raises(contains="float32 or bfloat16"):
        _ = leaky_relu(wide, w)
    with assert_raises(contains="float32 or bfloat16"):
        _ = eager_leaky(wide[w])
    assert_equal(len(wide.nodes), 0)


def _limits[d: DType](device: Device, mode: String) raises:
    # The last +inf is at index 34, in the odd tail after full vectors.
    var data = Tensor[d]([35])
    var values = [
        Float32(-1e20), 1e20, -1000, 1000, -20, 20, -inf[F](), inf[F](), nan[F]()
    ]
    for j in range(35):
        data.store(j, Scalar[d](values[j % 9]))
    var tape = Tape[d]()
    var x = tape.leaf(data.to(device))
    var direct = eager(tape[x], approximate=mode).cpu()
    assert_equal(direct.load(34), inf[d]())
    var y = gelu(tape, x, approximate=mode)
    tape.retain(y)
    tape.backward(sum(tape, y))
    var result = tape[y].cpu()
    var grad = tape.grad(x).cpu()
    for j in range(35):
        if j % 9 >= 6:
            assert_true(isnan(grad.load(j)))
            # PyTorch 2.15 exact GELU gave NaN here on x86 but +inf on CUDA.
            if j % 9 == 7:
                assert_equal(result.load(j), inf[d]())
            else:
                assert_true(isnan(result.load(j)))
        elif j % 9 % 2 == 0:
            assert_equal(result.load(j), Scalar[d](0))
            assert_equal(grad.load(j), Scalar[d](0))
        else:
            assert_equal(result.load(j), data.load(j))
            assert_equal(grad.load(j), Scalar[d](1))

    tape.reset()
    var frozen = tape.input(Tensor[d].scalar(0).to(device))
    var constant = gelu(tape, frozen, approximate=mode)
    assert_equal(tape[constant].rank(), 0)
    assert_true(not tape.needs_grad(constant))
    var weight = Parameter[d](Tensor[d].scalar(0).to(device))
    var p = tape.param(ParamRef[d](weight))
    var a = gelu(tape, p, approximate=mode)
    var b = gelu(tape, p, approximate=mode)
    tape.backward(add(tape, a, b))
    assert_equal(weight.grad.cpu().item(), Scalar[d](1))

    tape.reset()
    var base = tape.leaf(Tensor[d].zeros([4, 6], device))
    var empty = slice(tape, base, 1, 1, 0, 3)
    var output = gelu(tape, empty, approximate=mode)
    assert_equal(tape.shape(output), [0, 3])
    tape.backward(output, Tensor[d].zeros([0, 3], device))
    var dx = tape.grad(base).cpu()
    for j in range(24):
        assert_equal(dx.load(j), Scalar[d](0))


def gelu_test() raises:
    var results = TensorTestResults()
    for i in range(2 if gpu_count() else 1):
        var device = Device.cpu() if i == 0 else Device.gpu()
        _rounding(device)
        _validation(device)
        for mode in [String("none"), String("tanh")]:
            _limits[F](device, mode)
            _limits[BF](device, mode)
            for layout in [
                String("rectangle"),
                "slice",
                "permute",
                "transpose",
                "offset",
                "dense",
            ]:
                _view[F](device, mode, layout, results)
                _view[BF](device, mode, layout, results)
            print("GELU", mode, "views and gradients", device)
    if not gpu_count():
        print("Skipped GELU replay and BF16 GPU cases (no GPU)")
    results.print_summary()
    assert_equal(results.failed, 0)


def main() raises:
    gelu_test()
