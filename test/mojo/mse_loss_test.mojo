"""Reductions of the squared error, with gradients for both operands."""

from std.testing import assert_equal, assert_raises, assert_true

from ember import Device, Tensor, gpu_count
from ember.autograd import Tape, mse
from ember.tensor import capture
from test.utils.test_results import TensorTestResults

comptime F32 = DType.float32
comptime BF16 = DType.bfloat16


def _data[d: DType](values: List[Float64]) raises -> Tensor[d]:
    var x = Tensor[d]([2, 3])
    for i in range(6):
        x.store(i, Scalar[d](values[i]))
    return x^


def _batch(b: Int) -> Tuple[List[Float64], List[Float64], List[Float64]]:
    # Predictions, targets and one upstream gradient per element. Every
    # product is exact in BFloat16.
    if b == 0:
        return (
            [-2.0, 1.0, 3.0, 1.5, 0.0, -0.25],
            [1.0, 1.0, 1.0, -1.0, 0.5, 2.0],
            [2.0, -3.0, -0.5, 7.0, 1.5, -1.0],
        )
    return (
        [4.0, -1.0, 0.5, 2.0, 2.0, 1.0],
        [0.0, 2.0, 1.0, 2.0, -3.0, 1.5],
        [-1.0, 0.5, 4.0, 3.0, 0.25, -2.0],
    )


def _check[
    d: DType
](
    mut results: TensorTestResults,
    b: Int,
    reduction: String,
    loss: Tensor[d],
    dx: Tensor[d],
    dt: Tensor[d],
) raises:
    var batch = _batch(b)
    var total = Float64(0)
    for i in range(6):
        var r = batch[0][i] - batch[1][i]
        total += r * r
        var g = 2 * r * (batch[2][i] if reduction == "none" else -1.5)
        if reduction == "none":
            assert_equal(loss.load(i), Scalar[d](r * r))
        if reduction == "mean":
            var tol = 0.01 if d == BF16 else 1e-6
            results.assert_close(Float64(dx.load(i)), g / 6, "input", tol)
        else:
            assert_equal(dx.load(i), Scalar[d](g))
        assert_equal(dt.load(i), -dx.load(i))
    if reduction == "none":
        assert_equal(loss.layout.shape, [2, 3])
        return
    assert_equal(loss.rank(), 0)
    if reduction == "sum":
        assert_equal(loss.item(), Scalar[d](total))
    else:
        var tol = 0.01 if d == BF16 else 1e-6
        results.assert_close(Float64(loss.item()), total / 6, "mean", tol)


def _matrix[
    d: DType
](device: Device, reduction: String, mut results: TensorTestResults) raises:
    var scalar = reduction != "none"
    var shape = List[Int]() if scalar else [2, 3]
    var data = Tensor[d].zeros([2, 3], device)
    var target = Tensor[d].zeros([2, 3], device)
    var seed = Tensor[d].zeros(shape, device)
    var loss = Tensor[d].zeros(shape, device)
    var dx = Tensor[d].zeros([2, 3], device)
    var dt = Tensor[d].zeros([2, 3], device)

    def load(b: Int) raises {mut data, mut target, mut seed, imm scalar}:
        var batch = _batch(b)
        data.copy_from(_data[d](batch[0]))
        target.copy_from(_data[d](batch[1]))
        if scalar:
            seed.fill(-1.5)
        else:
            seed.copy_from(_data[d](batch[2]))

    def step() raises {
        imm data,
        imm target,
        imm reduction,
        imm seed,
        imm loss,
        imm dx,
        imm dt,
    }:
        var tape = Tape[d]()
        var x = tape.leaf(data.view())
        var t = tape.leaf(target.view())
        var y = mse(tape, x, t, reduction=reduction)
        tape.backward(y, seed.view())
        var l = loss.view()
        var gx = dx.view()
        var gt = dt.view()
        l.copy_from(tape[y])
        gx.copy_from(tape.grad(x))
        gt.copy_from(tape.grad(t))

    for b in range(2):
        load(b)
        step()
        _check(results, b, reduction, loss.cpu(), dx.cpu(), dt.cpu())
    if device.is_gpu():
        var graph = capture(device, step)
        for b in [0, 1, 0]:
            load(b)
            graph.replay()
            _check(results, b, reduction, loss.cpu(), dx.cpu(), dt.cpu())


def _contract(device: Device) raises:
    var batch = _batch(0)
    var tape = Tape[F32]()
    var x = tape.leaf(_data[F32](batch[0]).to(device))
    var t = tape.input(_data[F32](batch[1]).to(device))
    var short = tape.input(Tensor[F32].zeros([3], device))
    var count = len(tape.nodes)
    for reduction in [String("batchmean"), "avg", ""]:
        with assert_raises(contains="mse: invalid loss reduction"):
            _ = mse(tape, x, t, reduction=reduction)
    for reduction in [String("mean"), "sum", "none"]:
        with assert_raises(contains="mse: "):
            _ = mse(tape, x, short, reduction=reduction)
    assert_equal(len(tape.nodes), count)
    var implicit = mse(tape, x, t)
    var explicit = mse(tape, x, t, reduction="mean")
    assert_equal(tape[implicit].cpu().item(), tape[explicit].cpu().item())
    var total = mse(tape, x, t, reduction="sum")
    tape.backward(total)
    assert_equal(tape.grad(x).cpu().load(0), Float32(-6))
    assert_true(not tape.has_grad(t))

    var wide = Tape[DType.float64]()
    var a = wide.leaf(Tensor[DType.float64]([2], fill=3).to(device))
    var b = wide.input(Tensor[DType.float64]([2], fill=1).to(device))
    count = len(wide.nodes)
    for reduction in [String("sum"), "none"]:
        with assert_raises(contains="mse: expected a float32 or bfloat16"):
            _ = mse(wide, a, b, reduction=reduction)
    assert_equal(len(wide.nodes), count)
    assert_equal(wide[mse(wide, a, b)].cpu().item(), Float64(4))


def mse_loss_test() raises:
    var results = TensorTestResults()
    for index in range(2 if gpu_count() else 1):
        var device = Device.cpu() if index == 0 else Device.gpu()
        for reduction in [String("mean"), "sum", "none"]:
            _matrix[F32](device, reduction, results)
            _matrix[BF16](device, reduction, results)
        _contract(device)
        print("MSE reductions and gradients passed", device)
    if not gpu_count():
        print("Skipped MSE replay (no GPU)")
    results.print_summary()
    if results.failed:
        raise Error("MSE tests failed")


def main() raises:
    mse_loss_test()
