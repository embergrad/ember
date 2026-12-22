"""Huber values and slopes at both transitions and invalid deltas."""

from std.math import inf, nan
from std.testing import assert_equal, assert_raises, assert_true

from ember import Device, Tensor, gpu_count
from ember.autograd import Tape, mul, sum
from ember.autograd.huber_loss import huber_loss
from test.utils.test_results import TensorTestResults

comptime F = DType.float32


def _transition[d: DType](device: Device, mut results: TensorTestResults) raises:
    var data = Tensor[d]([2, 3])
    var seed = Tensor[d]([2, 3])
    var residuals: List[Float32] = [-1.75, -1.5, -1.25, 1.25, 1.5, 1.75]
    var seeds: List[Float32] = [2, -3, -0.5, 7, 1.5, -1]
    var errors: List[Float32] = [1.5, 1.125, 0.78125, 0.78125, 1.125, 1.5]
    var gradients: List[Float64] = [-3, 4.5, 0.625, 8.75, 2.25, -1.5]
    for i in range(6):
        data.store(i, Scalar[d](residuals[i] + 1))
        seed.store(i, Scalar[d](seeds[i]))
    for direct in [True, False]:
        var tape = Tape[d]()
        var x = tape.leaf(data.to(device))
        var t = tape.leaf(Tensor[d]([2, 3], fill=1).to(device))
        var y = huber_loss(tape, x, t, reduction="none", delta=1.5)
        assert_equal(tape.shape(y), [2, 3])
        var loss = tape[y].cpu()
        if direct:
            tape.backward(y, seed.to(device))
        else:
            var g = tape.input(seed.to(device))
            var product = mul(tape, y, g)
            var dot = sum(tape, product)
            tape.backward(dot)
        var dx = tape.grad(x).cpu()
        var dt = tape.grad(t).cpu()
        for i in range(6):
            assert_equal(loss.load(i), Scalar[d](errors[i]))
            results.assert_close(Float64(dx.load(i)), gradients[i], "input")
            assert_equal(dt.load(i), -Scalar[d](gradients[i]))


def _validation(device: Device) raises:
    var tape = Tape[F]()
    var data = Tensor[F].scalar(2).to(device)
    var x = tape.input(data.view())
    var t = tape.leaf(Tensor[F].scalar(0).to(device))
    for delta in [
        nan[DType.float64](), inf[DType.float64](), -1, 0, 1e-60, 1e60
    ]:
        with assert_raises(contains="huber_loss: delta"):
            _ = huber_loss(tape, x, t, delta=delta)
    with assert_raises(contains="huber_loss: invalid loss reduction"):
        _ = huber_loss(tape, x, t, reduction="batchmean")
    assert_equal(len(tape.nodes), 0)
    var y = huber_loss(tape, x, t)
    assert_equal(tape[y].rank(), 0)
    assert_equal(tape[y].cpu().item(), Float32(1.5))
    tape.backward(y, Tensor[F].scalar(2).to(device))
    assert_equal(tape.grad(t).cpu().item(), Float32(-2))
    assert_true(not tape.has_grad(x))
    tape.reset()
    var frozen = tape.input(data.view())
    var target = tape.leaf(Tensor[F].scalar(1).to(device))
    with assert_raises(contains="before reset"):
        _ = huber_loss(tape, x, target)
    var loss = huber_loss(tape, frozen, target)
    data.fill(1)
    with assert_raises(contains="modified after huber_loss"):
        tape.backward(loss)
    assert_true(not tape.has_grad(target))


def huber_loss_test() raises:
    var results = TensorTestResults()
    for index in range(2 if gpu_count() else 1):
        var device = Device.cpu() if index == 0 else Device.gpu()
        _transition[F](device, results)
        _transition[DType.bfloat16](device, results)
        _validation(device)
        print("Huber transitions and delta validation", device)
    if not gpu_count():
        print("Skipped Huber GPU cases (no GPU)")
    results.print_summary()
    assert_equal(results.failed, 0)


def main() raises:
    huber_loss_test()
