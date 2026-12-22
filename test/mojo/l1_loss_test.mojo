"""Absolute error, equality and signed upstream gradients."""

from std.testing import assert_equal, assert_raises, assert_true

from ember import Device, Tensor, gpu_count
from ember.autograd import Tape, mul, sum
from ember.autograd.l1_loss import l1_loss
from test.utils.test_results import TensorTestResults

comptime F = DType.float32


def _seeded[d: DType](device: Device, mut results: TensorTestResults) raises:
    var data = Tensor[d]([2, 3])
    var seed = Tensor[d]([2, 3])
    var values: List[Float32] = [-2, 1, 3, 1.5, 0, 1]
    var seeds: List[Float32] = [2, -3, -0.5, 7, 1.5, -1]
    var errors: List[Float32] = [3, 0, 2, 0.5, 1, 0]
    var gradients: List[Float64] = [-2, 0, -0.5, 7, -1.5, 0]
    for i in range(6):
        data.store(i, Scalar[d](values[i]))
        seed.store(i, Scalar[d](seeds[i]))
    for direct in [True, False]:
        var tape = Tape[d]()
        var x = tape.leaf(data.to(device))
        var t = tape.leaf(Tensor[d]([2, 3], fill=1).to(device))
        var y = l1_loss(tape, x, t, reduction="none")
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


def _lifetime(device: Device) raises:
    var tape = Tape[F]()
    var data = Tensor[F].scalar(-2).to(device)
    var x = tape.input(data.view())
    var t = tape.leaf(Tensor[F].scalar(1).to(device))
    with assert_raises(contains="l1_loss: invalid loss reduction"):
        _ = l1_loss(tape, x, t, reduction="batchmean")
    var y = l1_loss(tape, x, t)
    data.fill(3)
    with assert_raises(contains="modified after l1_loss"):
        tape.backward(y)
    assert_true(not tape.has_grad(t))
    tape.reset()
    var frozen = tape.input(data.view())
    var target = tape.leaf(Tensor[F].scalar(1).to(device))
    with assert_raises(contains="before reset"):
        _ = l1_loss(tape, frozen, t)
    var loss = l1_loss(tape, frozen, target)
    tape.backward(loss, Tensor[F].scalar(-2).to(device))
    assert_equal(tape[loss].rank(), 0)
    assert_equal(tape.grad(target).cpu().item(), Float32(2))
    assert_true(not tape.has_grad(frozen))


def l1_loss_test() raises:
    var results = TensorTestResults()
    for index in range(2 if gpu_count() else 1):
        var device = Device.cpu() if index == 0 else Device.gpu()
        _seeded[F](device, results)
        _seeded[DType.bfloat16](device, results)
        _lifetime(device)
        print("L1 signed seeds and equality", device)
    if not gpu_count():
        print("Skipped L1 GPU cases (no GPU)")
    results.print_summary()
    assert_equal(results.failed, 0)


def main() raises:
    l1_loss_test()
