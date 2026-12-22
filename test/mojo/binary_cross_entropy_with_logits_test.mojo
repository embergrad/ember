"""Binary cross-entropy from logits, including tails lost by sigmoid."""

from std.math import log
from std.testing import assert_equal, assert_raises, assert_true

from ember import Device, Tensor, gpu_count
from ember.autograd import Tape, mul, sum
from ember.autograd.binary_cross_entropy_with_logits import (
    binary_cross_entropy_with_logits as bce,
)
from test.utils.test_results import TensorTestResults

comptime F32 = DType.float32


def _matrix[d: DType](values: List[Float64]) raises -> Tensor[d]:
    var data = Tensor[d]([2, 3])
    for i in range(6):
        data.store(i, Scalar[d](values[i]))
    return data^


def _margins[d: DType](device: Device, mut results: TensorTestResults) raises:
    var target = _matrix[d]([1, 0, 0.25, 0, 1, 0.75]).to(device)
    var seed = _matrix[d]([2, -3, -0.5, -1, 7, 1.5])
    # The first column is correct, the second opposite, the third soft.
    # At 20 and 100 the loss and slope magnitude both round to exp(-margin).
    for m in [Float64(0), 20, 100, 1000]:
        var data = _matrix[d]([m, m, m, -m, -m, -m]).to(device)
        var tape = Tape[d]()
        var x = tape.leaf(data.view())
        var t = tape.leaf(target.view())
        var y = bce(tape, x, t, reduction="none")
        assert_equal(tape.shape(y), [2, 3])
        assert_equal(tape[y].device(), device)
        tape.backward(y, seed.to(device))
        var loss = tape[y].cpu()
        var dx = tape.grad(x).cpu()
        var dt = tape.grad(t).cpu()
        var tail = Float32(0)
        if m == 20:
            tail = 2.061153622438558e-9
        elif m == 100:
            tail = 3.720075976020836e-44
        var small = log(Float64(2)) if m == 0 else Float64(tail)
        var p = Float64(0.5) if m == 0 else Float64(tail)
        var losses = [small, m + small, 0.75 * m + small]
        var slopes = [-p, 1 - p, 0.75 - p]
        for i in range(6):
            var g = Float64(seed.load(i)) * (Float64(1) if i < 3 else -1)
            results.assert_close(
                Float64(loss.load(i)),
                Float64(Scalar[d](losses[i % 3])),
                "element loss",
                2e-6,
                0,
            )
            results.assert_close(
                Float64(dx.load(i)),
                Float64(Scalar[d](g * slopes[i % 3])),
                "logit gradient",
                2e-6,
                0,
            )
            assert_equal(dt.load(i), Scalar[d](-m * g))

        # A scalar dot product should inject exactly the same seed.
        tape.reset()
        x = tape.leaf(data.view())
        t = tape.leaf(target.view())
        y = bce(tape, x, t, reduction="none")
        var weights = tape.input(seed.to(device))
        var dot = sum(tape, mul(tape, y, weights))
        tape.backward(dot)
        var dot_dx = tape.grad(x).cpu()
        var dot_dt = tape.grad(t).cpu()
        for i in range(6):
            assert_equal(dot_dx.load(i), dx.load(i))
            assert_equal(dot_dt.load(i), dt.load(i))


def _validation(device: Device) raises:
    var tape = Tape[F32]()
    var x = tape.leaf(Tensor[F32].zeros([2, 3], device))
    var short = tape.input(Tensor[F32].zeros([2, 1], device))
    var empty = tape.input(Tensor[F32].zeros([0], device))
    var transposed = tape.input(
        Tensor[F32].zeros([3, 2], device).permute([1, 0])
    )
    with assert_raises(contains="binary_cross_entropy_with_logits: invalid"):
        _ = bce(tape, x, x, reduction="batchmean")
    with assert_raises(contains="shapes differ"):
        _ = bce(tape, x, short)
    with assert_raises(contains="nonempty"):
        _ = bce(tape, empty, empty)
    with assert_raises(contains="contiguous"):
        _ = bce(tape, x, transposed)
    if device.is_gpu():
        var host = tape.input(Tensor[F32]([2, 3]))
        with assert_raises(contains="devices differ"):
            _ = bce(tape, x, host)
    # The same leaf contributes both derivatives, including the target term.
    var both = tape.leaf(Tensor[F32].scalar(0.5).to(device))
    var y = bce(tape, both, both)
    assert_equal(tape[y].rank(), 0)
    tape.backward(y)
    assert_true(abs(tape.grad(both).cpu().item() + 0.37754067) < 1e-6)
    tape.reset()
    var scalar = tape.input(Tensor[F32].scalar(-2).to(device))
    with assert_raises(contains="before reset"):
        _ = bce(tape, scalar, x)
    var target = tape.leaf(Tensor[F32].scalar(0.25).to(device))
    var single = bce(tape, scalar, target, reduction="sum")
    tape.backward(single, Tensor[F32].scalar(-1.5).to(device))
    assert_equal(tape.grad(target).cpu().item(), Float32(-3))
    assert_true(not tape.has_grad(scalar))

    for mutate_input in [True, False]:
        tape.reset()
        var a = Tensor[F32].zeros([2, 3], device)
        var b = Tensor[F32].zeros([2, 3], device)
        var logits = tape.leaf(a.view())
        var labels = tape.leaf(b.view())
        var loss = bce(tape, logits, labels)
        if mutate_input:
            a.fill(1)
        else:
            b.fill(1)
        with assert_raises(contains="modified after binary_cross_entropy"):
            tape.backward(loss)
        assert_true(not tape.has_grad(logits) and not tape.has_grad(labels))


def binary_cross_entropy_with_logits_test() raises:
    var results = TensorTestResults()
    print("gpu_count", gpu_count())
    for i in range(2 if gpu_count() else 1):
        var device = Device.cpu() if i == 0 else Device.gpu()
        _margins[F32](device, results)
        _margins[DType.bfloat16](device, results)
        _validation(device)
        print("BCE logits: float32 and bfloat16 forward and backward", device)
    if not gpu_count():
        print("Skipped BCE logits GPU (no GPU)")
    results.print_summary()
    if results.failed:
        raise Error("binary cross-entropy with logits tests failed")


def main() raises:
    binary_cross_entropy_with_logits_test()
