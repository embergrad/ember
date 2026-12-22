"""KL reductions, both target representations and their zero-mass limits."""

from std.math import exp, inf, isnan, log
from std.testing import assert_equal, assert_raises, assert_true

from ember import Device, Tensor, gpu_count
from ember.autograd import Tape, mul, sum
from ember.autograd.kl_div import kl_div
from test.utils.test_results import TensorTestResults

comptime F = DType.float32


def _seeds[
    d: DType
](device: Device, logs: Bool, mut results: TensorTestResults) raises:
    var seed = Tensor[d]([2, 3])
    var seeds: List[Float64] = [2, -3, -0.5, 7, 1.5, -1]
    for i in range(6):
        seed.store(i, Scalar[d](seeds[i]))
    # exp(-1) and 1/2 give different slopes even with the same log input.
    var mass = exp(Float64(-1)) if logs else Float64(0.5)
    var gap = Float64(1) if logs else 2 + log(mass)
    for reduction in [String("none"), "sum", "mean", "batchmean"]:
        var divisor = 6 if reduction == "mean" else (
            2 if reduction == "batchmean" else 1
        )
        for direct in [True, False]:
            var tape = Tape[d]()
            var x = tape.leaf(Tensor[d]([2, 3], fill=-2).to(device))
            var target = Scalar[d](-1) if logs else Scalar[d](0.5)
            var t = tape.leaf(Tensor[d]([2, 3], fill=target).to(device))
            var y = kl_div(tape, x, t, reduction=reduction, log_target=logs)
            var value = tape[y].cpu()
            var g = Tensor[d].scalar(-1.5)
            if reduction == "none":
                assert_equal(tape.shape(y), [2, 3])
                g = seed.view()
            else:
                assert_equal(value.rank(), 0)
            if direct:
                tape.backward(y, g.to(device))
            else:
                var upstream = tape.input(g.to(device))
                var product = mul(tape, y, upstream)
                var dot = sum(tape, product)
                tape.backward(dot)
            var dx = tape.grad(x).cpu()
            var dt = tape.grad(t).cpu()
            var expected = mass * gap * 6 / Float64(value.size * divisor)
            for i in range(value.size):
                results.assert_close(
                    Float64(value.load(i)),
                    Float64(Scalar[d](expected)),
                    reduction,
                )
            var slope = (1 + gap) * (mass if logs else Float64(1))
            for i in range(6):
                var scale = Float64(g.load(i if g.rank() else 0)) / Float64(divisor)
                results.assert_close(
                    Float64(dx.load(i)), Float64(Scalar[d](-mass * scale)), "input"
                )
                results.assert_close(
                    Float64(dt.load(i)), Float64(Scalar[d](slope * scale)), "target"
                )


def _zero[d: DType](device: Device, logs: Bool) raises:
    var tape = Tape[d]()
    var x = tape.leaf(Tensor[d].scalar(-2).to(device))
    var zero = Scalar[d](-inf[F]()) if logs else Scalar[d](0)
    var t = tape.leaf(Tensor[d].scalar(zero).to(device))
    var y = kl_div(tape, x, t, reduction="batchmean", log_target=logs)
    tape.backward(y, Tensor[d].scalar(2).to(device))
    assert_equal(tape[y].rank(), 0)
    if logs:
        assert_true(isnan(Float32(tape[y].cpu().item())))
    else:
        assert_equal(tape[y].cpu().item(), Scalar[d](0))
    assert_equal(tape.grad(x).cpu().item(), Scalar[d](0))
    assert_true(isnan(Float32(tape.grad(t).cpu().item())))


def _lifetime(device: Device) raises:
    var tape = Tape[F]()
    var data = Tensor[F].scalar(-2).to(device)
    var x = tape.input(data.view())
    var t = tape.leaf(Tensor[F].scalar(1).to(device))
    with assert_raises(contains="kl_div: invalid loss reduction"):
        _ = kl_div(tape, x, t, reduction="batch")
    var y = kl_div(tape, x, t, reduction="batchmean")
    assert_equal(tape[y].cpu().item(), Float32(2))
    tape.backward(y)
    assert_true(not tape.has_grad(x))
    assert_equal(tape.grad(t).cpu().item(), Float32(3))
    tape.reset()
    var frozen = tape.input(data.view())
    var target = tape.leaf(Tensor[F].scalar(-1).to(device))
    with assert_raises(contains="before reset"):
        _ = kl_div(tape, frozen, t)
    var loss = kl_div(tape, frozen, target, log_target=True)
    data.fill(0)
    with assert_raises(contains="modified after kl_div"):
        tape.backward(loss)
    assert_true(not tape.has_grad(target))


def kl_div_test() raises:
    var results = TensorTestResults()
    for index in range(2 if gpu_count() else 1):
        var device = Device.cpu() if index == 0 else Device.gpu()
        for logs in [False, True]:
            _seeds[F](device, logs, results)
            _seeds[DType.bfloat16](device, logs, results)
            _zero[F](device, logs)
            _zero[DType.bfloat16](device, logs)
        _lifetime(device)
        print("KL reductions and zero-mass cases", device)
    if not gpu_count():
        print("Skipped KL GPU cases (no GPU)")
    results.print_summary()
    assert_equal(results.failed, 0)


def main() raises:
    kl_div_test()
