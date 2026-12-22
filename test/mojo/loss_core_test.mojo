"""Classification and floating loss contracts on stock and SDK maps."""

from std.math import exp, inf, isnan, log, nan
from std.testing import assert_equal, assert_raises, assert_true

from ember import Device, Tensor, gpu_count
from ember.autograd import Tape
from ember.autograd._loss import _elementwise_loss
import ember.nn.functional as F
from ember.tensor import capture
from test.utils.test_results import TensorTestResults

comptime F32 = DType.float32
comptime I64 = DType.int64
comptime BF = DType.bfloat16


def _data[d: DType](values: List[Float64]) raises -> Tensor[d]:
    var x = Tensor[d]([len(values)])
    for i in range(len(values)):
        x.store(i, Scalar[d](values[i]))
    return x^


def _f[
    w: Int
](x: SIMD[F32, w], t: SIMD[F32, w], k: SIMD[F32, w]) -> SIMD[F32, w]:
    return x + k * t


def _dx[
    w: Int
](x: SIMD[F32, w], t: SIMD[F32, w], k: SIMD[F32, w]) -> SIMD[F32, w]:
    return SIMD[F32, w](1)


def _dt[
    w: Int
](x: SIMD[F32, w], t: SIMD[F32, w], k: SIMD[F32, w]) -> SIMD[F32, w]:
    return k


def _maps[
    d: DType
](device: Device, k: Float64, mut results: TensorTestResults) raises:
    # At +/-256 a BF16 store before summation would lose the offset.
    var data = _data[d]([256, -256, 1, 256, -256, 1]).view([2, 3]).to(device)
    var target = Tensor[d]([2, 3], fill=1).to(device)
    for reduction in [String("mean"), "sum", "none", "batchmean"]:
        var tape = Tape[d]()
        var x = tape.leaf(data.view())
        var t = tape.leaf(target.view())
        var y = _elementwise_loss[_f, _dx, _dt](
            tape, "probe", x, t, reduction, k, allow_batchmean=True
        )
        var divisor = 6 if reduction == "mean" else (
            2 if reduction == "batchmean" else 1
        )
        var seeds = _data[d]([2, -3, -0.5, 7, 0, -1]).view([2, 3])
        if reduction == "none":
            assert_equal(tape.shape(y), [2, 3])
            tape.backward(y, seeds.to(device))
        else:
            assert_equal(tape[y].rank(), 0)
            tape.backward(y, Tensor[d].scalar(-1.5).to(device))
            var exact = (2 + k * 6) / Float64(divisor)
            results.assert_close(
                Float64(tape[y].cpu().item()),
                Float64(Scalar[d](exact)),
                "wide reduction",
            )
        var gx = tape.grad(x).cpu()
        var gt = tape.grad(t).cpu()
        for i in range(6):
            var g = Float64(
                seeds.load(i)
            ) if reduction == "none" else -1.5 / Float64(divisor)
            assert_equal(gx.load(i), Scalar[d](g))
            assert_equal(gt.load(i), Scalar[d](g * k))
    print("loss map: scalar, two gradients, wide reduction", d, device)


def _map_lifetimes(device: Device) raises:
    var tape = Tape[F32]()
    var data = Tensor[F32].zeros([2, 3], device)
    var x = tape.input(data.view())
    var t = tape.leaf(data.view())
    var y = _elementwise_loss[_f, _dx, _dt](tape, "probe", x, t, "sum", 2)
    data.fill(1)
    with assert_raises():
        tape.backward(y)
    assert_true(not tape.has_grad(t))
    tape.reset()
    var scalar = tape.leaf(Tensor[F32].scalar(1).to(device))
    var both = _elementwise_loss[_f, _dx, _dt](
        tape, "probe", scalar, scalar, "batchmean", 2, allow_batchmean=True
    )
    tape.backward(both)
    assert_equal(tape.grad(scalar).cpu().item(), Float32(3))


def _worked(device: Device, mut results: TensorTestResults) raises:
    var weights = _data[F32]([1, 2, 4]).to(device)
    var labels = _data[I64]([2, -100, 0, -100]).to(device)
    var tape = Tape[F32]()
    var x = tape.leaf(Tensor[F32].zeros([4, 3], device))
    var mean = F.cross_entropy(
        tape,
        x,
        [2, -100, 0, -100],
        weight=weights.view(),
        ignore_index=-100,
        label_smoothing=0.2,
    )
    results.assert_close(
        Float64(tape[mean].cpu().item()),
        74 * log(Float64(3)) / 75,
        "mean divisor 5",
    )
    var rows = F.cross_entropy(
        tape,
        x,
        labels,
        weight=weights.view(),
        ignore_index=-100,
        reduction="none",
        label_smoothing=0.2,
    )
    labels.fill(1)
    weights.fill(0)
    tape.backward(rows, _data[F32]([2, -3, -0.5, 7]).to(device))
    var expected = _data[F32]([208, 196, -404, 0, 0, 0, 20, -13, -7, 0, 0, 0])
    var grad = tape.grad(x).cpu()
    var loss = tape[rows].cpu()
    for i in range(12):
        if i // 3 % 2:
            assert_equal(grad.load(i), Float32(0))
            assert_equal(loss.load(i // 3), Float32(0))
        else:
            results.assert_close(
                Float64(grad.load(i)),
                Float64(expected.load(i)) / 90,
                "row seed and snapshot",
            )


def _check[
    d: DType
](
    mut results: TensorTestResults,
    x: Tensor[d],
    y: Tensor[I64],
    w: Tensor[F32],
    seed: Tensor[d],
    s: Float64,
    reduction: String,
    loss: Tensor[d],
    grad: Tensor[d],
) raises:
    # Independent Float64 reference for the small asymmetric fixture.
    # Evaluate the target distribution explicitly, without a max shift.
    var total = Float64(0)
    var divisor = Float64(0)
    var invalid = False
    var tol = Float64(0.009) if d == BF else Float64(2e-6)
    assert_equal(grad.layout.shape, x.layout.shape)
    if reduction == "none":
        assert_equal(loss.layout.shape, y.layout.shape)
    else:
        assert_equal(loss.rank(), 0)
    for r in range(4):
        var label = Int(y.load(r))
        if label >= 0 and label < 3:
            divisor += Float64(w.load(label))
    if reduction != "mean":
        divisor = 1
    for r in range(4):
        var label = Int(y.load(r))
        if label < 0 or label >= 3:
            var bad = label != -100
            invalid = invalid or bad
            if reduction == "none":
                assert_equal(
                    Float32(loss.load(r)), inf[F32]() if bad else Float32(0)
                )
            for j in range(3):
                assert_equal(grad.load(r * 3 + j), Scalar[d](0))
            continue
        var z = Float64(0)
        for j in range(3):
            z += exp(Float64(x.load(r * 3 + j)))
        var g = Float64(seed.load(r if reduction == "none" else 0))
        var row = Float64(0)
        for j in range(3):
            var p = exp(Float64(x.load(r * 3 + j))) / z
            var slope = Float64(0)
            for k in range(3):
                var a = Float64(w.load(k)) * (
                    s / 3 + (1 - s if k == label else Float64(0))
                )
                slope += a * (p - Float64(Int(k == j)))
                if k == j:
                    row -= a * log(p)
            var expected = Float64(Scalar[d](slope * g / divisor))
            results.assert_close(
                Float64(grad.load(r * 3 + j)),
                expected,
                "seeded gradient",
                tol,
                2e-6,
            )
        total += row
        if reduction == "none":
            results.assert_close(
                Float64(loss.load(r)), Float64(Scalar[d](row)), "row", tol
            )
    if reduction != "none":
        if invalid:
            assert_equal(Float32(loss.item()), inf[F32]())
        elif divisor == 0:
            assert_true(isnan(Float32(loss.item())))
        elif total == 0:
            assert_equal(loss.item(), Scalar[d](0))
        else:
            results.assert_close(
                Float64(loss.item()),
                Float64(Scalar[d](total / divisor)),
                reduction,
                tol,
            )


def _batch[
    d: DType
](b: Int, reduction: String) raises -> Tuple[
    Tensor[I64], Tensor[F32], Tensor[d]
]:
    var labels = _data[I64]([2, -100, 0, -100])
    var weights = _data[F32]([1, 2, 4])
    var seed = _data[d]([2, -3, -0.5, 7])
    if b == 1:
        labels = _data[I64]([1, 2, -100, 0])
        weights = _data[F32]([0, 5, 3])
        seed = _data[d]([1, 4, 2, -2])
    if b == 2:
        labels.fill(-100)
    if b == 3:
        labels = _data[I64]([4294967296, -1, -100, 1])
    if b == 4:
        labels.fill(4294967296)
    if reduction != "none":
        seed = Tensor[d].scalar(Scalar[d](2) if b == 1 else Scalar[d](-1.5))
    return labels^, weights^, seed^


def _matrix[
    d: DType
](
    device: Device,
    reduction: String,
    s: Float64,
    mut results: TensorTestResults,
) raises:
    var host = _data[d]([0.31, -1, 2, -2, 3, 1, 1, 0.7, -1.2, 4, 1, -1]).view(
        [4, 3]
    )
    var data = host.to(device)
    var labels = Tensor[I64].zeros([4], device)
    var weights = Tensor[F32].zeros([3], device)
    var shape = List[Int]()
    if reduction == "none":
        shape.append(4)
    var seeds = Tensor[d].zeros(shape, device)
    var loss = Tensor[d].zeros(shape, device)
    var grad = Tensor[d].zeros([4, 3], device)

    def step() raises {
        imm data,
        imm weights,
        imm labels,
        imm reduction,
        imm s,
        imm seeds,
        imm loss,
        imm grad,
    }:
        var tape = Tape[d]()
        var x = tape.leaf(data.view())
        var y = F.cross_entropy(
            tape,
            x,
            labels,
            weight=weights.view(),
            ignore_index=-100,
            reduction=reduction,
            label_smoothing=s,
        )
        tape.backward(y, seeds.view())
        var l = loss.view()
        var g = grad.view()
        l.copy_from(tape[y])
        g.copy_from(tape.grad(x))

    for b in range(5 if device.is_gpu() else 3):
        var batch = _batch[d](b, reduction)
        labels.copy_from(batch[0])
        weights.copy_from(batch[1])
        seeds.copy_from(batch[2])
        step()
        _check(
            results,
            host,
            batch[0],
            batch[1],
            batch[2],
            s,
            reduction,
            loss.cpu(),
            grad.cpu(),
        )
    if device.is_gpu():
        var graph = capture(device, step)
        # The tape has gone away. Queue device-to-device snapshots so that
        # no readback serializes the replays or hides scratch reuse bugs.
        var losses = List[Tensor[d]]()
        var gradients = List[Tensor[d]]()
        var order = [0, 1, 2, 3, 4, 0]
        var batches = List[Tuple[Tensor[I64], Tensor[F32], Tensor[d]]]()
        for b in order:
            var batch = _batch[d](b, reduction)
            batches.append(
                (batch[0].to(device), batch[1].to(device), batch[2].to(device))
            )
        for ref batch in batches:
            labels.copy_from(batch[0])
            weights.copy_from(batch[1])
            seeds.copy_from(batch[2])
            graph.replay()
            losses.append(loss.clone())
            gradients.append(grad.clone())
        for i in range(len(order)):
            var batch = _batch[d](order[i], reduction)
            _check(
                results,
                host,
                batch[0],
                batch[1],
                batch[2],
                s,
                reduction,
                losses[i].cpu(),
                gradients[i].cpu(),
            )


def _zero_weight(device: Device) raises:
    for s in [Float64(0), 0.2, 1]:
        for b in range(3):
            var tape = Tape[F32]()
            var x = tape.leaf(
                _data[F32]([1, -1, -0.3, 0.7]).view([2, 2]).to(device)
            )
            var w = _data[F32]([1, -1]) if b == 2 else _data[F32]([0, 1])
            var labels = Tensor[DType.int32]([2])
            labels.store(1, Int32(1 if b == 2 else (-100 if b == 1 else 0)))
            var y = F.cross_entropy(
                tape,
                x,
                labels.to(device),
                weight=w.to(device),
                ignore_index=-100,
                label_smoothing=s,
            )
            tape.backward(y, Tensor[F32].scalar(-1.5).to(device))
            var value = tape[y].cpu().item()
            var g = tape.grad(x).cpu()
            if b == 2 and s < 1:
                assert_equal(value, -inf[F32]())
            else:
                assert_true(isnan(value))
            for j in range(4):
                if b == 1 and j >= 2:
                    assert_equal(g.load(j), Float32(0))
                elif b == 2 and s == 0 and (j == 1 or j == 2):
                    assert_equal(
                        g.load(j), -inf[F32]() if j == 1 else inf[F32]()
                    )
                else:
                    assert_true(isnan(g.load(j)))


def _validation(device: Device, mut results: TensorTestResults) raises:
    var tape = Tape[F32]()
    var x = tape.leaf(Tensor[F32].zeros([2, 3], device))
    for s in [nan[DType.float64](), inf[DType.float64](), -0.1, 1.000000001]:
        with assert_raises():
            _ = F.cross_entropy(tape, x, [0, 1], label_smoothing=s)
    with assert_raises(contains="cross_entropy: label -100 out of range"):
        _ = F.cross_entropy(tape, x, [0, -100])
    with assert_raises(contains="cross_entropy: invalid loss reduction"):
        _ = F.cross_entropy(tape, x, [0, 1], reduction="batchmean")
    with assert_raises(contains="probe: invalid loss reduction"):
        _ = _elementwise_loss[_f, _dx, _dt](tape, "probe", x, x, "batchmean")
    with assert_raises(
        contains="cross_entropy: expected contiguous class weights"
    ):
        _ = F.cross_entropy(
            tape, x, [0, 1], weight=Tensor[F32].zeros([1, 3], device)
        )
    var strided = tape.input(Tensor[F32].zeros([3, 2], device).permute([1, 0]))
    assert_true(not tape[strided].is_contiguous())
    with assert_raises(contains="cross_entropy: expected non-empty contiguous"):
        _ = F.cross_entropy(tape, strided, [0, 1], reduction="none")
    var wide = _data[I64]([4294967296, 0]).to(device)
    var short = tape.input(Tensor[F32].zeros([2], device))
    with assert_raises(contains="probe: elementwise shapes differ"):
        _ = _elementwise_loss[_f, _dx, _dt](tape, "probe", x, short, "mean")
    if device.is_cpu():
        with assert_raises(
            contains="cross_entropy: label 4294967296 out of range"
        ):
            _ = F.cross_entropy(tape, x, wide, ignore_index=-1)
    else:
        with assert_raises():
            _ = F.cross_entropy(tape, x, wide, weight=Tensor[F32]([3]))
        var legacy = Tape[F32]()
        var z = legacy.leaf(tape[x].view())
        var bad = F.cross_entropy(legacy, z, wide)
        legacy.backward(bad)
        assert_equal(legacy[bad].cpu().item(), inf[F32]())
        var dx = legacy.grad(z).cpu()
        for j in range(3):
            results.assert_close(
                Float64(dx.load(j)), 1 / Float64(6), "legacy invalid row"
            )
    var a = F.cross_entropy(tape, x, wide, ignore_index=4294967296)
    var b = F.cross_entropy(tape, x, [4294967296, 0], ignore_index=4294967296)
    var c = F.cross_entropy(tape, x, [0, 1], ignore_index=0)
    for y in [a, b, c]:
        results.assert_close(
            Float64(tape[y].cpu().item()),
            log(Float64(3)),
            "ignore before narrowing",
        )
    tape.backward(a)
    var grad = tape.grad(x).cpu()
    assert_equal(grad.load(0), Float32(0))
    results.assert_close(
        Float64(grad.load(3)), -2 / Float64(3), "wide ignore gradient"
    )
    tape.reset()
    with assert_raises():
        _ = F.cross_entropy(tape, x, [0, 1])
    var scores = Tensor[F32]([1, 73], fill=980)
    scores.store(64, 1000)
    var z = tape.leaf(scores.to(device))
    var tail = F.cross_entropy(tape, z, [64], reduction="sum")
    tape.backward(tail)
    var expected = 72 * exp(Float64(-20))
    results.assert_close(
        Float64(tape[tail].cpu().item()), expected, "tiny loss", 2e-6, 0
    )
    results.assert_close(
        Float64(tape.grad(z).cpu().load(64)),
        -expected,
        "tiny gradient",
        2e-6,
        0,
    )


def loss_core_test() raises:
    var results = TensorTestResults()
    print("gpu_count", gpu_count())
    for index in range(2 if gpu_count() else 1):
        var device = Device.cpu() if index == 0 else Device.gpu()
        _maps[F32](device, 0.25, results)
        _maps[BF](device, 0.25, results)
        _map_lifetimes(device)
        _worked(device, results)
        _validation(device, results)
        _zero_weight(device)
        for reduction in [String("none"), "sum", "mean"]:
            for s in [Float64(0), 0.2, 1]:
                _matrix[F32](device, reduction, s, results)
                _matrix[BF](device, reduction, s, results)
        print("CE edge matrix passed", device)
    if not gpu_count():
        print("Skipped loss replay (no GPU)")
    results.print_summary()
    if results.failed:
        raise Error("loss core tests failed")


def main() raises:
    loss_core_test()
