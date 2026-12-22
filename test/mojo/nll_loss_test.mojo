"""Selection, sparse gradients and replay for negative log-likelihood."""

from std.math import inf, isnan, nan
from std.testing import assert_equal, assert_raises, assert_true

from ember import Device, Tensor, gpu_count
from ember.autograd import Tape, Value, add, gradcheck
from ember.autograd.nll_loss import nll_loss
from ember.nn.nll_loss import NLLLoss
from ember.tensor import capture
from test.utils.test_results import TensorTestResults

comptime F32 = DType.float32
comptime I64 = DType.int64


def _data[d: DType](values: List[Float64]) raises -> Tensor[d]:
    var x = Tensor[d]([len(values)])
    for i in range(len(values)):
        x.store(i, Scalar[d](values[i]))
    return x^


def _objective(mut tape: Tape[F32], x: Value) raises -> Value:
    return nll_loss(
        tape, x, [2, -100, 0], weight=_data[F32]([1, 2, 4]), ignore_index=-100
    )


def _criterion(device: Device) raises -> NLLLoss:
    var w = _data[F32]([1, 2, 4]).to(device)
    var loss = NLLLoss(weight=w.view(), ignore_index=1, reduction="sum")
    w.fill(3)
    return loss^


def _callable(device: Device) raises:
    # The original tensor has gone out of scope, but the change is live.
    var criterion = _criterion(device)
    var tape = Tape[F32]()
    var x = tape.leaf(_data[F32]([1, 2, 5, 4, 7, 9]).view([2, 3]).to(device))
    var a = criterion(tape, x, [2, 1])
    assert_equal(tape[a].cpu().item(), Float32(-15))
    var labels = _data[DType.int32]([2, 1]).to(device)
    var weights = _data[F32]([1, 2, 4]).to(device)
    var b = nll_loss(tape, x, labels, weight=weights.view(), reduction="sum")
    assert_equal(tape[b].cpu().item(), Float32(-34))
    labels.fill(0)
    weights.fill(0)
    var total = add(tape, a, b)
    tape.backward(total)
    var grad = tape.grad(x).cpu()
    var expected = _data[F32]([0, 0, -7, 0, -2, 0])
    for i in range(6):
        assert_equal(grad.load(i), expected.load(i))


def _validation(device: Device) raises:
    var tape = Tape[F32]()
    var x = tape.leaf(Tensor[F32].zeros([2, 3], device))
    var wide = _data[I64]([4294967296, 0]).to(device)
    with assert_raises(contains="out of range"):
        _ = nll_loss(tape, x, [-100, 0])
    with assert_raises(contains="invalid loss reduction"):
        _ = nll_loss(tape, x, wide, reduction="batchmean")
    with assert_raises(contains="one label per row"):
        _ = nll_loss(tape, x, [0])
    with assert_raises(contains="contiguous labels"):
        _ = nll_loss(tape, x, wide.view([1, 2]))
    with assert_raises(contains="class weights"):
        _ = nll_loss(tape, x, [0, 0], weight=Tensor[F32].zeros([2], device))
    with assert_raises(contains="invalid loss reduction"):
        _ = NLLLoss(reduction="avg")
    with assert_raises(contains="class weights"):
        _ = NLLLoss(weight=Tensor[F32]([1, 3]))
    var strided = tape.input(Tensor[F32].zeros([3, 2], device).permute([1, 0]))
    with assert_raises(contains="contiguous scores"):
        _ = nll_loss(tape, strided, [0, 1])
    if device.is_cpu():
        with assert_raises(contains="4294967296 out of range"):
            _ = nll_loss(tape, x, wide, ignore_index=-1)
    else:
        with assert_raises(contains="contiguous labels"):
            _ = nll_loss(tape, x, wide.cpu())
        with assert_raises(contains="class weights"):
            _ = nll_loss(tape, x, wide, weight=Tensor[F32]([3]))
    var criterion = NLLLoss(ignore_index=4294967296)
    var y = criterion(tape, x, wide)
    tape.backward(y)
    var grad = tape.grad(x).cpu()
    assert_equal(grad.load(0), Float32(0))
    assert_equal(grad.load(3), Float32(-1))
    with assert_raises(contains="reset"):
        _ = nll_loss(tape, x, [0, 1])
    tape.reset()
    with assert_raises():
        _ = criterion(tape, x, wide)


def _tails(device: Device) raises:
    # Last row in a second block; target beyond two warp widths.
    var tape = Tape[F32]()
    var scores = Tensor[F32]([9, 73], fill=nan[F32]())
    scores.store(8 * 73 + 72, -2)
    var x = tape.leaf(scores.to(device))
    var labels = Tensor[DType.int32]([9], fill=-1)
    labels.store(8, 72)
    var rows = nll_loss(
        tape, x, labels.to(device), ignore_index=-1, reduction="none"
    )
    tape.backward(rows, Tensor[F32]([9], fill=inf[F32]()).to(device))
    var grad = tape.grad(x).cpu()
    var losses = tape[rows].cpu()
    for i in range(9):
        assert_equal(losses.load(i), Float32(2 if i == 8 else 0))
    for i in range(grad.size - 1):
        assert_equal(grad.load(i), Float32(0))
    assert_equal(grad.load(grad.size - 1), -inf[F32]())


def _batch[d: DType](b: Int, reduction: String) raises -> Tuple[
    Tensor[I64], Tensor[F32], Tensor[d]
]:
    var labels = _data[I64]([2, -100, 0, -100])
    var weights = _data[F32]([1, 2, 4])
    var seed = _data[d]([2, -3, -0.5, 7])
    if b == 1:
        labels = _data[I64]([0, 1, 2, -100])
        weights = _data[F32]([0, 1.003, 2.25])
        seed = _data[d]([-1, 3, 1.5, 4])
    elif b == 2:
        labels.fill(-100)
    elif b == 3:
        weights.fill(0)
    elif b == 4:
        labels = _data[I64]([4294967296, -1, -100, 1])
    elif b == 5:
        labels.fill(4294967296)
    if reduction != "none":
        seed = Tensor[d].scalar(Scalar[d](3) if b == 1 else Scalar[d](-1.5))
    return labels^, weights^, seed^


def _check[d: DType](
    mut results: TensorTestResults,
    b: Int,
    reduction: String,
    x: Tensor[d],
    loss: Tensor[d],
    grad: Tensor[d],
) raises:
    var batch = _batch[d](b, reduction)
    var total = Float64(0)
    var divisor = Float64(0)
    for i in range(4):
        var y = Int(batch[0].load(i))
        if y >= 0 and y < 3:
            divisor += Float64(batch[1].load(y))
    if reduction != "mean":
        divisor = 1
    for i in range(4):
        var y = Int(batch[0].load(i))
        var w = Float64(0)
        var row = Float64(0)
        if y >= 0 and y < 3:
            w = Float64(batch[1].load(y))
            row = -w * Float64(x.load(3 * i + y))
        elif y != -100:
            row = inf[DType.float64]()
        total += row
        if reduction == "none":
            assert_equal(loss.load(i), Scalar[d](row))
        var seed = batch[2].load(i if reduction == "none" else 0)
        for j in range(3):
            var g = grad.load(3 * i + j)
            if j != y:
                assert_equal(g, Scalar[d](0))
            elif divisor == 0:
                assert_true(isnan(Float32(g)))
            else:
                assert_equal(g, Scalar[d](-w / divisor) * seed)
    if reduction != "none":
        if b >= 4:
            assert_equal(Float32(loss.item()), inf[F32]())
        elif divisor == 0:
            assert_true(isnan(Float32(loss.item())))
        elif total == 0:
            assert_equal(loss.item(), Scalar[d](0))
        else:
            results.assert_close(
                Float64(loss.item()), Float64(Scalar[d](total / divisor)), reduction
            )


def _matrix[d: DType](
    device: Device, reduction: String, mut results: TensorTestResults
) raises:
    var host = _data[d]([1, 9, 5, 2, -3, 4, -2, 0, 1, 7, -1, 3]).view([4, 3])
    var data = host.to(device)
    var labels = Tensor[I64].zeros([4], device)
    var weights = Tensor[F32].zeros([3], device)
    var criterion = NLLLoss(
        weight=weights.view(), ignore_index=-100, reduction=reduction
    )
    var shape = List[Int]()
    if reduction == "none":
        shape.append(4)
    var seeds = Tensor[d].zeros(shape, device)
    var loss = Tensor[d].zeros(shape, device)
    var grad = Tensor[d].zeros([4, 3], device)

    def step() raises {
        imm data, imm labels, imm criterion, imm seeds, imm loss, imm grad
    }:
        var tape = Tape[d]()
        var x = tape.leaf(data.view())
        var y = criterion(tape, x, labels)
        tape.backward(y, seeds.view())
        var l = loss.view()
        var g = grad.view()
        l.copy_from(tape[y])
        g.copy_from(tape.grad(x))

    for b in range(6 if device.is_gpu() else 4):
        var batch = _batch[d](b, reduction)
        labels.copy_from(batch[0])
        weights.copy_from(batch[1])
        seeds.copy_from(batch[2])
        step()
        _check(results, b, reduction, host, loss.cpu(), grad.cpu())
    if device.is_gpu():
        var graph = capture(device, step)
        var order = [0, 1, 2, 3, 4, 5, 0]
        var batches = List[Tuple[Tensor[I64], Tensor[F32], Tensor[d]]]()
        var losses = List[Tensor[d]]()
        var grads = List[Tensor[d]]()
        for b in order:
            var batch = _batch[d](b, reduction)
            batches.append(
                (batch[0].to(device), batch[1].to(device), batch[2].to(device))
            )
        # Retain device snapshots without a host wait between replays.
        for ref batch in batches:
            labels.copy_from(batch[0])
            weights.copy_from(batch[1])
            seeds.copy_from(batch[2])
            graph.replay()
            losses.append(loss.clone())
            grads.append(grad.clone())
        for i in range(len(order)):
            _check(results, order[i], reduction, host, losses[i].cpu(), grads[i].cpu())


def nll_loss_test() raises:
    var results = TensorTestResults()
    assert_true(gradcheck[_objective](Tensor[F32]([3, 3], fill=-1)))
    print("gpu_count", gpu_count())
    for index in range(2 if gpu_count() else 1):
        var device = Device.cpu() if index == 0 else Device.gpu()
        _callable(device)
        _validation(device)
        _tails(device)
        for reduction in [String("none"), "sum", "mean"]:
            _matrix[F32](device, reduction, results)
            _matrix[DType.bfloat16](device, reduction, results)
        print("NLL selection, gradients and reductions passed", device)
    if not gpu_count():
        print("Skipped NLL replay (no GPU)")
    results.print_summary()
    if results.failed:
        raise Error("NLL tests failed")


def main() raises:
    nll_loss_test()
