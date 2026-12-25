"""Loss criteria against the functions they call, eagerly and on replay."""

from std.math import nan
from std.testing import assert_equal, assert_raises, assert_true

from ember import Device, Tensor, gpu_count
from ember.autograd import Tape, Value, add
import ember.nn.functional as F
from ember.nn import (
    BCEWithLogitsLoss,
    CrossEntropyLoss,
    HuberLoss,
    KLDivLoss,
    L1Loss,
    MSELoss,
)
from ember.tensor import capture
from test.utils.test_results import TensorTestResults

comptime F32 = DType.float32
comptime BF16 = DType.bfloat16
comptime LossFn[d: DType] = def(
    mut Tape[d], Value, Value, Bool, Bool
) raises thin -> Value
"""A loss of input and target. The flags select the criterion instead of the
function, and other options than the defaults."""


def _data[d: DType](values: List[Float64]) raises -> Tensor[d]:
    var x = Tensor[d]([len(values)])
    for i in range(len(values)):
        x.store(i, Scalar[d](values[i]))
    return x^


def _mse[
    d: DType
](
    mut tape: Tape[d], x: Value, t: Value, criterion: Bool, options: Bool
) raises -> Value:
    if criterion:
        var loss = MSELoss(reduction="sum") if options else MSELoss()
        return loss(tape, x, t)
    return F.mse_loss(tape, x, t, reduction="sum" if options else "mean")


def _bce[
    d: DType
](
    mut tape: Tape[d], x: Value, t: Value, criterion: Bool, options: Bool
) raises -> Value:
    if criterion:
        var loss = BCEWithLogitsLoss(
            reduction="none"
        ) if options else BCEWithLogitsLoss()
        return loss(tape, x, t)
    return F.binary_cross_entropy_with_logits(
        tape, x, t, reduction="none" if options else "mean"
    )


def _l1[
    d: DType
](
    mut tape: Tape[d], x: Value, t: Value, criterion: Bool, options: Bool
) raises -> Value:
    if criterion:
        var loss = L1Loss(reduction="sum") if options else L1Loss()
        return loss(tape, x, t)
    return F.l1_loss(tape, x, t, reduction="sum" if options else "mean")


def _huber[
    d: DType
](
    mut tape: Tape[d], x: Value, t: Value, criterion: Bool, options: Bool
) raises -> Value:
    if criterion:
        var loss = HuberLoss(
            reduction="none", delta=0.5
        ) if options else HuberLoss()
        return loss(tape, x, t)
    if options:
        return F.huber_loss(tape, x, t, reduction="none", delta=0.5)
    return F.huber_loss(tape, x, t)


def _kl[
    d: DType
](
    mut tape: Tape[d], x: Value, t: Value, criterion: Bool, options: Bool
) raises -> Value:
    if criterion:
        var loss = KLDivLoss(
            reduction="batchmean", log_target=True
        ) if options else KLDivLoss()
        return loss(tape, x, t)
    if options:
        return F.kl_div(tape, x, t, reduction="batchmean", log_target=True)
    return F.kl_div(tape, x, t)


def _same[
    d: DType
](mut results: TensorTestResults, a: Tensor[d], b: Tensor[d]) raises:
    var x = a.cpu()
    var y = b.cpu()
    assert_equal(x.layout.shape, y.layout.shape)
    for i in range(x.size):
        results.assert_close(
            Float64(x.load(i)),
            Float64(y.load(i)),
            "criterion and function",
            rtol=0,
            atol=0,
        )


def _compare[
    d: DType, f: LossFn[d]
](
    mut results: TensorTestResults, device: Device, options: Bool, rows: Bool
) raises:
    # Residuals on both sides of either Huber delta. Targets are valid
    # probabilities.
    var data = _data[d]([-2, 0.5, 3, 1.5, 0, -0.75]).view([2, 3]).to(device)
    var target = _data[d]([0.25, 0.75, 0.5, 1, 0.125, 0.5]).view([2, 3])
    target = target.to(device)
    var shape = [2, 3] if rows else List[Int]()
    var losses = List[Tensor[d]]()
    var grads = List[Tensor[d]]()
    for _ in range(2):
        losses.append(Tensor[d].zeros(shape, device))
        grads.append(Tensor[d].zeros([2, 3], device))
        grads.append(Tensor[d].zeros([2, 3], device))
    var seed = Tensor[d].zeros(shape, device)
    seed.fill(-1.5)

    def step() raises {
        imm data, imm target, imm options, imm losses, imm grads, imm seed
    }:
        var tape = Tape[d]()
        var a = tape.leaf(data.view())
        var b = tape.leaf(data.view())
        var s = tape.leaf(target.view())
        var t = tape.leaf(target.view())
        var y = f(tape, a, s, True, options)
        var z = f(tape, b, t, False, options)
        # Backward frees both losses, so copy them first.
        var values = [y, z]
        for i in range(2):
            var out = losses[i].view()
            out.copy_from(tape[values[i]])
        tape.backward(add(tape, y, z), seed.view())
        var leaves = [a, s, b, t]
        for i in range(4):
            var out = grads[i].view()
            out.copy_from(tape.grad(leaves[i]))

    step()
    _same(results, losses[0], losses[1])
    _same(results, grads[0], grads[2])
    _same(results, grads[1], grads[3])
    if not device.is_gpu():
        return
    var before = losses[0].cpu()
    var graph = capture(device, step)
    data.copy_from(_data[d]([1, -0.25, 2, -3, 0.5, 4]).view([2, 3]))
    graph.replay()
    _same(results, losses[0], losses[1])
    _same(results, grads[0], grads[2])
    _same(results, grads[1], grads[3])
    assert_true(losses[0].cpu().load(0) != before.load(0))


def _weighted(device: Device) raises -> CrossEntropyLoss:
    var weight = _data[F32]([1, 2, 4]).to(device)
    var criterion = CrossEntropyLoss(
        weight=weight.view(),
        ignore_index=1,
        reduction="none",
        label_smoothing=0.25,
    )
    weight.fill(3)
    return criterion^


def _classes[
    d: DType
](
    mut results: TensorTestResults, device: Device, criterion: CrossEntropyLoss
) raises:
    # The weights were moved out of the caller's scope after a live change.
    var weight = Tensor[F32]([3], fill=3).to(device)
    var scores = _data[d]([1, 2, 5, 4, 7, 9, 0, -1, 0.5]).view([3, 3])
    scores = scores.to(device)
    var labels = _data[DType.int32]([2, 1, 0]).to(device)
    var seed = _data[d]([2, 5, -0.5]).to(device)
    var tape = Tape[d]()
    var a = tape.leaf(scores.view())
    var b = tape.leaf(scores.view())
    var c = tape.leaf(scores.view())
    var y = criterion(tape, a, labels)
    var z = criterion(tape, b, [2, 1, 0])
    var expected = F.cross_entropy(
        tape,
        c,
        labels,
        weight=weight.view(),
        ignore_index=1,
        reduction="none",
        label_smoothing=0.25,
    )
    _same(results, tape[y], tape[expected])
    _same(results, tape[z], tape[expected])
    assert_equal(tape[y].cpu().load(1), Scalar[d](0))
    var total = add(tape, add(tape, y, z), expected)
    tape.backward(total, seed^)
    _same(results, tape.grad(a), tape.grad(c))
    _same(results, tape.grad(b), tape.grad(c))
    assert_true(tape.grad(c).cpu().load(0) != 0)

    # Without options, the criterion uses the default mean.
    var plain = Tape[d]()
    var x = plain.leaf(scores.view())
    var mean = CrossEntropyLoss()(plain, x, labels)
    var function = F.cross_entropy(plain, x, labels)
    assert_equal(plain[mean].rank(), 0)
    _same(results, plain[mean], plain[function])


def _class_replay() raises:
    var device = Device.gpu()
    var weight = _data[F32]([1, 2, 4]).to(device)
    var criterion = CrossEntropyLoss(weight=weight.view(), reduction="sum")
    var scores = Tensor[F32].zeros([2, 3], device)
    var labels = _data[DType.int32]([0, 0]).to(device)
    var loss = Tensor[F32].zeros(List[Int](), device)

    def step() raises {imm scores, imm labels, imm criterion, imm loss}:
        var tape = Tape[F32]()
        var x = tape.leaf(scores.view())
        var y = criterion(tape, x, labels)
        tape.backward(y)
        var out = loss.view()
        out.copy_from(tape[y])

    var graph = capture(device, step)
    graph.replay()
    var log3 = Float32(1.0986123)
    assert_true(abs(loss.cpu().item() - 2 * log3) < 1e-5)
    # Replay reads the new labels and the weights shared with the criterion.
    labels.copy_from(_data[DType.int32]([1, 2]))
    weight.copy_from(_data[F32]([1, 3, 5]))
    graph.replay()
    assert_true(abs(loss.cpu().item() - 8 * log3) < 1e-5)


def _options() raises:
    with assert_raises(contains="CrossEntropyLoss: invalid loss reduction"):
        _ = CrossEntropyLoss(reduction="batchmean")
    with assert_raises(contains="CrossEntropyLoss: label_smoothing"):
        _ = CrossEntropyLoss(label_smoothing=1.5)
    with assert_raises(contains="CrossEntropyLoss: label_smoothing"):
        _ = CrossEntropyLoss(label_smoothing=nan[DType.float64]())
    with assert_raises(contains="CrossEntropyLoss: expected nonempty"):
        _ = CrossEntropyLoss(weight=Tensor[F32]([1, 3]))
    with assert_raises(contains="MSELoss: invalid loss reduction"):
        _ = MSELoss(reduction="batchmean")
    with assert_raises(contains="BCEWithLogitsLoss: invalid loss reduction"):
        _ = BCEWithLogitsLoss(reduction="avg")
    with assert_raises(contains="L1Loss: invalid loss reduction"):
        _ = L1Loss(reduction="avg")
    with assert_raises(contains="HuberLoss: invalid loss reduction"):
        _ = HuberLoss(reduction="avg")
    # 1e-50 and 1e39 are finite and positive only in Float64.
    for delta in [Float64(0), -1, 1e-50, 1e39, nan[DType.float64]()]:
        with assert_raises(contains="HuberLoss: delta must be"):
            _ = HuberLoss(delta=delta)
    with assert_raises(contains="KLDivLoss: invalid loss reduction"):
        _ = KLDivLoss(reduction="avg")


def _elementwise[
    d: DType
](mut results: TensorTestResults, device: Device) raises:
    for options in [False, True]:
        _compare[d, _mse[d]](results, device, options, False)
        _compare[d, _bce[d]](results, device, options, options)
        _compare[d, _l1[d]](results, device, options, False)
        _compare[d, _huber[d]](results, device, options, options)
        _compare[d, _kl[d]](results, device, options, False)


def losses_test() raises:
    var results = TensorTestResults()
    _options()
    for index in range(2 if gpu_count() else 1):
        var device = Device.cpu() if index == 0 else Device.gpu()
        _elementwise[F32](results, device)
        _elementwise[BF16](results, device)
        # One criterion serves both tape types.
        var criterion = _weighted(device)
        _classes[F32](results, device, criterion)
        _classes[BF16](results, device, criterion)
        print("Loss criteria match their functions", device)
    if gpu_count():
        _class_replay()
    else:
        print("Skipped criterion replay (no GPU)")
    results.print_summary()
    if results.failed:
        raise Error("loss criteria differ from their functions")


def main() raises:
    losses_test()
