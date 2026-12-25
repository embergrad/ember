"""Softmax cross-entropy on the tape."""

from ember.autograd._loss import _record_classification
from ember.autograd.tape import Tape, Value
from ember.nn.loss import (
    _check_classification,
    _check_class_tensor,
    _check_label,
    _check_loss_dtype,
    _cross_entropy_options,
    cross_entropy as cross_entropy_fused,
)
from ember.ops.scale import scale_by
from ember.tensor import Tensor
from ember.tensor._gpu import is_recording


def _check_smoothing(name: String, smoothing: Float64) raises:
    if not (smoothing >= 0 and smoothing <= 1):
        raise Error(name, ": label_smoothing must be in [0, 1]")


def _default_mean[
    d: DType
](
    tape: Tape[d],
    weight: Optional[Tensor[DType.float32]],
    ignore_index: Optional[Int],
    reduction: String,
    smoothing: Float64,
) raises -> Bool:
    if tape._backward_done:
        raise Error("cross_entropy: call reset() after backward")
    _check_smoothing("cross_entropy", smoothing)
    var fast = (
        not weight
        and not ignore_index
        and reduction == "mean"
        and smoothing == 0
    )
    if not fast:
        _check_loss_dtype[d]("cross_entropy")
    return fast


def cross_entropy[
    dtype: DType, //
](
    mut tape: Tape[dtype],
    logits: Value,
    labels: List[Int],
    *,
    weight: Optional[Tensor[DType.float32]] = None,
    ignore_index: Optional[Int] = None,
    reduction: String = "mean",
    label_smoothing: Float64 = 0.0,
) raises -> Value:
    """Softmax cross-entropy with host class indices, outside capture.

    Parameters:
        dtype: The tape element type.

    Args:
        tape: The recording tape.
        logits: Contiguous scores [batch, classes].
        labels: One class index per row.
        weight: Optional fixed Float32 class weights on the scores device.
        ignore_index: Omit matching labels. By default no label is ignored.
        reduction: `none` for rows, `sum`, or `mean` over target weights.
        label_smoothing: Fraction of uniform target mass, from 0 to 1.

    Returns:
        A scalar or a vector of batch length on the scores device.

    Raises:
        An error for invalid arguments or a host upload during capture.
    """
    var fast = _default_mean(
        tape, weight, ignore_index, reduction, label_smoothing
    )
    ref x = tape[logits]
    var name = String("cross_entropy")
    _check_classification(name, x, len(labels), weight, reduction)
    for y in labels:
        _check_label(name, y, x.layout.shape[1], ignore_index)
    if x.device().is_gpu() and is_recording():
        raise Error("cross_entropy: capture needs labels on the scores device")
    if fast:
        if x.device().is_cpu():
            return _host_mean(tape, logits, labels)
        var host = Tensor[DType.int32]([len(labels)])
        for i in range(len(labels)):
            host.unsafe_ptr().unsafe_store(i, Int32(labels[i]))
        return _device_mean(tape, logits, host.to(x.device()))
    var wide = Tensor[DType.int64]([len(labels)])
    for i in range(len(labels)):
        wide.unsafe_ptr().unsafe_store(i, Int64(labels[i]))
    var result = _cross_entropy_options(
        x,
        wide.to(x.device()),
        weight,
        ignore_index,
        reduction,
        Float32(label_smoothing),
    )
    return _record_classification(tape, name, logits, result[0], result[1])


def cross_entropy[
    dtype: DType, index: DType, //
](
    mut tape: Tape[dtype],
    logits: Value,
    labels: Tensor[index],
    *,
    weight: Optional[Tensor[DType.float32]] = None,
    ignore_index: Optional[Int] = None,
    reduction: String = "mean",
    label_smoothing: Float64 = 0.0,
) raises -> Value:
    """Softmax cross-entropy with class indices on the scores device.

    Smoothing weights every class, but the mean divides by the sum of
    target weights (the valid row count without weights). Ignored rows
    contribute zero even when all rows are ignored and the mean is NaN.
    Outside the default mean path, zero local derivatives stay zero even
    when the upstream gradient is infinite or NaN.
    GPU labels outside the class range give infinite loss without a host
    wait. Validate labels before upload. During capture the graph reads
    the labels and weights again on every replay.

    Parameters:
        dtype: The tape element type.
        index: Int32 or Int64.

    Args:
        tape: The recording tape.
        logits: Contiguous scores [batch, classes].
        labels: Contiguous vector of batch length.
        weight: Optional fixed Float32 class weights on the scores device.
        ignore_index: Omit matching labels. By default no label is ignored.
        reduction: `none` for rows, `sum`, or `mean` over target weights.
        label_smoothing: Fraction of uniform target mass, from 0 to 1.

    Returns:
        A scalar or a vector of batch length on the scores device.

    Raises:
        An error for invalid shapes, devices, options or host labels.
    """
    var fast = _default_mean(
        tape, weight, ignore_index, reduction, label_smoothing
    )
    ref x = tape[logits]
    var name = String("cross_entropy")
    _check_class_tensor(name, x, labels, weight, ignore_index, reduction)
    if fast:
        if x.device().is_cpu():
            var list = List[Int](capacity=labels.size)
            for i in range(labels.size):
                list.append(Int(labels.load(i)))
            return _host_mean(tape, logits, list)
        comptime if index == DType.int64:
            var checked = rebind[Tensor[DType.int64]](labels)._map[
                _label32[...]
            ]()
            return _device_mean(tape, logits, checked.cast[DType.int32]())
        else:
            return _device_mean(
                tape, logits, rebind[Tensor[DType.int32]](labels)
            )
    var result = _cross_entropy_options(
        x, labels, weight, ignore_index, reduction, Float32(label_smoothing)
    )
    return _record_classification(tape, name, logits, result[0], result[1])


def _label32[w: Int](x: SIMD[DType.int64, w]) -> SIMD[DType.int64, w]:
    comptime V = SIMD[DType.int64, w]
    return (x.ge(V(0)) & x.le(V(2147483647))).select(x, V(-1))


def _host_mean[
    d: DType
](mut tape: Tape[d], logits: Value, labels: List[Int]) raises -> Value:
    var result = cross_entropy_fused(tape[logits], labels)
    var grad = tape.input(result[1].view(), name="d_cross_entropy")
    return tape.record(
        "cross_entropy",
        [logits],
        Tensor[d].scalar(Scalar[d](result[0])),
        _cross_entropy_backward[d],
        keeps=[grad],
    )


def _device_mean[
    d: DType
](
    mut tape: Tape[d], logits: Value, labels: Tensor[DType.int32]
) raises -> Value:
    var result = cross_entropy_fused(tape[logits], labels)
    var grad = tape.input(result[1].view(), name="d_cross_entropy")
    return tape.record(
        "cross_entropy",
        [logits],
        result[0].view(),
        _cross_entropy_backward[d],
        keeps=[grad],
    )


def _cross_entropy_backward[dtype: DType](mut tape: Tape[dtype], i: Int) raises:
    var logits = tape.nodes[i].inputs[0]
    var y = tape.nodes[i].output
    var grad = tape.nodes[i].keeps[0]
    # Preserve the original scalar kernel and launch-free unit seed.
    var seed = tape.host_grad(y)
    if seed and seed.value() == 1:
        tape.accumulate(logits, tape[grad].view())
        return
    tape.accumulate(logits, scale_by(tape[grad], tape.grad(y)))
