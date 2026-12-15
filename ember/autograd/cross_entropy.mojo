"""Softmax cross-entropy on the tape."""

from ember.autograd.tape import Tape, Value
from ember.nn.loss import cross_entropy as cross_entropy_fused
from ember.ops.scale import scale_by
from ember.tensor import Tensor


def cross_entropy[
    dtype: DType, //
](mut tape: Tape[dtype], logits: Value, labels: List[Int]) raises -> Value:
    """Mean softmax cross-entropy over a batch.

    Matches `torch.nn.functional.cross_entropy(logits, labels)`. The forward
    pass also calculates the gradient (softmax - one_hot) / batch and keeps
    it on the tape, so the backward pass only scales it.

    Parameters:
        dtype: The element type.

    Args:
        tape: The tape.
        logits: Unnormalized scores, shape [batch, classes].
        labels: The class of each row, each in [0, classes).

    Returns:
        The loss, a tensor of shape [].

    Raises:
        An error if `logits` is not 2D, the number of labels differs from the
        rows, or a label is out of range.
    """
    _check_labels(tape[logits], labels)
    if tape[logits].device().is_gpu():
        var host = Tensor[DType.int32]([len(labels)])
        for i in range(len(labels)):
            host.unsafe_ptr().unsafe_store(i, Int32(labels[i]))
        return cross_entropy(tape, logits, host.to(tape[logits].device()))
    var result = cross_entropy_fused(tape[logits], labels)
    var grad = tape.input(result[1].view(), name="d_cross_entropy")
    return tape.record(
        "cross_entropy",
        [logits],
        Tensor[dtype].scalar(Scalar[dtype](result[0])),
        _cross_entropy_backward[dtype],
        int_attrs=[grad.id],
        keeps=[grad],
    )


def cross_entropy[
    dtype: DType, //
](
    mut tape: Tape[dtype], logits: Value, labels: Tensor[DType.int32]
) raises -> Value:
    """Mean softmax cross-entropy over a batch, with the labels in a tensor.

    The form for a captured step on the GPU: the labels are a tensor on the
    device of the logits, which the step's caller overwrites before each
    replay. On the GPU a label out of range gives an infinite loss instead
    of an error, because checking it would wait for the GPU.

    Parameters:
        dtype: The element type.

    Args:
        tape: The tape.
        logits: Unnormalized scores, shape [batch, classes].
        labels: The class of each row, shape [batch], each in [0, classes).

    Returns:
        The loss, a tensor of shape [] on the device of the logits.

    Raises:
        An error if `logits` is not 2D, the number of labels differs from the
        rows, or the tensors are on different devices. On the CPU, also if
        a label is out of range.
    """
    ref x = tape[logits]
    if x.rank() != 2:
        raise Error("cross_entropy: logits must be 2D [batch, classes]")
    if x.size == 0 or not x.is_contiguous() or not labels.is_contiguous():
        raise Error(
            "cross_entropy: expected non-empty contiguous logits and contiguous"
            " labels"
        )
    if labels.size != x.layout.shape[0] or labels.rank() != 1:
        raise Error("cross_entropy: labels ", labels.layout, " for ", x.layout)
    if labels.device() != x.device():
        raise Error(
            "cross_entropy: logits on ",
            x.device(),
            " and labels on ",
            labels.device(),
        )
    if x.device().is_cpu():
        var list = List[Int](capacity=labels.size)
        for i in range(labels.size):
            list.append(Int(labels.load(i)))
        return cross_entropy(tape, logits, list)
    var result = cross_entropy_fused(x, labels)
    # Both outputs are fresh allocations. Keep them alive on the tape
    # without scheduling a device copy of each result.
    var grad = tape.input(result[1].view(), name="d_cross_entropy")
    return tape.record(
        "cross_entropy",
        [logits],
        result[0].view(),
        _cross_entropy_backward[dtype],
        int_attrs=[grad.id],
        keeps=[grad],
    )


def _check_labels[
    dtype: DType
](logits: Tensor[dtype], labels: List[Int]) raises:
    if logits.rank() != 2:
        raise Error("cross_entropy: logits must be 2D [batch, classes]")
    if logits.size == 0 or not logits.is_contiguous():
        raise Error("cross_entropy: expected non-empty contiguous logits")
    var rows = logits.layout.shape[0]
    var cols = logits.layout.shape[1]
    if len(labels) != rows:
        raise Error(
            String(t"cross_entropy: {len(labels)} labels for {rows} rows")
        )
    for label in labels:
        if label < 0 or label >= cols:
            raise Error(String(t"cross_entropy: label {label} out of range"))


def _cross_entropy_backward[dtype: DType](mut tape: Tape[dtype], i: Int) raises:
    var logits = tape.nodes[i].inputs[0]
    var y = tape.nodes[i].output
    var grad = tape._handle(tape.nodes[i].int_attrs[0])
    # backward(loss) seeds the loss with one. Reuse the saved gradient
    # in that case, without reading a device scalar or launching scale_by.
    var seed = tape.host_grad(y)
    if seed and seed.value() == 1:
        tape.accumulate(logits, tape[grad].view())
        return
    tape.accumulate(logits, scale_by(tape[grad], tape.grad(y)))


def _label32[w: Int](x: SIMD[DType.int64, w]) -> SIMD[DType.int64, w]:
    comptime V = SIMD[DType.int64, w]
    return (x.ge(V(0)) & x.le(V(2147483647))).select(x, V(-1))


def cross_entropy[
    dtype: DType, //
](
    mut tape: Tape[dtype], logits: Value, labels: Tensor[DType.int64]
) raises -> Value:
    """Compute cross-entropy with int64 labels, preserving invalid indices.

    Parameters:
        dtype: The element type.

    Args:
        tape: The recording tape.
        logits: Class scores.
        labels: One int64 label per row.

    Returns:
        Mean loss on the logits device.

    Raises:
        An error for an invalid shape, device or host label.
    """
    if not labels.is_contiguous():
        raise Error("cross_entropy: expected contiguous labels")
    var checked = labels._map[_label32[...]]()
    return cross_entropy(tape, logits, checked.cast[DType.int32]())
