"""Loss functions that return the loss and its gradient.
"""

from ember.kernels.cpu.activation import exponential, log
from std.sys import has_accelerator

import ember.kernels.gpu.train as gpu_train
from ember.ops.reduce import sum as sum_on_device
from ember.tensor import Tensor
from ember.tensor._gpu import gpu_context


def cross_entropy[
    dtype: DType
](logits: Tensor[dtype], labels: List[Int]) raises -> Tuple[
    Float64, Tensor[dtype]
]:
    """Mean softmax cross-entropy over a batch, and its gradient.

    Matches `torch.nn.functional.cross_entropy(logits, labels)`.

    Args:
        logits: Unnormalized scores, shape [batch, classes].
        labels: Class index per row, each in [0, classes).

    Parameters:
        dtype: The element type.

    Returns:
        The mean loss and d(loss)/d(logits), shape [batch, classes].

    Raises:
        An error if `logits` is not 2D, the label count does not match the
        rows, or a label is out of range.
    """
    if logits.rank() != 2:
        raise Error("cross_entropy: logits must be 2D [batch, classes]")
    if (
        logits.size == 0
        or logits.device().is_gpu()
        or not logits.is_contiguous()
    ):
        raise Error(
            "cross_entropy: expected non-empty contiguous CPU logits for host"
            " labels"
        )
    var rows = logits.layout.shape[0]
    var cols = logits.layout.shape[1]
    if len(labels) != rows:
        raise Error(
            String(t"cross_entropy: {len(labels)} labels for {rows} rows")
        )

    var grad = Tensor[dtype](rows, cols)
    var total = 0.0
    var inv_rows = 1.0 / Float64(rows)
    for i in range(rows):
        var label = labels[i]
        if label < 0 or label >= cols:
            raise Error(String(t"cross_entropy: label {label} out of range"))
        var x = logits.unsafe_ptr().unsafe_offset(i * cols)
        var g = grad.unsafe_ptr().unsafe_offset(i * cols)

        # Subtract the row max before exp for numerical stability.
        var row_max = Float64(x.unsafe_load(0))
        for j in range(1, cols):
            row_max = max(row_max, Float64(x.unsafe_load(j)))
        var tail = Float64(0)
        var target = Float64(0)
        for j in range(cols):
            var e = exponential[DType.float64, 1](
                Float64(x.unsafe_load(j)) - row_max
            )
            g.unsafe_store(j, Scalar[dtype](e))
            if j == label:
                target = e
            else:
                tail += e
        var denom = target + tail
        var offset = Float64(x.unsafe_load(label)) - row_max
        var loss = log[DType.float64, 1](denom) - offset
        if offset == 0 and tail < 1:
            # Recover the relative error in the rounded sum 1 + tail.
            loss = tail if denom == 1 else loss * (tail / (denom - 1))
        total += loss

        # grad = (softmax - one_hot) / batch
        for j in range(cols):
            var p = Float64(g.unsafe_load(j)) / denom
            if j == label:
                p = -tail / denom
            g.unsafe_store(j, Scalar[dtype](p * inv_rows))
    return total * inv_rows, grad^


def cross_entropy[
    dtype: DType
](logits: Tensor[dtype], labels: Tensor[DType.int32]) raises -> Tuple[
    Tensor[dtype], Tensor[dtype]
]:
    """Mean softmax cross-entropy over a batch on the GPU, and its gradient.

    The loss stays on the GPU: the result is a tensor of shape []. Each row
    is computed in Float32 by one warp; a label out of range gives an
    infinite loss.

    Args:
        logits: Unnormalized scores, shape [batch, classes], on a GPU.
        labels: Class index per row, shape [batch], on the same GPU.

    Parameters:
        dtype: The element type.

    Returns:
        The mean loss, shape [], and d(loss)/d(logits), shape
        [batch, classes].

    Raises:
        An error if `logits` is not 2D and contiguous, or the labels do not
        match the rows.
    """
    if logits.rank() != 2 or not logits.is_contiguous():
        raise Error("cross_entropy: logits must be 2D [batch, classes]")
    var rows = logits.layout.shape[0]
    var cols = logits.layout.shape[1]
    if (
        logits.size == 0
        or not logits.device().is_gpu()
        or labels.device() != logits.device()
        or labels.rank() != 1
        or not labels.is_contiguous()
    ):
        raise Error(
            "cross_entropy: expected non-empty GPU logits and a contiguous"
            " label vector on the same GPU"
        )
    if labels.size != rows:
        raise Error(
            String(t"cross_entropy: {labels.size} labels for {rows} rows")
        )
    var device = logits.device()
    var grad = Tensor[dtype].uninitialized([rows, cols], device)
    var row_loss = Tensor[dtype].uninitialized([rows], device)
    comptime if has_accelerator():
        gpu_train.cross_entropy(
            gpu_context(device),
            logits._gpu_ptr(),
            labels._gpu_ptr(),
            grad._gpu_ptr(),
            row_loss._gpu_ptr(),
            rows,
            cols,
        )
    return sum_on_device(row_loss), grad^
