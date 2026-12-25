"""Loss functions that return the loss and its gradient.
"""

from ember.kernels.cpu.activation import exponential, log
from std.math import ceildiv
from std.sys import has_accelerator

import ember.kernels.gpu.train as gpu_train
from ember.ops.reduce import sum_rows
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


def _loss_cast[
    src: DType, //, dst: DType
](x: Tensor[src]) raises -> Tensor[dst]:
    comptime if src == dst:
        return rebind[Tensor[dst]](x).view()
    else:
        return x.cast[dst]()


def _check_loss_dtype[d: DType](name: String) raises:
    comptime if d != DType.float32 and d != DType.bfloat16:
        raise Error(name, ": expected a float32 or bfloat16 loss tape")


def _check_reduction(
    name: String, reduction: String, batchmean: Bool = False
) raises:
    if reduction == "none" or reduction == "sum" or reduction == "mean":
        return
    if not batchmean or reduction != "batchmean":
        raise Error(name, ": invalid loss reduction: ", reduction)


def _class_weights(
    name: String, weight: Optional[Tensor[DType.float32]]
) raises -> Optional[Tensor[DType.float32]]:
    # Check the weights of a criterion and share them with it.
    if not weight:
        return None
    if (
        weight[].rank() != 1
        or not weight[].is_contiguous()
        or not weight[].size
    ):
        raise Error(name, ": expected nonempty contiguous class weights")
    return weight[].view()


def _check_classification[
    d: DType
](
    name: String,
    x: Tensor[d],
    count: Int,
    weight: Optional[Tensor[DType.float32]],
    reduction: String,
) raises:
    _check_reduction(name, reduction)
    if x.rank() != 2 or not x.is_contiguous() or not x.size:
        raise Error(
            name, ": expected non-empty contiguous scores [batch, classes]"
        )
    if count != x.layout.shape[0]:
        raise Error(name, ": expected one label per row")
    if weight and (
        weight[].rank() != 1
        or not weight[].is_contiguous()
        or weight[].size != x.layout.shape[1]
        or weight[].device() != x.device()
    ):
        raise Error(
            name,
            ": expected contiguous class weights [classes] on the scores device",
        )


def _check_label(
    name: String, y: Int, classes: Int, ignore_index: Optional[Int]
) raises:
    if ignore_index and y == ignore_index[]:
        return
    if y < 0 or y >= classes:
        raise Error(name, ": label ", y, " out of range")


def _check_class_tensor[
    d: DType, index: DType
](
    name: String,
    x: Tensor[d],
    labels: Tensor[index],
    weight: Optional[Tensor[DType.float32]],
    ignore_index: Optional[Int],
    reduction: String,
) raises:
    comptime assert index == DType.int32 or index == DType.int64
    _check_classification(name, x, labels.size, weight, reduction)
    if (
        labels.rank() != 1
        or not labels.is_contiguous()
        or labels.device() != x.device()
    ):
        raise Error(
            name, ": expected contiguous labels [batch] on the scores device"
        )
    if x.device().is_cpu():
        for i in range(labels.size):
            _check_label(
                name, Int(labels.load(i)), x.layout.shape[1], ignore_index
            )


def _class_rows[
    d: DType
](x: Tensor[d], reduction: String) raises -> Tensor[DType.float32]:
    var shape: List[Int] = [x.layout.shape[0]]
    if reduction != "none":
        shape.append(gpu_train._CLASS_STATS)
    return Tensor[DType.float32].uninitialized(shape, x.device())


def _reduce_classification[
    index: DType, //, d: DType, nll: Bool
](
    rows: Tensor[DType.float32],
    local: Tensor[DType.float32],
    labels: Tensor[index],
    ignore_index: Optional[Int],
    reduction: String,
    smoothing: Float32 = 0,
) raises -> Tuple[Tensor[d], Tensor[d]]:
    if reduction == "none":
        return _loss_cast[d](rows), _loss_cast[d](local)
    var total = sum_rows(rows)
    var device = rows.device()
    var loss = Tensor[d].uninitialized(List[Int](), device)
    var grad = Tensor[d].uninitialized(local.layout.shape, device)
    var cols = local.layout.shape[1]
    var ignore = Int64(ignore_index[] if ignore_index else 0)
    var mean = reduction == "mean"
    if device.is_cpu():
        for i in range(local.size):
            gpu_train._finish_class[nll](
                total.unsafe_ptr(),
                labels.unsafe_ptr(),
                local.unsafe_ptr(),
                loss.unsafe_ptr(),
                grad.unsafe_ptr(),
                i,
                cols,
                ignore,
                Bool(ignore_index),
                mean,
                smoothing,
            )
    else:
        comptime if has_accelerator():
            gpu_context(device).enqueue_function[
                gpu_train._finish_class_kernel[d, index, nll]
            ](
                total._gpu_ptr(),
                labels._gpu_ptr(),
                local._gpu_ptr(),
                loss._gpu_ptr(),
                grad._gpu_ptr(),
                Int64(local.size),
                Int64(cols),
                ignore,
                Int32(Int(Bool(ignore_index))),
                Int32(Int(mean)),
                smoothing,
                grid_dim=ceildiv(local.size, 256),
                block_dim=256,
            )
    return loss^, grad^


def _cross_entropy_options[
    d: DType, index: DType
](
    x: Tensor[d],
    labels: Tensor[index],
    weight: Optional[Tensor[DType.float32]],
    ignore_index: Optional[Int],
    reduction: String,
    smoothing: Float32,
) raises -> Tuple[Tensor[d], Tensor[d]]:
    # Called after validation. Labels stay in their original width until
    # the row kernel compares them to the full signed ignore index.
    var device = x.device()
    var rows = _class_rows(x, reduction)
    var local = Tensor[DType.float32].uninitialized(x.layout.shape, device)
    var cols = x.layout.shape[1]
    var ignore = Int64(ignore_index[] if ignore_index else 0)
    var reduced = reduction != "none"
    # The unweighted kernel never reads this argument.
    var weights = weight[].view() if weight else local.view()
    if device.is_cpu():
        for r in range(labels.size):
            var y = Int(labels.load(r))
            gpu_train._ce_row[1](
                x.unsafe_ptr(),
                weights.unsafe_ptr(),
                local.unsafe_ptr(),
                rows.unsafe_ptr(),
                r,
                cols,
                0,
                y,
                Bool(ignore_index) and y == Int(ignore),
                Bool(weight),
                reduced,
                smoothing,
            )
    else:
        comptime if has_accelerator():
            comptime per_block = gpu_train._ROWS_PER_BLOCK
            gpu_context(device).enqueue_function[
                gpu_train._ce_rows_kernel[d, index]
            ](
                x._gpu_ptr(),
                labels._gpu_ptr(),
                weights._gpu_ptr(),
                local._gpu_ptr(),
                rows._gpu_ptr(),
                Int64(labels.size),
                Int64(cols),
                ignore,
                Int32(Int(Bool(ignore_index))),
                Int32(Int(Bool(weight))),
                Int32(Int(reduced)),
                smoothing,
                grid_dim=ceildiv(labels.size, per_block),
                block_dim=32 * per_block,
            )
    return _reduce_classification[d, False](
        rows, local, labels, ignore_index, reduction, smoothing
    )
