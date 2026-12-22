"""Negative log-likelihood on the tape."""

from std.math import ceildiv
from std.sys import has_accelerator

from ember.autograd._loss import _record_classification
from ember.autograd.tape import Tape, Value
from ember.kernels.gpu._nll_loss import _nll_row, _nll_rows_kernel
from ember.kernels.gpu.train import _ROWS_PER_BLOCK
from ember.nn.loss import (
    _check_class_tensor,
    _check_classification,
    _check_label,
    _check_loss_dtype,
    _class_rows,
    _reduce_classification,
)
from ember.tensor import Tensor
from ember.tensor._gpu import gpu_context, is_recording


def _check_tape[d: DType](tape: Tape[d]) raises:
    _check_loss_dtype[d]("nll_loss")
    if tape._backward_done:
        raise Error("nll_loss: call reset() after backward")


def nll_loss[
    dtype: DType, //
](
    mut tape: Tape[dtype],
    input: Value,
    target: List[Int],
    *,
    weight: Optional[Tensor[DType.float32]] = None,
    ignore_index: Optional[Int] = None,
    reduction: String = "mean",
) raises -> Value:
    """Negative log-likelihood with host class indices, outside capture.

    Parameters:
        dtype: Float32 or BFloat16.

    Args:
        tape: The recording tape.
        input: Contiguous log-probabilities [batch, classes].
        target: One class index per row.
        weight: Fixed Float32 class weights on the input device.
        ignore_index: Omit this index. By default all labels count.
        reduction: `none` for rows, `sum`, or `mean` over target weights.

    Returns:
        A scalar or a vector of batch length on the input device.

    Raises:
        An error for invalid arguments or a host upload during capture.
    """
    _check_tape(tape)
    ref x = tape[input]
    _check_classification("nll_loss", x, len(target), weight, reduction)
    for y in target:
        _check_label("nll_loss", y, x.layout.shape[1], ignore_index)
    if x.device().is_gpu() and is_recording():
        raise Error("nll_loss: capture needs labels on the input device")
    var labels = Tensor[DType.int64]([len(target)])
    for i in range(len(target)):
        labels.unsafe_ptr().unsafe_store(i, Int64(target[i]))
    var result = _nll(x, labels.to(x.device()), weight, ignore_index, reduction)
    return _record_classification(tape, "nll_loss", input, result[0], result[1])


def nll_loss[
    dtype: DType, index: DType, //
](
    mut tape: Tape[dtype],
    input: Value,
    target: Tensor[index],
    *,
    weight: Optional[Tensor[DType.float32]] = None,
    ignore_index: Optional[Int] = None,
    reduction: String = "mean",
) raises -> Value:
    """Select the negative log-probability of each target without a softmax.

    Only the selected class gets a derivative. Ignored rows contribute
    zero even when all rows are ignored and the mean is NaN. Invalid GPU
    labels give infinite loss and zero gradient for that row without a
    host wait. Validate labels before upload. Replay reads the current
    labels and weights. Backward uses the derivative saved by forward,
    rounded to the tape dtype. Zero derivatives stay zero for any seed.

    Parameters:
        dtype: Float32 or BFloat16.
        index: Int32 or Int64.

    Args:
        tape: The recording tape.
        input: Contiguous log-probabilities [batch, classes].
        target: Contiguous class indices [batch] on the input device.
        weight: Fixed Float32 class weights on the input device.
        ignore_index: Omit this index. By default all labels count.
        reduction: `none` for rows, `sum`, or `mean` divided by the sum
            of valid target weights (the valid row count without weights).

    Returns:
        A scalar or a vector of batch length on the input device.

    Raises:
        An error for invalid shapes, devices, options or host labels.
    """
    _check_tape(tape)
    ref x = tape[input]
    _check_class_tensor("nll_loss", x, target, weight, ignore_index, reduction)
    var result = _nll(x, target, weight, ignore_index, reduction)
    return _record_classification(tape, "nll_loss", input, result[0], result[1])


def _nll[
    d: DType, index: DType
](
    x: Tensor[d],
    labels: Tensor[index],
    weight: Optional[Tensor[DType.float32]],
    ignore_index: Optional[Int],
    reduction: String,
) raises -> Tuple[Tensor[d], Tensor[d]]:
    var device = x.device()
    var rows = _class_rows(x, reduction)
    var local = Tensor[DType.float32].uninitialized(x.layout.shape, device)
    var cols = x.layout.shape[1]
    var ignore = Int64(ignore_index[] if ignore_index else 0)
    var reduced = reduction != "none"
    # The unweighted kernel never reads the weights pointer.
    var weights = weight[].view() if weight else local.view()
    if device.is_cpu():
        for r in range(labels.size):
            var y = Int(labels.load(r))
            _nll_row[1](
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
            )
    else:
        comptime if has_accelerator():
            gpu_context(device).enqueue_function[_nll_rows_kernel[d, index]](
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
                grid_dim=ceildiv(labels.size, _ROWS_PER_BLOCK),
                block_dim=32 * _ROWS_PER_BLOCK,
            )
    return _reduce_classification[d, True](
        rows, local, labels, ignore_index, reduction
    )
