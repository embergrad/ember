"""Axis reductions with shared CPU and GPU row arithmetic."""

from std.math import ceildiv, sqrt
from std.sys import has_accelerator
from max.gpu import global_idx
from ember.kernels.gpu.elementwise import GpuPointer
from ember.tensor import Tensor
from ember.tensor._gpu import gpu_context
from ember.tensor._shape import _Reduction

comptime _SUM = 0
comptime _MEAN = 1
comptime _MAX = 2
comptime _MIN = 3
comptime _VAR = 4
comptime _STD = 5
comptime _ARGMAX = 6


def _validate(plan: _Reduction, op: Int, correction: Int) raises:
    if plan.width == 0 and op != _SUM:
        raise Error("reduction requires a non-empty axis")
    if op == _VAR or op == _STD:
        if correction < 0 or correction >= plan.width:
            raise Error(
                "correction must be nonnegative and smaller than the reduction"
                " size"
            )
    if op == _ARGMAX and plan.width > Int(Int32.MAX):
        raise Error("argmax index exceeds int32")


@always_inline
def _stats[
    dtype: DType
](src: GpuPointer[dtype], start: Int, width: Int, op: Int) -> Tuple[
    Float64, Float64, Int
]:
    # Sum, or Welford mean and M2, or extremum with its tie count and first index.
    var value = Float64(0)
    var aux = Float64(0)
    var index = 0
    if op == _SUM or op == _MEAN:
        for j in range(width):
            value += Float64(src.unsafe_load(start + j))
    elif op == _VAR or op == _STD:
        for j in range(width):
            var x = Float64(src.unsafe_load(start + j))
            var delta = x - value
            value += delta / Float64(j + 1)
            aux += delta * (x - value)
    else:
        value = Float64(src.unsafe_load(start))
        aux = 1
        for j in range(1, width):
            var x = Float64(src.unsafe_load(start + j))
            var better = x < value if op == _MIN else x > value
            if better or (x != x and value == value):
                value = x
                index = j
                aux = 1
            elif x == value or (x != x and value != value):
                aux += 1
    return (value, aux, index)


@always_inline
def _forward_row[
    dtype: DType, out_type: DType
](
    src: GpuPointer[dtype],
    dst: GpuPointer[out_type],
    i: Int,
    width: Int,
    op: Int,
    correction: Int,
):
    var stats = _stats(src, i * width, width, op)
    var value = stats[0]
    if op == _MEAN:
        value /= Float64(width)
    elif op == _VAR or op == _STD:
        value = stats[1] / Float64(width - correction)
        if op == _STD:
            value = sqrt(value)
    elif op == _ARGMAX:
        value = Float64(stats[2])
    dst.unsafe_store(i, Scalar[out_type](value))


def _forward_kernel[
    dtype: DType, out_type: DType
](
    src: GpuPointer[dtype],
    dst: GpuPointer[out_type],
    rows: Int64,
    width: Int64,
    op: Int64,
    correction: Int64,
):
    var i = Int(global_idx.x)
    if i < Int(rows):
        _forward_row(src, dst, i, Int(width), Int(op), Int(correction))


def _forward[
    dtype: DType, //, out_type: DType
](
    x: Tensor[dtype], plan: _Reduction, op: Int, correction: Int
) raises -> Tensor[out_type]:
    _validate(plan, op, correction)
    if x.size == 0:
        return Tensor[out_type].zeros(plan.result, x.device())
    var data = x.permute(plan.order).contiguous()
    var out = Tensor[out_type].uninitialized(plan.result, x.device())
    if x.device().is_cpu():
        var src = data._gpu_ptr()
        var dst = out._gpu_ptr()
        for i in range(plan.rows):
            _forward_row(src, dst, i, plan.width, op, correction)
    else:
        comptime if has_accelerator():
            gpu_context(x.device()).enqueue_function[
                _forward_kernel[dtype, out_type]
            ](
                data._gpu_ptr(),
                out._gpu_ptr(),
                Int64(plan.rows),
                Int64(plan.width),
                Int64(op),
                Int64(correction),
                grid_dim=ceildiv(plan.rows, 128),
                block_dim=128,
            )
        else:
            raise Error("reduction: no GPU support")
    return out^


@always_inline
def _backward_row[
    dtype: DType
](
    src: GpuPointer[dtype],
    dy: GpuPointer[dtype],
    dx: GpuPointer[dtype],
    i: Int,
    width: Int,
    op: Int,
    correction: Int,
):
    var start = i * width
    var stats = _stats(src, start, width, op)
    var scale = Float64(dy.unsafe_load(i))
    var divisor = Float64(width - correction)
    if op == _VAR:
        scale *= 2 / divisor
    elif op == _STD:
        if stats[1] == 0:
            scale = 0
        else:
            scale /= divisor * sqrt(stats[1] / divisor)
    else:
        scale /= stats[1]
    for j in range(width):
        var x = Float64(src.unsafe_load(start + j))
        var grad = Float64(0)
        if op == _VAR or op == _STD:
            grad = scale * (x - stats[0])
        elif x == stats[0] or (x != x and stats[0] != stats[0]):
            grad = scale
        dx.unsafe_store(start + j, Scalar[dtype](grad))


def _backward_kernel[
    dtype: DType
](
    src: GpuPointer[dtype],
    dy: GpuPointer[dtype],
    dx: GpuPointer[dtype],
    rows: Int64,
    width: Int64,
    op: Int64,
    correction: Int64,
):
    var i = Int(global_idx.x)
    if i < Int(rows):
        _backward_row(src, dy, dx, i, Int(width), Int(op), Int(correction))


def _backward[
    dtype: DType
](
    x: Tensor[dtype],
    dy: Tensor[dtype],
    plan: _Reduction,
    op: Int,
    correction: Int,
) raises -> Tensor[dtype]:
    var data = x.permute(plan.order).contiguous()
    var dx = Tensor[dtype].uninitialized(data.shape(), x.device())
    if plan.rows > 0:
        if x.device().is_cpu():
            var src = data._gpu_ptr()
            var grad = dy._gpu_ptr()
            var dst = dx._gpu_ptr()
            for i in range(plan.rows):
                _backward_row(src, grad, dst, i, plan.width, op, correction)
        else:
            comptime if has_accelerator():
                gpu_context(x.device()).enqueue_function[
                    _backward_kernel[dtype]
                ](
                    data._gpu_ptr(),
                    dy._gpu_ptr(),
                    dx._gpu_ptr(),
                    Int64(plan.rows),
                    Int64(plan.width),
                    Int64(op),
                    Int64(correction),
                    grid_dim=ceildiv(plan.rows, 128),
                    block_dim=128,
                )
            else:
                raise Error("reduction: no GPU support")
    return dx.permute(plan.inverse())
