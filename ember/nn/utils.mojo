"""Gradient clipping for parameter lists."""

from std.collections import Set
from std.math import ceildiv, isinf, sqrt
from std.sys import has_accelerator

import ember._spark as spark
import ember.kernels.gpu.clip as gpu
from ember.nn.param import ParamRef
from ember.tensor import Tensor
from ember.tensor._gpu import gpu_context

comptime _Accum[
    dtype: DType
] = DType.float64 if dtype == DType.float64 else DType.float32


def _validate[
    dtype: DType
](params: List[ParamRef[dtype]], limit: Float64) raises:
    comptime assert dtype.is_floating_point()
    if not (limit >= 0) or isinf(limit):
        raise Error("gradient clipping requires a finite non-negative limit")
    if not params:
        raise Error("gradient clipping requires at least one parameter")
    var seen = Set[Int]()
    for ref p in params:
        if p.device() != params[0].device():
            raise Error("gradient clipping requires a single device")
        var addr = Int(p._value._data) if p.size() else Int(p._flag[].ptr)
        if addr in seen:
            raise Error("gradient clipping received a duplicate parameter")
        seen.add(addr)


def _active[dtype: DType](p: ParamRef[dtype]) -> Bool:
    return p.requires_grad() and p.has_grad() and p.size() > 0


def _blocks(n: Int) -> Int:
    return min(1024, ceildiv(n, gpu._THREADS))


def clip_grad_norm_[
    dtype: DType
](params: List[ParamRef[dtype]], max_norm: Float64) raises -> Tensor[
    _Accum[dtype]
]:
    """Scale gradients in place by min(1, max_norm / (global L2 norm + 1e-6)).

    Frozen parameters and missing gradients are ignored. CUDA graphs capture
    the active gradient set and limit, and recompute the norm on every replay.

    Parameters:
        dtype: The floating-point gradient type.

    Args:
        params: Distinct parameters on one device.
        max_norm: Finite non-negative upper bound on the L2 norm.

    Returns:
        The pre-clipping norm as a scalar on the same device, zero if no
        gradients are present. Its dtype is float64 for float64 parameters
        and float32 otherwise.

    Raises:
        For invalid limits, empty, duplicate or mixed-device parameters,
        or if allocation or a GPU launch fails.
    """
    _validate(params, max_norm)
    spark.push[spark.CLIP_GRAD_NORM]()
    try:
        return _clip_norm(params, max_norm)
    finally:
        spark.pop()


def _clip_norm[
    dtype: DType
](params: List[ParamRef[dtype]], max_norm: Float64) raises -> Tensor[
    _Accum[dtype]
]:
    comptime A = _Accum[dtype]
    var device = params[0].device()
    if device.is_cpu():
        var total = Float64(0)
        for ref p in params:
            if _active(p):
                for i in range(p.size()):
                    var x = Float64(p.grad_ptr().unsafe_load(i))
                    total += x * x
        var length = sqrt(total)
        var ratio = max_norm / (length + 1e-6)
        var scale = (Float64(1) if ratio > 1 else ratio).cast[A]()
        for ref p in params:
            if _active(p):
                p._grad._mark_write()
                for i in range(p.size()):
                    var x = p._grad._data.unsafe_load(i).cast[A]()
                    p._grad._data.unsafe_store(i, (x * scale).cast[dtype]())
        return Tensor[A].scalar(length.cast[A]())
    comptime if has_accelerator():
        var count = 0
        for ref p in params:
            if _active(p):
                count += _blocks(p.size())
        if count == 0:
            return Tensor[A].zeros([], device)
        var norm = Tensor[A].uninitialized([], device)
        var sums = Tensor[DType.float64].uninitialized([count], device)
        var offset = 0
        for ref p in params:
            if _active(p):
                var blocks = _blocks(p.size())
                gpu_context(device).enqueue_function[gpu._partials[dtype]](
                    sums._gpu_ptr(),
                    p._grad._gpu_ptr(),
                    Int64(offset),
                    Int64(p.size()),
                    grid_dim=blocks,
                    block_dim=gpu._THREADS,
                )
                offset += blocks
        gpu_context(device).enqueue_function[gpu._finish[A]](
            norm._gpu_ptr(),
            sums._gpu_ptr(),
            Int64(count),
            max_norm,
            grid_dim=1,
            block_dim=gpu._THREADS,
        )
        for ref p in params:
            if _active(p):
                p._grad._mark_write()
                gpu_context(device).enqueue_function[gpu._scale_grad[dtype, A]](
                    p._grad._gpu_ptr(),
                    sums._gpu_ptr(),
                    Int64(p.size()),
                    grid_dim=ceildiv(p.size(), gpu._THREADS),
                    block_dim=gpu._THREADS,
                )
        return norm^
    else:
        raise Error("gradient clipping requires GPU support for GPU parameters")


def clip_grad_value_[
    dtype: DType
](params: List[ParamRef[dtype]], clip_value: Float64) raises:
    """Clamp gradients in place to the symmetric interval around zero.

    Frozen parameters and missing gradients are ignored.

    Parameters:
        dtype: The floating-point gradient type.

    Args:
        params: Distinct parameters on one device.
        clip_value: Finite non-negative bound on each absolute gradient.

    Raises:
        For invalid limits, empty, duplicate or mixed-device parameters,
        or if a GPU launch fails.
    """
    _validate(params, clip_value)
    spark.push[spark.CLIP_GRAD_VALUE]()
    try:
        _clip_value(params, clip_value)
    finally:
        spark.pop()


def _clip_value[
    dtype: DType
](params: List[ParamRef[dtype]], clip_value: Float64) raises:
    var limit = clip_value.cast[dtype]()
    for ref p in params:
        if not _active(p):
            continue
        p._grad._mark_write()
        if p.device().is_cpu():
            for i in range(p.size()):
                var x = p._grad._data.unsafe_load(i)
                if x > limit:
                    p._grad._data.unsafe_store(i, limit)
                elif x < -limit:
                    p._grad._data.unsafe_store(i, -limit)
        else:
            comptime if has_accelerator():
                gpu_context(p.device()).enqueue_function[
                    gpu._clamp_grad[dtype]
                ](
                    p._grad._gpu_ptr(),
                    limit,
                    Int64(p.size()),
                    grid_dim=ceildiv(p.size(), gpu._THREADS),
                    block_dim=gpu._THREADS,
                )
