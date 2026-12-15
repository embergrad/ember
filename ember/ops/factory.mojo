"""Tensor construction on CPU and GPU."""
from ember.tensor import Device, Tensor
from std.math import cos, log, sqrt


def ones[
    dtype: DType
](shape: List[Int], device: Device = Device.cpu()) raises -> Tensor[dtype]:
    """Create a tensor filled with ones.

    Parameters:
        dtype: The element type.

    Args:
        shape: Output shape.
        device: Output device.

    Returns:
        The result on the selected device.

    Raises:
        An error for an invalid input or failed device operation.
    """
    return full[dtype](shape, Scalar[dtype](1), device)


def full[
    dtype: DType
](
    shape: List[Int], value: Scalar[dtype], device: Device = Device.cpu()
) raises -> Tensor[dtype]:
    """Create a tensor filled with a constant.

    Parameters:
        dtype: The element type.

    Args:
        shape: Output shape.
        value: Fill value.
        device: Output device.

    Returns:
        The result on the selected device.

    Raises:
        An error for an invalid input or failed device operation.
    """
    var out = Tensor[dtype].uninitialized(shape, device)
    out.fill(value)
    return out^


def rand[
    dtype: DType
](shape: List[Int], device: Device = Device.cpu()) raises -> Tensor[dtype]:
    """Sample uniform values on the host using the layer RNG.

    Parameters:
        dtype: The element type.

    Args:
        shape: Output shape.
        device: Output device.

    Returns:
        The result on the selected device.

    Raises:
        An error for an invalid input or failed device operation.
    """
    var x = Tensor[dtype].uninitialized(shape)
    x.rand()
    return x.to(device)


def randn[
    dtype: DType
](shape: List[Int], device: Device = Device.cpu()) raises -> Tensor[dtype]:
    """Sample standard normal values on the host using the layer RNG.

    Parameters:
        dtype: The element type.

    Args:
        shape: Output shape.
        device: Output device.

    Returns:
        The result on the selected device.

    Raises:
        An error for an invalid input or failed device operation.
    """
    var u = rand[DType.float32](shape)
    var v = rand[DType.float32](shape)
    for i in range(u.size):
        var radius = sqrt(-2.0 * log(max(Float64(u.load(i)), 1.0e-38)))
        u.unsafe_ptr().unsafe_store(
            i, Float32(radius * cos(6.283185307179586 * Float64(v.load(i))))
        )
    return u.cast[dtype]().to(device)


def zeros_like[dtype: DType, //](x: Tensor[dtype]) raises -> Tensor[dtype]:
    """Allocate zeros with the same shape, dtype and device.

    Parameters:
        dtype: The element type.

    Args:
        x: Input tensor or tape value.

    Returns:
        The result on the selected device.

    Raises:
        An error for an invalid input or failed device operation.
    """
    return Tensor[dtype].zeros(x.shape(), x.device())


def arange(
    start: Int, stop: Int, step: Int = 1, device: Device = Device.cpu()
) raises -> Tensor[DType.int64]:
    """Create a half-open range of signed integers.

    Args:
        start: First index.
        stop: Exclusive end.
        step: Nonzero increment.
        device: Output device.

    Returns:
        The result on the selected device.

    Raises:
        An error for an invalid input or failed device operation.
    """
    if step == 0:
        raise Error("arange: step must be nonzero")
    var count = 0
    if (step > 0 and stop > start) or (step < 0 and stop < start):
        var low = min(start, stop)
        var high = max(start, stop)
        if low < 0 and high > Int.MAX + low:
            raise Error("arange: range too large")
        count = 1 if step == Int.MIN else 1 + (high - low - 1) // abs(step)
    var out = Tensor[DType.int64].uninitialized([count])
    for i in range(count):
        out.unsafe_ptr().unsafe_store(i, Int64(start + i * step))
    return out.to(device)
