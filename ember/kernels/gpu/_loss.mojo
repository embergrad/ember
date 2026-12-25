"""One pass for losses whose target slope is the negative input slope."""

from max.gpu import global_idx

from ember.kernels.gpu.elementwise import GpuPointer

comptime _Slope = def(Float32, Float32, Float32) thin -> Float32


def _difference_backward_kernel[
    d: DType, slope: _Slope
](
    dx: GpuPointer[d],
    dt: GpuPointer[d],
    x: GpuPointer[d],
    t: GpuPointer[d],
    seed: GpuPointer[d],
    option: Float32,
    factor: Float64,
    scalar: Int32,
    trainable: Int32,
    size: Int64,
):
    var i = Int(global_idx.x)
    if i >= Int(size):
        return
    var local = slope(Float32(x.unsafe_load(i)), Float32(t.unsafe_load(i)), option)
    var scale: Float32
    if scalar != 0:
        # Match scale_by: multiply in Float64, then round before scaling.
        scale = Float32(Float64(seed.unsafe_load(0)) * factor)
    else:
        scale = Float32(seed.unsafe_load(i))
    dx.unsafe_store(i, Scalar[d](local * scale))
    if trainable != 0:
        dt.unsafe_store(i, Scalar[d](-local * scale))
