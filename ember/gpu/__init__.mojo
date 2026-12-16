"""Explicit BF16 kernel selection on disposable inputs before graph capture."""

from std.sys import has_accelerator
from std.time import perf_counter_ns

from ember.tensor import Device, Tensor
from ember.tensor._gpu import gpu_context, is_recording
from ember.ops import relu_backward
from ember.ops.conv import (
    _pool_backward,
    _pool_eligible,
    _pool_exact,
    _pool_measured,
)
from ember.kernels.gpu.conv import (
    ConvShape,
    _rgb_eligible,
    _rgb_measured,
    _rgb3_shape,
    _rgb_trial,
)
from ember.kernels.gpu.tuning import (
    _RGB_FORWARD,
    _RGB_WGRAD,
    _POOL_RELU,
    _Decision,
    _DECISIONS,
    _MAX_CHOICES,
    _lookup,
    _policy,
)

comptime _B = DType.bfloat16
comptime _T = Tensor[_B]


@fieldwise_init
struct TuningResult(Copyable):
    """A BF16 dispatch decision. Times are synchronized microseconds per call.
    """

    var source: String
    """One of measured, cached, fixed or disabled."""
    var specialized: Bool
    """Whether eligible calls should use the specialized implementation."""
    var generic_us: Float64
    """Median generic time, or zero when no timing is needed."""
    var specialized_us: Float64
    """Median specialized time, or zero when no timing is needed."""


def _scratch(shape: List[Int], device: Device, pool: Bool) raises -> _T:
    # Preserve caller RNG state and keep reductions exactly representable in FP32.
    var a = _T(shape)
    for i in range(a.size):
        var v = (37 * i + i // 7 + i // 17) % 3
        a.unsafe_ptr().unsafe_store(i, Scalar[_B](v if pool else v - 1))
    return a.to(device)


def _median(mut values: List[Float64]) -> Float64:
    for i in range(1, len(values)):
        for j in reversed(range(i)):
            if values[j] <= values[j + 1]:
                break
            var tmp = values[j]
            values[j] = values[j + 1]
            values[j + 1] = tmp
    return (values[1] + values[2]) * 0.5


def _measure(
    device: Device, op: Int, s: ConvShape, flag: Bool, default: Bool
) raises -> TuningResult:
    var ctx = gpu_context(device)
    var pool = op == _POOL_RELU
    var wgrad = op == _RGB_WGRAD
    var n = s.batch
    var c = s.channels
    var h = s.height
    var w = s.width
    var o = s.out_channels
    var x = _scratch([n, c, h, w], device, pool)
    var other_shape: List[Int] = [o, 3, 3, 3]
    var out_shape: List[Int] = [n, o, h, w]
    if pool:
        other_shape = [n, c, h // 2, w // 2]
    elif wgrad:
        swap(other_shape, out_shape)
    var other = _scratch(other_shape, device, False)
    var bias = _scratch([o], device, False)
    var output = _T.zeros(out_shape, device)

    @always_inline
    @__parameter
    def run(special: Bool) raises -> _T:
        if pool:
            if special:
                return _pool_backward[True](x, other, 2, 2)
            return relu_backward(x, _pool_backward[False](x, other, 2, 2))
        _rgb_trial(
            ctx,
            s,
            output._gpu_ptr(),
            x._gpu_ptr(),
            other._gpu_ptr(),
            bias._gpu_ptr(),
            wgrad,
            flag,
            special,
        )
        return output.view()

    # Each candidate starts with identical nonzero weights for accumulated dW.
    output.fill(1)
    var expected = run(False).cpu()
    output.fill(1)
    var actual = run(True).cpu()
    for i in range(expected.size):
        if (
            expected.unsafe_ptr().unsafe_load(i)[0]
            != actual.unsafe_ptr().unsafe_load(i)[0]
        ):
            raise Error("autotune: incorrect candidate at element ", i)

    var a = List[Float64](length=4, fill=0)
    var b = List[Float64](length=4, fill=0)
    var reps = 8
    for r in range(4):
        for j in range(2):
            var special = (r + j) % 2 == 1
            if wgrad and flag:
                output.fill(1)
            ctx.synchronize()
            var start = perf_counter_ns()
            for _ in range(reps):
                _ = run(special)
            ctx.synchronize()
            var t = Float64(perf_counter_ns() - start) / Float64(reps * 1000)
            if special:
                b[r] = t
            else:
                a[r] = t
    var wins = 0
    var losses = 0
    for r in range(4):
        if b[r] < a[r]:
            wins += 1
        if a[r] < b[r]:
            losses += 1
    var generic = _median(a)
    var specialized = _median(b)
    var selected = default
    if wins >= 3 and specialized < generic * 0.95:
        selected = True
    elif losses >= 3 and generic < specialized * 0.95:
        selected = False
    var cache = _DECISIONS.get_or_create_ptr()
    if len(cache[]) >= _MAX_CHOICES:
        _ = cache[].pop(0)
    cache[].append(
        _Decision(
            Int(ctx.id()),
            op,
            n,
            c,
            h,
            w,
            o,
            flag,
            selected,
            generic,
            specialized,
        )
    )
    return TuningResult("measured", selected, generic, specialized)


def autotune(
    operation: String,
    shape: List[Int],
    *,
    out_channels: Int = 0,
    bias: Bool = False,
    accumulate: Bool = False,
    device: Device = Device.gpu(),
) raises -> TuningResult:
    """Compare two BF16 implementations on synthetic data before training.

    Call from one thread during setup. Captures use existing decisions and
    replay never consults the cache. The six original pooling shapes and
    two original RGB shapes keep their device profile unconditionally.

    Args:
        operation: One of rgb3_forward, rgb3_wgrad or pool2_relu_backward.
        shape: Positive NCHW input dimensions.
        out_channels: RGB output channels, or zero for pooling.
        bias: Include a bias in RGB forward.
        accumulate: Add into the existing weight gradient for RGB backward.
        device: GPU on which to test and remember this shape.

    Returns:
        The selected implementation, source and measured times if applicable.

    Raises:
        If capture is active, the device or shape is unsupported, the flags are
        inconsistent, or validation or execution fails.
    """
    if is_recording():
        raise Error("autotune must run outside graph capture")
    if len(shape) != 4:
        raise Error("autotune requires a four-dimensional NCHW shape")
    var size = 1
    for d in shape:
        if d <= 0 or d > (1 << 25) // size:
            raise Error("autotune needs 1 to 2^25 input elements")
        size *= d
    var n = shape[0]
    var c = shape[1]
    var h = shape[2]
    var w = shape[3]
    var pool = operation == "pool2_relu_backward"
    var wgrad = operation == "rgb3_wgrad"
    if not pool and not wgrad and operation != "rgb3_forward":
        raise Error("unsupported BF16 autotune operation")
    if (bias and (wgrad or pool)) or (accumulate and not wgrad):
        raise Error(
            "bias is for forward only and accumulate for weight gradients only"
        )
    var op = _POOL_RELU if pool else (_RGB_WGRAD if wgrad else _RGB_FORWARD)
    var flag = bias or accumulate
    var o = c if pool else out_channels
    var s = ConvShape(n, c, h, w, 3, 3, 1, 1, h, w, o)
    if pool:
        if out_channels or not _pool_eligible(h, w, size):
            raise Error(
                "autotune needs even pool dimensions and no out_channels"
            )
    elif not _rgb_eligible(s, wgrad):
        raise Error("unsupported RGB autotune shape")
    comptime if has_accelerator():
        var ctx = gpu_context(device)
        var policy = _policy(ctx).settings
        var mode = policy.pool2_relu_backward if pool else (
            policy.rgb3_wgrad if wgrad else policy.rgb3_forward
        )
        if mode == 0:
            return TuningResult("disabled", False, 0, 0)
        if _pool_exact(n, c, h, w) if pool else _rgb3_shape(s):
            return TuningResult("fixed", True, 0, 0)
        var cached = _lookup(ctx, op, n, c, h, w, o, flag)
        if cached:
            var d = cached.value()
            return TuningResult("cached", d.special, d.generic_us, d.special_us)
        var family = _pool_measured(h, w, size) if pool else _rgb_measured(
            s, wgrad
        )
        return _measure(device, op, s, flag, mode == 2 and family)
    else:
        raise Error("autotune requires a GPU build")


def clear_autotune(device: Device = Device.gpu()) raises:
    """Clear measured choices for one GPU before creating new graphs.

    Args:
        device: GPU to clear. Existing graph replays are unaffected.

    Raises:
        If capture is active or the device is unavailable.
    """
    if is_recording():
        raise Error("clear_autotune must run outside graph capture")
    var id = Int(gpu_context(device).id())
    var cache = _DECISIONS.get_or_create_ptr()
    for i in reversed(range(len(cache[]))):
        if cache[][i].device == id:
            _ = cache[].pop(i)
