import std.math as math
from std.memory import bitcast

from ember import Device, Tensor, gpu_count
from ember.autograd import Tape
from ember.autograd import map as tape_map
from ember.autograd import add as tape_add
from ember.autograd import mean as tape_mean
from ember.autograd import mul as tape_mul
from ember.autograd import sum as tape_sum
from ember.kernels.cpu import activation
from ember.nn import Parameter, ParamRef
from ember.ops import map, map_
from test.utils.test_results import TensorTestResults

comptime F32 = DType.float32
comptime F64 = DType.float64


def _gelu[d: DType, w: Int](x: SIMD[d, w]) -> SIMD[d, w]:
    """GELU in its tanh form: eight operations as a chain of tensors."""
    return (
        0.5
        * x
        * (1 + activation.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))
    )


def _gelu_grad[d: DType, w: Int](x: SIMD[d, w]) -> SIMD[d, w]:
    var t = activation.tanh(0.7978845608 * (x + 0.044715 * x * x * x))
    return 0.5 * (1 + t) + 0.5 * x * (1 - t * t) * 0.7978845608 * (
        1 + 0.134145 * x * x
    )


def _hypot2[d: DType, w: Int](a: SIMD[d, w], b: SIMD[d, w]) -> SIMD[d, w]:
    return a * a + b * b


def _blend[
    d: DType, w: Int
](a: SIMD[d, w], b: SIMD[d, w], c: SIMD[d, w]) -> SIMD[d, w]:
    """a where c is positive, b elsewhere, plus the product."""
    return c.gt(0).select(a, b) + a * b * c


def _update[
    d: DType, w: Int
](
    p: SIMD[d, w],
    m: SIMD[d, w],
    v: SIMD[d, w],
    g: SIMD[d, w],
    lr: SIMD[d, w],
    decay: SIMD[d, w],
) -> SIMD[d, w]:
    """Six values: four tensors and two scalars."""
    return p - lr * (m / (v * v + 1) + decay * g)


def _weighted[
    d: DType, w: Int
](
    a: SIMD[d, w],
    b: SIMD[d, w],
    c: SIMD[d, w],
    k: SIMD[d, w],
    e: SIMD[d, w],
    g: SIMD[d, w],
    h: SIMD[d, w],
    i: SIMD[d, w],
) -> SIMD[d, w]:
    """Eight values, each with its own weight, so that two values in each
    other's place change the result."""
    return a + 2 * b + 4 * c + 8 * k + 16 * e + 32 * g + 64 * h + 128 * i


def _scaled[d: DType, w: Int](x: SIMD[d, w], s: SIMD[d, w]) -> SIMD[d, w]:
    return x * s


def _mix[
    d: DType, w: Int
](a: SIMD[d, w], t: SIMD[d, w], b: SIMD[d, w], c: SIMD[d, w]) -> SIMD[d, w]:
    """A scalar between tensors: a + t * (b - a) + c."""
    return a + t * (b - a) + c


def _affine[
    d: DType, w: Int
](
    x: SIMD[d, w],
    mean: SIMD[d, w],
    scale: SIMD[d, w],
    gamma: SIMD[d, w],
    beta: SIMD[d, w],
) -> SIMD[d, w]:
    return (x - mean) * scale * gamma + beta


def _product[d: DType, w: Int](a: SIMD[d, w], b: SIMD[d, w]) -> SIMD[d, w]:
    return a * b * b


def _product_da[d: DType, w: Int](a: SIMD[d, w], b: SIMD[d, w]) -> SIMD[d, w]:
    return b * b


def _product_db[d: DType, w: Int](a: SIMD[d, w], b: SIMD[d, w]) -> SIMD[d, w]:
    return 2 * a * b


def _fma[
    d: DType, w: Int
](a: SIMD[d, w], b: SIMD[d, w], c: SIMD[d, w]) -> SIMD[d, w]:
    return a * b + c * c


def _fma_da[
    d: DType, w: Int
](a: SIMD[d, w], b: SIMD[d, w], c: SIMD[d, w]) -> SIMD[d, w]:
    return b


def _fma_db[
    d: DType, w: Int
](a: SIMD[d, w], b: SIMD[d, w], c: SIMD[d, w]) -> SIMD[d, w]:
    return a


def _fma_dc[
    d: DType, w: Int
](a: SIMD[d, w], b: SIMD[d, w], c: SIMD[d, w]) -> SIMD[d, w]:
    return 2 * c


def _gelu_ref(x: Float64) -> Float64:
    return 0.5 * x * (1 + math.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))


def _signed[dtype: DType](n: Int) raises -> Tensor[dtype]:
    """Values between -4 and 4."""
    var t = Tensor[dtype]([n])
    t.rand()
    return (t - 0.5) * 8


def _worst[dtype: DType](a: Tensor[dtype], b: Tensor[dtype]) raises -> Float64:
    """The largest |a - b| / max(1, |a|) over the elements, on the CPU; 1e300
    for a NaN or for different shapes."""
    if a.layout.shape != b.layout.shape:
        return 1e300
    var x = a.cpu()
    var y = b.cpu()
    var worst = 0.0
    for i in range(x.size):
        var u = Float64(x.load(i))
        var d = abs(u - Float64(y.load(i))) / max(1.0, abs(u))
        if not (d <= 1e300):
            return 1e300
        worst = max(worst, d)
    return worst


def _check_device[
    dtype: DType
](
    mut results: TensorTestResults,
    device: Device,
    name: String,
    atol: Float64,
) raises:
    """`map` and `map_` with one, two and three inputs on `device`, against
    each element calculated alone."""
    # Sizes around the SIMD width and the 4 elements of a GPU thread, and
    # more than one block.
    for n in [1, 3, 4, 7, 17, 1001, 70001]:
        var tag = String(" ", name, " n=", n)
        var a = _signed[dtype](n)
        var b = _signed[dtype](n)
        var c = _signed[dtype](n)
        var gelu = Tensor[dtype]([n])
        var hypot2 = Tensor[dtype]([n])
        var blend = Tensor[dtype]([n])
        for i in range(n):
            var x = a.load(i)
            var y = b.load(i)
            var z = c.load(i)
            gelu.store(i, Scalar[dtype](_gelu_ref(Float64(x))))
            hypot2.store(i, x * x + y * y)
            blend.store(i, (x if z > 0 else y) + x * y * z)
        var da = a.to(device)
        var db = b.to(device)
        var dc = c.to(device)
        var one = map[_gelu[dtype, ...]](da)
        var two = map[_hypot2[dtype, ...]](da, db)
        var three = map[_blend[dtype, ...]](da, db, dc)
        results.assert_close(_worst(gelu, one), 0, "one input" + tag, atol=atol)
        results.assert_close(
            _worst(hypot2, two), 0, "two inputs" + tag, atol=atol
        )
        results.assert_close(
            _worst(blend, three), 0, "three inputs" + tag, atol=atol
        )
        results.assert_close(
            Float64(Int(three.device() == device)), 1, "device" + tag
        )
        # In place: the same elements as the new tensor, bit for bit.
        var x1 = da.copy()
        map_[_gelu[dtype, ...]](x1)
        results.assert_close(_worst(one, x1), 0, "one, in place" + tag, atol=0)
        var x2 = da.copy()
        map_[_hypot2[dtype, ...]](x2, db)
        results.assert_close(_worst(two, x2), 0, "two, in place" + tag, atol=0)
        var x3 = da.copy()
        map_[_blend[dtype, ...]](x3, db, dc)
        results.assert_close(
            _worst(three, x3), 0, "three, in place" + tag, atol=0
        )
        # Scalars that are only known at run time, as the element type and
        # as Float64, after and between the tensors.
        var lr = Scalar[dtype](0.25) * Scalar[dtype](n % 3 + 1)
        var decay = 0.125 * Float64(n % 5)
        var update = Tensor[dtype]([n])
        var scaled = Tensor[dtype]([n])
        var mix = Tensor[dtype]([n])
        var affine = Tensor[dtype]([n])
        for i in range(n):
            var x = a.load(i)
            var y = b.load(i)
            var z = c.load(i)
            update.store(
                i, x - lr * (y / (z * z + 1) + Scalar[dtype](decay) * x)
            )
            scaled.store(i, x * lr)
            mix.store(i, x + lr * (y - x) + z)
            affine.store(i, (x - lr) * Scalar[dtype](decay) * y + z)
        results.assert_close(
            _worst(update, map[_update[dtype, ...]](da, db, dc, da, lr, decay)),
            0,
            "six values, two scalars" + tag,
            atol=atol,
        )
        results.assert_close(
            _worst(scaled, map[_scaled[dtype, ...]](da, lr)),
            0,
            "a tensor and a scalar" + tag,
            atol=atol,
        )
        results.assert_close(
            _worst(mix, map[_mix[dtype, ...]](da, lr, db, dc)),
            0,
            "a scalar between tensors" + tag,
            atol=atol,
        )
        results.assert_close(
            _worst(affine, map[_affine[dtype, ...]](da, lr, decay, db, dc)),
            0,
            "five values" + tag,
            atol=atol,
        )
        var weighted = Tensor[dtype]([n])
        for i in range(n):
            var x = a.load(i)
            var y = b.load(i)
            var z = c.load(i)
            weighted.store(
                i,
                x
                + 2 * y
                + 4 * z
                + 8 * lr
                + 16 * x
                + 32 * Scalar[dtype](decay)
                + 64 * y
                + 128 * z,
            )
        results.assert_close(
            _worst(
                weighted,
                map[_weighted[dtype, ...]](da, db, dc, lr, da, decay, db, dc),
            ),
            0,
            "eight values" + tag,
            atol=64 * atol,
        )
        var x8 = db.copy()
        map_[_weighted[dtype, ...]](x8, db, dc, lr, da, decay, db, dc)
        results.assert_close(
            _worst(
                map[_weighted[dtype, ...]](db, db, dc, lr, da, decay, db, dc),
                x8,
            ),
            0,
            "eight, in place" + tag,
            atol=0,
        )
        var x6 = da.copy()
        map_[_update[dtype, ...]](x6, db, dc, da, lr, decay)
        results.assert_close(
            _worst(update, x6), 0, "six, in place" + tag, atol=atol
        )
    # The shape of the inputs is kept.
    var m = Tensor[dtype]([3, 5, 7])
    m.rand()
    var dm = m.to(device)
    results.assert_close(
        Float64(
            Int(map[_hypot2[dtype, ...]](dm, dm).layout.shape == [3, 5, 7])
        ),
        1,
        String("shape kept ", name),
    )
    # A row of a slice starts one element in: on a GPU, not 16-byte aligned.
    var wide = Tensor[dtype]([3, 33])
    wide.rand()
    var row = wide.slice(1, 1, 1, 32)
    var expected = Tensor[dtype]([1, 32])
    for j in range(32):
        expected[0, j] = Scalar[dtype](_gelu_ref(Float64(row[0, j])))
    results.assert_close(
        _worst(
            expected, map[_gelu[dtype, ...]](wide.to(device).slice(1, 1, 1, 32))
        ),
        0,
        String("misaligned view ", name),
        atol=atol,
    )


def check_map(mut results: TensorTestResults) raises:
    print("\nTest: map on the CPU")
    _check_device[F32](results, Device.cpu(), "float32", 2e-6)
    _check_device[F64](results, Device.cpu(), "float64", 1e-14)
    if gpu_count() == 0:
        print("\nSkipped: map on the GPU (no GPU)")
        return
    print("\nTest: map on the GPU")
    _check_device[F32](results, Device.gpu(), "float32 on the GPU", 2e-6)
    _check_device[F64](results, Device.gpu(), "float64 on the GPU", 1e-14)


def _raises_one(x: Tensor[F32]) -> Bool:
    try:
        _ = map[_gelu[F32, ...]](x)
    except:
        return True
    return False


def _raises_two(a: Tensor[F32], b: Tensor[F32]) -> Bool:
    try:
        _ = map[_hypot2[F32, ...]](a, b)
    except:
        return True
    return False


def _raises_three(a: Tensor[F32], b: Tensor[F32], c: Tensor[F32]) -> Bool:
    try:
        _ = map[_blend[F32, ...]](a, b, c)
    except:
        return True
    return False


def check_map_errors(mut results: TensorTestResults) raises:
    print("\nTest: map refuses what it cannot run")
    var a = Tensor[F32]([4, 6])
    var b = Tensor[F32]([6, 4])
    var c = Tensor[F32]([4, 6])
    a.rand()
    b.rand()
    c.rand()
    results.assert_close(
        Float64(Int(_raises_two(a, b))), 1, "two inputs, shapes differ"
    )
    results.assert_close(
        Float64(Int(_raises_three(a, c, b))), 1, "three inputs, shapes differ"
    )
    # Columns 1 to 4 of every row: the rows have gaps between them.
    var gaps = a.slice(0, 1, 4, 4)
    results.assert_close(Float64(Int(_raises_one(gaps))), 0, "a strided input")
    results.assert_close(
        Float64(Int(_raises_two(a.slice(0, 0, 4, 4), gaps))),
        0,
        "a strided second input",
    )
    var raised = False
    var d = a.copy()
    try:
        map_[_hypot2[F32, ...]](d, b)
    except:
        raised = True
    results.assert_close(Float64(Int(raised)), 1, "in place, shapes differ")
    results.assert_close(
        Float64(Int(not _raises_three(a, c, a))), 1, "equal shapes run"
    )
    if gpu_count() > 0:
        results.assert_close(
            Float64(Int(_raises_two(a, c.gpu()))), 1, "two devices"
        )
        results.assert_close(
            Float64(Int(_raises_three(a.gpu(), c.gpu(), a))),
            1,
            "three, two devices",
        )


# --- Formulas with several results. ----------------------------------------


def _cross[
    d: DType, w: Int
](a: SIMD[d, w], b: SIMD[d, w]) -> Tuple[SIMD[d, w], SIMD[d, w]]:
    """Each result needs the old element of the other output."""
    return (b * 2, a + b)


def _rotate[
    d: DType, w: Int
](a: SIMD[d, w], b: SIMD[d, w], c: SIMD[d, w]) -> Tuple[
    SIMD[d, w], SIMD[d, w], SIMD[d, w]
]:
    return (b, c, a)


def _first_moment[
    d: DType, w: Int
](m: SIMD[d, w], g: SIMD[d, w], beta1: SIMD[d, w]) -> SIMD[d, w]:
    return beta1 * m + (1 - beta1) * g


def _second_moment[
    d: DType, w: Int
](v: SIMD[d, w], g: SIMD[d, w], beta2: SIMD[d, w]) -> SIMD[d, w]:
    return beta2 * v + (1 - beta2) * g * g


def _descend[
    d: DType, w: Int
](
    p: SIMD[d, w],
    m: SIMD[d, w],
    v: SIMD[d, w],
    shrink: SIMD[d, w],
    step: SIMD[d, w],
    eps: SIMD[d, w],
) -> SIMD[d, w]:
    return shrink * p - step * m / (math.sqrt(v) + eps)


def _moments[
    d: DType, w: Int
](
    m: SIMD[d, w],
    v: SIMD[d, w],
    g: SIMD[d, w],
    beta1: SIMD[d, w],
    beta2: SIMD[d, w],
) -> Tuple[SIMD[d, w], SIMD[d, w]]:
    return (
        _first_moment[d, w](m, g, beta1),
        _second_moment[d, w](v, g, beta2),
    )


def _adamw[
    d: DType, w: Int
](
    p: SIMD[d, w],
    m: SIMD[d, w],
    v: SIMD[d, w],
    g: SIMD[d, w],
    beta1: SIMD[d, w],
    beta2: SIMD[d, w],
    shrink: SIMD[d, w],
    step: SIMD[d, w],
    eps: SIMD[d, w],
) -> Tuple[SIMD[d, w], SIMD[d, w], SIMD[d, w]]:
    """An AdamW step: nine values, of which the first three are written."""
    var m2 = _first_moment[d, w](m, g, beta1)
    var v2 = _second_moment[d, w](v, g, beta2)
    return (_descend[d, w](p, m2, v2, shrink, step, eps), m2, v2)


def _twelve[
    d: DType, w: Int
](
    a: SIMD[d, w],
    b: SIMD[d, w],
    c: SIMD[d, w],
    e: SIMD[d, w],
    f: SIMD[d, w],
    g: SIMD[d, w],
    h: SIMD[d, w],
    i: SIMD[d, w],
    j: SIMD[d, w],
    k: SIMD[d, w],
    l: SIMD[d, w],
    m: SIMD[d, w],
) -> Tuple[SIMD[d, w], SIMD[d, w]]:
    """Each value has its own weight, so a value in the wrong place shows."""
    var low = a + 2 * b + 4 * c + 8 * e + 16 * f + 32 * g
    var high = h + 2 * i + 4 * j + 8 * k + 16 * l + 32 * m
    return (low + 64 * high, low - high)


def _rotate4[
    d: DType, w: Int
](a: SIMD[d, w], b: SIMD[d, w], c: SIMD[d, w], e: SIMD[d, w]) -> Tuple[
    SIMD[d, w], SIMD[d, w], SIMD[d, w], SIMD[d, w]
]:
    return (b, c, e, a)


def _largest[
    d: DType, w: Int
](largest: SIMD[d, w], v: SIMD[d, w]) -> SIMD[d, w]:
    return max(largest, v)


def _descend_plain[
    d: DType, w: Int
](
    p: SIMD[d, w],
    m: SIMD[d, w],
    v: SIMD[d, w],
    step: SIMD[d, w],
    eps: SIMD[d, w],
) -> SIMD[d, w]:
    return p - step * m / (math.sqrt(v) + eps)


def _amsgrad[
    d: DType, w: Int
](
    p: SIMD[d, w],
    m: SIMD[d, w],
    v: SIMD[d, w],
    largest: SIMD[d, w],
    g: SIMD[d, w],
    beta1: SIMD[d, w],
    beta2: SIMD[d, w],
    step: SIMD[d, w],
    eps: SIMD[d, w],
) -> Tuple[SIMD[d, w], SIMD[d, w], SIMD[d, w], SIMD[d, w]]:
    """An AMSGrad step: nine values, of which the first four are written."""
    var m2 = _first_moment[d, w](m, g, beta1)
    var v2 = _second_moment[d, w](v, g, beta2)
    var largest2 = _largest[d, w](largest, v2)
    return (_descend_plain[d, w](p, m2, largest2, step, eps), m2, v2, largest2)


def _twelve4[
    d: DType, w: Int
](
    a: SIMD[d, w],
    b: SIMD[d, w],
    c: SIMD[d, w],
    e: SIMD[d, w],
    f: SIMD[d, w],
    g: SIMD[d, w],
    h: SIMD[d, w],
    i: SIMD[d, w],
    j: SIMD[d, w],
    k: SIMD[d, w],
    l: SIMD[d, w],
    m: SIMD[d, w],
) -> Tuple[SIMD[d, w], SIMD[d, w], SIMD[d, w], SIMD[d, w]]:
    """`_twelve` and its two parts."""
    var low = a + 2 * b + 4 * c + 8 * e + 16 * f + 32 * g
    var high = h + 2 * i + 4 * j + 8 * k + 16 * l + 32 * m
    return (low + 64 * high, low - high, low, high)


def _split[d: DType, w: Int](a: SIMD[d, w]) -> Tuple[SIMD[d, w], SIMD[d, w]]:
    """One value, two results."""
    return (a * 2, a + 1)


def _positive[dtype: DType](n: Int) raises -> Tensor[dtype]:
    """Values between 0 and 0.01, as second moments."""
    var t = Tensor[dtype]([n])
    t.rand()
    return t * 0.01


def _check_outputs_device[
    dtype: DType
](
    mut results: TensorTestResults,
    device: Device,
    name: String,
    atol: Float64,
) raises:
    """`map_` and `map` with two to four results on `device`, against each
    element calculated alone and against one `map_` for each output."""
    for n in [1, 3, 4, 7, 17, 1001, 70001]:
        var tag = String(" ", name, " n=", n)
        var a = _signed[dtype](n)
        var b = _signed[dtype](n)
        var c = _signed[dtype](n)
        # Two values, two results.
        var cross_a = Tensor[dtype]([n])
        var cross_b = Tensor[dtype]([n])
        for i in range(n):
            cross_a.store(i, b.load(i) * 2)
            cross_b.store(i, a.load(i) + b.load(i))
        var x = a.to(device).copy()
        var y = b.to(device).copy()
        map_[_cross[dtype, ...]](x, y)
        results.assert_close(
            _worst(cross_a, x), 0, "two results, first" + tag, atol=atol
        )
        results.assert_close(
            _worst(cross_b, y), 0, "two results, second" + tag, atol=atol
        )
        # Three values, three results: each tensor gets the next one.
        x = a.to(device).copy()
        y = b.to(device).copy()
        var z = c.to(device).copy()
        map_[_rotate[dtype, ...]](x, y, z)
        results.assert_close(_worst(b, x), 0, "three results, first" + tag)
        results.assert_close(_worst(c, y), 0, "three results, second" + tag)
        results.assert_close(_worst(a, z), 0, "three results, third" + tag)
        # An AdamW step: one pass against one pass for each tensor, bit for
        # bit. The scalars are of the element type and Float64.
        var g = (_signed[dtype](n) * 0.025).to(device)
        var beta1 = Scalar[dtype](0.9)
        var beta2 = 0.999
        var shrink = Scalar[dtype](0.99999)
        var step = 0.0015
        var eps = Scalar[dtype](1e-8)
        var p1 = a.to(device).copy()
        var m1 = (b * 0.025).to(device).copy()
        var v1 = _positive[dtype](n).to(device).copy()
        var p3 = p1.copy()
        var m3 = m1.copy()
        var v3 = v1.copy()
        var m2 = m1.copy()
        var v2 = v1.copy()
        for _ in range(2):
            map_[_adamw[dtype, ...]](
                p1, m1, v1, g, beta1, beta2, shrink, step, eps
            )
            map_[_first_moment[dtype, ...]](m3, g, beta1)
            map_[_second_moment[dtype, ...]](v3, g, beta2)
            map_[_descend[dtype, ...]](p3, m3, v3, shrink, step, eps)
            map_[_moments[dtype, ...]](m2, v2, g, beta1, beta2)
        results.assert_close(_worst(p3, p1), 0, "AdamW, p" + tag, atol=0)
        results.assert_close(_worst(m3, m1), 0, "AdamW, m" + tag, atol=0)
        results.assert_close(_worst(v3, v1), 0, "AdamW, v" + tag, atol=0)
        results.assert_close(_worst(m3, m2), 0, "moments, m" + tag, atol=0)
        results.assert_close(_worst(v3, v2), 0, "moments, v" + tag, atol=0)
        # Twelve values: tensors and scalars in turn.
        var s1 = Scalar[dtype](0.5)
        var s2 = 0.25 * Float64(n % 3 + 1)
        var sum_ = Tensor[dtype]([n])
        var difference = Tensor[dtype]([n])
        for i in range(n):
            var u = a.load(i)
            var v = b.load(i)
            var t = c.load(i)
            var low = (
                u + 2 * v + 4 * t + 8 * s1 + 16 * u + 32 * Scalar[dtype](s2)
            )
            var high = (
                v + 2 * t + 4 * s1 + 8 * u + 16 * Scalar[dtype](s2) + 32 * v
            )
            sum_.store(i, low + 64 * high)
            difference.store(i, low - high)
        var da = a.to(device)
        var db = b.to(device)
        var dc = c.to(device)
        x = da.copy()
        y = db.copy()
        map_[_twelve[dtype, ...]](x, y, dc, s1, da, s2, db, dc, s1, da, s2, db)
        results.assert_close(
            _worst(sum_, x), 0, "twelve values, first" + tag, atol=512 * atol
        )
        results.assert_close(
            _worst(difference, y),
            0,
            "twelve values, second" + tag,
            atol=512 * atol,
        )
        # Four results: each tensor gets the next one.
        x = da.copy()
        y = db.copy()
        z = dc.copy()
        var fourth = (a * 3).to(device).copy()
        map_[_rotate4[dtype, ...]](x, y, z, fourth)
        results.assert_close(_worst(b, x), 0, "four results, first" + tag)
        results.assert_close(_worst(c, y), 0, "four results, second" + tag)
        results.assert_close(
            _worst(a * 3, z), 0, "four results, third" + tag, atol=atol
        )
        results.assert_close(_worst(a, fourth), 0, "four results, fourth" + tag)
        # An AMSGrad step: one pass against four, bit for bit.
        var p4 = a.to(device).copy()
        var m4 = (b * 0.025).to(device).copy()
        var v4 = _positive[dtype](n).to(device).copy()
        var l4 = (v4 * 1.5).copy()
        var p5 = p4.copy()
        var m5 = m4.copy()
        var v5 = v4.copy()
        var l5 = l4.copy()
        # `map` with the old values, before `map_` overwrites them.
        var fresh = map[_amsgrad[dtype, ...]](
            p4, m4, v4, l4, g, beta1, beta2, step, eps
        )
        for round in range(2):
            map_[_amsgrad[dtype, ...]](
                p4, m4, v4, l4, g, beta1, beta2, step, eps
            )
            map_[_moments[dtype, ...]](m5, v5, g, beta1, beta2)
            map_[_largest[dtype, ...]](l5, v5)
            map_[_descend_plain[dtype, ...]](p5, m5, l5, step, eps)
            if round == 0:
                # After one step, the tensors hold what `map` returned.
                results.assert_close(
                    _worst(p4, fresh[0]),
                    0,
                    "map, four results, p" + tag,
                    atol=0,
                )
                results.assert_close(
                    _worst(m4, fresh[1]),
                    0,
                    "map, four results, m" + tag,
                    atol=0,
                )
                results.assert_close(
                    _worst(v4, fresh[2]),
                    0,
                    "map, four results, v" + tag,
                    atol=0,
                )
                results.assert_close(
                    _worst(l4, fresh[3]),
                    0,
                    "map, four results, largest" + tag,
                    atol=0,
                )
        results.assert_close(_worst(p5, p4), 0, "AMSGrad, p" + tag, atol=0)
        results.assert_close(_worst(m5, m4), 0, "AMSGrad, m" + tag, atol=0)
        results.assert_close(_worst(v5, v4), 0, "AMSGrad, v" + tag, atol=0)
        results.assert_close(
            _worst(l5, l4), 0, "AMSGrad, largest" + tag, atol=0
        )
        # Twelve values and four results, in place and as new tensors.
        x = da.copy()
        y = db.copy()
        z = dc.copy()
        # The fourth value is an output here, so it is a tensor of s1.
        var w4 = Tensor[dtype]([n])
        w4.fill(s1)
        w4 = w4.to(device).copy()
        map_[_twelve4[dtype, ...]](x, y, z, w4, da, s2, db, dc, s1, da, s2, db)
        var new4 = map[_twelve4[dtype, ...]](
            da, db, dc, s1, da, s2, db, dc, s1, da, s2, db
        )
        results.assert_close(
            _worst(sum_, x), 0, "twelve to four, first" + tag, atol=512 * atol
        )
        results.assert_close(
            _worst(difference, y),
            0,
            "twelve to four, second" + tag,
            atol=512 * atol,
        )
        results.assert_close(
            _worst(x, new4[0]), 0, "map, twelve to four, first" + tag, atol=0
        )
        results.assert_close(
            _worst(y, new4[1]), 0, "map, twelve to four, second" + tag, atol=0
        )
        results.assert_close(
            _worst(z, new4[2]), 0, "map, twelve to four, third" + tag, atol=0
        )
        results.assert_close(
            _worst(w4, new4[3]), 0, "map, twelve to four, fourth" + tag, atol=0
        )
        # `map` with two and three results: new tensors, and the values stay.
        var pair = map[_cross[dtype, ...]](da, db)
        results.assert_close(
            _worst(cross_a, pair[0]),
            0,
            "map, two results, first" + tag,
            atol=atol,
        )
        results.assert_close(
            _worst(cross_b, pair[1]),
            0,
            "map, two results, second" + tag,
            atol=atol,
        )
        results.assert_close(_worst(a, da), 0, "map keeps a" + tag, atol=0)
        results.assert_close(_worst(b, db), 0, "map keeps b" + tag, atol=0)
        var triple = map[_rotate[dtype, ...]](da, db, dc)
        results.assert_close(_worst(b, triple[0]), 0, "map, three, first" + tag)
        results.assert_close(
            _worst(c, triple[1]), 0, "map, three, second" + tag
        )
        results.assert_close(_worst(a, triple[2]), 0, "map, three, third" + tag)
        # One value, two results; and a first moment with scalars.
        var halves = map[_split[dtype, ...]](da)
        results.assert_close(
            _worst(a * 2, halves[0]),
            0,
            "map, one value, first" + tag,
            atol=atol,
        )
        results.assert_close(
            _worst(a + 1, halves[1]),
            0,
            "map, one value, second" + tag,
            atol=atol,
        )
        var m6 = m1.copy()
        var v6 = v1.copy()
        var moments = map[_moments[dtype, ...]](m6, v6, g, beta1, beta2)
        map_[_moments[dtype, ...]](m6, v6, g, beta1, beta2)
        results.assert_close(
            _worst(m6, moments[0]), 0, "map, moments, m" + tag, atol=0
        )
        results.assert_close(
            _worst(v6, moments[1]), 0, "map, moments, v" + tag, atol=0
        )
    # Rows of a slice start one element in: on a GPU, not 16-byte aligned.
    var wide = Tensor[dtype]([3, 33])
    wide.rand()
    var on_device = wide.to(device).copy()
    var row1 = on_device.slice(0, 1, 1, 32)
    var row2 = on_device.slice(2, 1, 1, 32)
    map_[_cross[dtype, ...]](row1, row2)
    var expected1 = Tensor[dtype]([1, 32])
    var expected2 = Tensor[dtype]([1, 32])
    for j in range(32):
        expected1[0, j] = wide[2, j + 1] * 2
        expected2[0, j] = wide[0, j + 1] + wide[2, j + 1]
    results.assert_close(
        _worst(expected1, on_device.slice(0, 1, 1, 32)),
        0,
        String("misaligned views, first ", name),
        atol=atol,
    )
    results.assert_close(
        _worst(expected2, on_device.slice(2, 1, 1, 32)),
        0,
        String("misaligned views, second ", name),
        atol=atol,
    )
    # `map` reads such rows and writes new tensors.
    var rows = map[_cross[dtype, ...]](
        wide.to(device).slice(0, 1, 1, 32), wide.to(device).slice(2, 1, 1, 32)
    )
    results.assert_close(
        _worst(expected1, rows[0]),
        0,
        String("map, misaligned views, first ", name),
        atol=atol,
    )
    results.assert_close(
        _worst(expected2, rows[1]),
        0,
        String("map, misaligned views, second ", name),
        atol=atol,
    )
    # The row between them is not written.
    results.assert_close(
        _worst(wide.slice(1, 0, 1, 33), on_device.slice(1, 0, 1, 33)),
        0,
        String("the row between the outputs ", name),
        atol=0,
    )


def check_map_outputs(mut results: TensorTestResults) raises:
    print("\nTest: map_ with several results on the CPU")
    _check_outputs_device[F32](results, Device.cpu(), "float32", 2e-6)
    _check_outputs_device[F64](results, Device.cpu(), "float64", 1e-14)
    if gpu_count() == 0:
        print("\nSkipped: map_ with several results on the GPU (no GPU)")
        return
    print("\nTest: map_ with several results on the GPU")
    _check_outputs_device[F32](
        results, Device.gpu(), "float32 on the GPU", 2e-6
    )
    _check_outputs_device[F64](
        results, Device.gpu(), "float64 on the GPU", 1e-14
    )


def _raises_cross(mut a: Tensor[F32], mut b: Tensor[F32]) -> Bool:
    try:
        map_[_cross[F32, ...]](a, b)
    except:
        return True
    return False


def _raises_new(a: Tensor[F32], b: Tensor[F32]) -> Bool:
    try:
        _ = map[_cross[F32, ...]](a, b)
        return False
    except:
        return True


def check_map_outputs_errors(mut results: TensorTestResults) raises:
    print("\nTest: map_ with several results refuses what it cannot run")
    var a = Tensor[F32]([4, 6])
    var b = Tensor[F32]([4, 6])
    var c = Tensor[F32]([6, 4])
    a.rand()
    b.rand()
    c.rand()
    results.assert_close(
        Float64(Int(not _raises_cross(a, b))), 1, "two tensors run"
    )
    results.assert_close(
        Float64(Int(_raises_cross(a, c))), 1, "outputs, shapes differ"
    )
    var same = a.view()
    results.assert_close(
        Float64(Int(_raises_cross(a, same))), 1, "one tensor as two outputs"
    )
    # Rows 0 to 2 and rows 1 to 3 of one tensor share two rows.
    var upper = a.slice(0, 0, 3, 6)
    var lower = a.slice(1, 0, 3, 6)
    results.assert_close(
        Float64(Int(_raises_cross(upper, lower))), 1, "outputs that overlap"
    )
    # Rows 0 to 1 and rows 2 to 3 do not.
    var top = a.slice(0, 0, 2, 6)
    var bottom = a.slice(2, 0, 2, 6)
    results.assert_close(
        Float64(Int(not _raises_cross(top, bottom))),
        1,
        "two parts of one tensor run",
    )
    var gaps = a.slice(0, 1, 4, 4)
    var whole = b.slice(0, 0, 4, 4)
    results.assert_close(
        Float64(Int(_raises_cross(whole, gaps))),
        1,
        "an output that is not contiguous",
    )
    var before = a.copy()
    var raised = False
    try:
        map_[_moments[F32, ...]](a, b, c, 0.9, 0.999)
    except:
        raised = True
    results.assert_close(Float64(Int(raised)), 1, "an input, shapes differ")
    results.assert_close(
        _worst(before, a), 0, "a refused call writes nothing", atol=0
    )
    # `map` with several results: the same checks for its values.
    results.assert_close(
        Float64(Int(not _raises_new(a, b))), 1, "map, two tensors run"
    )
    results.assert_close(
        Float64(Int(_raises_new(a, c))), 1, "map, shapes differ"
    )
    results.assert_close(
        Float64(Int(_raises_new(gaps, whole))),
        0,
        "map, strided first input",
    )
    results.assert_close(
        Float64(Int(_raises_new(whole, gaps))),
        0,
        "map, strided second input",
    )
    # A value may be given two times, and the values may share memory.
    results.assert_close(
        Float64(Int(not _raises_new(upper, lower))), 1, "map, values overlap"
    )
    if gpu_count() > 0:
        var on_gpu = b.gpu()
        results.assert_close(
            Float64(Int(_raises_cross(a, on_gpu))), 1, "outputs on two devices"
        )
        results.assert_close(
            Float64(Int(_raises_new(a, on_gpu))), 1, "map, two devices"
        )


def _gradient(device: Device, x: Tensor[F32]) raises -> Tensor[F32]:
    """The gradient of sum(gelu(x)) from the tape, on `device`."""
    var tape = Tape[F32]()
    var v = tape.leaf(x.to(device), name="x")
    var y = tape_map[_gelu[F32, ...], _gelu_grad[F32, ...]](
        tape, v, name="gelu"
    )
    var loss = tape_sum(tape, y)
    tape.backward(loss)
    return tape.grad(v).cpu()


def check_map_on_tape(mut results: TensorTestResults) raises:
    print("\nTest: map on the tape")
    var n = 1003
    var x = _signed[F32](n)
    # The derivative by central differences in float64.
    var want = Tensor[F32]([n])
    for i in range(n):
        var u = Float64(x.load(i))
        want.store(
            i, Float32((_gelu_ref(u + 1e-6) - _gelu_ref(u - 1e-6)) / 2e-6)
        )
    results.assert_close(
        _worst(want, _gradient(Device.cpu(), x)), 0, "gradient", atol=1e-5
    )
    if gpu_count() > 0:
        results.assert_close(
            _worst(want, _gradient(Device.gpu(), x)),
            0,
            "gradient on the GPU",
            atol=1e-5,
        )


def _gradients(
    device: Device, a: Tensor[F32], b: Tensor[F32], c: Tensor[F32]
) raises -> List[Tensor[F32]]:
    """The gradients of sum(a * b * b) and of sum(a * b + c * c) on the
    tape, with `b` of the first and `a` of the second as inputs that need
    none."""
    var out = List[Tensor[F32]]()
    var tape = Tape[F32]()
    var va = tape.leaf(a.to(device), name="a")
    var vb = tape.leaf(b.to(device), name="b")
    var vc = tape.leaf(c.to(device), name="c")
    var y = tape_map[
        _product[F32, ...], _product_da[F32, ...], _product_db[F32, ...]
    ](tape, va, vb)
    tape.backward(tape_sum(tape, y))
    out.append(tape.grad(va).cpu())
    out.append(tape.grad(vb).cpu())
    var tape3 = Tape[F32]()
    var wa = tape3.input(a.to(device))
    var wb = tape3.leaf(b.to(device), name="b")
    var wc = tape3.leaf(c.to(device), name="c")
    var z = tape_map[
        _fma[F32, ...], _fma_da[F32, ...], _fma_db[F32, ...], _fma_dc[F32, ...]
    ](tape3, wa, wb, wc, name="fma")
    tape3.backward(tape_sum(tape3, z))
    out.append(tape3.grad(wb).cpu())
    out.append(tape3.grad(wc).cpu())
    return out^


def check_map_inputs_on_tape(mut results: TensorTestResults) raises:
    print("\nTest: map of two and three inputs on the tape")
    var n = 1003
    var a = _signed[F32](n)
    var b = _signed[F32](n)
    var c = _signed[F32](n)
    var da = Tensor[F32]([n])
    var db = Tensor[F32]([n])
    var eb = Tensor[F32]([n])
    var ec = Tensor[F32]([n])
    for i in range(n):
        da.store(i, b.load(i) * b.load(i))
        db.store(i, 2 * a.load(i) * b.load(i))
        eb.store(i, a.load(i))
        ec.store(i, 2 * c.load(i))
    var devices: List[Device] = [Device.cpu()]
    if gpu_count() > 0:
        devices.append(Device.gpu())
    for device in devices:
        var g = _gradients(device, a, b, c)
        var tag = String(" on ", device)
        results.assert_close(
            _worst(da, g[0]), 0, "two inputs, first" + tag, atol=1e-6
        )
        results.assert_close(
            _worst(db, g[1]), 0, "two inputs, second" + tag, atol=1e-6
        )
        results.assert_close(
            _worst(eb, g[2]), 0, "three inputs, second" + tag, atol=1e-6
        )
        results.assert_close(
            _worst(ec, g[3]), 0, "three inputs, third" + tag, atol=1e-6
        )

        # All three inputs name the same parameter. The first derivative
        # overwrites the buffer and the next two must add to it. A second
        # backward pass adds again, this time with a dense output gradient.
        var weight = Parameter[F32](a.to(device))
        var expected = Tensor[F32]([n])
        for step in range(2):
            var tape = Tape[F32]()
            var p = tape.param(ParamRef[F32](weight))
            var y = tape_map[
                _fma[F32, ...],
                _fma_da[F32, ...],
                _fma_db[F32, ...],
                _fma_dc[F32, ...],
            ](tape, p, p, p)
            if step == 1:
                y = tape_mul(tape, y, tape.input(b.to(device)))
            tape.backward(tape_sum(tape, y))
            for i in range(n):
                var scale = 1 + b.load(i) if step == 1 else Float32(1)
                expected.store(i, 4 * a.load(i) * scale)
            results.assert_close(
                _worst(expected, weight.grad.cpu()),
                0,
                String("map parameter step ", step) + tag,
                atol=2e-6,
            )

        # A previous contribution can still be visible through another
        # tensor. Adding the derivative must leave the other view alone.
        var prior = b.to(device)
        var saved = prior.copy()
        var shared = Tape[F32]()
        var leaf = shared.leaf(a.to(device))
        shared.accumulate(leaf, prior.view())
        var cube = tape_map[
            _product[F32, ...], _product_da[F32, ...], _product_db[F32, ...]
        ](shared, leaf, leaf)
        shared.backward(tape_sum(shared, cube))
        results.assert_close(
            _worst(prior, saved), 0, "map preserves shared gradient" + tag
        )
        var total = Tensor[F32]([n])
        for i in range(n):
            total.store(i, b.load(i) + 3 * a.load(i) * a.load(i))
        results.assert_close(
            _worst(total, shared.grad(leaf)),
            0,
            "map accumulates after detaching" + tag,
            atol=2e-6,
        )


def _uniform_cases(
    device: Device, x: Tensor[F32], w: Tensor[F32]
) raises -> List[Tensor[F32]]:
    """Gradients that are one number for every element on their way down:
    `sum` and `mean` give their input such a gradient, `map` reads it as a
    scalar, and every other reader gets a tensor."""
    var out = List[Tensor[F32]]()
    # A leaf below a mean: the number is written out after the pass.
    var t1 = Tape[F32]()
    var a = t1.leaf(x.to(device))
    t1.backward(tape_mean(t1, a))
    out.append(t1.grad(a).cpu())
    # A mean right after a map: the map reads the number 1 / n.
    var t2 = Tape[F32]()
    var b = t2.leaf(x.to(device))
    t2.backward(
        tape_mean(t2, tape_map[_gelu[F32, ...], _gelu_grad[F32, ...]](t2, b))
    )
    out.append(t2.grad(b).cpu())
    # A product between the map and the sum: `mul` reads tensors only, so
    # the tape writes its gradient out, and the map gets a tensor.
    var t3 = Tape[F32]()
    var c = t3.leaf(x.to(device))
    var weights = t3.input(w.to(device))
    var y3 = tape_map[_gelu[F32, ...], _gelu_grad[F32, ...]](t3, c)
    t3.backward(tape_sum(t3, tape_mul(t3, y3, weights)))
    out.append(t3.grad(c).cpu())
    # A map of a map: the outer one reads the number, the inner one the
    # tensor that the outer one made.
    var t4 = Tape[F32]()
    var d = t4.leaf(x.to(device))
    var inner = tape_map[_gelu[F32, ...], _gelu_grad[F32, ...]](t4, d)
    t4.backward(
        tape_sum(t4, tape_map[_gelu[F32, ...], _gelu_grad[F32, ...]](t4, inner))
    )
    out.append(t4.grad(d).cpu())
    # One value below two sums: a number and a number.
    var t5 = Tape[F32]()
    var e = t5.leaf(x.to(device))
    t5.backward(tape_add(t5, tape_sum(t5, e), tape_mean(t5, e)))
    out.append(t5.grad(e).cpu())
    # A number and a tensor for one value, in both orders of arrival.
    var t6 = Tape[F32]()
    var f = t6.leaf(x.to(device))
    var plain = tape_sum(t6, f)
    var curved = tape_sum(
        t6, tape_map[_gelu[F32, ...], _gelu_grad[F32, ...]](t6, f)
    )
    t6.backward(tape_add(t6, plain, curved))
    out.append(t6.grad(f).cpu())
    var t7 = Tape[F32]()
    var g = t7.leaf(x.to(device))
    var curved7 = tape_sum(
        t7, tape_map[_gelu[F32, ...], _gelu_grad[F32, ...]](t7, g)
    )
    var plain7 = tape_sum(t7, g)
    t7.backward(tape_add(t7, curved7, plain7))
    out.append(t7.grad(g).cpu())
    # A parameter below a mean: its gradient buffer gets the number in
    # every element.
    var weight = Parameter[F32](x.to(device))
    var t8 = Tape[F32]()
    var h = t8.param(ParamRef[F32](weight), name="weight")
    t8.backward(tape_mean(t8, h))
    out.append(t8.grad(h).cpu())
    # A parameter below a map and a sum.
    var weight9 = Parameter[F32](x.to(device))
    var t9 = Tape[F32]()
    var k = t9.param(ParamRef[F32](weight9), name="weight")
    t9.backward(
        tape_sum(t9, tape_map[_gelu[F32, ...], _gelu_grad[F32, ...]](t9, k))
    )
    out.append(t9.grad(k).cpu())
    return out^


def check_uniform_gradients(mut results: TensorTestResults) raises:
    print("\nTest: gradients that are one number")
    var n = 1003
    var x = _signed[F32](n)
    var w = _signed[F32](n)
    var want = List[Tensor[F32]]()
    for _ in range(9):
        want.append(Tensor[F32]([n]))
    for i in range(n):
        var u = Float64(x.load(i))
        var slope = (_gelu_ref(u + 1e-6) - _gelu_ref(u - 1e-6)) / 2e-6
        var v = _gelu_ref(u)
        var outer = (_gelu_ref(v + 1e-6) - _gelu_ref(v - 1e-6)) / 2e-6
        want[0].store(i, Float32(1.0 / Float64(n)))
        want[1].store(i, Float32(slope / Float64(n)))
        want[2].store(i, Float32(slope * Float64(w.load(i))))
        want[3].store(i, Float32(outer * slope))
        want[4].store(i, Float32(1.0 + 1.0 / Float64(n)))
        want[5].store(i, Float32(1.0 + slope))
        want[6].store(i, Float32(1.0 + slope))
        want[7].store(i, Float32(1.0 / Float64(n)))
        want[8].store(i, Float32(slope))
    var names = [
        "a leaf below a mean",
        "a mean after a map",
        "a product between map and sum",
        "a map of a map",
        "a sum and a mean of one value",
        "a number, then a tensor",
        "a tensor, then a number",
        "a parameter below a mean",
        "a parameter below a map and a sum",
    ]
    var devices: List[Device] = [Device.cpu()]
    if gpu_count() > 0:
        devices.append(Device.gpu())
    for device in devices:
        var got = _uniform_cases(device, x, w)
        for k in range(9):
            results.assert_close(
                _worst(want[k], got[k]),
                0,
                String(names[k], " on ", device),
                atol=2e-5,
            )


def _log[d: DType, w: Int](x: SIMD[d, w]) -> SIMD[d, w]:
    return activation.log(x)


def _log_ulps(device: Device, x: Tensor[F32]) raises -> Float64:
    """The largest error of `activation.log` over `x`, in units of the last
    place of the float64 result rounded to float32."""
    var got = map[_log[F32, ...]](x.to(device)).cpu()
    var worst = 0.0
    for i in range(x.size):
        var want = math.log(Float64(x.load(i)))
        var a = abs(Float64(Float32(want)))
        if a == 0:
            if got.load(i) != 0:
                return 1e30
            continue
        var ulp = 2.0 ** (math.floor(math.log2(a)) - 23)
        worst = max(worst, abs(Float64(got.load(i)) - want) / ulp)
    return worst


def check_log(mut results: TensorTestResults) raises:
    print("\nTest: log in a formula")
    # Every 7,001st normal float32 from the smallest to the largest: more
    # than one thread's worth, so the CPU runs them on several.
    var first = 0x00800000
    var n = (0x7F800000 - first) // 7001
    var x = Tensor[F32]([n])
    for i in range(n):
        x.store(
            i,
            bitcast[F32, 1](SIMD[DType.int32, 1](Int32(first + i * 7001)))[0],
        )
    results.assert_close(
        _log_ulps(Device.cpu(), x), 0, "log within 1 ulp", atol=1.0
    )
    # Next to 1, where the library's log on the GPU is 40,000 ulp off.
    var near = Tensor[F32]([4096])
    for i in range(4096):
        near.store(i, Float32(1.0 + Float64(i - 2048) * 1.2e-7))
    results.assert_close(
        _log_ulps(Device.cpu(), near), 0, "log next to 1", atol=1.0
    )

    var infinity = Float32(1e30) * Float32(1e30)
    var special = Tensor[F32]([6])
    special.store(0, 0.0)
    special.store(1, -1.0)
    special.store(2, infinity)
    special.store(3, infinity - infinity)
    special.store(4, 1.0)
    # The largest subnormal number: its exponent field is 0.
    special.store(5, bitcast[F32, 1](SIMD[DType.int32, 1](0x007FFFFF))[0])
    var devices: List[Device] = [Device.cpu()]
    if gpu_count() > 0:
        results.assert_close(
            _log_ulps(Device.gpu(), x), 0, "log within 1 ulp, GPU", atol=1.0
        )
        results.assert_close(
            _log_ulps(Device.gpu(), near), 0, "log next to 1, GPU", atol=1.0
        )
        devices.append(Device.gpu())
    for device in devices:
        var y = map[_log[F32, ...]](special.to(device)).cpu()
        var name = String("log on ", device, ": ")
        results.assert_close(
            1.0 if y.load(0) == -infinity else 0.0,
            1.0,
            name + "0 gives -infinity",
        )
        results.assert_close(
            1.0 if y.load(1) != y.load(1) else 0.0, 1.0, name + "-1 gives a NaN"
        )
        results.assert_close(
            1.0 if y.load(2) == infinity else 0.0, 1.0, name + "infinity stays"
        )
        results.assert_close(
            1.0 if y.load(3) != y.load(3) else 0.0, 1.0, name + "a NaN stays"
        )
        results.assert_close(
            1.0 if y.load(4) == 0 else 0.0, 1.0, name + "1 gives 0"
        )
        results.assert_close(
            Float64(y.load(5)), -87.33654486976, name + "subnormal", atol=1e-5
        )

    # float64 goes through the library.
    var wide = Tensor[F64]([100])
    for i in range(100):
        wide.store(i, 0.01 + Float64(i) * 0.37)
    var wide_log = map[_log[F64, ...]](wide)
    var worst = 0.0
    for i in range(100):
        worst = max(worst, abs(wide_log.load(i) - math.log(wide.load(i))))
    results.assert_close(worst, 0, "log in float64", atol=1e-14)


def _check_strided_map(mut results: TensorTestResults, device: Device) raises:
    var host = Tensor[F32](2, 3)
    for i in range(6):
        host.store(i, Float32(i))
    var x = host.to(device).permute([1, 0])
    var y = Tensor[F32]([3, 2], 2).to(device)
    var z = map[_hypot2[F32, ...]](y, x).cpu()
    var both = map[_cross[F32, ...]](x, x)
    var total = both[1].cpu()
    var tape = Tape[F32]()
    var v = tape.leaf(x.view())
    var rejected = False
    try:
        _ = tape_map[_gelu[F32, ...], _gelu_grad[F32, ...]](tape, v)
    except:
        rejected = True
    results.assert_close(Float64(Int(rejected)), 1, "reject strided tape map")
    for i in range(6):
        var a = Float64(i // 2 + 3 * (i % 2))
        results.assert_close(Float64(z.load(i)), 4 + a * a, "packed input")
        results.assert_close(Float64(total.load(i)), 2 * a, "packed outputs")


def map_test() raises:
    var results = TensorTestResults()
    _check_strided_map(results, Device.cpu())
    if gpu_count() > 0:
        _check_strided_map(results, Device.gpu())
    check_map(results)
    check_log(results)
    check_map_errors(results)
    check_map_outputs(results)
    check_map_outputs_errors(results)
    check_map_on_tape(results)
    check_map_inputs_on_tape(results)
    check_uniform_gradients(results)
    results.print_summary()
    if results.failed > 0:
        raise Error(String(results.failed) + " map checks failed")
