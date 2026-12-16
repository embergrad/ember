import std.math as math
from std.math import isinf, isnan

from ember import Device, Tensor, gpu_count, matmul, relu, relu_
from ember.ops import (
    conv2d,
    get_float32_matmul_precision,
    matmul_into,
    matmul_nt,
    matmul_tn,
    matmul_tn_into,
    max_pool2d,
    max_pool2d_backward,
    relu_backward,
    set_float32_matmul_precision,
    sigmoid,
    sum,
    sum_rows,
    tanh,
)
from ember.ops.conv import (
    channel_sums,
    conv2d_input_grad,
    conv2d_weight_grad,
    conv_geometry,
)
from test.utils.test_results import TensorTestResults

comptime F32 = DType.float32
comptime F64 = DType.float64
comptime BF16 = DType.bfloat16


def _counting(shape: List[Int]) raises -> Tensor[F32]:
    """A tensor with the elements 0, 1, 2, ..."""
    var t = Tensor[F32](shape)
    for i in range(t.size):
        t.store(i, Float32(i))
    return t^


def check_device_type(mut results: TensorTestResults) raises:
    print("\nTest: Device")
    results.assert_close(
        Float64(Int(Device.cpu() == Device.cpu())), 1, "cpu == cpu"
    )
    results.assert_close(
        Float64(Int(Device.gpu(0) != Device.gpu(1))), 1, "gpu:0 != gpu:1"
    )
    results.assert_close(
        Float64(Int(Device.cpu() != Device.gpu())), 1, "cpu != gpu"
    )
    results.assert_close(
        Float64(Int(String(Device.gpu(1)) == "gpu:1")), 1, "gpu text"
    )
    results.assert_close(
        Float64(Int(String(Device.cpu()) == "cpu")), 1, "cpu text"
    )


def check_cpu_tensors(mut results: TensorTestResults) raises:
    print("\nTest: tensors on the CPU")
    var a = _counting([2, 3])
    results.assert_close(
        Float64(Int(a.device() == Device.cpu())), 1, "new tensor on the CPU"
    )
    # to() the same device is a view: it shares the memory.
    var same = a.to(Device.cpu())
    same.store(0, 42)
    results.assert_close(Float64(a.load(0)), 42, "to(cpu) of a CPU tensor")
    var z = Tensor[F32].zeros([4], Device.cpu())
    results.assert_close(Float64(z[3]), 0, "zeros on the CPU")


def check_gpu_tensors(mut results: TensorTestResults) raises:
    if gpu_count() == 0:
        print("\nSkipped: GPU tensors (no GPU)")
        return
    print("\nTest: tensors on the GPU")
    var a = _counting([3, 4])
    var g = a.gpu()
    results.assert_close(
        Float64(Int(g.device() == Device.gpu(0))), 1, "gpu() is on gpu:0"
    )
    results.assert_close(
        Float64(Int(g.view([4, 3]).device() == Device.gpu())),
        1,
        "a view keeps the device",
    )
    results.assert_close(
        Float64(Int(g.slice(1, 0, 2, 4).device() == Device.gpu())),
        1,
        "a slice keeps the device",
    )
    var back = g.cpu()
    results.assert_close(Float64(Int(back == a)), 1, "round trip")

    # The copy is complete when to() returns.
    a.store(5, -1)
    results.assert_close(Float64(g.cpu().load(5)), 5, "copy, not a view")

    # copy() and fill() run on the GPU.
    var g2 = g.copy()
    g2.fill(7)
    results.assert_close(Float64(g2.cpu()[2, 3]), 7, "fill on the GPU")
    results.assert_close(Float64(g.cpu()[2, 3]), 11, "copy is deep")
    var z = Tensor[F32].zeros([1000], Device.gpu())
    results.assert_close(Float64(z.cpu()[999]), 0, "zeros on the GPU")

    # A transfer packs a strided rectangle, including its storage offset.
    var packed = a.slice(0, 1, 3, 2).gpu()
    a.store(5, 42)
    results.assert_shape_equal(packed.shape(), [3, 2], "strided transfer")
    results.assert_close(
        Float64(Int(packed.is_contiguous())), 1, "dense GPU copy"
    )
    var host = packed.cpu()
    results.assert_close(Float64(host[0, 0]), 1, "slice offset")
    results.assert_close(Float64(host[1, 0]), -1, "independent slice copy")
    results.assert_close(Float64(host[2, 1]), 10, "slice row stride")

    var raised = False
    try:
        _ = a.to(Device.gpu(gpu_count()))
    except:
        raised = True
    results.assert_close(Float64(Int(raised)), 1, "missing GPU refused")


def _wrong(g: Tensor[F32], value: Float32) raises -> Float64:
    """The number of elements of a GPU tensor that differ from `value`."""
    var host = g.cpu()
    var wrong = 0
    for i in range(host.size):
        if host.load(i) != value:
            wrong += 1
    return Float64(wrong)


def check_batch_copies(mut results: TensorTestResults) raises:
    """Batches for a training step: from the host, where the source may
    change as soon as the call returns, and from a data set on the GPU."""
    if gpu_count() == 0:
        print("\nSkipped: batch copies to the GPU (no GPU)")
        return
    print("\nTest: batch copies to the GPU")
    var gpu = Device.gpu()
    var big = Tensor[F32](2048, 2048)
    big.rand()
    var work = big.to(gpu)

    # The GPU is busy when the copy starts, and the source changes at once.
    var host = Tensor[F32](256, 784)
    var g = Tensor[F32].zeros([256, 784], gpu)
    var wrong = 0.0
    for trial in range(10):
        var value = Float32(trial + 1)
        host.fill(value)
        for _ in range(4):
            var c = matmul(work, work)
            _ = c.size
        g.copy_from(host)
        host.fill(-1)
        wrong += _wrong(g, value)
    results.assert_close(wrong, 0, "copy_from, then the source changes")

    # The same for to(), with a source that is destroyed.
    wrong = 0.0
    for trial in range(10):
        var value = Float32(trial + 1)
        for _ in range(4):
            var c = matmul(work, work)
            _ = c.size
        var moved = Tensor[F32].zeros([1], gpu)
        if True:
            var source = Tensor[F32](64, 784)
            source.fill(value)
            moved = source.to(gpu)
            source.fill(-1)
        wrong += _wrong(moved, value)
    results.assert_close(wrong, 0, "to(), then the source is destroyed")

    # Sizes from 1 element to above 1 MiB.
    var counts: List[Int] = [1, 7, 1024, 100000, 3, 262144, 262145, 50000, 1]
    wrong = 0.0
    var kept = List[Tensor[F32]]()
    for k in range(len(counts)):
        var source = Tensor[F32](counts[k])
        source.fill(Float32(k))
        kept.append(source.to(gpu))
        source.fill(-1)
    for k in range(len(counts)):
        wrong += _wrong(kept[k], Float32(k))
    results.assert_close(wrong, 0, "sizes from 1 element to above 1 MiB")

    # A data set on the GPU: each batch is a contiguous slice of it, and
    # copy_from between two tensors on the GPU does not wait.
    comptime BATCHES = 8
    comptime BATCH = 16
    var images = _counting([BATCHES * BATCH, 12])
    var targets = Tensor[DType.int32](BATCHES, BATCH)
    for i in range(BATCHES * BATCH):
        targets.store(i, Int32(i * 3))
    var gpu_images = images.to(gpu)
    var gpu_targets = targets.to(gpu)
    var x = Tensor[F32].zeros([BATCH, 3, 2, 2], gpu)
    var labels = Tensor[DType.int32].zeros([BATCH], gpu)
    var image_errors = 0
    var label_errors = 0
    for b in range(BATCHES):
        x.copy_from(
            gpu_images.slice(b * BATCH, 0, BATCH, 12).view([BATCH, 3, 2, 2])
        )
        labels.copy_from(gpu_targets.slice(b, 0, 1, BATCH).view([BATCH]))
        var got = x.cpu()
        var got_labels = labels.cpu()
        for i in range(BATCH * 12):
            if got.load(i) != images.load(b * BATCH * 12 + i):
                image_errors += 1
        for i in range(BATCH):
            if got_labels.load(i) != targets.load(b * BATCH + i):
                label_errors += 1
    results.assert_close(Float64(image_errors), 0, "batches of images")
    results.assert_close(Float64(label_errors), 0, "batches of int32 labels")
    results.assert_close(
        Float64(Int(gpu_images.cpu() == images)), 1, "the data set is unchanged"
    )


def _max_relative(cpu: Tensor[F32], gpu: Tensor[F32]) raises -> Float64:
    """The largest |cpu - gpu| / max(1, |cpu|) over the elements; 1e300 if
    one is not a number (`max` drops a NaN)."""
    var back = gpu.cpu()
    var worst = 0.0
    for i in range(cpu.size):
        var x = Float64(cpu.load(i))
        var d = abs(x - Float64(back.load(i))) / max(1.0, abs(x))
        if isnan(d):
            return 1e300
        worst = max(worst, d)
    return worst


def check_gpu_elementwise(mut results: TensorTestResults) raises:
    if gpu_count() == 0:
        print("\nSkipped: GPU elementwise operations (no GPU)")
        return
    print("\nTest: elementwise operations on the GPU")
    # Sizes around the 4 elements per thread, and more than one block.
    for n in [1, 3, 4, 7, 1001, 70001]:
        var a = Tensor[F32]([n])
        a.rand()
        a = a - 0.5
        var b = Tensor[F32]([n])
        b.rand()
        b = b + 0.1
        var ga = a.gpu()
        var gb = b.gpu()
        var tag = String(" n=", n)
        results.assert_close(_max_relative(a + b, ga + gb), 0, "add" + tag)
        results.assert_close(_max_relative(a - b, ga - gb), 0, "sub" + tag)
        results.assert_close(_max_relative(a * b, ga * gb), 0, "mul" + tag)
        results.assert_close(
            _max_relative(a / b, ga / gb), 0, "div" + tag, atol=1e-6
        )
        results.assert_close(
            _max_relative(b**a, gb**ga), 0, "pow" + tag, atol=1e-5
        )
        results.assert_close(
            _max_relative(b**0.5, gb**0.5), 0, "root" + tag, atol=1e-6
        )
        results.assert_close(
            _max_relative(b.sqrt(), gb.sqrt()), 0, "sqrt" + tag, atol=1e-6
        )
        results.assert_close(_max_relative(a**2, ga**2), 0, "square" + tag)
        results.assert_close(
            _max_relative(a * 3, ga * 3), 0, "mul scalar" + tag
        )
        results.assert_close(_max_relative(relu(a), relu(ga)), 0, "relu" + tag)
        results.assert_close(
            _max_relative(sigmoid(a), sigmoid(ga)),
            0,
            "sigmoid" + tag,
            atol=1e-5,
        )
        results.assert_close(_max_relative(tanh(a), tanh(ga)), 0, "tanh" + tag)
        results.assert_close(
            _max_relative(
                relu_backward(relu(a), b), relu_backward(relu(ga), gb)
            ),
            0,
            "relu_backward" + tag,
        )
        var c = a.copy()
        relu_(c)
        var gc = ga.copy()
        relu_(gc)
        results.assert_close(_max_relative(c, gc), 0, "relu_" + tag)
        results.assert_close(
            Float64(Int((ga + gb).device() == Device.gpu())),
            1,
            "result on the GPU" + tag,
        )

    # A row of a slice starts one element in: not 16-byte aligned.
    var m = Tensor[F32]([3, 33])
    m.rand()
    var row = m.slice(1, 1, 1, 32)
    var expected = Tensor[F32]([1, 32])
    for j in range(32):
        expected[0, j] = row[0, j] * 2
    results.assert_close(
        _max_relative(expected, m.gpu().slice(1, 1, 1, 32) * 2),
        0,
        "misaligned view",
    )


def _tanh_inputs[dtype: DType]() raises -> Tensor[dtype]:
    """-10 to 10 in steps of 0.0005, 7.9 to 9.1 in steps of 0.0003 (where
    the float32 formula reaches 1) and magnitudes from 1e-6 to 12 with both
    signs."""
    var x = Tensor[dtype]([40001 + 4001 + 2000])
    for i in range(40001):
        x.store(i, Scalar[dtype](-10.0 + 0.0005 * Float64(i)))
    for i in range(4001):
        x.store(40001 + i, Scalar[dtype](7.9 + 0.0003 * Float64(i)))
    for i in range(2000):
        var m = math.exp(math.log(1e-6) + math.log(12e6) * Float64(i) / 1999.0)
        x.store(44002 + i, Scalar[dtype](m if i % 2 == 0 else -m))
    return x^


def _ulps[dtype: DType](got: Float64, want: Float64) -> Float64:
    """|got - want| in units in the last place of `dtype` at `want`."""
    comptime bits = 8 if dtype == BF16 else (24 if dtype == F32 else 53)
    if want == 0:
        return 0.0 if got == 0 else 1e300
    var exponent = math.floor(math.log2(abs(want)))
    return abs(got - want) / math.exp2(exponent - Float64(bits - 1))


def _tanh_error[
    dtype: DType
](x: Tensor[dtype], y: Tensor[dtype]) raises -> Float64:
    """The largest distance of y from tanh(x) in units in the last place,
    against the standard library's float64 tanh on the CPU (2.5 ulp of
    float64 from the exact value); 1e300 if an element is not a number or
    beyond 1."""
    var worst = 0.0
    for i in range(x.size):
        var got = Float64(y.load(i))
        if isnan(got) or abs(got) > 1:
            return 1e300
        worst = max(worst, _ulps[dtype](got, math.tanh(Float64(x.load(i)))))
    return worst


def _check_tanh[
    dtype: DType
](mut results: TensorTestResults, name: String, bound: Float64) raises:
    var x = _tanh_inputs[dtype]()
    var values: List[Float64] = [
        math.nan[F64](),
        100.0,
        -100.0,
        math.inf[F64](),
        -math.inf[F64](),
        1e-30,
        -1e-30,
    ]
    var special = Tensor[dtype]([7])
    for i in range(7):
        special.store(i, Scalar[dtype](values[i]))
    var devices: List[Device] = [Device.cpu()]
    if gpu_count() > 0:
        devices.append(Device.gpu())
    for device in devices:
        var tag = String(
            name, " tanh on the ", "CPU" if device.is_cpu() else "GPU"
        )
        var worst = _tanh_error(x, tanh(x.to(device)).cpu())
        results.assert_close(
            Float64(Int(worst <= bound)),
            1,
            String(tag, ": ", worst, " ulp, at most ", bound),
        )
        var s = tanh(special.to(device)).cpu()
        results.assert_close(
            Float64(Int(isnan(s.load(0)))), 1, tag + ": a NaN stays one"
        )
        var ones = True
        for i in range(1, 5):
            ones = ones and Float64(s.load(i)) == (1.0 if i % 2 == 1 else -1.0)
        results.assert_close(
            Float64(Int(ones)), 1, tag + ": 1 and -1 at 100 and infinity"
        )
        results.assert_close(
            Float64(
                Int(
                    s.load(5) == special.load(5)
                    and s.load(6) == special.load(6)
                )
            ),
            1,
            tag + ": x itself near 0",
        )
    if gpu_count() > 0:
        # Both devices run the same formula (not for 16 bits, see
        # `activation.tanh`).
        var cpu = tanh(x)
        var gpu = tanh(x.to(Device.gpu())).cpu()
        var apart = 0.0
        for i in range(x.size):
            apart = max(
                apart,
                _ulps[dtype](Float64(gpu.load(i)), Float64(cpu.load(i))),
            )
        results.assert_close(
            Float64(Int(apart <= 1)),
            1,
            String(name, " tanh: the devices are ", apart, " ulp apart"),
        )


def check_tanh(mut results: TensorTestResults) raises:
    print("\nTest: tanh accuracy")
    # The standard library's tanh: 128 ulp in float32 and 1.2e9 in float64
    # on the GPU; on the CPU a NaN returned 1 and results reached 1.0000002.
    _check_tanh[F32](results, "float32", 5)
    _check_tanh[BF16](results, "bfloat16", 0.52)
    # Against a reference that is itself 2.5 ulp off.
    _check_tanh[F64](results, "float64", 8)


def _sigmoid_error[
    dtype: DType
](x: Tensor[dtype], y: Tensor[dtype]) raises -> Float64:
    """The largest distance of y from sigmoid(x) in units in the last
    place; 1e300 if an element is not a number or outside 0 to 1. The
    exact value is 1 / (2 + expm1(-x)) with the library's float64 expm1,
    which is within 1 ulp (its exp is not)."""
    var worst = 0.0
    for i in range(x.size):
        var got = Float64(y.load(i))
        if isnan(got) or got < 0 or got > 1:
            return 1e300
        var want = 1.0 / (2.0 + math.expm1(-Float64(x.load(i))))
        worst = max(worst, _ulps[dtype](got, want))
    return worst


def _check_sigmoid[
    dtype: DType
](
    mut results: TensorTestResults,
    name: String,
    bound: Float64,
    apart_bound: Float64,
) raises:
    # -30 to 30 in steps of 0.001, and magnitudes from 1e-6 with both
    # signs.
    var x = Tensor[dtype]([60001 + 2000])
    for i in range(60001):
        x.store(i, Scalar[dtype](-30.0 + 0.001 * Float64(i)))
    for i in range(2000):
        var m = math.exp(math.log(1e-6) + math.log(3e7) * Float64(i) / 1999.0)
        x.store(60001 + i, Scalar[dtype](m if i % 2 == 0 else -m))
    var values: List[Float64] = [
        math.nan[F64](),
        100.0,
        math.inf[F64](),
        -math.inf[F64](),
        0.0,
    ]
    var expected: List[Float64] = [0.0, 1.0, 1.0, 0.0, 0.5]
    var special = Tensor[dtype]([5])
    for i in range(5):
        special.store(i, Scalar[dtype](values[i]))
    var devices: List[Device] = [Device.cpu()]
    if gpu_count() > 0:
        devices.append(Device.gpu())
    for device in devices:
        var tag = String(
            name, " sigmoid on the ", "CPU" if device.is_cpu() else "GPU"
        )
        var worst = _sigmoid_error(x, sigmoid(x.to(device)).cpu())
        results.assert_close(
            Float64(Int(worst <= bound)),
            1,
            String(tag, ": ", worst, " ulp, at most ", bound),
        )
        var s = sigmoid(special.to(device)).cpu()
        results.assert_close(
            Float64(Int(isnan(s.load(0)))), 1, tag + ": a NaN stays one"
        )
        var ends = True
        for i in range(1, 5):
            ends = ends and Float64(s.load(i)) == expected[i]
        results.assert_close(
            Float64(Int(ends)),
            1,
            tag + ": 1 at 100 and infinity, 0 at -infinity, 0.5 at 0",
        )
    if gpu_count() > 0:
        var cpu = sigmoid(x)
        var gpu = sigmoid(x.to(Device.gpu())).cpu()
        var apart = 0.0
        for i in range(x.size):
            apart = max(
                apart,
                _ulps[dtype](Float64(gpu.load(i)), Float64(cpu.load(i))),
            )
        results.assert_close(
            Float64(Int(apart <= apart_bound)),
            1,
            String(name, " sigmoid: the devices are ", apart, " ulp apart"),
        )


def check_sigmoid(mut results: TensorTestResults) raises:
    print("\nTest: sigmoid accuracy")
    # With the standard library's exp: a NaN returned 0 on the CPU, float64
    # was 43,000 ulp off at -11 and float32 on the GPU 12.
    # float32 runs the library's exp on the CPU and Ember's on the GPU.
    _check_sigmoid[F32](results, "float32", 4, 5)
    _check_sigmoid[BF16](results, "bfloat16", 0.52, 1)
    # Against a reference that is itself 2 ulp off.
    _check_sigmoid[F64](results, "float64", 6, 1)


def check_gpu_reductions(mut results: TensorTestResults) raises:
    if gpu_count() == 0:
        print("\nSkipped: GPU reductions (no GPU)")
        return
    print("\nTest: reductions on the GPU")
    # Around one block of 256 threads, and more blocks than the first pass.
    for n in [1, 255, 256, 257, 300001]:
        var a = Tensor[F32]([n])
        a.rand()
        var gpu = sum(a.gpu())
        results.assert_close(
            Float64(Int(gpu.device() == Device.gpu())), 1, "sum on the GPU"
        )
        results.assert_close(
            Float64(gpu.cpu().item()),
            Float64(sum(a).item()),
            String("sum n=", n),
        )
    # One chunk of rows, several chunks, and few columns.
    var shapes: List[List[Int]] = [[1, 1], [128, 10], [7, 3001], [5000, 3]]
    for s in shapes:
        var m = Tensor[F32](s)
        m.rand()
        results.assert_close(
            _max_relative(sum_rows(m), sum_rows(m.gpu())),
            0,
            String("sum_rows ", s[0], "x", s[1]),
            atol=1e-5,
        )


def _channel_sums_error(t: Tensor[F32]) raises -> Float64:
    """The largest relative error of the GPU's channel sums of `t` against
    sums in Float64."""
    var batch = t.layout.shape[0]
    var channels = t.layout.shape[1]
    var plane = t.layout.shape[2] * t.layout.shape[3]
    var sums = channel_sums(t.gpu()).cpu()
    var worst = 0.0
    for c in range(channels):
        var exact = 0.0
        for b in range(batch):
            for q in range(plane):
                exact += Float64(t.load((b * channels + c) * plane + q))
        var d = abs(Float64(sums.load(c)) - exact) / abs(exact)
        if isnan(d):
            return 1e300
        worst = max(worst, d)
    return worst


def check_gpu_channel_sums(mut results: TensorTestResults) raises:
    if gpu_count() == 0:
        print("\nSkipped: channel sums (no GPU)")
        return
    print("\nTest: channel sums on the GPU")
    # The result is the Float64 sum rounded once: within half a unit in the
    # last place, 6e-8 of the value. Equal elements round the same way at
    # every add: a thread adds about 200 of them here, and a plain float32
    # sum per thread was off by 1.5e-6.
    var equal = Tensor[F32]([256, 32, 28, 28])
    for i in range(equal.size):
        equal.store(i, 0.1)
    var worst = _channel_sums_error(equal)
    results.assert_close(
        Float64(Int(worst <= 6e-8)),
        1,
        String("channel_sums of equal elements (", worst, ")"),
    )
    # Several chunks of images per channel, and a plane that is no multiple
    # of the block.
    var r = Tensor[F32]([9, 50, 13, 13])
    r.rand()
    worst = _channel_sums_error(r)
    results.assert_close(
        Float64(Int(worst <= 6e-8)),
        1,
        String("channel_sums of random elements (", worst, ")"),
    )


def _signed(shape: List[Int], scale: Float32 = 1) raises -> Tensor[F32]:
    """Random values in [-scale, scale) that bfloat16 holds exactly."""
    var t = Tensor[F32](shape)
    t.rand()
    for i in range(t.size):
        t.store(i, (t.load(i) * 2 - 1) * scale)
    return t.cast[BF16]().cast[F32]()


def _beyond_half_ulp(
    got: Tensor[BF16], want: Tensor[F32], k: Int
) raises -> Int:
    """How many elements of `got` are further from `want` than rounding
    it to bfloat16 once allows: half a unit in the last place, 2^-8 of the
    value at most, plus the error of a float32 sum of k products."""
    var g = got.cpu().cast[F32]()
    if g.layout.shape != want.layout.shape:
        return want.size + 1
    var bad = 0
    for i in range(want.size):
        var w = Float64(want.load(i))
        var bound = abs(w) / 256 * 1.05 + 1e-7 * Float64(k) + 1e-6
        if not (abs(Float64(g.load(i)) - w) <= bound):
            bad += 1
    return bad


def check_gpu_bfloat16(mut results: TensorTestResults) raises:
    if gpu_count() == 0:
        print("\nSkipped: bfloat16 matmul (no GPU)")
        return
    print("\nTest: bfloat16 matmul on the GPU")
    # [m, n, k], one per branch of the tile choice for 16-bit types: 64 x 64
    # and 32 x 64 tiles that fill the GPU, 32 x 32 tiles without a split
    # and with 8 and 32 splits, 64 x 32 tiles with 4 splits; then sizes off
    # the tiles, a K that ends in half a tile, rows of C that are not
    # 16-byte aligned (element stores), paired loads along K or M, and
    # odd row lengths (widened to float32).
    var shapes: List[List[Int]] = [
        [512, 512, 64],
        [16, 4000, 8],
        [64, 64, 64],
        [64, 128, 3136],
        [8, 8, 30000],
        [256, 128, 3136],
        [33, 72, 136],
        [40, 48, 264],
        [64, 10, 784],
        [10, 128, 256],
        [256, 128, 10],
        [14, 40, 72],
        [34, 24, 66],
        [31, 16, 2],
        [17, 24, 11],
        [5, 7, 3],
    ]
    for s in shapes:
        var m = s[0]
        var n = s[1]
        var k = s[2]
        var a = _signed([m, k])
        var b = _signed([k, n])
        var bt = _signed([n, k])
        var at = _signed([k, m])
        var tag = String(m, " x ", n, " x ", k)
        results.assert_close(
            Float64(
                _beyond_half_ulp(
                    matmul(a.cast[BF16]().gpu(), b.cast[BF16]().gpu()),
                    matmul(a, b),
                    k,
                )
            ),
            0,
            "bfloat16 matmul " + tag,
        )
        results.assert_close(
            Float64(
                _beyond_half_ulp(
                    matmul_nt(a.cast[BF16]().gpu(), bt.cast[BF16]().gpu()),
                    matmul_nt(a, bt),
                    k,
                )
            ),
            0,
            "bfloat16 matmul_nt " + tag,
        )
        results.assert_close(
            Float64(
                _beyond_half_ulp(
                    matmul_tn(at.cast[BF16]().gpu(), b.cast[BF16]().gpu()),
                    matmul_tn(at, b),
                    k,
                )
            ),
            0,
            "bfloat16 matmul_tn " + tag,
        )
    # c += a @ b rounds once, C + the float32 sum: on the tensor cores
    # without and with a split, paired loads, and widened.
    var added: List[List[Int]] = [
        [64, 64, 64],
        [64, 128, 3136],
        [64, 64, 68],
        [64, 128, 10],
        [32, 32, 2050],
        [64, 64, 67],
    ]
    for s in added:
        var m = s[0]
        var n = s[1]
        var k = s[2]
        var a = _signed([m, k])
        var b = _signed([k, n])
        var c0 = _signed([m, n], 30)
        var c = c0.cast[BF16]().gpu()
        matmul_into(
            c, a.cast[BF16]().gpu(), b.cast[BF16]().gpu(), accumulate=True
        )
        results.assert_close(
            Float64(_beyond_half_ulp(c, c0 + matmul(a, b), k)),
            0,
            String("bfloat16 matmul_into, added, ", m, " x ", n, " x ", k),
        )


def check_gpu_pooling(mut results: TensorTestResults) raises:
    if gpu_count() == 0:
        print("\nSkipped: GPU pooling (no GPU)")
        return
    print("\nTest: max pooling on the GPU")
    # [batch, channels, height, width, kernel, stride]: the 2x2 case, odd
    # sizes, a stride larger than the window, overlapping windows.
    var cases: List[List[Int]] = [
        [2, 3, 8, 8, 2, 2],
        [2, 3, 9, 7, 2, 2],
        [1, 2, 9, 11, 2, 3],
        [1, 2, 11, 13, 3, 2],
        [1, 2, 10, 10, 3, 1],
    ]
    for c in cases:
        var x = Tensor[F32]([c[0], c[1], c[2], c[3]])
        x.rand()
        # Four distinct values: many ties inside each window.
        for i in range(x.size):
            x.store(i, Float32(Int(x.load(i) * 4)))
        var y = max_pool2d(x, c[4], c[5])
        var dy = Tensor[F32](y.layout.shape)
        dy.rand()
        var tag = String(" ", c[2], "x", c[3], " k=", c[4], " s=", c[5])
        results.assert_close(
            _max_relative(y, max_pool2d(x.gpu(), c[4], c[5])),
            0,
            "max_pool2d" + tag,
        )
        results.assert_close(
            _max_relative(
                max_pool2d_backward(x, dy, c[4], c[5]),
                max_pool2d_backward(x.gpu(), dy.gpu(), c[4], c[5]),
            ),
            0,
            "max_pool2d_backward" + tag,
        )
    var raised = False
    try:
        var x = Tensor[F32]([1, 1, 4, 4])
        _ = max_pool2d_backward(x.gpu(), Tensor[F32]([1, 1, 2, 2]), 2)
    except:
        raised = True
    results.assert_close(Float64(Int(raised)), 1, "mixed devices refused")


def _rand(shape: List[Int]) raises -> Tensor[F32]:
    var t = Tensor[F32](shape)
    t.rand()
    return t^


def check_gpu_matmul(mut results: TensorTestResults) raises:
    if gpu_count() == 0:
        print("\nSkipped: GPU matmul (no GPU)")
        return
    print("\nTest: matmul on the GPU")
    # [m, n, k]: one element, sizes off the tiles and the 4-wide loads,
    # few rows, and a long k that splits.
    var shapes: List[List[Int]] = [
        [1, 1, 1],
        [5, 7, 3],
        [33, 65, 129],
        [130, 140, 150],
        # Large tiles with unaligned rows in both input layouts and C.
        [893, 895, 513],
        [16, 3000, 9],
        [7, 9, 20000],
    ]
    for s in shapes:
        var m = s[0]
        var n = s[1]
        var k = s[2]
        var a = _rand([m, k])
        var b = _rand([k, n])
        var bt = _rand([n, k])
        var at = _rand([k, m])
        var tag = String(" ", m, "x", n, "x", k)
        results.assert_close(
            _max_relative(matmul(a, b), matmul(a.gpu(), b.gpu())),
            0,
            "matmul" + tag,
            atol=1e-5,
        )
        results.assert_close(
            _max_relative(matmul_nt(a, bt), matmul_nt(a.gpu(), bt.gpu())),
            0,
            "matmul_nt" + tag,
            atol=1e-5,
        )
        var c = _rand([m, n])
        var cg = c.gpu()
        matmul_tn_into(c, at, b, accumulate=True)
        matmul_tn_into(cg, at.gpu(), b.gpu(), accumulate=True)
        results.assert_close(
            _max_relative(c, cg), 0, "matmul_tn accumulate" + tag, atol=1e-5
        )
    var v = _rand([300])
    var w = _rand([300])
    var mv = _rand([5, 300])
    var vm = _rand([300, 7])
    results.assert_close(
        _max_relative(matmul(v, w), matmul(v.gpu(), w.gpu())),
        0,
        "dot",
        atol=1e-5,
    )
    results.assert_close(
        _max_relative(matmul(mv, v), matmul(mv.gpu(), v.gpu())),
        0,
        "mat @ vec",
        atol=1e-5,
    )
    results.assert_close(
        _max_relative(matmul(v, vm), matmul(v.gpu(), vm.gpu())),
        0,
        "vec @ mat",
        atol=1e-5,
    )
    var x = _rand([2, 3, 17, 33])
    var y = _rand([2, 3, 33, 9])
    var y1 = _rand([33, 9])
    results.assert_close(
        _max_relative(matmul(x, y), matmul(x.gpu(), y.gpu())),
        0,
        "batched",
        atol=1e-5,
    )
    results.assert_close(
        _max_relative(matmul(x, y1), matmul(x.gpu(), y1.gpu())),
        0,
        "batched, one matrix",
        atol=1e-5,
    )
    var raised = False
    try:
        _ = matmul(x.gpu(), y)
    except:
        raised = True
    results.assert_close(Float64(Int(raised)), 1, "mixed devices refused")


def _all_equal(shape: List[Int], value: Float32) raises -> Tensor[F32]:
    var t = Tensor[F32](shape)
    for i in range(t.size):
        t.store(i, value)
    return t^


def _worst_error(got: Tensor[F32], want: Float64) raises -> Float64:
    """The largest |got - want| / want over the elements of a GPU tensor; 1
    for a NaN."""
    var back = got.cpu()
    var worst = 0.0
    for i in range(back.size):
        var d = abs(Float64(back.load(i)) - want) / want
        if not (d <= 1):
            return 1
        worst = max(worst, d)
    return worst


def check_gpu_long_sums(mut results: TensorTestResults) raises:
    if gpu_count() == 0:
        print("\nSkipped: long sums on the GPU (no GPU)")
        return
    print("\nTest: long sums in float32 on the GPU")
    # Equal elements round the same way at every add: as one sum per
    # thread over K = 4096 these products were off by 5e-5. K now runs in
    # slices of at most 512 terms, which are exact here, and so is their
    # sum. Every round has to agree: the slices of a tile wait for each
    # other, and one that read C too early would lose the slices before it.
    var e = Float32(77) / 256
    var want = 4096 * Float64(e) * Float64(e)
    var a = _all_equal([4096, 128], e).gpu()
    var b = _all_equal([4096, 784], e).gpu()
    var x = _all_equal([512, 4096], e).gpu()
    var y = _all_equal([4096, 512], e).gpu()
    var worst_tn = 0.0
    var worst = 0.0
    for _ in range(10):
        worst_tn = max(worst_tn, _worst_error(matmul_tn(a, b), want))
        worst = max(worst, _worst_error(matmul(x, y), want))
    results.assert_close(
        Float64(Int(worst_tn <= 1e-6)),
        1,
        String("matmul_tn 128 x 784 with K = 4096 (", worst_tn, ")"),
    )
    results.assert_close(
        Float64(Int(worst <= 1e-6)),
        1,
        String("matmul 512 x 512 with K = 4096 (", worst, ")"),
    )
    # Random products in ordered slices against the CPU, [m, n, k]: K off
    # the slices and the tiles, few rows, and C off the tiles.
    var shapes: List[List[Int]] = [
        [512, 512, 2048],
        [448, 448, 3072],
        [513, 511, 2049],
        [128, 784, 4096],
        [120, 300, 4099],
        [250, 250, 3001],
        [64, 2048, 4096],
        [300, 250, 1024],
    ]
    for s in shapes:
        var m = s[0]
        var n = s[1]
        var k = s[2]
        var p = _rand([m, k])
        var q = _rand([k, n])
        var pt = _rand([k, m])
        var tag = String(" ", m, "x", n, "x", k)
        results.assert_close(
            _max_relative(matmul(p, q), matmul(p.gpu(), q.gpu())),
            0,
            "matmul in slices" + tag,
            atol=1e-5,
        )
        var c = _rand([m, n])
        var cg = c.gpu()
        matmul_tn_into(c, pt, q, accumulate=True)
        matmul_tn_into(cg, pt.gpu(), q.gpu(), accumulate=True)
        results.assert_close(
            _max_relative(c, cg),
            0,
            "matmul_tn accumulate in slices" + tag,
            atol=1e-5,
        )
    # Each product of a batch has its own locks.
    var u = _rand([3, 120, 1100])
    var v = _rand([3, 1100, 250])
    results.assert_close(
        _max_relative(matmul(u, v), matmul(u.gpu(), v.gpu())),
        0,
        "batched in slices",
        atol=1e-5,
    )


def check_precision_setting(mut results: TensorTestResults) raises:
    print("\nTest: float32 matmul precision")
    results.assert_close(
        Float64(Int(get_float32_matmul_precision() == "highest")),
        1,
        "highest by default",
    )
    set_float32_matmul_precision("medium")
    results.assert_close(
        Float64(Int(get_float32_matmul_precision() == "high")),
        1,
        "medium reads back as high",
    )
    set_float32_matmul_precision("highest")
    var raised = False
    try:
        set_float32_matmul_precision("low")
    except:
        raised = True
    results.assert_close(Float64(Int(raised)), 1, "unknown precision refused")


def check_gpu_tf32(mut results: TensorTestResults) raises:
    if gpu_count() == 0:
        print("\nSkipped: TF32 matmul (no GPU)")
        return
    print("\nTest: TF32 matmul on the GPU")
    set_float32_matmul_precision("high")
    # [m, n, k], one per branch of the tile choice: 128 x 128 tiles, 64 x 64
    # without and with a split, 32 x 32 split, long K on 32 x 64 tiles;
    # sizes off the tiles, and odd K, which copies element by element.
    var shapes: List[List[Int]] = [
        [300, 260, 600],
        # A full wave and a partial second wave on a 36-SM GPU.
        [768, 768, 512],
        [816, 816, 512],
        [256, 1000, 64],
        [256, 128, 3136],
        [64, 128, 3136],
        [128, 64, 4096],
        [64, 128, 784],
        [7, 9, 20000],
        [33, 65, 129],
        [5, 7, 3],
        [16, 3000, 9],
    ]
    for s in shapes:
        var m = s[0]
        var n = s[1]
        var k = s[2]
        var a = _rand([m, k])
        var b = _rand([k, n])
        var bt = _rand([n, k])
        var at = _rand([k, m])
        var tag = String(" ", m, "x", n, "x", k)
        # Inputs rounded to 10 bits of mantissa: about 1e-4 relative.
        results.assert_close(
            _max_relative(matmul(a, b), matmul(a.gpu(), b.gpu())),
            0,
            "tf32 matmul" + tag,
            atol=2e-3,
        )
        results.assert_close(
            _max_relative(matmul_nt(a, bt), matmul_nt(a.gpu(), bt.gpu())),
            0,
            "tf32 matmul_nt" + tag,
            atol=2e-3,
        )
        var c = _rand([m, n])
        var cg = c.gpu()
        matmul_tn_into(c, at, b, accumulate=True)
        matmul_tn_into(cg, at.gpu(), b.gpu(), accumulate=True)
        results.assert_close(
            _max_relative(c, cg),
            0,
            "tf32 matmul_tn accumulate" + tag,
            atol=2e-3,
        )
    var x = _rand([2, 3, 17, 33])
    var y = _rand([2, 3, 33, 9])
    results.assert_close(
        _max_relative(matmul(x, y), matmul(x.gpu(), y.gpu())),
        0,
        "tf32 batched",
        atol=2e-3,
    )

    # A split K adds its partial products in a fixed order, whichever
    # block finishes a tile last: two runs give the same bits.
    var la = _rand([64, 3136]).gpu()
    var lb = _rand([3136, 128]).gpu()
    var first = matmul(la, lb).cpu()
    var second = matmul(la, lb).cpu()
    var same = True
    for i in range(first.size):
        if first.load(i) != second.load(i):
            same = False
    results.assert_close(Float64(Int(same)), 1, "split K deterministic")

    # 1 + 3/4 of a TF32 place rounds up to 1 + 2^-10, to nearest; dropping
    # the low bits would give 1. A sum of 8 such products is then exactly
    # 8 (1 + 2^-10); in float32 it would be 8 (1 + 3 * 2^-12).
    var near = Tensor[F32]([32, 8])
    var ones = Tensor[F32]([8, 32])
    for i in range(256):
        near.store(i, Float32(1.0 + 3.0 / 4096.0))
        ones.store(i, 1.0)
    var r = matmul(near.gpu(), ones.gpu()).cpu()
    results.assert_close(
        Float64(r.load(0)), 8.0 * (1.0 + 1.0 / 1024.0), "tf32 rounds to nearest"
    )

    # NaN and infinity reach the results they touch, and only those.
    var inf = Float32.MAX * 2
    var p = _rand([40, 50])
    p.store(0, inf)  # row 0
    p.store(50, inf - inf)  # row 1: NaN
    var q = matmul(p.gpu(), _rand([50, 30]).gpu()).cpu()
    results.assert_close(Float64(Int(isinf(q.load(0)))), 1, "inf kept")
    results.assert_close(Float64(Int(isnan(q.load(30)))), 1, "NaN kept")
    results.assert_close(
        Float64(Int(not isnan(q.load(60)) and not isinf(q.load(60)))),
        1,
        "other rows finite",
    )

    # A convolution forward pass with K = 48 x 9 >= 256 runs on tensor
    # cores, with a bias and stride 2, sizes off the tiles.
    var cx = _rand([2, 48, 31, 29])
    var cw = _rand([40, 48, 3, 3])
    var cb = _rand([40])
    results.assert_close(
        _max_relative(
            conv2d(cx, cw, cb, stride=2, padding=1),
            conv2d(cx.gpu(), cw.gpu(), cb.gpu(), stride=2, padding=1),
        ),
        0,
        "tf32 conv2d",
        atol=2e-3,
    )
    set_float32_matmul_precision("highest")


def check_gpu_conv(mut results: TensorTestResults) raises:
    if gpu_count() == 0:
        print("\nSkipped: GPU convolution (no GPU)")
        return
    print("\nTest: convolution on the GPU")
    # [batch, channels, height, width, out channels, kernel, stride,
    # padding]: one input channel, stride 2 without padding, a 5x5 kernel
    # with odd sizes, a 1x1 kernel, and 4-wide planes.
    var cases: List[List[Int]] = [
        [2, 1, 12, 12, 8, 3, 1, 1],
        [2, 3, 9, 7, 5, 3, 2, 0],
        [3, 4, 11, 13, 6, 5, 2, 2],
        [1, 2, 5, 5, 3, 1, 1, 0],
        [2, 8, 8, 8, 16, 3, 1, 1],
    ]
    for c in cases:
        var x = _rand([c[0], c[1], c[2], c[3]])
        var w = _rand([c[4], c[1], c[5], c[5]])
        var b = _rand([c[4]])
        var tag = String(
            " ",
            c[1],
            "x",
            c[2],
            "x",
            c[3],
            " k=",
            c[5],
            " s=",
            c[6],
            " p=",
            c[7],
        )
        var y = conv2d(x, w, b, stride=c[6], padding=c[7])
        results.assert_close(
            _max_relative(
                y, conv2d(x.gpu(), w.gpu(), b.gpu(), stride=c[6], padding=c[7])
            ),
            0,
            "conv2d" + tag,
            atol=1e-5,
        )
        var g = conv_geometry(x, w, c[6], c[7])
        var dy = _rand(y.layout.shape)
        results.assert_close(
            _max_relative(
                conv2d_input_grad(dy, w, g),
                conv2d_input_grad(dy.gpu(), w.gpu(), g),
            ),
            0,
            "conv2d_input_grad" + tag,
            atol=1e-5,
        )
        var dw = _rand(w.layout.shape)
        var dwg = dw.gpu()
        conv2d_weight_grad(dw, x, dy, g, accumulate=True)
        conv2d_weight_grad(dwg, x.gpu(), dy.gpu(), g, accumulate=True)
        results.assert_close(
            _max_relative(dw, dwg), 0, "conv2d_weight_grad" + tag, atol=1e-5
        )
        results.assert_close(
            _max_relative(channel_sums(dy), channel_sums(dy.gpu())),
            0,
            "channel_sums" + tag,
            atol=1e-5,
        )
    var raised = False
    try:
        _ = conv2d(_rand([1, 1, 5, 5]).gpu(), _rand([2, 1, 3, 3]))
    except:
        raised = True
    results.assert_close(Float64(Int(raised)), 1, "mixed devices refused")


def device_test() raises:
    var results = TensorTestResults()
    check_device_type(results)
    check_cpu_tensors(results)
    check_gpu_tensors(results)
    check_batch_copies(results)
    check_gpu_elementwise(results)
    check_tanh(results)
    check_sigmoid(results)
    check_gpu_reductions(results)
    check_gpu_pooling(results)
    check_gpu_matmul(results)
    check_gpu_long_sums(results)
    check_precision_setting(results)
    check_gpu_tf32(results)
    check_gpu_bfloat16(results)
    check_gpu_conv(results)
    check_gpu_channel_sums(results)
    results.print_summary()
    if results.failed > 0:
        raise Error(String(results.failed) + " device checks failed")
