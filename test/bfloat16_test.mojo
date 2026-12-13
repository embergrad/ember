"""bfloat16 on both devices against the same work in float32: products and
channel sums on the CPU, every tape operation, and optimizers that step
bfloat16 parameters."""

from std.math import isnan
import std.random as random

from ember import Device, Tensor, gpu_count, matmul
import ember.autograd as ag
from ember.autograd import Tape, Value
from ember.nn import Linear, ParamRef
from ember.ops import matmul_nt, matmul_tn
from ember.ops.conv import (
    channel_sums,
    conv2d,
    conv2d_input_grad,
    conv2d_weight_grad,
    conv_geometry,
)
from ember.optim import SGD, Adam
from test.utils.test_results import TensorTestResults

comptime F32 = DType.float32
comptime BF16 = DType.bfloat16


def _values(
    shape: List[Int], seed: Int, scale: Float32 = 1
) raises -> Tensor[F32]:
    """Random values in [-scale, scale) that bfloat16 holds exactly."""
    random.seed(seed)
    var t = Tensor[F32](shape)
    t.rand()
    for i in range(t.size):
        t.store(i, (t.load(i) * 2 - 1) * scale)
    return t.cast[BF16]().cast[F32]()


def _max_diff(a: Tensor[F32], b: Tensor[F32]) raises -> Float64:
    """The largest |a - b| over the largest |a|: the gradients of a mean
    are small, and a difference measured against 1 would hide a wrong one.
    1e300 if the shapes differ or an element is not a number (`max` drops
    a NaN)."""
    if a.layout.shape != b.layout.shape:
        return 1e300
    var worst = 0.0
    var largest = 1e-30
    for i in range(a.size):
        var x = Float64(a.load(i))
        var d = abs(x - Float64(b.load(i)))
        if isnan(d):
            return 1e300
        worst = max(worst, d)
        largest = max(largest, abs(x))
    return worst / largest


def _within(
    mut results: TensorTestResults,
    a: Tensor[F32],
    b: Tensor[F32],
    tol: Float64,
    name: String,
) raises:
    var d = _max_diff(a, b)
    results.assert_close(
        Float64(Int(d <= tol)), 1, name + " (" + String(d) + ")"
    )


def _beyond_ulps(
    got: Tensor[F32], want: Tensor[F32], ulps: Float64, slack: Float64
) raises -> Int:
    """How many elements of `got` are further from `want` than `ulps` units
    in the last place of bfloat16, 2^-7 of the value at most, plus `slack`."""
    if got.layout.shape != want.layout.shape:
        return want.size + 1
    var bad = 0
    for i in range(want.size):
        var w = Float64(want.load(i))
        if not (abs(Float64(got.load(i)) - w) <= ulps * abs(w) / 128 + slack):
            bad += 1
    return bad


# ===----------------------------------------------------------------------=== #
# Products and channel sums on the CPU
# ===----------------------------------------------------------------------=== #


def check_cpu_products(mut results: TensorTestResults) raises:
    print("\nTest: bfloat16 matmul on the CPU")
    # [m, n, k]: few rows (summed row by row), the blocked product, sizes
    # off the vectors, and a long K. The products are summed in float32 and
    # rounded once: half a unit in the last place from the float32 product.
    var shapes: List[List[Int]] = [
        [1, 1, 1],
        [3, 40, 300],
        [5, 7, 3],
        [33, 65, 129],
        [96, 80, 200],
        [8, 8, 30000],
    ]
    for s in shapes:
        var m = s[0]
        var n = s[1]
        var k = s[2]
        var a = _values([m, k], 1)
        var b = _values([k, n], 2)
        var bt = _values([n, k], 3)
        var at = _values([k, m], 4)
        var tag = String(m, " x ", n, " x ", k)
        var slack = 1e-7 * Float64(k) + 1e-6
        results.assert_close(
            Float64(
                _beyond_ulps(
                    matmul(a.cast[BF16](), b.cast[BF16]()).cast[F32](),
                    matmul(a, b),
                    0.525,
                    slack,
                )
            ),
            0,
            "bfloat16 matmul " + tag,
        )
        results.assert_close(
            Float64(
                _beyond_ulps(
                    matmul_nt(a.cast[BF16](), bt.cast[BF16]()).cast[F32](),
                    matmul_nt(a, bt),
                    0.525,
                    slack,
                )
            ),
            0,
            "bfloat16 matmul_nt " + tag,
        )
        results.assert_close(
            Float64(
                _beyond_ulps(
                    matmul_tn(at.cast[BF16](), b.cast[BF16]()).cast[F32](),
                    matmul_tn(at, b),
                    0.525,
                    slack,
                )
            ),
            0,
            "bfloat16 matmul_tn " + tag,
        )


def check_cpu_vectors(mut results: TensorTestResults) raises:
    print("\nTest: bfloat16 vector products on the CPU")
    # Same-sign elements: summed in bfloat16, a dot product stops growing
    # at 256 times its terms, and 100,000 quarters came to 64.
    var half = Tensor[F32]([100000])
    for i in range(half.size):
        half.store(i, 0.5)
    var dot = matmul(half.cast[BF16](), half.cast[BF16]()).cast[F32]()
    results.assert_close(
        Float64(_beyond_ulps(dot, matmul(half, half), 0.525, 0)),
        0,
        String("dot product of 100000 halves (", dot.load(0), ")"),
    )
    # Row by row, and above 4M elements through the blocked product.
    var shapes: List[List[Int]] = [[8, 50000], [50, 100000]]
    for s in shapes:
        var a = _values([s[0], s[1]], 6)
        for i in range(a.size):
            a.store(i, abs(a.load(i)))
        var x = Tensor[F32]([s[1]])
        for i in range(x.size):
            x.store(i, 0.5)
        results.assert_close(
            Float64(
                _beyond_ulps(
                    matmul(a.cast[BF16](), x.cast[BF16]()).cast[F32](),
                    matmul(a, x),
                    0.525,
                    1e-2,
                )
            ),
            0,
            String("matrix-vector product, ", s[0], " x ", s[1]),
        )


def _conv_grads[dtype: DType](device: Device) raises -> List[Tensor[F32]]:
    """The gradients of the mean of a convolution of 256 images of halves:
    weight, bias and input."""
    var tape = Tape[dtype]()
    var halves = Tensor[F32]([256, 1, 28, 28])
    for i in range(halves.size):
        halves.store(i, 0.5)
    var x = tape.leaf(halves.cast[dtype]().to(device))
    var w = tape.leaf(_values([32, 1, 3, 3], 7).cast[dtype]().to(device))
    var b = tape.leaf(_values([32], 8).cast[dtype]().to(device))
    tape.backward(ag.mean(tape, ag.conv2d(tape, x, w, b, padding=1)))
    var out = List[Tensor[F32]]()
    out.append(tape.grad(w).cpu().cast[F32]())
    out.append(tape.grad(b).cpu().cast[F32]())
    out.append(tape.grad(x).cpu().cast[F32]())
    return out^


def check_conv_sums(mut results: TensorTestResults) raises:
    print("\nTest: bfloat16 convolution gradients of a batch")
    # The gradients of a batch are sums of 200,704 equal terms here. On the
    # CPU they were added in bfloat16, rounded at every add, and the bias
    # gradient came out 10% short; in float32 they are rounded once.
    var f32 = _conv_grads[F32](Device.cpu())
    var parts = ["weight", "bias", "input"]
    var devices: List[Device] = [Device.cpu()]
    if gpu_count() > 0:
        devices.append(Device.gpu())
    for device in devices:
        var place = String("CPU") if device == Device.cpu() else String("GPU")
        var got = _conv_grads[BF16](device)
        for i in range(3):
            _within(
                results,
                f32[i],
                got[i],
                0.006,
                parts[i] + " gradient on the " + place,
            )


def _absolute(t: Tensor[F32]) raises -> Tensor[F32]:
    var out = Tensor[F32](t.layout.shape.copy())
    for i in range(t.size):
        out.store(i, abs(t.load(i)))
    return out^


def _beyond_sum(
    got: Tensor[BF16], want: Tensor[F32], terms: Tensor[F32]
) raises -> Int:
    """How many elements of `got` are further from the float32 sums `want`
    than a bfloat16 rounding (half a unit in the last place, with a little
    room) and the float32 noise of a sum in another order. `terms` holds
    the sums of the absolute terms, which bound that noise."""
    var g = got.cpu().cast[F32]()
    if g.layout.shape != want.layout.shape:
        return want.size + 1
    var bad = 0
    for i in range(want.size):
        var w = Float64(want.load(i))
        var room = abs(w) / 250 + Float64(terms.load(i)) * 4e-6 + 1e-30
        if not (abs(Float64(g.load(i)) - w) <= room):
            bad += 1
    return bad


def check_gpu_conv_passes(mut results: TensorTestResults) raises:
    print("\nTest: bfloat16 convolution passes on the GPU")
    if gpu_count() == 0:
        return
    # [batch, channels, height, width, filters, kernel height, padding],
    # optionally followed by kernel width (default 3) and stride (default 1).
    # The first rows are the CNN layers in the benchmarks. Other cases
    # cover positions per row that are not a
    # multiple of 8, channel counts that are not, each padding, kernels
    # that are not square, more filters than one tile, an input of one
    # element, and few channels (the direct gradient kernels). The last
    # three 3-wide cases take the wide forward tile and rows that a tile of the weight
    # gradient does not cover whole. The 5 x 5 cases exercise aligned
    # loads, masked tails, padding on both edges and split reductions.
    var shapes: List[List[Int]] = [
        [64, 32, 14, 14, 64, 3, 1],
        [8, 16, 64, 64, 32, 3, 1],
        [8, 32, 32, 32, 64, 3, 1],
        [4, 1, 28, 28, 32, 3, 1],
        [2, 3, 20, 20, 16, 3, 1],
        [2, 4, 12, 12, 8, 3, 1],
        [2, 2, 9, 9, 8, 2, 1],
        [3, 8, 9, 11, 16, 3, 0],
        [3, 8, 9, 11, 16, 3, 2],
        [2, 5, 7, 13, 7, 3, 1],
        [2, 12, 17, 8, 20, 3, 1],
        [1, 6, 3, 3, 3, 3, 0],
        [2, 8, 10, 16, 8, 1, 0],
        [2, 8, 10, 16, 8, 2, 1],
        [2, 7, 12, 30, 70, 5, 2],
        [1, 40, 6, 40, 130, 3, 1],
        [1, 16, 1, 1, 16, 3, 1],
        [1, 9, 33, 65, 17, 3, 1],
        [9, 16, 64, 64, 32, 3, 1],
        [3, 20, 10, 72, 40, 3, 1],
        [2, 8, 12, 40, 24, 3, 0],
        [64, 32, 14, 14, 64, 5, 2, 5],
        [4, 16, 16, 16, 32, 5, 2, 5],
        [3, 9, 11, 13, 17, 5, 1, 5],
        [2, 7, 9, 12, 65, 5, 0, 5],
        [1, 3, 5, 5, 6, 5, 0, 5],
        [1, 1, 1, 1, 1, 5, 2, 5],
        [2, 8, 7, 15, 16, 5, 2, 5],
        # Packed weight rows, one input channel and a partial second tile.
        [4, 1, 28, 28, 32, 5, 2, 5],
        [2, 5, 12, 17, 33, 5, 1, 5],
        # Flipped 5 x 5 weights need four or three zeros on the left.
        # Include a single output pixel and a partial second tile of dx.
        [2, 5, 5, 5, 3, 5, 0, 5],
        [2, 33, 8, 13, 7, 5, 0, 5],
        [2, 9, 3, 11, 5, 5, 1, 5],
        [1, 8, 1, 1, 9, 5, 2, 5],
        # Wider padding and a non-square kernel keep the float32 fallback.
        [2, 5, 9, 8, 11, 5, 3, 5],
        [2, 7, 8, 9, 13, 3, 1, 5],
        # Pointwise rows, including image planes ending mid-word.
        [64, 32, 14, 14, 64, 1, 0, 1],
        [2, 7, 9, 11, 33, 1, 0, 1],
        [2, 3, 1, 1, 5, 1, 0, 1],
        [4, 16, 8, 16, 32, 1, 0, 1],
        # Even and odd starts for the 17-element stride-two windows.
        [64, 32, 14, 14, 64, 3, 1, 3, 2],
        [4, 32, 16, 16, 64, 3, 1, 3, 2],
        [3, 7, 9, 17, 15, 3, 0, 3, 2],
        [2, 8, 19, 21, 33, 3, 1, 3, 2],
        [1, 1, 1, 1, 1, 3, 1, 3, 2],
        [2, 4, 3, 3, 7, 3, 0, 3, 2],
    ]
    var gpu = Device.gpu()
    var seed = 100
    for s in shapes:
        var pad = s[6]
        var stride = s[8] if len(s) > 8 else 1
        var kw = s[7] if len(s) > 7 else 3
        var x = _values([s[0], s[1], s[2], s[3]], seed)
        var w = _values([s[4], s[1], s[5], kw], seed + 1)
        var b = _values([s[4]], seed + 2)
        var g = conv_geometry(x, w, stride, pad)
        var dy = _values([s[0], s[4], g.out_h(), g.out_w()], seed + 3)
        var dw0 = _values(w.layout.shape, seed + 4)
        seed += 5
        var ax = _absolute(x)
        var aw = _absolute(w)
        var ad = _absolute(dy)
        var gx = x.cast[BF16]().to(gpu)
        var gw = w.cast[BF16]().to(gpu)
        var gd = dy.cast[BF16]().to(gpu)
        var name = String(
            s[0],
            "x",
            s[1],
            "x",
            s[2],
            "x",
            s[3],
            " to ",
            s[4],
            " filters of ",
            s[5],
            "x",
            kw,
            ", stride ",
            stride,
            ", padding ",
            pad,
        )
        results.assert_close(
            Float64(
                _beyond_sum(
                    conv2d(
                        gx,
                        gw,
                        b.cast[BF16]().to(gpu),
                        stride=stride,
                        padding=pad,
                    ),
                    conv2d(x, w, b, stride=stride, padding=pad),
                    conv2d(ax, aw, _absolute(b), stride=stride, padding=pad),
                )
            ),
            0,
            "forward with bias, " + name,
        )
        results.assert_close(
            Float64(
                _beyond_sum(
                    conv2d(gx, gw, stride=stride, padding=pad),
                    conv2d(x, w, stride=stride, padding=pad),
                    conv2d(ax, aw, stride=stride, padding=pad),
                )
            ),
            0,
            "forward, " + name,
        )
        results.assert_close(
            Float64(
                _beyond_sum(
                    conv2d_input_grad(gd, gw, g),
                    conv2d_input_grad(dy, w, g),
                    conv2d_input_grad(ad, aw, g),
                )
            ),
            0,
            "input gradient, " + name,
        )
        var got = Tensor[BF16].uninitialized(w.layout.shape, gpu)
        conv2d_weight_grad(got, gx, gd, g, accumulate=False)
        var want = Tensor[F32](w.layout.shape)
        conv2d_weight_grad(want, x, dy, g, accumulate=False)
        var terms = Tensor[F32](w.layout.shape)
        conv2d_weight_grad(terms, ax, ad, g, accumulate=False)
        results.assert_close(
            Float64(_beyond_sum(got, want, terms)),
            0,
            "weight gradient, " + name,
        )
        var added = dw0.cast[BF16]().to(gpu)
        conv2d_weight_grad(added, gx, gd, g, accumulate=True)
        var want_added = dw0.cast[F32]()
        conv2d_weight_grad(want_added, x, dy, g, accumulate=True)
        for i in range(terms.size):
            terms.store(i, terms.load(i) + abs(dw0.load(i)))
        results.assert_close(
            Float64(_beyond_sum(added, want_added, terms)),
            0,
            "weight gradient added to a tensor, " + name,
        )


def check_batched_conv_gradients(mut results: TensorTestResults) raises:
    if gpu_count() == 0:
        return
    # Aligned and odd channel/plane strides. Request all three gradients
    # together so the batched product must coexist with the other passes.
    # Batch, channels, height, width, filters, kernel, stride, padding.
    var shapes: List[List[Int]] = [
        [3, 32, 16, 16, 64, 1, 1, 0],
        [2, 7, 11, 11, 13, 1, 1, 0],
        [3, 32, 14, 14, 64, 3, 2, 1],
        [2, 16, 16, 16, 32, 3, 2, 1],
        [2, 9, 10, 14, 17, 3, 2, 1],
        [1, 8, 2, 2, 16, 3, 2, 1],
        [2, 8, 10, 13, 16, 3, 2, 1],
        [2, 7, 12, 12, 16, 3, 2, 1],
        [2, 9, 11, 13, 17, 3, 2, 1],
        [4, 17, 15, 17, 33, 3, 2, 0],
        [1, 8, 8, 10, 16, 3, 2, 0],
        [2, 8, 1, 1, 16, 3, 2, 1],
        # All three 5 x 5 gradients together, including odd output widths.
        [3, 9, 13, 15, 17, 5, 1, 2],
        [2, 7, 7, 9, 11, 5, 1, 0],
        [2, 8, 8, 10, 9, 5, 1, 1],
    ]
    for s in shapes:
        var x = _values([s[0], s[1], s[2], s[3]], 101)
        var w = _values([s[4], s[1], s[5], s[5]], 102)
        var b = _values([s[4]], 103)
        var g = conv_geometry(x, w, s[6], s[7])
        var dy = _values([s[0], s[4], g.out_h(), g.out_w()], 104)
        var name = String(
            " for ", s[1], " channels, ", s[2], "x", s[3], ", stride ", s[6]
        )
        var tape = Tape[BF16]()
        var a = tape.leaf(x.cast[BF16]().gpu())
        var p = tape.leaf(w.cast[BF16]().gpu())
        var q = tape.leaf(b.cast[BF16]().gpu())
        var y = ag.conv2d(tape, a, p, q, stride=s[6], padding=s[7])
        var d = tape.input(dy.cast[BF16]().gpu())
        tape.backward(ag.sum(tape, ag.mul(tape, y, d)))
        results.assert_close(
            Float64(
                _beyond_sum(
                    tape.grad(a),
                    conv2d_input_grad(dy, w, g),
                    conv2d_input_grad(_absolute(dy), _absolute(w), g),
                )
            ),
            0,
            "input gradient" + name,
        )
        var dw = Tensor[F32](w.layout.shape)
        var terms = Tensor[F32](w.layout.shape)
        conv2d_weight_grad(dw, x, dy, g, accumulate=False)
        conv2d_weight_grad(
            terms, _absolute(x), _absolute(dy), g, accumulate=False
        )
        results.assert_close(
            Float64(_beyond_sum(tape.grad(p), dw, terms)),
            0,
            "weight gradient" + name,
        )
        results.assert_close(
            Float64(
                _beyond_sum(
                    tape.grad(q), channel_sums(dy), channel_sums(_absolute(dy))
                )
            ),
            0,
            "bias gradient" + name,
        )


def check_channel_sums(mut results: TensorTestResults) raises:
    print("\nTest: bfloat16 channel sums")
    # A bfloat16 sum stops growing at 256 times its elements: 200,704
    # halves came to 4,224 on the CPU. Summed in float32, they are exact.
    var halves = Tensor[F32]([256, 3, 28, 28])
    for i in range(halves.size):
        halves.store(i, 0.5)
    var mixed = _values([9, 5, 13, 13], 5)
    var devices: List[Device] = [Device.cpu()]
    if gpu_count() > 0:
        devices.append(Device.gpu())
    for device in devices:
        var place = String("CPU") if device == Device.cpu() else String("GPU")
        var sums = channel_sums(halves.cast[BF16]().to(device)).cpu()
        var wrong = 0
        for c in range(3):
            if Float64(sums.load(c)) != 100352:
                wrong += 1
        results.assert_close(
            Float64(wrong), 0, "sums of 200,704 halves on the " + place
        )
        # Mixed signs: half a unit in the last place from the float32 sums.
        results.assert_close(
            Float64(
                _beyond_ulps(
                    channel_sums(mixed.cast[BF16]().to(device))
                    .cpu()
                    .cast[F32](),
                    channel_sums(mixed),
                    0.525,
                    1e-4,
                )
            ),
            0,
            "sums of mixed signs on the " + place,
        )


# ===----------------------------------------------------------------------=== #
# Tape operations
# ===----------------------------------------------------------------------=== #

comptime OPS = 7
# Every result is rounded to 8 bits, 0.002 of its size, and a gradient is
# several results deep: the largest difference here is 0.0086 of the
# largest element.
comptime TOL = 0.025


def _grads[dtype: DType](device: Device, op: Int) raises -> List[Tensor[F32]]:
    """The loss of operation `op` on fixed inputs and two of its gradients,
    computed in `dtype` on `device`."""

    def leaf(
        mut tape: Tape[dtype],
        shape: List[Int],
        seed: Int,
        scale: Float32 = 1,
    ) raises {imm device} -> Value:
        return tape.leaf(_values(shape, seed, scale).cast[dtype]().to(device))

    var tape = Tape[dtype]()
    var a = leaf(tape, [6, 5], 1)
    var b = leaf(tape, [6, 5], 2)
    var loss: Value
    var g1 = a
    var g2 = b
    if op == 0:
        loss = ag.sum(tape, ag.mul(tape, ag.add(tape, a, b), b))
    elif op == 1:
        g2 = leaf(tape, [5], 3)
        loss = ag.mean(tape, ag.sigmoid(tape, ag.add(tape, a, g2)))
    elif op == 2:
        loss = ag.mse(tape, ag.tanh(tape, a), b)
    elif op == 3:
        var h = ag.relu(tape, ag.reshape(tape, a, [3, 10]))
        loss = ag.sum(tape, ag.mul(tape, h, ag.reshape(tape, b, [3, 10])))
    elif op == 4:
        g2 = leaf(tape, [4, 5], 4)
        var bias = leaf(tape, [4], 5)
        var logits = ag.linear(tape, a, g2, bias)
        loss = ag.cross_entropy(tape, logits, [0, 3, 1, 2, 3, 0])
    else:
        var x = leaf(tape, [3, 2, 8, 8], 6)
        var w = leaf(tape, [4, 2, 3, 3], 7, 0.3)
        var bias = leaf(tape, [4], 8)
        var c = ag.conv2d(tape, x, w, bias, padding=1)
        loss = ag.mean(tape, ag.tanh(tape, ag.max_pool2d(tape, c, 2)))
        g1 = x if op == 5 else bias
        g2 = w
    tape.backward(loss)
    var out = List[Tensor[F32]]()
    out.append(tape[loss].cpu().cast[F32]())
    out.append(tape.grad(g1).cpu().cast[F32]())
    out.append(tape.grad(g2).cpu().cast[F32]())
    return out^


def check_tape_ops(mut results: TensorTestResults) raises:
    print("\nTest: tape operations in bfloat16")
    var names = [
        "add mul sum",
        "row add sigmoid mean",
        "tanh mse",
        "reshape relu",
        "linear cross_entropy",
        "conv pool tanh mean, input and weight",
        "conv pool tanh mean, bias and weight",
    ]
    var parts = ["loss", "first gradient", "second gradient"]
    for op in range(OPS):
        var f32 = _grads[F32](Device.cpu(), op)
        var cpu = _grads[BF16](Device.cpu(), op)
        for i in range(3):
            _within(
                results,
                f32[i],
                cpu[i],
                TOL,
                names[op] + ": " + parts[i] + " on the CPU",
            )
        if gpu_count() == 0:
            continue
        var gpu = _grads[BF16](Device.gpu(), op)
        for i in range(3):
            _within(
                results,
                f32[i],
                gpu[i],
                TOL,
                names[op] + ": " + parts[i] + " on the GPU",
            )
            _within(
                results,
                cpu[i],
                gpu[i],
                TOL,
                names[op] + ": " + parts[i] + ", GPU against CPU",
            )


# ===----------------------------------------------------------------------=== #
# Optimizers on bfloat16 parameters
# ===----------------------------------------------------------------------=== #

comptime OPT_STEPS = 50


def _stepped[dtype: DType](device: Device, adam: Bool) raises -> Tensor[F32]:
    """A weight after OPT_STEPS steps on a constant gradient."""
    random.seed(3)
    var layer = Linear[dtype](96, 20, device=device)
    layer.weight.value.copy_from(_values([20, 96], 21).cast[dtype]().to(device))
    var g = _values([20, 96], 22).cast[dtype]().to(device)
    var sgd = SGD[dtype](layer.parameters(), lr=1e-3)
    var opt = Adam[dtype](layer.parameters(), lr=1e-3)
    for _ in range(OPT_STEPS):
        layer.weight.grad.copy_from(g)
        ParamRef(layer.weight).set_has_grad(True)
        if adam:
            opt.step()
        else:
            sgd.step()
    return layer.weight.value.cpu().cast[F32]()


def check_optimizers(mut results: TensorTestResults) raises:
    print("\nTest: optimizers on bfloat16 parameters")
    var start = _values([20, 96], 21)
    var devices: List[Device] = [Device.cpu()]
    if gpu_count() > 0:
        devices.append(Device.gpu())
    for adam in [False, True]:
        var name = String("Adam") if adam else String("SGD")
        # A step of 0.001 is under half a unit in the last place of most of
        # these weights: stepped in bfloat16 itself they would stay where
        # they are. The optimizer steps a float32 copy and rounds it, so the
        # weights are the float32 run, rounded.
        var want = _stepped[F32](Device.cpu(), adam).cast[BF16]().cast[F32]()
        for device in devices:
            var place = String("CPU") if device == Device.cpu() else String(
                "GPU"
            )
            var got = _stepped[BF16](device, adam)
            results.assert_close(
                Float64(_beyond_ulps(got, want, 1.01, 0)),
                0,
                name + " on the " + place + ": within a unit of float32's",
            )
            var differ = _beyond_ulps(got, want, 0, 0)
            results.assert_close(
                Float64(Int(differ * 100 <= want.size)),
                1,
                String(
                    name, " on the ", place, ": ", differ, " weights differ"
                ),
            )
            var still = _beyond_ulps(got, start, 0, 0)
            results.assert_close(
                Float64(Int(still * 2 >= want.size)),
                1,
                String(name, " on the ", place, ": ", still, " weights moved"),
            )


def bfloat16_test() raises:
    var results = TensorTestResults()
    check_cpu_products(results)
    check_cpu_vectors(results)
    check_channel_sums(results)
    check_conv_sums(results)
    check_gpu_conv_passes(results)
    check_batched_conv_gradients(results)
    check_tape_ops(results)
    check_optimizers(results)
    results.print_summary()
    if results.failed > 0:
        raise Error(String(results.failed) + " bfloat16 checks failed")
