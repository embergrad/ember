"""Tensors without elements on every path that rebuilds a pointer from an
address: fused formulas, in place and with several results, views and pinned
uploads. Mojo 1.3 aborts on a pointer made from address 0, so these must
neither crash nor write."""

from ember import Device, Tensor, gpu_count
import ember.ops as ops
from ember.ops import map, map_
from ember.tensor import PinnedBuffer, Stream
from test.utils.test_results import TensorTestResults

comptime F = DType.float32
comptime T = Tensor[F]


def _double[d: DType, w: Int](x: SIMD[d, w]) -> SIMD[d, w]:
    return x * 2


def _add[d: DType, w: Int](a: SIMD[d, w], b: SIMD[d, w]) -> SIMD[d, w]:
    return a + b


def _fma[
    d: DType, w: Int
](a: SIMD[d, w], b: SIMD[d, w], c: SIMD[d, w]) -> SIMD[d, w]:
    return a * b + c


def _cross[
    d: DType, w: Int
](a: SIMD[d, w], b: SIMD[d, w]) -> Tuple[SIMD[d, w], SIMD[d, w]]:
    return (b * 2, a + b)


def _check(
    mut results: TensorTestResults, device: Device, shape: List[Int]
) raises:
    var tag = String(" ", shape, " on ", device)
    var a = T.zeros(shape, device)
    var b = T.zeros(shape, device)
    var c = T.zeros(shape, device)
    results.assert_close(Float64(a.size), 0, "no elements" + tag)
    results.assert_shape_equal(
        map[_double[F, ...]](a).layout.shape, shape, "map, one value" + tag
    )
    results.assert_shape_equal(
        map[_add[F, ...]](a, b).layout.shape, shape, "map, two values" + tag
    )
    results.assert_shape_equal(
        map[_add[F, ...]](a, Float32(1)).layout.shape,
        shape,
        "map, a scalar" + tag,
    )
    results.assert_shape_equal(
        map[_fma[F, ...]](a, b, c).layout.shape,
        shape,
        "map, three values" + tag,
    )
    var pair = map[_cross[F, ...]](a, b)
    results.assert_shape_equal(
        pair[1].layout.shape, shape, "map, two results" + tag
    )
    map_[_double[F, ...]](a)
    map_[_fma[F, ...]](a, b, c)
    map_[_cross[F, ...]](a, b)
    results.assert_shape_equal(a.layout.shape, shape, "map_ in place" + tag)
    results.assert_close(
        Float64(ops.sum(a).cpu().item()), 0, "sum of nothing" + tag
    )
    results.assert_shape_equal(
        (a * b + 1).cpu().layout.shape, shape, "operators" + tag
    )


def _check_view(mut results: TensorTestResults, device: Device) raises:
    """Views of no elements. `narrow` keeps the parent's address for an
    empty range instead of stepping one past the end, so these views point
    at the first element of their parent."""
    var tag = String(" on ", device)
    var host = T([2, 3], 5)
    var x = host.to(device)
    var tail = ops.narrow(x, 1, 3, 0)
    results.assert_shape_equal(
        map[_double[F, ...]](tail).layout.shape, [2, 0], "empty view" + tag
    )
    map_[_double[F, ...]](tail)
    results.assert_close(
        Float64(ops.sum(x).cpu().item()), 30, "the storage stays" + tag
    )
    # An empty view of a parent that starts two elements in.
    var line = T([6], 0)
    for i in range(6):
        line.store(i, Float32(i))
    var y = line.to(device)
    var parent = ops.narrow(y, 0, 2, 3)
    var child = ops.narrow(parent, 0, 3, 0)
    var size = 4  # bytes per element
    results.assert_close(
        Float64(Int(parent._gpu_ptr()) - Int(y._gpu_ptr())),
        Float64(2 * size),
        "parent starts two elements in" + tag,
    )
    results.assert_close(
        Float64(Int(child._gpu_ptr()) - Int(y._gpu_ptr())),
        Float64(2 * size),
        "an empty child keeps the parent's offset" + tag,
    )
    results.assert_shape_equal(
        map[_double[F, ...]](child).layout.shape, [0], "empty child" + tag
    )
    map_[_double[F, ...]](child)
    results.assert_close(
        Float64(ops.sum(y).cpu().item()), 15, "the parent stays" + tag
    )


def empty_test() raises:
    var results = TensorTestResults()
    var devices = List[Device]()
    devices.append(Device.cpu())
    if gpu_count() > 0:
        devices.append(Device.gpu())
    else:
        print("Skipped: empty tensors on the GPU (no GPU)")
    for device in devices:
        print("\nTest: empty tensors on", device)
        _check(results, device, [0])
        _check(results, device, [3, 0])
        _check(results, device, [0, 4, 2])
        _check_view(results, device)
    if gpu_count() > 0:
        var queue = Stream(Device.gpu())
        var dst = T.zeros([0], Device.gpu())
        var host = PinnedBuffer[F]([0], Device.gpu())
        var done = queue.copy_from_async(dst, host)
        done.synchronize()
        results.assert_shape_equal(dst.layout.shape, [0], "empty upload")
    results.print_summary()
    if results.failed > 0:
        raise Error(String(results.failed) + " empty tensor checks failed")
