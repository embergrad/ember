from ember import Device, Tensor, gpu_count
import ember.ops as ops
import ember.autograd as ag
from test.utils.test_results import TensorTestResults

comptime F = DType.float32
comptime T = Tensor[F]


def _check(mut results: TensorTestResults, device: Device) raises:
    var host = T(2, 3)
    for i in range(6):
        host.store(i, Float32(i + 1))
    var a = host.to(device)
    var row = a.slice(0, 0, 1, 3)
    var view = row.expand([4, -1])
    results.assert_close(Float64(view.layout.strides[0]), 0, "zero stride")
    results.assert_close(
        Float64(ops.sum_to_shape(view, [3]).cpu().load(2)), 12, "sum to row"
    )
    results.assert_close(
        Float64(ops.sum(a, dims=[-1, 0], keepdim=True).cpu().item()),
        21,
        "all axes",
    )
    results.assert_close(Float64(ops.mean(a, -1).cpu().load(1)), 5, "row mean")
    results.assert_close(Float64(ops.min(a, 0).cpu().load(1)), 2, "column min")
    results.assert_close(Float64(ops.max(a, 0).cpu().load(1)), 5, "column max")
    results.assert_close(Float64(ops.argmax(a).cpu().item()), 5, "flat argmax")
    results.assert_close(
        Float64(ops.variance(a, 1).cpu().load(0)), 1, "variance"
    )
    results.assert_close(Float64(ops.stddev(a, 1).cpu().load(0)), 1, "std")
    results.assert_close(Float64((a * row).cpu().load(5)), 18, "broadcast mul")
    var rejected = False
    try:
        view.copy_from(T([4, 3], 8).to(device))
    except:
        rejected = True
    results.assert_close(Float64(rejected), 1, "overlapping write")
    results.assert_close(Float64(row.cpu().load(0)), 1, "unchanged")
    var tape = ag.Tape[F]()
    var x = tape.leaf(a.view())
    var y = tape.leaf(row.view())
    var z = ag.mul(tape, x, y)
    var loss = ag.sum(tape, ag.mean(tape, z, 1))
    tape.backward(loss)
    results.assert_close(
        Float64(tape.grad(y).cpu().load(2)), 3, "broadcast gradient"
    )
    results.assert_close(
        Float64(tape.grad(x).cpu().load(2)), 1, "axis gradient"
    )


def reductions_test() raises:
    var results = TensorTestResults()
    _check(results, Device.cpu())
    if gpu_count() > 0:
        _check(results, Device.gpu())
    results.print_summary()
    if results.failed:
        raise Error("reduction checks failed")
