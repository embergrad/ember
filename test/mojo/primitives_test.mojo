from ember import Device, Tensor, gpu_count
import ember.ops as ops
import ember.autograd as ag
from test.utils.test_results import TensorTestResults


def _check[d: DType](mut results: TensorTestResults, device: Device) raises:
    var a = ops.full[d]([2, 9], 2, device)
    var t = ag.Tape[d]()
    var x = t.leaf(a.view())
    var b = ag.scalar(t, x, 3)
    var m = ops.lt(a, t[b])
    var bits = ops.ones[DType.bool]([17], device)
    results.assert_close(Float64(bits.cast[d]().cpu().load(16)), 1, "bool fill")
    bits.fill(False)
    results.assert_close(Float64(bits.cast[d]().cpu().load(0)), 0, "bool clear")
    results.assert_close(Float64(m.cast[d]().cpu().load(8)), 1, "mask")
    var y = ag.where(t, m, ag.pow(t, x, b), x)
    t.backward(ag.sum(t, y))
    results.assert_close(Float64(t.grad(x).cpu().load(8)), 12, "power")

    var u = ag.Tape[d]()
    var left = u.leaf(a.view())
    var right = u.leaf(a.T())
    var product = ag.matmul(u, left, right)
    var parts = ag.split(u, product, 1)
    var joined = ag.stack(u, parts)
    u.backward(ag.sum(u, joined))
    results.assert_close(Float64(u.grad(left).cpu().load(0)), 4, "left")
    results.assert_close(Float64(u.grad(right).cpu().load(0)), 4, "right")

    var v = ag.Tape[d]()
    var w = v.leaf(a.view())
    var ids = ops.ones[DType.int64]([3], device)
    var selected = ag.index_select(v, w, 1, ids)
    var pair = ag.topk(v, selected, 2)
    v.backward(ag.sum(v, pair[0]))
    results.assert_close(Float64(v.grad(w).cpu().load(1)), 2, "repeated")
    results.assert_close(Float64(v.grad(w).cpu().load(0)), 0, "unused")
    results.assert_close(Float64(ops.one_hot(ids).cpu().load(1)), 1, "labels")


def primitives_test() raises:
    var results = TensorTestResults()
    _check[DType.float32](results, Device.cpu())
    _check[DType.bfloat16](results, Device.cpu())
    if gpu_count() > 0:
        _check[DType.float32](results, Device.gpu())
        _check[DType.bfloat16](results, Device.gpu())
    results.print_summary()
    if results.failed:
        raise Error("primitive checks failed")
