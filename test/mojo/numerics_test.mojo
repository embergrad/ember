from ember import Device, Tensor, gpu_count
import ember.ops as ops
from test.utils.test_results import TensorTestResults


def _check[
    d: DType
](mut results: TensorTestResults, device: Device, low: Int, high: Int) raises:
    var inf = Float64(1e300) * Float64(1e300)
    var a = Tensor[d]([9])
    a.store(0, Scalar[d](low - 1))
    a.store(1, Scalar[d](low))
    a.store(2, Scalar[d](high))
    a.store(3, Scalar[d](high + 1))
    a.store(4, Scalar[d](-inf))
    a.store(5, Scalar[d](inf))
    a.store(6, Scalar[d](0))
    a.store(7, Scalar[d](1))
    a.store(8, Scalar[d](inf - inf))
    var x = a.to(device)
    var y = ops.exp(x).cpu()
    var name = String(d, " on ", device, " ")
    results.assert_close(Float64(y.load(0)), 0, name + "underflow", atol=0)
    results.assert_close(1.0 if y.load(1) > 0 else 0.0, 1, name + "subnormal")
    results.assert_close(
        1.0 if Float64(y.load(2)) < inf else 0.0, 1, name + "finite"
    )
    results.assert_close(
        1.0 if Float64(y.load(3)) == inf else 0.0, 1, name + "overflow"
    )
    results.assert_close(Float64(y.load(4)), 0, name + "exp(-inf)", atol=0)
    results.assert_close(
        1.0 if Float64(y.load(5)) == inf else 0.0, 1, name + "exp(inf)"
    )
    results.assert_close(Float64(y.load(6)), 1, name + "exp(0)")
    results.assert_close(Float64(ops.log(x).cpu().load(7)), 0, name + "log(1)")
    results.assert_close(
        1.0 if y.load(8) != y.load(8) else 0.0, 1, name + "exp(NaN)"
    )
    var unequal = ops.not_equal(x, x).cpu()
    results.assert_close(
        1.0 if unequal.load(8) else 0.0, 1, name + "NaN inequality"
    )


def numerics_test() raises:
    var results = TensorTestResults()
    var devices: List[Device] = [Device.cpu()]
    if gpu_count() > 0:
        devices.append(Device.gpu())
    for dev in devices:
        _check[DType.float32](results, dev, -103, 88)
        _check[DType.float64](results, dev, -745, 709)
        _check[DType.bfloat16](results, dev, -92, 88)
    results.print_summary()
    if results.failed:
        raise Error("numerical checks failed")
