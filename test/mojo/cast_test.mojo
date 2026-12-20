"""Float-to-bool casts follow PyTorch on every compiler: NaN, infinities and
nonzero values are True, +0.0 and -0.0 are False, in SIMD bodies and scalar
tails on the CPU and the GPU."""

from std.math import inf, nan

from ember import Device, Tensor, gpu_count
from test.utils.test_results import TensorTestResults


def _value[dtype: DType](k: Int) -> Scalar[dtype]:
    """The k-th value of a repeating pattern of eight."""
    var j = k % 8
    if j == 0:
        return nan[dtype]()
    if j == 1:
        return Scalar[dtype](-0.0)
    if j == 2:
        return Scalar[dtype](0.0)
    if j == 3:
        return inf[dtype]()
    if j == 4:
        return -inf[dtype]()
    if j == 5:
        return Scalar[dtype](1e-30)
    if j == 6:
        return Scalar[dtype](-2.5)
    return Scalar[dtype](1.0)


def _expected(k: Int) -> Bool:
    """PyTorch's `bool()` of `_value(k)`: only the two zeros are False."""
    var j = k % 8
    return j != 1 and j != 2


def _check[
    dtype: DType
](mut results: TensorTestResults, device: Device, n: Int, start: Int) raises:
    var host = Tensor[dtype]([n])
    for i in range(n):
        host.store(i, _value[dtype](start + i))
    var mask = host.to(device).cast[DType.bool]().cpu()
    var wrong = 0
    for i in range(n):
        if Bool(mask.load(i)) != _expected(start + i):
            wrong += 1
            print("  wrong at", i, "value", host.load(i), "got", mask.load(i))
    results.assert_close(
        Float64(wrong),
        0,
        String("bool cast ", dtype, " n=", n, " from ", start, " on ", device),
    )


def _check_sizes[
    dtype: DType
](mut results: TensorTestResults, device: Device) raises:
    # 21 and 17 leave NaN, the zeros and the infinities in the scalar tail
    # after 8-wide CPU and 4- or 8-wide GPU vectors; 1 has no vector at all
    # and 24 none in the tail.
    _check[dtype](results, device, 21, 0)
    _check[dtype](results, device, 17, 0)
    _check[dtype](results, device, 17, 1)
    _check[dtype](results, device, 1, 0)
    _check[dtype](results, device, 24, 0)


def _check_device(mut results: TensorTestResults, device: Device) raises:
    _check_sizes[DType.float32](results, device)
    _check_sizes[DType.float64](results, device)
    _check_sizes[DType.bfloat16](results, device)


def cast_test() raises:
    var results = TensorTestResults()
    print("\nTest: float to bool casts on the CPU")
    _check_device(results, Device.cpu())
    if gpu_count() > 0:
        print("\nTest: float to bool casts on the GPU")
        _check_device(results, Device.gpu())
    else:
        print("\nSkipped: float to bool casts on the GPU (no GPU)")
    results.print_summary()
    if results.failed > 0:
        raise Error(String(results.failed) + " cast checks failed")
