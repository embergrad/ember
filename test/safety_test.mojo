from ember import Device, Tensor, gpu_count
from ember.ops import gather_rows, relu, relu_, relu_backward, sigmoid, tanh
from test.utils.test_results import TensorTestResults

comptime T = Tensor[DType.float32]


def _check_device(mut results: TensorTestResults, device: Device) raises:
    var a = T([2, 3], 2).to(device)
    var wrong = T([3, 2], 1).to(device)
    var small = T([3], 1).to(device)
    var storage = T([2, 4], 3).to(device)
    var gaps = storage.slice(0, 0, 2, 3)
    var left = storage.slice(0, 0, 1, 3)
    var right = storage.slice(0, 1, 1, 3)
    comptime for i in range(15):
        var raised = False
        try:
            comptime if i == 0:
                _ = a + small
            elif i == 1:
                _ = a - wrong
            elif i == 2:
                _ = a * wrong
            elif i == 3:
                _ = a / wrong
            elif i == 4:
                _ = a**wrong
            elif i == 5:
                a.add_(wrong)
            elif i == 6:
                _ = gaps.sqrt()
            elif i == 7:
                _ = relu(gaps)
            elif i == 8:
                relu_(gaps)
            elif i == 9:
                _ = sigmoid(gaps)
            elif i == 10:
                _ = tanh(gaps)
            elif i == 11:
                _ = relu_backward(a, wrong)
            elif i == 12:
                a.add_(gaps)
            elif i == 13:
                left.add_(right)
            else:
                _ = gaps + a
        except:
            raised = True
        results.assert_close(
            Float64(Int(raised)), 1, String("invalid operand ", i)
        )
    if device.is_gpu():
        var host = T([2, 3], 1)
        var raised = False
        try:
            gather_rows(a, host, [0])
        except:
            raised = True
        results.assert_close(Float64(Int(raised)), 1, "GPU gather destination")
        raised = False
        try:
            gather_rows(host, a, [0])
        except:
            raised = True
        results.assert_close(Float64(Int(raised)), 1, "GPU gather source")
        results.assert_close(Float64(host.load(0)), 1, "unchanged host")
        raised = False
        try:
            a.add_(host)
        except:
            raised = True
        results.assert_close(Float64(Int(raised)), 1, "mixed device add_")
        raised = False
        try:
            _ = host + a
        except:
            raised = True
        results.assert_close(Float64(Int(raised)), 1, "mixed device add")
    var original = storage.cpu()
    for i in range(original.size):
        results.assert_close(Float64(original.load(i)), 3, "unchanged storage")
    var b = T([2, 3], 1).to(device)
    a.add_(b)
    var recovered = a.cpu()
    for i in range(recovered.size):
        results.assert_close(Float64(recovered.load(i)), 3, "recovery")
    var empty = T(0, 3).to(device)
    var out = empty + empty
    results.assert_close(Float64(out.size), 0, "empty addition")
    var scalar = T.scalar(2).to(device)
    var product = (scalar * scalar).cpu()
    results.assert_close(Float64(product.load(0)), 4, "scalar product")


def safety_test() raises:
    var results = TensorTestResults()
    _check_device(results, Device.cpu())
    if gpu_count() > 0:
        _check_device(results, Device.gpu())
    results.print_summary()
    if results.failed:
        raise Error("elementwise safety checks failed")
