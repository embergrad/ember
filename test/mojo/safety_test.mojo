from ember import Device, Tensor, gpu_count
from ember.ops import (
    matmul_into,
    matmul_nt_into,
    matmul_tn_into,
    sum,
    sum_rows,
    conv2d,
    max_pool2d,
    max_pool2d_backward,
)
from ember.ops import gather_rows, relu, relu_, relu_backward, sigmoid, tanh
from test.utils.test_results import TensorTestResults

comptime T = Tensor[DType.float32]


def _check_device(mut results: TensorTestResults, device: Device) raises:
    var a = T([2, 3], 2).to(device)
    var wrong = T([3, 2], 1).to(device)
    var small = T([4], 1).to(device)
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
                _ = gaps.permute([0, -2])
            elif i == 7:
                _ = gaps.permute([1])
            elif i == 8:
                relu_(gaps)
            elif i == 9:
                _ = gaps.squeeze(2)
            elif i == 10:
                _ = gaps.unsqueeze(-4)
            elif i == 11:
                _ = relu_backward(a, wrong)
            elif i == 12:
                a.add_(gaps)
            elif i == 13:
                left.add_(right)
            else:
                _ = gaps + wrong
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
    results.assert_close(Float64(relu(gaps).cpu().load(3)), 3, "strided relu")
    results.assert_close(Float64((gaps + a).cpu().load(4)), 5, "strided add")
    results.assert_close(
        Float64((gaps * 3).sqrt().cpu().load(0)), 3, "strided scalar"
    )
    results.assert_close(
        Float64(gaps.sqrt().cpu().load(0)), 1.7320508, "strided sqrt"
    )
    results.assert_close(
        Float64(sigmoid(gaps).cpu().load(0)), 0.9525741, "strided sigmoid"
    )
    results.assert_close(
        Float64(tanh(gaps).cpu().load(0)), 0.99505475, "strided tanh"
    )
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


def _check_storage(mut results: TensorTestResults, device: Device) raises:
    var host = T(2, 4)
    for i in range(8):
        host.store(i, Float32(i))
    var storage = host.to(device)
    var gaps = storage.slice(0, 1, 2, 2)
    var left = storage.slice(0, 0, 1, 3)
    var right = storage.slice(0, 1, 1, 3)
    var a = T([2, 2], 2).to(device)
    var alias = a.view()
    var b = T([2, 2], 1).to(device)
    var vector = T(2).to(device)
    var image = T(1, 1, 2, 2).to(device)
    comptime for i in range(32):
        var raised = False
        try:
            comptime if i == 0:
                _ = T([-1, 2])  # negative dimension
            elif i == 1:
                _ = T.uninitialized([Int.MAX, 2], device)  # overflow
            elif i == 2:
                _ = a[1]  # rank
            elif i == 3:
                _ = a[-1, 0]  # negative index
            elif i == 4:
                a[0, 3] = 9  # column bounds
            elif i == 5:
                _ = a.load(4)  # flat read
            elif i == 6:
                a.store(-1, 9)  # flat write
            elif i == 7:
                _ = a.item()  # item
            elif i == 8:
                _ = a.slice(-1, 0, 1, 1)  # slice origin
            elif i == 9:
                _ = a.slice(1, 0, Int.MAX, 1)  # slice extent
            elif i == 10:
                _ = vector.slice(0, 0, 1, 1)  # slice rank
            elif i == 11:
                _ = a.view([-1, -4])  # view
            elif i == 12:
                _ = a.reshape([3, 2])  # reshape
            elif i == 13:
                gaps.fill(9)  # strided fill
            elif i == 14:
                gaps.rand()  # strided rand
            elif i == 15:
                left.copy_from(right)  # overlap
            elif i == 16:
                _ = sum(gaps, dims=[1, -1])  # duplicate axis
            elif i == 17:
                _ = sum_rows(vector)  # sum rows rank
            elif i == 18:
                matmul_into(a, alias, b)  # output aliases A
            elif i == 19:
                matmul_nt_into(a, b, alias)  # output aliases B
            elif i == 20:
                matmul_tn_into(a, alias, b)  # transposed output aliases A
            elif i == 21:
                matmul_into(gaps, a, b)  # strided output
            elif i == 22:
                _ = conv2d(a, vector, vector)  # bad bias
            elif i == 23:
                _ = max_pool2d(image, 2, -1)  # negative stride
            elif i == 24:
                _ = max_pool2d_backward(image, a, 2)  # wrong gradient
            elif i == 25:
                _ = T.zeros([-1], device)
            elif i == 26:
                _ = vector.T()
            elif i == 27:
                _ = a.transpose(0, 2)
            elif i == 28:
                _ = gaps.view([4])
            elif i == 29:
                _ = gaps.permute([0, 2])
            elif i == 30:
                _ = gaps.load(0)
            elif i == 31:
                gaps.store(0, 1)
        except:
            raised = True
        results.assert_close(
            Float64(Int(raised)), 1, String("storage check ", i)
        )
    var original = a.cpu()
    for i in range(4):
        results.assert_close(
            Float64(original.load(i)), 2, "failed writes leave input intact"
        )
    var cloned = gaps.clone().cpu()
    var casted = gaps.cast[DType.float32]().cpu()
    results.assert_close(Float64(casted.load(2)), 5, "strided cast")
    if device.is_cpu():
        results.assert_close(
            Float64(Int(gaps == cloned)), 1, "strided equality"
        )
    var reshaped = gaps.reshape([4]).cpu()
    var copied = gaps.copy().cpu()
    for i in range(4):
        var expected = Float64(1 + i % 2 + 4 * (i // 2))
        results.assert_close(Float64(cloned.load(i)), expected, "clone strided")
        results.assert_close(Float64(copied.load(i)), expected, "copy strided")
        results.assert_close(
            Float64(reshaped.load(i)), expected, "reshape strided"
        )
    var empty = storage.slice(2, 4, 0, 0)
    results.assert_close(Float64(sum(empty).cpu().item()), 0, "empty sum")
    var zeros = sum_rows(T(0, 2).to(device)).cpu()
    results.assert_close(Float64(zeros.load(1)), 0, "empty row sum")
    matmul_into(a, T(2, 0).to(device), T(0, 2).to(device))
    results.assert_close(Float64(a.cpu().load(0)), 0, "empty contraction")


def safety_test() raises:
    var results = TensorTestResults()
    _check_storage(results, Device.cpu())
    _check_device(results, Device.cpu())
    if gpu_count() > 0:
        _check_storage(results, Device.gpu())
        _check_device(results, Device.gpu())
    results.print_summary()
    if results.failed:
        raise Error("safety checks failed")
