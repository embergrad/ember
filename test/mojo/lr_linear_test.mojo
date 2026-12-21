"""Linear interpolation, exact group rates and the hold after warm-up."""

from std.python import Python
from std.testing import assert_raises, assert_true

from ember import gpu_count
from ember.optim.lr_linear import LinearLR
from ember.tensor import Device
from test.mojo.lr_decay_test import _check_chain, _optimizer, _torch_opt
from test.mojo.lr_scheduler_test import _parameter
from test.utils.test_results import TensorTestResults


def _linear(
    device: Device, replay: Bool, mut results: TensorTestResults
) raises:
    var p = _parameter(device)
    var q = _parameter(device)
    var opt = _optimizer(p, q)
    with assert_raises():
        _ = LinearLR(opt, 0.0)
    with assert_raises():
        _ = LinearLR(opt, total_iters=0)
    var s = LinearLR(opt, 0.3, 0.95, 4)
    var other = _torch_opt()
    var api = Python.import_module("torch.optim.lr_scheduler")
    _check_chain(
        s, opt, p, q, api.LinearLR(other, 0.3, 0.95, 4), replay, results
    )


def lr_linear_test() raises:
    var results = TensorTestResults()
    _linear(Device.cpu(), False, results)
    if gpu_count():
        _linear(Device.gpu(), False, results)
        _linear(Device.gpu(), True, results)
    else:
        print("Skipped linear eager GPU and replay (no GPU)")
    results.print_summary()
    assert_true(results.failed == 0)


def main() raises:
    lr_linear_test()
