"""Cosine over two periods, including an edit at the first trough."""

from std.python import Python
from std.testing import assert_raises, assert_true

from ember import gpu_count
from ember.optim.lr_cosine import CosineAnnealingLR
from ember.tensor import Device
from test.mojo.lr_decay_test import _check_chain, _optimizer, _torch_opt
from test.mojo.lr_scheduler_test import _parameter
from test.utils.test_results import TensorTestResults


def _cosine(
    device: Device, replay: Bool, mut results: TensorTestResults
) raises:
    var p = _parameter(device)
    var q = _parameter(device)
    var opt = _optimizer(p, q)
    with assert_raises():
        _ = CosineAnnealingLR(opt, 0)
    with assert_raises():
        _ = CosineAnnealingLR(opt, 3, -1)
    var s = CosineAnnealingLR(opt, 3, 0.0123)
    var other = _torch_opt()
    var api = Python.import_module("torch.optim.lr_scheduler")
    _check_chain(
        s, opt, p, q, api.CosineAnnealingLR(other, 3, 0.0123), replay, results
    )


def lr_cosine_test() raises:
    var results = TensorTestResults()
    _cosine(Device.cpu(), False, results)
    if gpu_count():
        _cosine(Device.gpu(), False, results)
        _cosine(Device.gpu(), True, results)
    else:
        print("Skipped cosine eager GPU and replay (no GPU)")
    results.print_summary()
    assert_true(results.failed == 0)


def main() raises:
    lr_cosine_test()
