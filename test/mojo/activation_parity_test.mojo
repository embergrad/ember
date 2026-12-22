"""Directional differences and component checks on the original leaf."""

from std.math import isfinite
from std.python import Python
from std.testing import assert_equal, assert_true

from ember import Device, Tensor, gpu_count
from ember.autograd import Tape, Value, permute, slice, tanh, transpose
from ember.autograd.elu import elu
from ember.autograd.gelu import gelu
from ember.autograd.leaky_relu import leaky_relu
from ember.autograd.silu import silu
from ember.autograd.softplus import softplus
from ember.interop import from_numpy
from test.utils.test_results import TensorTestResults

comptime F = DType.float32
comptime T = Tensor[F]
comptime Activation = def(mut Tape[F], Value) raises thin -> Value


def _view(mut tape: Tape[F], x: Value, layout: String) raises -> Value:
    if layout == "dense":
        return x
    if layout == "offset":
        var row = slice(tape, x, 1, 0, 1, 6)
        assert_true(tape[row].is_contiguous())
        assert_equal(tape[row].storage_offset(), 6)
        return row
    if layout == "permute":
        return permute(tape, x, [1, 0])
    if layout == "transpose":
        return transpose(tape, x, 0, 1)
    var rect = slice(tape, x, 1, 1, 2, 3)
    if layout == "slice":
        return rect
    assert_equal(layout, "rectangle")
    var v = permute(tape, rect, [1, 0])
    assert_true(not tape[v].is_contiguous())
    assert_equal(tape[v].layout.strides[0], 1)
    assert_equal(tape[v].layout.strides[1], 6)
    assert_equal(tape[v].storage_offset(), 7)
    return v


def _dot(x: T, weights: T) raises -> Float64:
    assert_equal(x.shape(), weights.shape())
    var total = Float64(0)
    for i in range(x.size):
        total += Float64(x.load(i)) * Float64(weights.load(i))
    assert_true(isfinite(total))
    return total


def _objective[f: Activation](
    x: T, direction: T, weights: T, layout: String, step: Float32
) raises -> Float64:
    var data = x.clone()
    for i in range(data.size):
        var delta = step * direction.load(i)
        var z = x.load(i) + delta
        assert_equal(z - x.load(i), delta)
        assert_true(z * x.load(i) > 0 and z < 20)
        data.store(i, z)
    var tape = Tape[F]()
    var leaf = tape.leaf(data^)
    var v = _view(tape, leaf, layout)
    var y = f(tape, v)
    return _dot(tape[y], weights)


def _compare(
    mut results: TensorTestResults, actual: T, expected: T, label: String
) raises:
    assert_equal(actual.shape(), expected.shape())
    for i in range(actual.size):
        var a = actual.load(i)
        var b = expected.load(i)
        assert_equal(a == 0, b == 0)
        results.assert_close(
            Float64(a), Float64(b), String(label, " ", i), atol=2e-6
        )


def check_activation[f: Activation](
    mut results: TensorTestResults,
    name: String,
    device: Device,
    mode: String = "none",
) raises:
    Python.add_to_path("python")
    Python.add_to_path("test/python")
    var oracle = Python.import_module("activation_reference")
    var backend = "cuda" if device.is_gpu() else "cpu"
    for item in oracle.LAYOUTS:
        var layout = String(py=item)
        var label = String(name, " ", mode, " ", layout)
        var fixture = (
            oracle.fixture(name, layout, backend, approximate=mode)
            if name == "gelu"
            else oracle.fixture(name, layout, backend)
        )
        var x = from_numpy[F](fixture[0])
        var direction = from_numpy[F](fixture[1])
        var weights = from_numpy[F](fixture[2])
        var numerical = Float64(0)
        if not device.is_gpu():
            var hi = _objective[f](x, direction, weights, layout, 1.0 / 128)
            var lo = _objective[f](x, direction, weights, layout, -1.0 / 128)
            numerical = (hi - lo) * 64
            assert_true(isfinite(numerical))
        var wrong = Float64(0)
        for swap in [True, False]:
            if swap and device.is_gpu():
                continue
            var tape = Tape[F]()
            var leaf = tape.leaf(x.to(device))
            var v = _view(tape, leaf, layout)
            var y = f(tape, v)
            _compare(
                results, tape[y].cpu(), from_numpy[F](fixture[3]), label + " output"
            )
            var seed = weights.clone()
            if swap:
                seed.store(0, weights.load(1))
                seed.store(1, weights.load(0))
            tape.backward(y, seed.to(device))
            var dx = tape.grad(leaf).cpu()
            var projection = _dot(dx, direction)
            if swap:
                wrong = projection
                assert_true(abs(wrong - numerical) > 0.001)
            else:
                _compare(
                    results, dx, from_numpy[F](fixture[4]), label + " base gradient"
                )
                if not device.is_gpu():
                    results.assert_close(
                        projection, numerical, label + " direction", rtol=0, atol=0.001
                    )
                    if name == "leaky_relu":
                        assert_equal(projection - wrong, Float64(10))
    print(name, mode, "six taped layouts and original gradients", device)


def _control(mut tape: Tape[F], x: Value) raises -> Value:
    return tanh(tape, x)


def _exact(mut tape: Tape[F], x: Value) raises -> Value:
    return gelu(tape, x)


def _approx(mut tape: Tape[F], x: Value) raises -> Value:
    return gelu(tape, x, approximate="tanh")


def _silu(mut tape: Tape[F], x: Value) raises -> Value:
    return silu(tape, x)


def _leaky(mut tape: Tape[F], x: Value) raises -> Value:
    return leaky_relu(tape, x)


def _elu(mut tape: Tape[F], x: Value) raises -> Value:
    return elu(tape, x)


def _softplus(mut tape: Tape[F], x: Value) raises -> Value:
    return softplus(tape, x)


def activation_parity_test() raises:
    var results = TensorTestResults()
    for index in range(2 if gpu_count() else 1):
        var device = Device.cpu() if index == 0 else Device.gpu()
        check_activation[_control](results, "tanh", device)
        check_activation[_exact](results, "gelu", device)
        check_activation[_approx](results, "gelu", device, "tanh")
        check_activation[_silu](results, "silu", device)
        check_activation[_leaky](results, "leaky_relu", device)
        check_activation[_elu](results, "elu", device)
        check_activation[_softplus](results, "softplus", device)
    if not gpu_count():
        print("Skipped activation parity GPU cases (no GPU)")
    results.print_summary()
    assert_equal(results.failed, 0)
