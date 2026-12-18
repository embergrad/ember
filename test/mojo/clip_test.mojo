"""Global gradient clipping, skipped gradients and capture on the active stream."""

from std.math import sqrt
from std.testing import assert_equal, assert_raises

from ember import Device, Tensor, gpu_count
from ember.nn import Parameter, ParamRef
from ember.nn.utils import clip_grad_norm_, clip_grad_value_
from ember.tensor import capture
from test.utils.test_results import TensorTestResults

comptime F32 = DType.float32


def _check[d: DType](device: Device, mut results: TensorTestResults) raises:
    var p = Parameter(Tensor[d].zeros([1], device))
    var q = Parameter(Tensor[d].zeros([1], device))
    var absent = Parameter(Tensor[d].zeros([1], device))
    var frozen = Parameter(Tensor[d].zeros([1], device))
    var params: List[ParamRef[d]] = [
        ParamRef(p),
        ParamRef(q),
        ParamRef(absent),
        ParamRef(frozen),
    ]
    p.grad.fill(3)
    q.grad.fill(-4)
    absent.grad.fill(42)
    frozen.grad.fill(100)
    frozen.requires_grad_(False)
    results.assert_close(
        Float64(clip_grad_norm_(params, 1).cpu().item()), 0, "missing gradients"
    )
    params[0].set_has_grad(True)
    params[1].set_has_grad(True)
    var before = p.grad._version()
    var norm = clip_grad_norm_(params, 2.5)
    assert_equal(p.grad._version(), before + 1)
    results.assert_shape_equal(norm.layout.shape, [], "scalar norm")
    results.assert_close(Float64(norm.cpu().item()), 5, "unclipped norm")
    results.assert_close(Float64(p.grad.cpu().item()), 1.5, "global scale")
    results.assert_close(Float64(q.grad.cpu().item()), -2, "negative gradient")
    clip_grad_value_(params, 1)
    results.assert_close(Float64(p.grad.cpu().item()), 1, "upper clamp")
    results.assert_close(Float64(q.grad.cpu().item()), -1, "lower clamp")
    results.assert_close(
        Float64(absent.grad.cpu().item()), 42, "missing left intact"
    )
    results.assert_close(
        Float64(frozen.grad.cpu().item()), 100, "frozen left intact"
    )
    with assert_raises():
        _ = clip_grad_norm_(params, -1)
    with assert_raises():
        clip_grad_value_(params, -1)
    with assert_raises():
        _ = clip_grad_norm_[d]([ParamRef(p), ParamRef(p)], 0)
    with assert_raises():
        clip_grad_value_[d]([], 1)
    results.assert_close(
        Float64(p.grad.cpu().item()), 1, "validated before mutation"
    )
    _ = clip_grad_norm_(params, 0)
    results.assert_close(Float64(q.grad.cpu().item()), 0, "zero bound")
    results.assert_close(
        Float64(clip_grad_norm_(params, 0).cpu().item()), 0, "zero norm"
    )


def _replay(mut results: TensorTestResults) raises:
    var device = Device.gpu()
    var p = Parameter(Tensor[F32].zeros([1], device))
    var q = Parameter(Tensor[F32].zeros([1], device))
    var params: List[ParamRef[F32]] = [ParamRef(p), ParamRef(q)]
    params[0].set_has_grad(True)
    params[1].set_has_grad(True)
    var norm = Tensor[F32].zeros([], device)

    def step() raises {imm params, imm norm}:
        var out = norm.view()
        out.copy_from(clip_grad_norm_(params, 5))
        clip_grad_value_(params, 3.5)

    var graph = capture(device, step)
    for k in range(1, 4):
        p.grad.fill(Float32(3 * k))
        q.grad.fill(Float32(-4 * k))
        graph.replay()
        results.assert_close(
            Float64(norm.cpu().item()), Float64(5 * k), "fresh norm"
        )
        results.assert_close(Float64(p.grad.cpu().item()), 3, "replay scale")
        results.assert_close(Float64(q.grad.cpu().item()), -3.5, "replay clamp")
    var host = Parameter(Tensor[F32]([1]))
    with assert_raises():
        _ = clip_grad_norm_[F32]([ParamRef(p), ParamRef(host)], 0)
    results.assert_close(
        Float64(p.grad.cpu().item()), 3, "mixed device rejected"
    )


def clip_test() raises:
    var results = TensorTestResults()
    for index in range(2 if gpu_count() else 1):
        var device = Device.cpu() if index == 0 else Device.gpu()
        _check[F32](device, results)
        _check[DType.float64](device, results)
        _check[DType.bfloat16](device, results)
        # Span more than 1024 blocks and exercise the partial last block.
        var p = Parameter(Tensor[F32].zeros([262147], device))
        p.grad.fill(2)
        ParamRef(p).set_has_grad(True)
        var norm = clip_grad_norm_[F32]([ParamRef(p)], 1)
        results.assert_close(
            Float64(norm.cpu().item()),
            2 * sqrt(Float64(262147)),
            "strided partial sums",
        )
        results.assert_close(
            Float64(p.grad.cpu().load(262146)),
            1 / sqrt(Float64(262147)),
            "tail",
        )
    if gpu_count() > 0:
        _replay(results)
    results.print_summary()
    if results.failed:
        raise Error("gradient clipping tests failed")


def main() raises:
    clip_test()
