"""Host policy, explicit cache overrides and captured training after cache clear."""

from ember import Device, Tensor, gpu_count
import ember.autograd as ag
from ember.gpu import autotune, clear_autotune
from ember.tensor import capture
from ember.tensor._gpu import gpu_context
from ember.kernels.gpu.conv import ConvShape, _rgb3_forward, _rgb3_wgrad
from ember.kernels.gpu.tuning import (
    _DECISIONS,
    _Decision,
    _POOL_RELU,
    _RGB_FORWARD,
    _RGB_WGRAD,
    _policy,
)
from ember.ops.conv import _can_pool_relu
from test.utils.test_results import TensorTestResults

comptime B = DType.bfloat16
comptime POOL = "pool2_relu_backward"


def autotune_test() raises:
    var results = TensorTestResults()
    var rejected = False
    try:
        _ = autotune(POOL, [1, 1, 7, 8])
    except:
        rejected = True
    results.assert_close(1.0 if rejected else 0.0, 1, "odd windows")
    if gpu_count():
        var gpu = Device.gpu()
        var ctx = gpu_context(gpu)
        var policy = _policy(ctx).settings
        var shape: List[Int] = [9, 3, 44, 64]
        var x = Tensor[B](shape, fill=1).gpu()
        var y = Tensor[B].zeros([9, 16, 44, 64], gpu)
        var dy = Tensor[B]([9, 3, 22, 32], fill=3).gpu()
        var dx = Tensor[B].zeros(shape, gpu)
        var s = ConvShape(9, 3, 44, 64, 3, 3, 1, 1, 44, 64, 16)
        var cache = _DECISIONS.get_or_create_ptr()
        clear_autotune()
        var normal = _can_pool_relu(x)
        if normal != (policy.pool2_relu_backward == 2) or len(cache[]):
            raise Error("ordinary dispatch tuned without request")
        # Force each outcome independently of noisy timing. A disabled build
        # must ignore even an injected specialization.
        for k in range(2):
            clear_autotune()
            var enabled = k == 1
            for op in range(3):
                var pool = op == _POOL_RELU
                cache[].append(
                    _Decision(
                        Int(ctx.id()),
                        op,
                        9,
                        3,
                        44,
                        64,
                        3 if pool else 16,
                        not pool,
                        enabled,
                        2,
                        1,
                    )
                )
            if _can_pool_relu(x) != (
                enabled and policy.pool2_relu_backward != 0
            ):
                raise Error("pool override ignored")
            if _rgb3_forward(ctx, s, x._gpu_ptr(), y._gpu_ptr(), True) != (
                enabled and policy.rgb3_forward != 0
            ):
                raise Error("forward override ignored")
            if _rgb3_wgrad(ctx, s, x._gpu_ptr(), y._gpu_ptr(), True) != (
                enabled and policy.rgb3_wgrad != 0
            ):
                raise Error("wgrad override ignored")
            if _rgb3_forward(
                ctx, s, x._gpu_ptr().unsafe_offset(1), y._gpu_ptr(), True
            ):
                raise Error("override bypassed alignment")
            if _rgb3_wgrad(
                ctx, s, x._gpu_ptr(), y._gpu_ptr().unsafe_offset(1), True
            ):
                raise Error("override bypassed dy alignment")

        clear_autotune()
        var first = autotune(POOL, shape)
        var second = autotune(POOL, shape)
        if policy.pool2_relu_backward:
            if first.source != "measured" or second.source != "cached":
                raise Error("missing cache hit")
        elif first.source != "disabled" or len(cache[]):
            raise Error("disabled operation was tuned")
        if first.specialized != _can_pool_relu(x):
            raise Error("tuned choice not used")

        def step() raises {imm x, imm dy, mut dx}:
            var tape = ag.Tape[B]()
            var v = tape.leaf(x.view())
            var r = ag.relu(tape, v)
            var pool = ag.max_pool2d(tape, r, 2)
            tape.backward(pool, dy.view())
            dx.copy_from(tape.grad(v))

        var graph = capture(gpu, step)
        clear_autotune()
        graph.replay()
        var grad = dx.cpu()
        results.assert_close(Float64(grad.load(0)), 3, "captured gradient")
        results.assert_close(Float64(grad.load(1)), 0, "captured tie")
        if _can_pool_relu(x) != normal or len(cache[]):
            raise Error("clear or replay changed policy")
    results.print_summary()
    if results.failed:
        raise Error("autotuning checks failed")
