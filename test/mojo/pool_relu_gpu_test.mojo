"""Verify the disjoint BF16 pool and ReLU backward against a retained tape."""

from std.math import isnan, nan

import ember.autograd as ag
from ember import Tensor, gpu_count
from ember.ops.conv import _can_pool_relu, _pool_eligible
from ember.kernels.gpu.tuning import _policy
from ember.tensor._gpu import gpu_context
from test.utils.test_results import TensorTestResults

comptime B = DType.bfloat16


def _identity(mut tape: ag.Tape[B], i: Int) raises:
    var src = tape.nodes[i].inputs[0]
    var output = tape.nodes[i].output
    tape.accumulate(src, tape.grad(output).view())


def _run(
    x: Tensor[B], dy: Tensor[B], mode: Int, keep: Bool
) raises -> Tensor[B]:
    var tape = ag.Tape[B]()
    var v = tape.leaf(x.view())
    var r: ag.Value
    if mode == 1:
        var src = tape.record("identity", [v], x.clone(), _identity)
        r = ag.relu_(tape, src)
    elif mode == 2:
        # A name alone must never change this operation's derivative.
        r = tape.record("relu", [v], x.clone(), _identity)
    else:
        r = ag.relu(tape, v)
        tape.nodes[0].name = "renamed"
    if keep:
        tape.retain(r)
    var output = ag.max_pool2d(tape, r, 2)
    if mode == 3:
        var other = ag.max_pool2d(tape, r, 2)
        output = ag.add(tape, output, other)
    elif mode == 4:
        tape.accumulate_uniform(r, 1)
    tape.backward(output, dy.view())
    if not tape._got_grad[r.id] or tape.has_grad(r) != keep:
        raise Error("Unexpected intermediate gradient lifetime")
    if keep and mode == 0:
        # The second window has only nonpositive inputs. Its first
        # element receives the unmasked pool gradient before ReLU.
        if tape.grad(r).cpu().load(2) != 3:
            raise Error("Retained intermediate was masked")
    return tape.grad(v).cpu()


def pool_relu_gpu_test() raises:
    var results = TensorTestResults()
    if (
        _pool_eligible(3, 8, 24)
        or _pool_eligible(4, 7, 28)
        or _pool_eligible(4, 8, 0)
        or _pool_eligible(4, 8, 1 << 31)
        or not _pool_eligible(2, 2, 4)
    ):
        raise Error("Wrong window or index guard")
    var a = Tensor[B]([80, 64, 32, 32], fill=-1)
    a.store(0, 2)
    a.store(1, 2)
    a.store(32, 2)
    a.store(33, 2)
    a.store(4, nan[DType.float32]().cast[B]())
    a.store(5, 1)
    a.store(6, 2)
    a.store(7, nan[DType.float32]().cast[B]())
    a.store(40, 4)
    a.store(42, 0)
    var d = Tensor[B]([80, 64, 16, 16], fill=3)
    d.store(4, nan[DType.float32]().cast[B]())
    d.store(5, nan[DType.float32]().cast[B]())
    if _can_pool_relu(a):
        raise Error("Unexpected GPU dispatch on CPU")
    if gpu_count() == 0:
        var fallback = _run(a, d, 0, False)
        results.assert_close(Float64(fallback.load(0)), 3, "CPU first winner")
        results.assert_close(Float64(fallback.load(1)), 0, "CPU tie")
        results.print_summary()
        if results.failed:
            raise Error("CPU ReLU and pooling fallback failed")
        return
    var x = a.gpu()
    var dy = d.gpu()
    var mode_id = _policy(gpu_context(x.device())).settings.pool2_relu_backward
    if _can_pool_relu(x) != (mode_id != 0) or _can_pool_relu(a):
        raise Error("Wrong device policy")
    if _can_pool_relu(x.view([64, 80, 32, 32])) != (mode_id == 2):
        raise Error("Unexpected shape selected")
    var base = Tensor[B].zeros([65537, 1], x.device())
    var odd = base.slice(1, 0, 65536, 1).view([1, 16, 64, 64])
    if _can_pool_relu(odd) or _can_pool_relu(
        base.slice(0, 0, 65536, 1).view([1, 1, 1, 65536])
    ):
        raise Error("Unexpected alignment or odd height")
    var widths: List[Int] = [82, 64]
    for w in widths:
        var image = Tensor[B]([13, 17, 50, w], fill=-1)
        for i in range(2 * w, image.size):
            image.unsafe_ptr().unsafe_store(i, Scalar[B](i % 7 - 3))
        var input = image.gpu()
        var grad = Tensor[B]([13, 17, 25, w // 2], fill=3).gpu()
        if _can_pool_relu(input) != (mode_id == 2):
            raise Error("Wrong rectangular shape dispatch")
        for k in range(5):
            var control = _run(input, grad, k, True)
            var tested = _run(input, grad, k, False)
            for j in range(control.size):
                if control.load(j) != tested.load(j):
                    raise Error("Rectangular gradient mismatch ", k, " at ", j)
    for mode in range(5):
        var expected = _run(x, dy, mode, True)
        var actual = _run(x, dy, mode, False)
        for i in range(actual.size):
            var p = Float32(expected.load(i))
            var q = Float32(actual.load(i))
            if p != q and not (isnan(p) and isnan(q)):
                raise Error("Gradient mismatch for mode ", mode, " at ", i)
        results.assert_close(
            Float64(actual.size),
            Float64(expected.size),
            "ReLU and pool gradients",
        )
    results.print_summary()
