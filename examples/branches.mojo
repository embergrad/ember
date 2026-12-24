# One value in two branches: detach either one and compare the gradients, on a
# float32 tape and on a bfloat16 tape with a float32 parameter.
from std.testing import assert_equal

from ember import Device, Tensor, gpu_count
import ember.autograd as ag
from ember.autograd import Tape
from ember.nn import Parameter, ParamRef
from ember.tensor import capture

comptime F32 = DType.float32
comptime BF16 = DType.bfloat16


def full_precision() raises:
    var p = Parameter[F32](Tensor[F32]([1], fill=2))
    var expected: List[Float32] = [-9, 6, -15]
    for detached in range(3):  # 0: neither, 1: second, 2: first
        ParamRef(p).set_has_grad(False)
        # --8<-- [start:detach]
        var tape = Tape[F32]()
        var x = tape.input(Tensor[F32]([1], fill=3))
        var h = ag.mul(tape, tape.param(ParamRef(p)), x)  # shared
        var first = ag.detach(tape, h) if detached == 2 else h
        var second = ag.detach(tape, h) if detached == 1 else h
        # --8<-- [end:detach]
        var two = tape.input(Tensor[F32]([1], fill=2))
        var five = tape.input(Tensor[F32]([1], fill=5))
        var a = ag.mul(tape, two, first)
        var b = ag.mul(tape, five, second)
        var loss = ag.sum(tape, ag.sub(tape, a, b))
        tape.backward(loss)
        assert_equal(tape[loss].item(), -18)
        assert_equal(p.grad.load(0), expected[detached])
    print("ok float32")


def mixed(device: Device) raises:
    var p = Parameter[F32](Tensor[F32]([1], fill=2).to(device))
    var x = Tensor[F32]([1], fill=3).to(device)
    var two = Tensor[BF16]([1], fill=2).to(device)
    var five = Tensor[BF16]([1], fill=5).to(device)
    var loss = Tensor[F32].zeros(List[Int](), device)
    var tape = Tape[BF16]()

    def step() raises {
        mut tape, imm p, imm x, imm two, imm five, imm loss
    }:
        ParamRef(p).set_has_grad(False)
        # --8<-- [start:mixed]
        var w = tape.param_cast(ParamRef(p))  # p and p.grad stay float32
        var h = ag.mul(tape, w, tape.input(x.cast[BF16]()))
        var a = ag.mul(tape, tape.input(two.view()), h)
        var b = ag.mul(tape, tape.input(five.view()), ag.detach(tape, h))
        var value = ag.sum(tape, ag.sub(tape, a, b))
        tape.backward(value)
        var out = loss.view()
        out.copy_from(tape[value].cast[F32]())
        # --8<-- [end:mixed]
        tape.reset()

    if device.is_gpu():
        var graph = capture(device, step)
        for i in range(1, 3):  # the gradient follows each new input
            x.copy_from(Tensor[F32]([1], fill=Float32(3 * i)))
            graph.replay()
            assert_equal(loss.cpu().item(), Float32(-18 * i))
            assert_equal(p.grad.cpu().load(0), Float32(6 * i))
    else:
        step()
        assert_equal(loss.item(), -18)
        assert_equal(p.grad.load(0), 6)
    print("ok bfloat16", "GPU replay" if device.is_gpu() else "CPU")


def main() raises:
    full_precision()
    mixed(Device.cpu())
    if gpu_count():
        mixed(Device.gpu())
    else:
        print("no GPU: skipped the captured step")
