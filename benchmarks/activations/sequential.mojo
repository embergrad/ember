"""Exercise the native Sequential layer variant, including input gradients."""

from std.math import isfinite
from std.memory import bitcast
from std.sys import argv, num_physical_cores
from std.time import perf_counter_ns

from ember import Device, Tensor, gpu_count
from ember.autograd import Tape
from ember.nn import Linear, ReLU, Sequential, seed
from ember.nn.param import Parameter, ParamRef
from ember.optim import SGD
from ember.tensor import capture
from ember.tensor._gpu import gpu_context

comptime F = DType.float32


def _data(rows: Int, cols: Int, offset: Int) raises -> Tensor[F]:
    var x = Tensor[F](rows, cols)
    for i in range(x.size):
        x.store(i, Float32((17 * i + offset) % 61 - 30) / 32)
    return x^


def _bits(x: Tensor[F], allow_zero: Bool = False) raises:
    var host = x.cpu()
    var nonzero = False
    print("tensor", host.size)
    for i in range(host.size):
        var z = host.load(i)
        if not isfinite(z):
            raise Error("nonfinite result")
        if z != 0:
            nonzero = True
        print(bitcast[DType.uint32](z))
    if not nonzero and not allow_zero:
        raise Error("empty signal")


def _window(
    run: Some[def() raises], device: Device, warmup: Int, iterations: Int
) raises -> Int:
    for _ in range(warmup):
        run()
    if device.is_gpu():
        gpu_context(device).synchronize()
    var start = perf_counter_ns()
    for _ in range(iterations):
        run()
    if device.is_gpu():
        gpu_context(device).synchronize()
    return Int(perf_counter_ns() - start)


def _case(device: Device, replay: Bool, warmup: Int, iterations: Int) raises:
    seed(56)
    var layers = Sequential[F]()
    layers.append(Linear[F](16, 32))
    layers.append(ReLU[F]())
    layers.append(Linear[F](32, 8))
    var model = layers.to(device)
    var x = Parameter[F](_data(16, 16, 1).to(device))
    var input_ref = ParamRef(x)
    var weights = _data(16, 8, 7).to(device)
    var output = Tensor[F].zeros([16, 8], device)
    var params = model.parameters()
    params.append(input_ref.copy())
    var opt = SGD[F](params^, lr=0.125)
    var tape = Tape[F]()

    def step() raises {mut tape, mut opt, imm model, imm input_ref, imm weights, mut output}:
        opt.zero_grad()
        var v = tape.param(input_ref)
        var y = model(tape, v)
        output.copy_from(tape[y])
        tape.backward(y, weights.view())
        tape.reset()

    var ns: Int
    if replay:
        var graph = capture(device, step)

        def launch() raises {imm graph}:
            graph.replay()

        ns = _window(launch, device, warmup, iterations)
    else:
        ns = _window(step, device, warmup, iterations)
    print("case", "graph" if replay else ("eager" if device.is_gpu() else "cpu"), ns)
    _bits(output)
    _bits(x.grad)
    for p in model.parameters():
        _bits(p.tensor(), allow_zero=True)
        _bits(p.grad_tensor())


def main() raises:
    var args = argv()
    var warmup = Int(args[1])
    var iterations = Int(args[2])
    print("threads", num_physical_cores(), "gpus", gpu_count())
    _case(Device.cpu(), False, warmup, iterations)
    _case(Device.gpu(), False, warmup, iterations)
    _case(Device.gpu(), True, warmup, iterations)
