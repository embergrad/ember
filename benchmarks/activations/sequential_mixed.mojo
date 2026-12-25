"""The model of `sequential.mojo`, float32, on a bfloat16 tape.

The third argument picks the call: `module` for the `Sequential`, `manual` for
the same operations with parameters from `param_cast`.
"""

from std.sys import argv, num_physical_cores

from ember import Device, Tensor, gpu_count
from ember.autograd import Tape, linear, relu
from ember.nn import Linear, ReLU, Sequential, seed
from ember.nn.param import Parameter, ParamRef
from ember.optim import SGD
from ember.tensor import capture
from sequential import F, _bits, _data, _window

comptime BF16 = DType.bfloat16


def _case(
    device: Device, replay: Bool, warmup: Int, iterations: Int, manual: Bool
) raises:
    seed(56)
    var layers = Sequential[F]()
    layers.append(Linear[F](16, 32))
    layers.append(ReLU[F]())
    layers.append(Linear[F](32, 8))
    var model = layers.to(device)
    var x = Parameter[F](_data(16, 16, 1).to(device))
    var input_ref = ParamRef(x)
    var weights = _data(16, 8, 7).cast[BF16]().to(device)
    var output = Tensor[BF16].zeros([16, 8], device)
    var layer_params = model.parameters()
    var params = model.parameters()
    params.append(input_ref.copy())
    var opt = SGD[F](params^, lr=0.125)
    var tape = Tape[BF16]()

    def step() raises {
        mut tape,
        mut opt,
        imm model,
        imm layer_params,
        imm input_ref,
        imm weights,
        imm manual,
        mut output,
    }:
        opt.zero_grad()
        var y = tape.param_cast(input_ref)
        if manual:
            var w = tape.param_cast(layer_params[0], name="weight")
            var b = tape.param_cast(layer_params[1], name="bias")
            y = relu(tape, linear(tape, y, w, b))
            w = tape.param_cast(layer_params[2], name="weight")
            b = tape.param_cast(layer_params[3], name="bias")
            y = linear(tape, y, w, b)
        else:
            y = model(tape, y)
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
    print(
        "case",
        "graph" if replay else ("eager" if device.is_gpu() else "cpu"),
        ns,
    )
    _bits(output.cast[F]())
    _bits(x.grad)
    for p in model.parameters():
        _bits(p.tensor(), allow_zero=True)
        _bits(p.grad_tensor())


def main() raises:
    var args = argv()
    var warmup = Int(args[1])
    var iterations = Int(args[2])
    var call = String(args[3])
    if call != "manual" and call != "module":
        raise Error("expected manual or module")
    print("threads", num_physical_cores(), "gpus", gpu_count())
    _case(Device.cpu(), False, warmup, iterations, call == "manual")
    _case(Device.gpu(), False, warmup, iterations, call == "manual")
    _case(Device.gpu(), True, warmup, iterations, call == "manual")
