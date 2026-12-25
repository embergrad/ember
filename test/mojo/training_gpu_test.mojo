"""Training on the GPU: every tape operation against the CPU, whole training
steps against the CPU, and captured steps against the same steps run
eagerly on the GPU."""

from std.math import isnan
import std.random as random
from std.testing import assert_equal, assert_true

from ember import Device, Tensor, gpu_count
import ember.autograd as ag
from ember.autograd import Tape, Value
from ember.nn import (
    Conv2d,
    ELU,
    Flatten,
    GELU,
    LeakyReLU,
    Linear,
    MaxPool2d,
    Module,
    Parameter,
    ParamRef,
    ReLU,
    Sequential,
    Sigmoid,
    SiLU,
    Softplus,
    Tanh,
)
from ember.ops import matmul_tn
from ember.optim import SGD, Adam
from ember.tensor import StepGraph, capture
from test.utils.test_results import TensorTestResults

comptime F32 = DType.float32
comptime F64 = DType.float64
comptime BF16 = DType.bfloat16


def _rand(shape: List[Int], seed: Int) raises -> Tensor[F32]:
    random.seed(seed)
    var t = Tensor[F32](shape)
    t.rand()
    for i in range(t.size):
        t.store(i, t.load(i) * 2 - 1)
    return t^


def _max_diff(a: Tensor[F32], b: Tensor[F32]) raises -> Float64:
    """The largest |a - b| / max(1, |a|) over the elements; 1e300 if the
    shapes differ or an element is not a number (`max` drops a NaN)."""
    var ac = a.cpu()
    var bc = b.cpu()
    if ac.layout.shape != bc.layout.shape:
        return 1e300
    var worst = 0.0
    for i in range(ac.size):
        var scale = max(1.0, abs(Float64(ac.load(i))))
        var d = abs(Float64(ac.load(i)) - Float64(bc.load(i))) / scale
        if isnan(d):
            return 1e300
        worst = max(worst, d)
    return worst


def _mean_diff(a: Tensor[F32], b: Tensor[F32]) raises -> Float64:
    """The mean |a - b| over the elements; a NaN makes it NaN, which is
    within no tolerance."""
    var ac = a.cpu()
    var bc = b.cpu()
    if ac.layout.shape != bc.layout.shape:
        return 1e300
    var total = 0.0
    for i in range(ac.size):
        total += abs(Float64(ac.load(i)) - Float64(bc.load(i)))
    return total / Float64(ac.size)


def _same(
    mut results: TensorTestResults,
    a: Tensor[F32],
    b: Tensor[F32],
    name: String,
    tol: Float64 = 1e-5,
) raises:
    var d = _max_diff(a, b)
    results.assert_close(
        Float64(Int(d <= tol)), 1, name + " (" + String(d) + ")"
    )


# ===----------------------------------------------------------------------=== #
# One operation at a time
# ===----------------------------------------------------------------------=== #


def _grads(
    device: Device, op: Int
) raises -> Tuple[Tensor[F32], Tensor[F32], Tensor[F32]]:
    """The loss of operation `op` on fixed inputs, and the gradients of its
    two inputs, computed on `device`."""
    var tape = Tape[F32]()
    var a = tape.leaf(_rand([6, 5], 1).to(device), name="a")
    var b = tape.leaf(_rand([6, 5], 2).to(device), name="b")
    var row = tape.leaf(_rand([5], 3).to(device), name="row")
    var loss: Value
    if op == 0:
        loss = ag.sum(tape, ag.mul(tape, ag.add(tape, a, b), b))
    elif op == 1:
        loss = ag.mean(tape, ag.sigmoid(tape, ag.add(tape, a, row)))
    elif op == 2:
        loss = ag.mse(tape, ag.tanh(tape, a), b)
    elif op == 3:
        var h = ag.relu(tape, ag.reshape(tape, a, [3, 10]))
        loss = ag.sum(tape, ag.mul(tape, h, ag.reshape(tape, b, [3, 10])))
    else:
        var w = tape.leaf(_rand([4, 5], 4).to(device), name="w")
        var bias = tape.leaf(_rand([4], 5).to(device), name="bias")
        var logits = ag.linear(tape, a, w, bias)
        loss = ag.cross_entropy(tape, logits, [0, 3, 1, 2, 3, 0])
        tape.backward(loss)
        return (tape[loss].cpu(), tape.grad(a).cpu(), tape.grad(w).cpu())
    tape.backward(loss)
    var gb = tape.grad(b).cpu() if op != 1 else tape.grad(row).cpu()
    return (tape[loss].cpu(), tape.grad(a).cpu(), gb^)


def check_tape_ops(mut results: TensorTestResults) raises:
    print("\nTest: tape operations on the GPU")
    var names = [
        "add mul sum",
        "row add sigmoid mean",
        "tanh mse",
        "reshape relu",
        "linear cross_entropy",
    ]
    for op in range(5):
        var cpu = _grads(Device.cpu(), op)
        var gpu = _grads(Device.gpu(), op)
        _same(results, cpu[0], gpu[0], names[op] + ": loss")
        _same(results, cpu[1], gpu[1], names[op] + ": first gradient")
        _same(results, cpu[2], gpu[2], names[op] + ": second gradient")


# ===----------------------------------------------------------------------=== #
# Whole steps
# ===----------------------------------------------------------------------=== #


struct Net(Module, Movable):
    """conv -> relu_ -> pool -> linear -> relu -> linear, on 8 x 8 images."""

    comptime dtype = F32
    var conv: Conv2d[F32]
    var fc1: Linear[F32]
    var fc2: Linear[F32]

    def __init__(out self, device: Device) raises:
        random.seed(11)
        self.conv = Conv2d[F32](2, 6, 3, padding=1, device=device)
        self.fc1 = Linear[F32](6 * 4 * 4, 20, device=device)
        self.fc2 = Linear[F32](20, 5, device=device)

    def __call__[d: DType, //](
        self, mut tape: Tape[d], x: Value
    ) raises -> Value:
        var h = ag.max_pool2d(tape, ag.relu_(tape, self.conv(tape, x)), 2)
        h = ag.reshape(tape, h, [tape[h].layout.shape[0], 6 * 4 * 4])
        return self.fc2(tape, ag.relu(tape, self.fc1(tape, h)))

    def autocast(self, mut tape: Tape[BF16], x: Value) raises -> Value:
        """The same network on a bfloat16 tape, written with `param_cast`: the
        reference for `__call__` on that tape."""

        def p(var r: ParamRef[F32]) raises {mut tape} -> Value:
            return tape.param_cast(r)

        var c = ag.conv2d(
            tape,
            x,
            p(ParamRef(self.conv.weight)),
            p(ParamRef(self.conv.bias)),
            padding=1,
        )
        var h = ag.max_pool2d(tape, ag.relu_(tape, c), 2)
        h = ag.reshape(tape, h, [tape[h].layout.shape[0], 6 * 4 * 4])
        h = ag.linear(
            tape, h, p(ParamRef(self.fc1.weight)), p(ParamRef(self.fc1.bias))
        )
        return ag.linear(
            tape,
            ag.relu(tape, h),
            p(ParamRef(self.fc2.weight)),
            p(ParamRef(self.fc2.bias)),
        )

    def parameters(self) -> List[ParamRef[F32]]:
        var p = self.conv.parameters()
        p.extend(self.fc1.parameters())
        p.extend(self.fc2.parameters())
        return p^


def _forward[
    d: DType, //
](model: Some[Module], mut tape: Tape[d], x: Value) raises -> Value:
    """Call a model that is known only as a `Module`."""
    return model(tape, x)


comptime BATCH = 12
comptime STEPS = 3


def _batch(step: Int) raises -> Tuple[Tensor[F32], List[Int]]:
    var x = _rand([BATCH, 2, 8, 8], 100 + step)
    var labels = List[Int]()
    for i in range(BATCH):
        labels.append((i * 3 + step) % 5)
    return x^, labels^


def _eager_steps(
    device: Device, adam: Bool
) raises -> Tuple[List[Float64], Tensor[F32]]:
    """The losses of STEPS steps from the same start, and the final weight
    of the first linear layer."""
    var net = Net(device)
    var sgd = SGD[F32](net.parameters(), lr=0.1)
    var opt = Adam[F32](net.parameters(), lr=0.01)
    var tape = Tape[F32]()
    var losses = List[Float64]()
    for s in range(STEPS):
        var b = _batch(s)
        if adam:
            opt.zero_grad()
        else:
            sgd.zero_grad()
        var loss = ag.cross_entropy(
            tape, net(tape, tape.input(b[0].to(device))), b[1]
        )
        tape.backward(loss)
        if adam:
            opt.step()
        else:
            sgd.step()
        losses.append(Float64(tape[loss].cpu().item()))
        tape.reset()
    return losses^, net.fc1.weight.value.cpu()


def _captured_steps(adam: Bool) raises -> Tuple[List[Float64], Tensor[F32]]:
    """The same steps as `_eager_steps` on the GPU, recorded once and
    replayed, with new inputs copied in before each replay."""
    var gpu = Device.gpu()
    var net = Net(gpu)
    var sgd = SGD[F32](net.parameters(), lr=0.1)
    var opt = Adam[F32](net.parameters(), lr=0.01)
    var tape = Tape[F32]()
    var x = Tensor[F32].zeros([BATCH, 2, 8, 8], gpu)
    var labels = Tensor[DType.int32].zeros([BATCH], gpu)
    var loss = Tensor[F32].zeros(List[Int](), gpu)

    def step() raises {
        mut tape,
        mut sgd,
        mut opt,
        imm net,
        imm x,
        imm labels,
        imm loss,
        imm adam,
    }:
        if adam:
            opt.zero_grad()
        else:
            sgd.zero_grad()
        var l = ag.cross_entropy(tape, net(tape, tape.input(x.view())), labels)
        tape.backward(l)
        if adam:
            opt.step()
        else:
            sgd.step()
        var out = loss.view()
        out.copy_from(tape[l])
        tape.reset()

    var graph = capture(gpu, step)
    var losses = List[Float64]()
    for s in range(STEPS):
        var b = _batch(s)
        x.copy_from(b[0])
        var host = Tensor[DType.int32]([BATCH])
        for i in range(BATCH):
            host.store(i, Int32(b[1][i]))
        labels.copy_from(host)
        graph.replay()
        losses.append(Float64(loss.cpu().item()))
    return losses^, net.fc1.weight.value.cpu()


def _bf16_steps(
    adam: Bool, *, captured: Bool, manual: Bool = False
) raises -> Tuple[List[Float64], Tensor[F32]]:
    """The steps of `_eager_steps` on the GPU on a bfloat16 tape, with
    float32 parameters and optimizers: run one by one, or recorded once and
    replayed. `manual` takes `Net.autocast` instead of the module call."""
    var gpu = Device.gpu()
    var net = Net(gpu)
    var sgd = SGD[F32](net.parameters(), lr=0.1)
    var opt = Adam[F32](net.parameters(), lr=0.01)
    var tape = Tape[BF16]()
    var x = Tensor[F32].zeros([BATCH, 2, 8, 8], gpu)
    var labels = Tensor[DType.int32].zeros([BATCH], gpu)
    var loss = Tensor[F32].zeros(List[Int](), gpu)

    def step() raises {
        mut tape,
        mut sgd,
        mut opt,
        imm net,
        imm x,
        imm labels,
        imm loss,
        imm adam,
        imm manual,
    }:
        if adam:
            opt.zero_grad()
        else:
            sgd.zero_grad()
        var input = tape.input(x.cast[BF16]())
        var logits = net.autocast(tape, input) if manual else _forward(
            net, tape, input
        )
        var l = ag.cross_entropy(tape, logits, labels)
        tape.backward(l)
        if adam:
            opt.step()
        else:
            sgd.step()
        var out = loss.view()
        out.copy_from(tape[l].cast[F32]())
        tape.reset()

    var graph = Optional[StepGraph]()
    if captured:
        graph = capture(gpu, step)
    var losses = List[Float64]()
    for s in range(STEPS):
        var b = _batch(s)
        x.copy_from(b[0])
        var host = Tensor[DType.int32]([BATCH])
        for i in range(BATCH):
            host.store(i, Int32(b[1][i]))
        labels.copy_from(host)
        if captured:
            graph.value().replay()
        else:
            step()
        losses.append(Float64(loss.cpu().item()))
    return losses^, net.fc1.weight.value.cpu()


def check_bf16_steps(mut results: TensorTestResults) raises:
    print("\nTest: bfloat16 training steps on the GPU, eager and captured")
    for adam in [False, True]:
        var name = String("Adam") if adam else String("SGD")
        var f32 = _eager_steps(Device.gpu(), adam)
        var eager = _bf16_steps(adam, captured=False)
        var captured = _bf16_steps(adam, captured=True)
        var manual = _bf16_steps(adam, captured=False, manual=True)
        for s in range(STEPS):
            # 8 bits of mantissa: the losses follow float32 to about 1%.
            results.assert_close(
                eager[0][s],
                f32[0][s],
                name + " step " + String(s) + ": bfloat16 loss",
                2e-2,
            )
            results.assert_close(
                captured[0][s],
                eager[0][s],
                name + " step " + String(s) + ": replayed bfloat16 loss",
                1e-6,
            )
            results.assert_close(
                eager[0][s],
                manual[0][s],
                name + " step " + String(s) + ": module against param_cast",
                1e-6,
            )
        _same(
            results,
            manual[1],
            eager[1],
            name + ": module weights against param_cast",
            1e-7,
        )
        if adam:
            # Adam moves a weight up to lr per step whatever its gradient,
            # so where the rounding flips the sign of a tiny gradient the
            # two runs part by up to 2 lr per step: a bound on the largest
            # difference holds for any gradient, and did for the gradients
            # of wrong labels. The mean difference is 0.0009 here, 6% of
            # how far the weights move, and 0.012 with those gradients.
            var d = _mean_diff(f32[1], eager[1])
            results.assert_close(
                Float64(Int(d <= 0.003)),
                1,
                name + ": bfloat16 weights after the steps (" + String(d) + ")",
            )
        else:
            _same(
                results,
                f32[1],
                eager[1],
                name + ": bfloat16 weights after the steps",
                0.02,
            )
        _same(
            results,
            eager[1],
            captured[1],
            name + ": bfloat16 weights after replays",
            1e-7,
        )


def _all_layers(device: Device) raises -> Sequential[F32]:
    """Every layer of `ember.nn`, and two linear layers with one weight."""
    random.seed(12)
    var model = Sequential[F32]()
    model.append(Conv2d[F32](2, 6, 3, padding=1, device=device))
    model.append(ReLU[F32](inplace=True))
    model.append(MaxPool2d[F32](2))
    model.append(Flatten[F32]())
    model.append(Linear[F32](6 * 4 * 4, 20, device=device))
    model.append(GELU[F32]())
    var first = Linear[F32](20, 20, device=device)
    var second = Linear[F32](20, 20, device=device)
    second.weight = Parameter[F32](share=first.weight)
    model.append(first^)
    model.append(LeakyReLU[F32]())
    model.append(second^)
    model.append(SiLU[F32]())
    model.append(ELU[F32]())
    model.append(Softplus[F32]())
    model.append(Sigmoid[F32]())
    model.append(Tanh[F32]())
    model.append(Linear[F32](20, 5, device=device))
    return model^


def _all_layers_steps[
    d: DType
](device: Device, *, captured: Bool) raises -> Tuple[
    List[Float64], List[Tensor[F32]]
]:
    """The losses of STEPS SGD steps of `_all_layers` on a tape of `d`, and
    the parameters after them."""
    var model = _all_layers(device)
    var opt = SGD[F32](model.parameters(), lr=0.5)
    var tape = Tape[d]()
    var x = Tensor[F32].zeros([BATCH, 2, 8, 8], device)
    var labels = Tensor[DType.int32].zeros([BATCH], device)
    var loss = Tensor[F32].zeros(List[Int](), device)

    def step() raises {
        mut tape, mut opt, imm model, imm x, imm labels, imm loss
    }:
        opt.zero_grad()
        var l = ag.cross_entropy(
            tape, _forward(model, tape, tape.input(x.cast[d]())), labels
        )
        tape.backward(l)
        opt.step()
        var out = loss.view()
        out.copy_from(tape[l].cast[F32]())
        tape.reset()

    var graph = Optional[StepGraph]()
    if captured:
        graph = capture(device, step)
    var losses = List[Float64]()
    for s in range(STEPS):
        var b = _batch(s)
        x.copy_from(b[0])
        var host = Tensor[DType.int32]([BATCH])
        for i in range(BATCH):
            host.store(i, Int32(b[1][i]))
        labels.copy_from(host)
        if captured:
            graph.value().replay()
        else:
            step()
        losses.append(Float64(loss.cpu().item()))
    var weights = List[Tensor[F32]]()
    for p in model.parameters():
        weights.append(p.tensor().cpu())
    return losses^, weights^


def check_module_dtypes[d: DType](mut results: TensorTestResults) raises:
    print("\nTest: a Sequential of every layer on a", d, "tape")
    var name = String(d)
    var start = _all_layers(Device.cpu()).parameters()
    var cpu = _all_layers_steps[d](Device.cpu(), captured=False)
    var eager = _all_layers_steps[d](Device.gpu(), captured=False)
    var captured = _all_layers_steps[d](Device.gpu(), captured=True)
    var tol = 1e-5 if d == F32 else 2e-2
    for s in range(STEPS):
        var step = name + " step " + String(s)
        results.assert_close(eager[0][s], cpu[0][s], step + ": GPU loss", tol)
        results.assert_close(
            captured[0][s], eager[0][s], step + ": replayed loss", 1e-6
        )
    # Four weights and five biases: the tied weight counts once.
    results.assert_close(Float64(len(start)), 9, "distinct parameters", atol=0)
    for i in range(len(start)):
        var at = name + " parameter " + String(i)
        results.assert_close(
            Float64(Int(_max_diff(start[i].tensor(), eager[1][i]) > 0)),
            1,
            at + " moved",
        )
        _same(results, cpu[1][i], eager[1][i], at + " on the GPU", tol)
        _same(results, eager[1][i], captured[1][i], at + " replayed", 1e-7)


def _tied_weight[
    d: DType
](mut results: TensorTestResults, *, captured: Bool, passes: Int) raises:
    """One weight w in two layers: y = w (w x) and dy/dw = 2 w x, exact in
    bfloat16. The backward passes after the first add to the gradient."""
    var gpu = Device.gpu()
    var first = Linear[F32](1, 1, bias=False, device=gpu)
    var second = Linear[F32](1, 1, bias=False, device=gpu)
    first.weight.value.fill(1.5)
    second.weight = Parameter[F32](share=first.weight)
    var weight = ParamRef(first.weight)
    var model = Sequential[F32]()
    model.append(first^)
    model.append(ReLU[F32]())
    model.append(second^)
    var tape = Tape[d]()
    var x = Tensor[F32].zeros([1, 1], gpu)
    var output = Tensor[F32].zeros([1, 1], gpu)

    def step() raises {
        mut tape, imm model, imm weight, imm x, imm output, imm passes
    }:
        weight.set_has_grad(False)
        for _ in range(passes):
            var y = _forward(model, tape, tape.input(x.cast[d]()))
            var out = output.view()
            out.copy_from(tape[y].cast[F32]())
            tape.backward(y)
            tape.reset()

    var graph = Optional[StepGraph]()
    if captured:
        graph = capture(gpu, step)
    var name = String(
        d, " tied weight, ", passes, " passes, captured=", captured
    )
    # The second input shows that a step starts from a new gradient.
    for value in [Float32(2), Float32(4)]:
        x.copy_from(Tensor[F32]([1, 1], value))
        if captured:
            graph.value().replay()
        else:
            step()
        results.assert_close(
            Float64(output.cpu().item()),
            2.25 * Float64(value),
            name + ": output",
            rtol=0,
            atol=0,
        )
        results.assert_close(
            Float64(weight.grad_tensor().cpu().item()),
            3.0 * Float64(value) * Float64(passes),
            name + ": gradient",
            rtol=0,
            atol=0,
        )


def check_tied_weight(mut results: TensorTestResults) raises:
    print("\nTest: a tied weight on the GPU, eager and captured")
    for captured in [False, True]:
        for passes in [1, 2]:
            _tied_weight[F32](results, captured=captured, passes=passes)
            _tied_weight[BF16](results, captured=captured, passes=passes)


def _orphan_graph(
    adam: Bool,
    x: Tensor[F32],
    labels: Tensor[DType.int32],
    loss: Tensor[F32],
) raises -> StepGraph:
    """The step of `_captured_steps`, recorded. The model, the optimizers
    and the tape are gone when this returns: only the graph has their
    memory."""
    var gpu = Device.gpu()
    var net = Net(gpu)
    var sgd = SGD[F32](net.parameters(), lr=0.1)
    var opt = Adam[F32](net.parameters(), lr=0.01)
    var tape = Tape[F32]()

    def step() raises {
        mut tape,
        mut sgd,
        mut opt,
        imm net,
        imm x,
        imm labels,
        imm loss,
        imm adam,
    }:
        if adam:
            opt.zero_grad()
        else:
            sgd.zero_grad()
        var l = ag.cross_entropy(tape, net(tape, tape.input(x.view())), labels)
        tape.backward(l)
        if adam:
            opt.step()
        else:
            sgd.step()
        var out = loss.view()
        out.copy_from(tape[l])
        tape.reset()

    return capture(gpu, step)


def _orphan_steps(adam: Bool) raises -> Tuple[List[Float64], Float64]:
    """The losses of `_captured_steps` from a graph that is all that is left
    of its model, and the number of elements that the replays changed in
    tensors made after the capture."""
    var gpu = Device.gpu()
    var x = Tensor[F32].zeros([BATCH, 2, 8, 8], gpu)
    var labels = Tensor[DType.int32].zeros([BATCH], gpu)
    var loss = Tensor[F32].zeros(List[Int](), gpu)
    var graph = _orphan_graph(adam, x, labels, loss)
    # New tensors of many sizes: they get the memory that is free now.
    var later = List[Tensor[F32]]()
    var size = 1
    while size <= 1 << 18:
        for extra in range(3):
            var t = Tensor[F32].zeros([size + extra * (size // 2)], gpu)
            t.fill(1000)
            later.append(t^)
        size *= 2
    var losses = List[Float64]()
    for s in range(STEPS):
        var b = _batch(s)
        x.copy_from(b[0])
        var host = Tensor[DType.int32]([BATCH])
        for i in range(BATCH):
            host.store(i, Int32(b[1][i]))
        labels.copy_from(host)
        graph.replay()
        losses.append(Float64(loss.cpu().item()))
    var changed = 0
    for k in range(len(later)):
        var back = later[k].cpu()
        for i in range(back.size):
            if back.load(i) != 1000:
                changed += 1
    return losses^, Float64(changed)


def check_graph_keeps_tensors(mut results: TensorTestResults) raises:
    """A graph shares the memory of the tensors its step uses: a replay is
    right after the model is gone and new tensors exist."""
    print("\nTest: a captured step after its model is gone")
    for adam in [False, True]:
        var name = String("Adam") if adam else String("SGD")
        var captured = _captured_steps(adam)
        var orphan = _orphan_steps(adam)
        for s in range(STEPS):
            results.assert_close(
                orphan[0][s],
                captured[0][s],
                name + " step " + String(s) + ": loss without the model",
                1e-6,
            )
        results.assert_close(
            orphan[1], 0, name + ": tensors made after the capture"
        )


def check_training_steps(mut results: TensorTestResults) raises:
    print("\nTest: training steps on the GPU, eager and captured")
    for adam in [False, True]:
        var name = String("Adam") if adam else String("SGD")
        var cpu = _eager_steps(Device.cpu(), adam)
        var gpu = _eager_steps(Device.gpu(), adam)
        var captured = _captured_steps(adam)
        for s in range(STEPS):
            results.assert_close(
                gpu[0][s],
                cpu[0][s],
                name + " step " + String(s) + ": GPU loss",
                1e-5,
            )
            results.assert_close(
                captured[0][s],
                gpu[0][s],
                name + " step " + String(s) + ": replayed loss",
                1e-6,
            )
        _same(results, cpu[1], gpu[1], name + ": weights after the steps")
        _same(
            results, gpu[1], captured[1], name + ": weights after replays", 1e-7
        )


def _conv_grads64(device: Device, shape: List[Int]) raises -> List[Tensor[F64]]:
    """The output and the gradients of a float64 convolution with a bias:
    `shape` is [batch, channels, out channels, size, kernel, stride,
    padding]."""

    def values(shape: List[Int], seed: Int) raises -> Tensor[F64]:
        return _rand(shape, seed).cast[F64]()

    var tape = Tape[F64]()
    var k = shape[4]
    var x = tape.leaf(
        values([shape[0], shape[1], shape[3], shape[3]], 31).to(device)
    )
    var w = tape.leaf(values([shape[2], shape[1], k, k], 32).to(device))
    var b = tape.leaf(values([shape[2]], 33).to(device))
    var y = ag.conv2d(tape, x, w, b, stride=shape[5], padding=shape[6])
    var out = List[Tensor[F64]]()
    out.append(tape[y].cpu())
    tape.backward(ag.mean(tape, ag.mul(tape, y, y)))
    out.append(tape.grad(w).cpu())
    out.append(tape.grad(b).cpu())
    out.append(tape.grad(x).cpu())
    return out^


def check_float64_conv(mut results: TensorTestResults) raises:
    print("\nTest: float64 convolutions on the GPU")
    # 1 to 3 channels with a 3 x 3 kernel run the direct weight-gradient
    # kernel, which stages its rows in shared memory: with the 8 warps of
    # the 4-byte types its 8-byte form needed 117 and 142 KB of a block's
    # 99, and no program with a float64 convolution compiled.
    var shapes: List[List[Int]] = [
        [16, 1, 32, 28, 3, 1, 1],
        [16, 2, 8, 12, 3, 1, 1],
        [9, 3, 40, 17, 3, 1, 0],
        [4, 8, 16, 14, 3, 1, 1],
        [4, 16, 8, 9, 5, 2, 2],
    ]
    var parts = ["output", "weight gradient", "bias gradient", "input gradient"]
    for s in shapes:
        var cpu = _conv_grads64(Device.cpu(), s)
        var gpu = _conv_grads64(Device.gpu(), s)
        for i in range(4):
            var worst = 0.0
            var largest = 1e-300
            for e in range(cpu[i].size):
                var d = abs(cpu[i].load(e) - gpu[i].load(e))
                if isnan(d) or gpu[i].size != cpu[i].size:
                    worst = 1e300
                    break
                worst = max(worst, d)
                largest = max(largest, abs(cpu[i].load(e)))
            results.assert_close(
                Float64(Int(worst <= 1e-12 * largest)),
                1,
                String(
                    s[1],
                    " channels, kernel ",
                    s[4],
                    ": ",
                    parts[i],
                    " (",
                    worst / largest,
                    ")",
                ),
            )


def check_helpers(mut results: TensorTestResults) raises:
    print("\nTest: a NaN counts as a difference")
    var zero = Tensor[F32].zeros([4], Device.cpu())
    var bad = Tensor[F32].zeros([4], Device.cpu())
    bad.store(2, Float32(0) / Float32(0))
    results.assert_close(
        Float64(Int(_max_diff(zero, bad) > 1)),
        1,
        "a NaN in a largest difference",
    )
    results.assert_close(
        Float64(Int(_max_diff(bad, bad) > 1)), 1, "a NaN on both sides"
    )
    results.assert_close(
        Float64(Int(_mean_diff(zero, bad) <= 1e300)),
        0,
        "a NaN in a mean difference",
    )


def check_capture_errors(mut results: TensorTestResults) raises:
    print("\nTest: what a captured step may not do")
    var gpu = Device.gpu()
    var t = Tensor[F32].zeros([4], gpu)

    def reads_host() raises {imm t}:
        _ = t.cpu()

    var raised = False
    try:
        _ = capture(gpu, reads_host)
    except:
        raised = True
    results.assert_close(Float64(Int(raised)), 1, "a copy to the host raises")
    # The context records nothing after a failed capture: this runs eagerly.
    var u = t + t
    results.assert_close(Float64(u.cpu().load(0)), 0, "eager work after it")
    var cpu_raised = False
    try:
        _ = capture(Device.cpu(), reads_host)
    except:
        cpu_raised = True
    results.assert_close(
        Float64(Int(cpu_raised)), 1, "capture on the CPU raises"
    )


def check_captured_slices(mut results: TensorTestResults) raises:
    print("\nTest: a product in K slices in a captured step")
    # The slices of this product add to C in order, behind locks in a
    # buffer of the launch. A replay has to find that buffer and its zeros
    # again, with new inputs at every replay.
    var gpu = Device.gpu()
    var a = Tensor[F32].zeros([4096, 128], gpu)
    var b = Tensor[F32].zeros([4096, 784], gpu)
    var c = Tensor[F32].zeros([128, 784], gpu)

    def step() raises {imm a, imm b, imm c}:
        var out = c.view()
        out.copy_from(matmul_tn(a, b))

    var graph = capture(gpu, step)
    var worst = 0.0
    var worst_eager = 0.0
    for s in range(4):
        var host_a = _rand([4096, 128], 100 + s)
        var host_b = _rand([4096, 784], 200 + s)
        a.copy_from(host_a)
        b.copy_from(host_b)
        graph.replay()
        worst = max(worst, _max_diff(matmul_tn(host_a, host_b), c.cpu()))
        # The slices add in one order: the same bits as outside the graph.
        worst_eager = max(worst_eager, _max_diff(matmul_tn(a, b), c))
    # Sums of 4096 products between -1 and 1 cancel: the CPU and the GPU,
    # which add in different orders, differ by up to 1e-4.
    results.assert_close(worst, 0, "replays against the CPU", atol=5e-4)
    results.assert_close(
        worst_eager, 0, "replays against the eager product", atol=0
    )


def _pair(a: Float32, b: Float32) raises -> Tensor[F32]:
    var t = Tensor[F32]([2])
    t.store(0, a)
    t.store(1, b)
    return t^


def _shared_branch[d: DType](
    device: Device, replay: Bool, cut: Int, reverse: Bool, mut results: TensorTestResults
) raises:
    var p = Parameter(_pair(2, 1).to(device))
    var opt = SGD[F32]([ParamRef(p)], lr=0.125)
    var x = Tensor[F32].zeros([2], device)
    var left = _pair(2, -3).cast[d]().to(device)
    var right = _pair(-5, 1).cast[d]().to(device)
    var loss = Tensor[F32].zeros(List[Int](), device)

    def step() raises {
        mut opt, imm p, imm x, imm left, imm right, imm cut, imm reverse, imm loss
    }:
        opt.zero_grad()
        var tape = Tape[d]()
        var w = tape.param_cast(ParamRef(p))
        var h = ag.mul(tape, w, tape.input(x.cast[d]()))
        var terms = List[Value]()
        for j in range(2):
            var i = 1 - j if reverse else j
            var edge = ag.detach(tape, h) if i == cut else h
            assert_equal(tape.needs_grad(edge), i != cut)
            assert_true(tape[h]._overlaps(tape[edge]))
            var scale = left.view() if i == 0 else right.view()
            terms.append(ag.mul(tape, edge, tape.input(scale^)))
        var total = ag.sum(tape, ag.add(tape, terms[0], terms[1]))
        var dest = loss.view()
        dest.copy_from(tape[total].cast[F32]())
        tape.backward(total)
        opt.step()

    var graph = Optional[StepGraph]()
    if replay:
        graph = capture(device, step)
    var expected = _pair(2, 1)
    var slope = _pair(-3, -2)
    if cut == 0:
        slope = _pair(-5, 1)
    elif cut == 1:
        slope = _pair(2, -3)
    for batch in [_pair(3, 0), _pair(-2, 4)]:
        x.copy_from(batch)
        if replay:
            graph.value().replay()
        else:
            step()
        var want = (
            -3 * expected.load(0) * batch.load(0)
            - 2 * expected.load(1) * batch.load(1)
        )
        results.assert_close(
            Float64(loss.cpu().item()), Float64(want), "shared loss", rtol=0, atol=0
        )
        for i in range(2):
            var grad = slope.load(i) * batch.load(i)
            assert_equal(p.grad.cpu().load(i), grad)
            expected.store(i, expected.load(i) - 0.125 * grad)
            assert_equal(p.value.cpu().load(i), expected.load(i))


def training_gpu_test() raises:
    var results = TensorTestResults()
    for cut in [-1, 0, 1]:
        for reverse in [False, True]:
            _shared_branch[F32](Device.cpu(), False, cut, reverse, results)
            _shared_branch[BF16](Device.cpu(), False, cut, reverse, results)
            if gpu_count():
                for replay in [False, True]:
                    _shared_branch[F32](Device.gpu(), replay, cut, reverse, results)
                    _shared_branch[BF16](Device.gpu(), replay, cut, reverse, results)
    if gpu_count() == 0:
        print("No GPU: skipping the GPU training tests")
    else:
        check_helpers(results)
        check_tape_ops(results)
        check_training_steps(results)
        check_graph_keeps_tensors(results)
        check_bf16_steps(results)
        check_module_dtypes[F32](results)
        check_module_dtypes[BF16](results)
        check_tied_weight(results)
        check_float64_conv(results)
        check_capture_errors(results)
        check_captured_slices(results)
    results.print_summary()
    if results.failed > 0:
        raise Error(String(results.failed) + " training checks failed")
