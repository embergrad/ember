# Activations with their options, on a transposed slice and in a captured GPU
# step. Checks each result.
from std.testing import assert_true

from ember import Device, Tensor, gpu_count
from ember.autograd import Tape
import ember.autograd as ag
from ember.nn import GELU, Linear, Sequential
import ember.nn.functional as F
from ember.tensor import capture

comptime F32 = DType.float32


def close(got: Float32, want: Float64) raises:
    assert_true(abs(Float64(got) - want) <= 1e-5 * abs(want))


def in_window(i: Int) -> Bool:
    """Whether element `i` of a 4 x 6 matrix is in rows 1-2, columns 1-3."""
    return 1 <= i // 6 <= 2 and 1 <= i % 6 <= 3


def layers() raises:
    # --8<-- [start:layer]
    var model = Sequential[F32]()
    model.append(Linear[F32](6, 16))
    model.append(GELU[F32](approximate="tanh"))
    model.append(Linear[F32](16, 1))
    # --8<-- [end:layer]
    var out = model.forward(Tensor[F32]([4, 6], fill=1))
    assert_true(out.size == 4 and len(model.parameters()) == 4)
    print(model)


def leaky_relu() raises:
    var data = Tensor[F32]([3])
    data.store(0, -2)
    data.store(2, 3)
    # --8<-- [start:leaky_relu]
    var tape = Tape[F32]()
    var x = tape.leaf(data^)  # -2, 0, 3
    var y = F.leaky_relu(tape, x, negative_slope=0.1)
    tape.retain(y)
    tape.backward(ag.sum(tape, y))
    # --8<-- [end:leaky_relu]
    close(tape[y].load(0), -0.2)
    close(tape[y].load(2), 3)
    close(tape.grad(x).load(0), 0.1)
    close(tape.grad(x).load(1), 0.1)
    close(tape.grad(x).load(2), 1)
    print("LeakyReLU", tape[y].load(0), tape.grad(x).load(1))


def softplus() raises:
    var data = Tensor[F32]([4])
    for i in range(4):
        data.store(i, Float32(i - 1))
    # --8<-- [start:softplus]
    var tape = Tape[F32]()
    var x = tape.leaf(data^)  # -1, 0, 1, 2
    var y = F.softplus(tape, x, beta=2, threshold=2)
    tape.retain(y)
    tape.backward(ag.sum(tape, y))
    # --8<-- [end:softplus]
    var values: List[Float64] = [0.063464006, 0.346573590, 1.063464006, 2]
    var slopes: List[Float64] = [0.119202922, 0.5, 0.880797078, 1]
    for i in range(4):
        close(tape[y].load(i), values[i])
        close(tape.grad(x).load(i), slopes[i])
    print("Softplus", tape[y].load(2), tape.grad(x).load(2))


def view() raises:
    # Row 1 of the window is -1, 0, 1 and row 2 is 2, 1, 0.
    var data = Tensor[F32]([4, 6], fill=3)
    for c in range(1, 4):
        data.store(6 + c, Float32(c - 2))
        data.store(12 + c, Float32(3 - c))
    var values: List[Float32] = [2, -3, -0.5, 0.25, 7, 1.5]
    var factors = Tensor[F32]([3, 2])
    for i in range(6):
        factors.store(i, values[i])
    # --8<-- [start:view]
    var tape = Tape[F32]()
    var x = tape.leaf(data^)  # 4 x 6
    var rows = ag.slice(tape, x, 1, 1, 2, 3)  # rows 1-2, columns 1-3
    var window = ag.permute(tape, rows, [1, 0])  # 3 x 2, no copy
    var y = F.gelu(tape, window)
    tape.backward(y, factors^)  # one factor per output
    # --8<-- [end:view]
    # The slope of GELU at -1, 0, 1 and 2, 1, 0, times the factors.
    var want: List[Float64] = [
        -0.166630941, -0.25, 7.583208294, -3.255695403, 0.270828868, 0.75
    ]
    var grad = tape.grad(x).copy()
    for i in range(24):
        if in_window(i):
            close(grad.load(i), want[(i // 6 - 1) * 3 + i % 6 - 1])
        else:
            assert_true(grad.load(i) == 0)
    print("view", grad.load(7), grad.load(13))


def replayed() raises:
    var gpu = Device.gpu()
    # --8<-- [start:capture]
    var data = Tensor[F32].zeros([4, 6], gpu)
    var output = Tensor[F32].zeros([3, 2], gpu)
    var grad = Tensor[F32].zeros([4, 6], gpu)
    var gelu = GELU[F32](approximate="tanh")

    def step() raises {imm data, imm output, imm grad, imm gelu}:
        var tape = Tape[F32]()
        var x = tape.leaf(data.view())
        var rows = ag.slice(tape, x, 1, 1, 2, 3)
        var y = gelu(tape, ag.permute(tape, rows, [1, 0]))
        var output_view = output.view()
        output_view.copy_from(tape[y])
        tape.backward(ag.sum(tape, y))
        var grad_view = grad.view()
        grad_view.copy_from(tape.grad(x))

    var graph = capture(gpu, step)
    data.copy_from(Tensor[F32]([4, 6], fill=1))
    graph.replay()
    var first = output.cpu()
    data.copy_from(Tensor[F32]([4, 6], fill=-1))  # no new capture
    graph.replay()
    # --8<-- [end:capture]
    var second = output.cpu()
    for i in range(6):
        close(first.load(i), 0.841191991)
        close(second.load(i), -0.158808009)
    var g = grad.cpu()
    for i in range(24):
        if in_window(i):
            close(g.load(i), -0.082964084)
        else:
            assert_true(g.load(i) == 0)
    print("replayed", first.load(0), second.load(0))


def main() raises:
    layers()
    leaky_relu()
    softplus()
    view()
    if gpu_count() == 0:
        print("no GPU: skipped replayed")
        return
    replayed()
