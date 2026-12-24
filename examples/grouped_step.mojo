# Upload two mini-batches at a time, replay the captured update once for each
# and read their losses together. Checks the losses, weights and Adam state
# against a run that uploads and reads every mini-batch by itself.
from std.testing import assert_equal

import ember.autograd as ag
from ember import Device, Tensor, gpu_count
from ember.nn import Linear
from ember.ops import narrow, select
from ember.optim import Adam
from ember.tensor import capture

comptime F32 = DType.float32
comptime COUNT = 5
comptime BATCH = 4


def train(group_size: Int) raises -> List[Float32]:
    var gpu = Device.gpu()
    var model = Linear[F32](3, 1, device=gpu)
    var weight = Tensor[F32]([1, 3], fill=0.5)
    model.weight.value.copy_from(weight)
    var opt = Adam[F32](model.parameters(), lr=0.02)
    var tape = ag.Tape[F32]()
    var images = Tensor[F32]([COUNT, BATCH, 3])
    var targets = Tensor[F32]([COUNT, BATCH, 1])
    for i in range(images.size):
        images.store(i, Float32(i % 7) - 3)
    for i in range(targets.size):
        targets.store(i, Float32(i % 3))
    var history = List[Float32]()

    # --8<-- [start:buffers]
    # The captured update always reads x and y and writes loss.
    var x = Tensor[F32].zeros([BATCH, 3], gpu)
    var y = Tensor[F32].zeros([BATCH, 1], gpu)
    var loss = Tensor[F32].zeros(List[Int](), gpu)
    # Extra GPU memory: one slot per mini-batch of a group.
    var group_x = Tensor[F32].zeros([group_size, BATCH, 3], gpu)
    var group_y = Tensor[F32].zeros([group_size, BATCH, 1], gpu)
    var group_loss = Tensor[F32].zeros([group_size], gpu)
    # --8<-- [end:buffers]

    def step() raises {mut tape, mut opt, imm model, imm x, imm y, imm loss}:
        opt.zero_grad()
        var prediction = model(tape, tape.input(x.view()))
        var value = ag.mse(tape, prediction, tape.input(y.view()))
        tape.backward(value)
        opt.step()
        var out = loss.view()
        out.copy_from(tape[value])
        tape.reset()

    var graph = capture(gpu, step)
    # --8<-- [start:groups]
    for start in range(0, COUNT, group_size):
        var n = min(group_size, COUNT - start)  # the last group can be short
        var slots_x = narrow(group_x, 0, 0, n)
        var slots_y = narrow(group_y, 0, 0, n)
        slots_x.copy_from(narrow(images, 0, start, n))  # one upload per input
        slots_y.copy_from(narrow(targets, 0, start, n))
        for i in range(n):
            x.copy_from(select(group_x, 0, i))  # a copy on the GPU
            y.copy_from(select(group_y, 0, i))
            graph.replay()  # one update
            var slot = select(group_loss, 0, i)
            slot.copy_from(loss)  # before the next replay overwrites it
        var losses = narrow(group_loss, 0, 0, n).cpu()  # one read
        for i in range(n):
            history.append(losses.load(i))
    # --8<-- [end:groups]

    var state = opt.state_dict()
    assert_equal(Int(state.steps[0]), COUNT)
    var trained = model.weight.value.cpu()
    for i in range(3):
        history.append(trained.load(i))
        history.append(state.buffer("exp_avg", 0).load(i))
        history.append(state.buffer("exp_avg_sq", 0).load(i))
    return history^


def main() raises:
    if gpu_count() == 0:
        print("no GPU")
        return
    var single = train(1)
    var grouped = train(2)
    assert_equal(len(grouped), COUNT + 9)
    for i in range(len(single)):
        assert_equal(grouped[i], single[i])
    print("ok five updates in groups of 2, 2 and 1")
