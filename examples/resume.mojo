# Snapshots in memory: go back to update 3, before a learning-rate change, and
# repeat the remaining updates. Checks each loss and rate against the first run.
from std.testing import assert_equal

from ember import Device, Tensor, gpu_count
from ember.autograd import Tape, cross_entropy
from ember.nn import (
    Buffers,
    Linear,
    ModuleState,
    Sequential,
    SiLU,
    get_rng_state,
    seed,
    set_rng_state,
)
from ember.ops import randn
from ember.optim import SGD, StepLR
from ember.tensor import capture

comptime F32 = DType.float32
comptime UPDATES = 8


def train(
    model: Sequential[F32],
    mut opt: SGD[F32],
    mut schedule: StepLR,
    device: Device,
    start: Int,
    stop: Int,
) raises -> List[Float64]:
    """Run the updates after `start` and return each rate and loss."""
    var tape = Tape[F32]()
    var x = Tensor[F32].zeros([32, 8], device)
    var labels = Tensor[DType.int32].zeros([32], device)
    var loss = Tensor[F32].zeros(List[Int](), device)
    var host = Tensor[DType.int32]([32])
    for i in range(32):
        host.store(i, Int32(i % 3))
    labels.copy_from(host)

    def step() raises {
        mut tape, mut opt, imm model, imm x, imm labels, imm loss
    }:
        opt.zero_grad()
        var value = cross_entropy(
            tape, model(tape, tape.input(x.view())), labels
        )
        tape.backward(value)
        opt.step()
        var out = loss.view()
        out.copy_from(tape[value])
        tape.reset()

    var history = List[Float64]()
    if device.is_gpu():
        # Capture after restoring. An older graph cannot replay.
        var graph = capture(device, step)
        for _ in range(start, stop):
            x.copy_from(randn[F32]([32, 8]))
            history.append(opt.group_lr_exact(0))
            graph.replay()
            schedule.step(opt)
            history.append(Float64(loss.cpu().item()))
    else:
        for _ in range(start, stop):
            x.copy_from(randn[F32]([32, 8]))
            history.append(opt.group_lr_exact(0))
            step()
            schedule.step(opt)
            history.append(Float64(loss.item()))
    return history^


def check(device: Device) raises:
    seed(42)
    var model = Sequential[F32]()
    model.append(Linear[F32](8, 16, device=device))
    model.append(SiLU[F32]())
    model.append(Linear[F32](16, 3, device=device))
    var opt = SGD[F32](model.parameters(), lr=0.1, momentum=0.9)
    opt.set_group_lr_exact(0, 0.1)
    var schedule = StepLR(opt, step_size=4, gamma=0.5)
    var buffers = Buffers[F32]()
    _ = train(model, opt, schedule, device, 0, 3)

    # --8<-- [start:save]
    var completed = 3
    var weights = ModuleState[F32](
        model.named_parameters(), buffers.named_buffers()
    )
    var optimizer_state = opt.state_dict()
    var schedule_state = schedule.state_dict(opt, step=completed)
    var rng = get_rng_state()
    # --8<-- [end:save]

    var expected = train(model, opt, schedule, device, completed, UPDATES)
    assert_equal(expected[0], 0.1)  # update 4
    assert_equal(expected[2], 0.05)  # update 5

    # --8<-- [start:restore]
    weights.restore(model.named_parameters(), buffers.named_buffers())
    opt.load_state_dict(optimizer_state)
    schedule.load_state_dict(opt, schedule_state, step=completed)
    set_rng_state(rng)
    # Capture GPU graphs again before the next update.
    # --8<-- [end:restore]

    var repeated = train(model, opt, schedule, device, completed, UPDATES)
    assert_equal(len(repeated), 2 * (UPDATES - completed))
    for i in range(len(expected)):
        assert_equal(repeated[i], expected[i])
    print("ok repeated updates 4 to 8", "GPU" if device.is_gpu() else "CPU")


def main() raises:
    check(Device.cpu())
    if gpu_count():
        check(Device.gpu())
    else:
        print("no GPU: skipped the captured step")
