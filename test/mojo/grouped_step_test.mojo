"""One captured update per mini-batch, one loss download per group."""

import ember.autograd as ag
from ember import Device, Tensor, gpu_count
from ember.nn import Parameter, ParamRef
from ember.ops import narrow, select
from ember.optim import Adam
from ember.tensor import StepGraph, capture
from test.utils.test_results import TensorTestResults

comptime F32 = DType.float32


def _train(
    device: Device, size: Int, mut results: TensorTestResults
) raises -> List[Float32]:
    var p = Parameter[F32](Tensor[F32].zeros([2], device))
    p.value.fill(1)
    var opt = Adam[F32]([ParamRef(p)], lr=0.02)
    var tape = ag.Tape[F32]()
    var x = Tensor[F32].zeros([2], device)
    var y = Tensor[F32].zeros([2], device)
    var loss = Tensor[F32].zeros(List[Int](), device)

    def update() raises {mut tape, mut opt, imm p, imm x, imm y, imm loss}:
        opt.zero_grad()
        var w = tape.param(ParamRef(p))
        var pred = ag.mul(tape, w, tape.input(x.view()))
        var value = ag.mse(tape, pred, tape.input(y.view()))
        tape.backward(value)
        opt.step()
        var dst = loss.view()
        dst.copy_from(tape[value])
        tape.reset()

    var graph = Optional[StepGraph]()
    if device.is_gpu():
        graph = capture(device, update)

    var xs = Tensor[F32].zeros([size, 2], device)
    var ys = Tensor[F32].zeros([size, 2], device)
    var losses = Tensor[F32].zeros([size], device)
    var values = List[Float32]()
    var reads = 0
    for start in range(0, 5, size):
        var n = min(size, 5 - start)
        var a = Tensor[F32]([n, 2])
        var b = Tensor[F32]([n, 2])
        for i in range(n * 2):
            a.store(i, Float32(2 * start + i - 3))
            b.store(i, Float32((2 * start + i) % 3 + 1))
        if size == 1:
            x.copy_from(select(a, 0, 0))
            y.copy_from(select(b, 0, 0))
        else:
            var ax = narrow(xs, 0, 0, n)
            var by = narrow(ys, 0, 0, n)
            ax.copy_from(a)
            by.copy_from(b)
        for i in range(n):
            if size > 1:
                x.copy_from(select(xs, 0, i))
                y.copy_from(select(ys, 0, i))
            if device.is_gpu():
                graph.value().replay()
            else:
                update()
            if size > 1:
                var slot = select(losses, 0, i)
                slot.copy_from(loss)
        if size == 1:
            values.append(loss.cpu().item())
        else:
            var host = narrow(losses, 0, 0, n).cpu()
            for i in range(n):
                values.append(host.load(i))
        reads += 1

    var state = opt.state_dict()
    results.assert_close(Float64(state.steps[0]), 5, "Adam updates")
    results.assert_close(Float64(reads), 5.0 if size == 1 else 3.0, "loss reads")
    var weights = p.value.cpu()
    for i in range(2):
        values.append(weights.load(i))
        values.append(state.buffer("exp_avg", 0).load(i))
        values.append(state.buffer("exp_avg_sq", 0).load(i))
    return values^


def _compare(device: Device, mut results: TensorTestResults) raises:
    var direct = _train(device, 1, results)
    var grouped = _train(device, 2, results)
    for i in range(11):
        results.assert_close(
            Float64(grouped[i]),
            Float64(direct[i]),
            "losses, weights and moments " + String(i),
            atol=0,
            rtol=0,
        )


def grouped_step_test() raises:
    var results = TensorTestResults()
    _compare(Device.cpu(), results)
    if gpu_count():
        _compare(Device.gpu(), results)
    else:
        print("No GPU: skipping grouped replay")
    results.print_summary()
    if results.failed:
        raise Error("grouped updates differ from per-step updates")
