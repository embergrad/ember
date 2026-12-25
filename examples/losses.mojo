# Cross-entropy with padding, class weights and one gradient factor per row,
# then the same loss in a captured GPU step. Checks each result.
from std.math import isnan, log
from std.testing import assert_true

from ember import Device, Tensor, gpu_count
from ember.autograd import Tape, Value
import ember.autograd as ag
from ember.nn import CrossEntropyLoss, NLLLoss
import ember.nn.functional as F
from ember.tensor import capture

comptime F32 = DType.float32
comptime I64 = DType.int64


def close(got: Float32, want: Float64) raises:
    assert_true(abs(Float64(got) - want) <= 1e-5 * max(1.0, abs(want)))


def class_weights() raises -> Tensor[F32]:
    var weight = Tensor[F32]([3])
    weight[0] = 1
    weight[1] = 2
    weight[2] = 4
    return weight^


def weighted_mean() raises:
    var weight = class_weights()
    # --8<-- [start:weights]
    var tape = Tape[F32]()
    var logits = tape.leaf(Tensor[F32](4, 3))  # zeros
    var loss = F.cross_entropy(
        tape,
        logits,
        [2, -100, 0, -100],  # rows 1 and 3 are padding
        weight=weight.view(),  # 1, 2, 4
        ignore_index=-100,
        label_smoothing=0.2,
    )
    tape.backward(loss)
    # --8<-- [end:weights]
    close(tape[loss].item(), 74 * log(Float64(3)) / 75)
    print("weighted mean", tape[loss].item())


def criterion_calls() raises:
    var weight = class_weights()
    # --8<-- [start:criterion]
    var criterion = CrossEntropyLoss(
        weight=weight.view(), ignore_index=-100, label_smoothing=0.2
    )
    var tape = Tape[F32]()
    var logits = tape.leaf(Tensor[F32](4, 3))
    var loss = criterion(tape, logits, [2, -100, 0, -100])
    # --8<-- [end:criterion]
    close(tape[loss].item(), 74 * log(Float64(3)) / 75)
    print("CrossEntropyLoss", tape[loss].item())


def seeded_rows() raises:
    var weight = class_weights()
    # --8<-- [start:rows]
    var tape = Tape[F32]()
    var logits = tape.leaf(Tensor[F32](4, 3))
    var rows = F.cross_entropy(
        tape,
        logits,
        [2, -100, 0, -100],
        weight=weight.view(),
        ignore_index=-100,
        reduction="none",
        label_smoothing=0.2,
    )
    var seeds = Tensor[F32]([4])  # one factor per row
    seeds[0] = 2
    seeds[1] = -3
    seeds[2] = -0.5
    seeds[3] = 7
    tape.backward(rows, seeds^)
    # --8<-- [end:rows]
    var want: List[Float64] = [104, 98, -202, 0, 0, 0, 10, -6.5, -3.5, 0, 0, 0]
    for i in range(12):
        close(tape.grad(logits).load(i), want[i] / 45)
    print("seeded rows", tape[rows].load(0), tape[rows].load(2))


# --8<-- [start:log_softmax]
def log_softmax(mut tape: Tape[F32], x: Value) raises -> Value:
    """Log-probabilities of scores [batch, classes]."""
    var z = ag.sub(tape, x, ag.max(tape, x, 1, keepdim=True))
    var total = ag.sum(tape, ag.exp(tape, z), 1, keepdim=True)
    return ag.sub(tape, z, ag.log(tape, total))


# --8<-- [end:log_softmax]


def nll_class() raises:
    var weight = class_weights()
    var tape = Tape[F32]()
    var logits = tape.leaf(Tensor[F32](2, 3))  # zeros
    # --8<-- [start:nllloss]
    var criterion = NLLLoss(weight=weight.view(), ignore_index=-100)
    var loss = criterion(tape, log_softmax(tape, logits), [2, -100])
    # --8<-- [end:nllloss]
    tape.backward(loss)
    close(tape[loss].item(), log(Float64(3)))
    close(tape.grad(logits)[0, 2], -2.0 / 3)
    print("NLLLoss", tape[loss].item())


def replayed() raises:
    var gpu = Device.gpu()
    var weight = class_weights().to(gpu)
    # --8<-- [start:capture]
    var scores = Tensor[F32].zeros([4, 3], gpu)
    var labels = Tensor[I64].zeros([4], gpu)
    var loss = Tensor[F32].zeros(List[Int](), gpu)
    var grad = Tensor[F32].zeros([4, 3], gpu)

    def step() raises {imm scores, imm labels, imm weight, imm loss, imm grad}:
        var tape = Tape[F32]()
        var x = tape.leaf(scores.view())
        var l = F.cross_entropy(
            tape, x, labels, weight=weight.view(), ignore_index=-100
        )
        tape.backward(l)
        var loss_out = loss.view()
        var grad_out = grad.view()
        loss_out.copy_from(tape[l])
        grad_out.copy_from(tape.grad(x))

    var graph = capture(gpu, step)
    var host = Tensor[I64]([4], fill=-100)
    labels.copy_from(host)  # all rows ignored
    graph.replay()
    assert_true(isnan(loss.cpu().item()))
    host[0] = 2
    labels.copy_from(host)  # one row counts, with no new capture
    graph.replay()
    # --8<-- [end:capture]
    close(loss.cpu().item(), log(Float64(3)))
    var g = grad.cpu()
    close(g[0, 0], 1.0 / 3)
    close(g[0, 2], -2.0 / 3)
    assert_true(g[1, 0] == 0)
    print("replayed", loss.cpu().item())


def main() raises:
    weighted_mean()
    criterion_calls()
    seeded_rows()
    nll_class()
    if gpu_count() == 0:
        print("no GPU: skipped replayed")
        return
    replayed()
