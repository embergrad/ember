# A 784-128-10 MLP with three SGD steps on random data. The full MNIST version
# is experiments/mnist/train.mojo.
from ember import Tensor
from ember.autograd import Tape, Value
import ember.nn.functional as F
from ember.nn import Linear, Module, ParamRef
from ember.optim import SGD

comptime F32 = DType.float32
comptime LR: Float32 = 0.1


# --8<-- [start:model]
struct MLP(Module, Movable):
    comptime dtype = F32
    var fc1: Linear[F32]
    var fc2: Linear[F32]

    def __init__(out self) raises:
        self.fc1 = Linear[F32](784, 128, name="fc1")
        self.fc2 = Linear[F32](128, 10, name="fc2")

    def __call__[
        d: DType, //
    ](self, mut tape: Tape[d], x: Value) raises -> Value:
        return self.fc2(tape, F.relu(tape, self.fc1(tape, x)))

    def parameters(self) -> List[ParamRef[F32]]:
        var params = self.fc1.parameters()
        params.extend(self.fc2.parameters())
        return params^


# --8<-- [end:model]


# --8<-- [start:step]
def train_step(
    model: MLP,
    mut opt: SGD[F32],
    mut tape: Tape[F32],
    x: Tensor[F32],
    labels: List[Int],
) raises -> Float64:
    opt.zero_grad()
    # Forward pass: every operation records itself on the tape.
    var logits = model(tape, tape.input(x.view()))
    var loss = F.cross_entropy(tape, logits, labels)
    # Backward pass: the gradients go into the parameters' buffers.
    tape.backward(loss)
    opt.step()
    var value = Float64(tape[loss].item())
    tape.reset()  # the next step records a new tape
    return value


# --8<-- [end:step]


def main() raises:
    var model = MLP()
    var opt = SGD[F32](model.parameters(), lr=LR)
    var tape = Tape[F32]()
    var x = Tensor[F32](64, 784)
    x.rand()
    var labels = List[Int](length=64, fill=3)
    for _ in range(3):
        print("loss", train_step(model, opt, tape, x, labels))
