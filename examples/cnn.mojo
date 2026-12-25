# A small convolutional network: as a Sequential and as a struct, with five
# SGD steps on random images. The full MNIST version is
# experiments/mnist/train_cnn.mojo.
from ember import Tensor, relu_
from ember.autograd import Tape, Value
import ember.autograd as ag
from ember.nn import (
    Conv2d,
    Flatten,
    Linear,
    MaxPool2d,
    Module,
    ParamRef,
    ReLU,
    Sequential,
)
from ember.ops import conv2d, max_pool2d
from ember.optim import SGD

comptime F32 = DType.float32
comptime LR: Float32 = 0.01
comptime BATCH = 16


# --8<-- [start:model]
struct CNN(Module, Movable):
    comptime dtype = F32
    var conv1: Conv2d[F32]
    var conv2: Conv2d[F32]
    var fc1: Linear[F32]
    var fc2: Linear[F32]

    def __init__(out self) raises:
        self.conv1 = Conv2d[F32](1, 32, 3, padding=1, name="conv1")
        self.conv2 = Conv2d[F32](32, 64, 3, padding=1, name="conv2")
        self.fc1 = Linear[F32](64 * 7 * 7, 128, name="fc1")
        self.fc2 = Linear[F32](128, 10, name="fc2")

    def __call__[
        d: DType, //
    ](self, mut tape: Tape[d], x: Value) raises -> Value:
        """Logits [batch, 10] from images [batch, 1, 28, 28]."""
        var h = ag.max_pool2d(tape, ag.relu_(tape, self.conv1(tape, x)), 2)
        h = ag.max_pool2d(tape, ag.relu_(tape, self.conv2(tape, h)), 2)
        var n = tape[h].layout.shape[0]
        h = ag.reshape(tape, h, [n, 64 * 7 * 7])
        return self.fc2(tape, ag.relu_(tape, self.fc1(tape, h)))

    def parameters(self) -> List[ParamRef[F32]]:
        var params = self.conv1.parameters()
        params.extend(self.conv2.parameters())
        params.extend(self.fc1.parameters())
        params.extend(self.fc2.parameters())
        return params^


# --8<-- [end:model]


# --8<-- [start:predict]
def _relu(var x: Tensor[F32]) raises -> Tensor[F32]:
    """ReLU in place on a tensor that nothing else uses."""
    relu_(x)
    return x^


def predict(model: CNN, x: Tensor[F32]) raises -> Tensor[F32]:
    """The logits without a tape, for evaluation."""
    var h = max_pool2d(_relu(model.conv1.forward(x)), 2)
    h = max_pool2d(_relu(model.conv2.forward(h)), 2)
    var n = h.layout.shape[0]
    return model.fc2.forward(_relu(model.fc1.forward(h.view([n, 64 * 7 * 7]))))


# --8<-- [end:predict]


def main() raises:
    var x = Tensor[F32]([BATCH, 1, 28, 28])  # NCHW: batch, channels, rows, cols
    x.rand()
    var labels = List[Int](length=BATCH, fill=0)
    for i in range(BATCH):
        labels[i] = i % 10

    # --8<-- [start:shapes]
    # 1 -> 32 channels, 3 x 3 kernel, a zero border of 1
    var conv = Conv2d[F32](1, 32, 3, padding=1)
    var y = conv.forward(x)  # [16, 1, 28, 28] -> [16, 32, 28, 28]
    var p = max_pool2d(y, 2)  # -> [16, 32, 14, 14]
    var s = Conv2d[F32](1, 8, 5, stride=2).forward(x)  # (28 - 5) // 2 + 1 = 12
    print(conv, y.shape(), p.shape(), s.shape())
    # The parameters: [32, 1, 3, 3] and [32]
    print(conv.weight.value.shape(), conv.bias.value.shape())
    # --8<-- [end:shapes]

    # --8<-- [start:ops]
    var w = Tensor[F32](
        [4, 1, 3, 3]
    )  # [out_channels, channels, kernel, kernel]
    w.rand()
    var edges = conv2d(x, w, padding=1)  # no layer and no bias
    print(edges.shape())  # [16, 4, 28, 28]
    # --8<-- [end:ops]

    # --8<-- [start:sequential]
    var seq = Sequential[F32]()
    seq.append(Conv2d[F32](1, 32, 3, padding=1))
    seq.append(ReLU[F32](inplace=True))
    seq.append(MaxPool2d[F32](2))
    seq.append(Conv2d[F32](32, 64, 3, padding=1))
    seq.append(ReLU[F32](inplace=True))
    seq.append(MaxPool2d[F32](2))
    seq.append(Flatten[F32]())
    seq.append(Linear[F32](64 * 7 * 7, 128))
    seq.append(ReLU[F32](inplace=True))
    seq.append(Linear[F32](128, 10))
    print(seq.forward(x).shape())  # [16, 10], without a tape
    # --8<-- [end:sequential]

    # --8<-- [start:train]
    var model = CNN()
    var opt = SGD[F32](model.parameters(), lr=LR)
    var tape = Tape[F32]()
    for step in range(5):
        opt.zero_grad()
        var logits = model(tape, tape.input(x.view()))
        var loss = ag.cross_entropy(tape, logits, labels)
        if step == 0:
            print(tape.summary())
        tape.backward(loss)
        opt.step()
        print(
            "loss", tape[loss].item(), "peak MB", tape.peak_bytes() // 1000000
        )
        tape.reset()
    # --8<-- [end:train]

    print(predict(model, x).shape())
