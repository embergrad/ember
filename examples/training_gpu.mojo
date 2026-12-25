# The MLP of training.mojo on the GPU: three eager steps, then the same step
# captured once and replayed. Needs a GPU to run; it builds without one.
from ember import Device, Tensor, gpu_count
from ember.autograd import Tape, Value, cross_entropy, relu
from ember.nn import Linear, Module, ParamRef
from ember.optim import SGD
from ember.tensor import capture

comptime F32 = DType.float32
comptime LR: Float32 = 0.1
comptime BATCH = 64


# --8<-- [start:model]
struct MLP(Module, Movable):
    comptime dtype = F32
    var fc1: Linear[F32]
    var fc2: Linear[F32]

    def __init__(out self, device: Device) raises:
        self.fc1 = Linear[F32](784, 128, name="fc1", device=device)
        self.fc2 = Linear[F32](128, 10, name="fc2", device=device)

    def __call__[
        d: DType, //
    ](self, mut tape: Tape[d], x: Value) raises -> Value:
        return self.fc2(tape, relu(tape, self.fc1(tape, x)))

    def parameters(self) -> List[ParamRef[F32]]:
        var params = self.fc1.parameters()
        params.extend(self.fc2.parameters())
        return params^


# --8<-- [end:model]


def main() raises:
    if gpu_count() == 0:
        print("no GPU")
        return
    var gpu = Device.gpu()
    var model = MLP(gpu)
    var opt = SGD[F32](model.parameters(), lr=LR)
    var tape = Tape[F32]()
    var host_x = Tensor[F32](BATCH, 784)
    host_x.rand()
    var host_labels = Tensor[DType.int32]([BATCH])
    for i in range(BATCH):
        host_labels[i] = Int32(i % 10)

    # --8<-- [start:eager]
    for _ in range(3):
        opt.zero_grad()
        var x = tape.input(host_x.gpu())
        var loss = cross_entropy(tape, model(tape, x), host_labels.gpu())
        tape.backward(loss)
        opt.step()
        print("loss", tape[loss].cpu().item())
        tape.reset()
    # --8<-- [end:eager]

    # --8<-- [start:dataset]
    # A data set of 8 batches on the GPU.
    var host_images = Tensor[F32](8 * BATCH, 784)
    host_images.rand()
    var host_targets = Tensor[DType.int32](8, BATCH)
    for i in range(8 * BATCH):
        host_targets.store(i, Int32(i % 10))
    var images = host_images.gpu()
    var targets = host_targets.gpu()
    # --8<-- [end:dataset]

    # --8<-- [start:capture]
    # The step's inputs and output: tensors that exist before the capture.
    var x = Tensor[F32].zeros([BATCH, 784], gpu)
    var labels = Tensor[DType.int32].zeros([BATCH], gpu)
    var loss = Tensor[F32].zeros(List[Int](), gpu)

    def step() raises {
        mut tape, mut opt, imm model, imm x, imm labels, imm loss
    }:
        opt.zero_grad()
        var l = cross_entropy(tape, model(tape, tape.input(x.view())), labels)
        tape.backward(l)
        opt.step()
        var out = loss.view()
        out.copy_from(tape[l])  # a copy on the GPU, recorded with the step
        tape.reset()

    # Runs the host code of `step` once; its GPU work is recorded, not run.
    var graph = capture(gpu, step)
    for _ in range(3):
        x.copy_from(host_x)  # new inputs, before each replay
        labels.copy_from(host_labels)
        graph.replay()
        print("loss", loss.cpu().item())
    # --8<-- [end:capture]

    # --8<-- [start:batches]
    for b in range(8):
        # Each batch is a contiguous slice. A copy on the GPU does not wait.
        x.copy_from(images.slice(b * BATCH, 0, BATCH, 784))
        labels.copy_from(targets.slice(b, 0, 1, BATCH).view([BATCH]))
        graph.replay()
        print("loss", loss.cpu().item())
    # --8<-- [end:batches]
