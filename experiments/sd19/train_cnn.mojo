# Train a small convolutional network on 128x128 NIST SD19 digits with Ember.
#
#   uv run python experiments/sd19/download.py   # once, ~1 GB download
#   uv run mojo run -I . experiments/sd19/train_cnn.mojo
#
# Three times conv 3x3, ReLU, max pool 2 (1 -> 16 -> 32 -> 64 channels,
# 128 -> 64 -> 32 -> 16 pixels), then a 16384-128-10 MLP. Options:
# -D EPOCHS=n (default 2), -D BATCH=n (128), -D PROFILE=1 to print the
# memory of one step. experiments/sd19/train_cnn_torch.py trains the same
# model in PyTorch.

from std.memory import unsafe_memcpy
from std.python import Python, PythonObject
from std.sys.defines import get_defined_int
import std.random as random
from std.time import perf_counter

from ember import Tensor, relu_
from ember.autograd import Tape, Value
import ember.autograd as ag
from ember.interop import numpy_view
from ember.ops import gather_rows, max_pool2d
from ember.nn import Conv2d, Linear, Module, ParamRef
from ember.optim import SGD

comptime F32 = DType.float32
comptime U8 = DType.uint8
comptime DATA_DIR = "data/sd19/"
comptime SIDE = 128
comptime INPUTS = SIDE * SIDE
comptime BATCH = get_defined_int["BATCH", 128]()
comptime EPOCHS = get_defined_int["EPOCHS", 2]()
comptime PROFILE = get_defined_int["PROFILE", 0]()
comptime LR: Float32 = 0.02
comptime SEED = 42
comptime EVAL_BATCH = 250


def load_images(np: PythonObject, name: String) raises -> Tensor[U8]:
    """Map [N, 128, 128] uint8 images as [N, 16384] bytes, without a copy."""
    # Memory-mapped: the file's pages are read on first use and stay in the
    # page cache, which the system can reclaim, so a dataset larger than the
    # RAM still trains.
    var raw = np.load(DATA_DIR + name + ".npy", mmap_mode="r")
    return numpy_view[U8](raw.reshape(Int(py=raw.shape[0]), INPUTS))


def load_labels(np: PythonObject, name: String) raises -> List[Int]:
    var raw = np.load(DATA_DIR + name + ".npy").astype(np.int64)
    var n = Int(py=raw.shape[0])
    var labels = List[Int](length=n, fill=0)
    unsafe_memcpy(
        dest=labels.unsafe_ptr().unsafe_bitcast[Int64](),
        src=raw.ctypes.data.unsafe_get_as_pointer[DType.int64](),
        count=n,
    )
    return labels^


struct CNN(Module):
    comptime dtype = F32
    var conv1: Conv2d[F32]
    var conv2: Conv2d[F32]
    var conv3: Conv2d[F32]
    var fc1: Linear[F32]
    var fc2: Linear[F32]

    def __init__(out self) raises:
        self.conv1 = Conv2d[F32](1, 16, 3, padding=1, name="conv1")
        self.conv2 = Conv2d[F32](16, 32, 3, padding=1, name="conv2")
        self.conv3 = Conv2d[F32](32, 64, 3, padding=1, name="conv3")
        self.fc1 = Linear[F32](64 * 16 * 16, 128, name="fc1")
        self.fc2 = Linear[F32](128, 10, name="fc2")

    def __call__[
        d: DType, //
    ](self, mut tape: Tape[d], x: Value) raises -> Value:
        """Logits [batch, 10] from images [batch, 1, 128, 128]."""
        var h = ag.max_pool2d(tape, ag.relu_(tape, self.conv1(tape, x)), 2)
        h = ag.max_pool2d(tape, ag.relu_(tape, self.conv2(tape, h)), 2)
        h = ag.max_pool2d(tape, ag.relu_(tape, self.conv3(tape, h)), 2)
        var n = tape[h].layout.shape[0]
        h = ag.reshape(tape, h, [n, 64 * 16 * 16])
        return self.fc2(tape, ag.relu_(tape, self.fc1(tape, h)))

    def predict(self, x: Tensor[F32]) raises -> Tensor[F32]:
        """The logits without a tape, for evaluation."""
        var h = max_pool2d(_relu(self.conv1.forward(x)), 2)
        h = max_pool2d(_relu(self.conv2.forward(h)), 2)
        h = max_pool2d(_relu(self.conv3.forward(h)), 2)
        var n = h.layout.shape[0]
        return self.fc2.forward(
            _relu(self.fc1.forward(h.view([n, 64 * 16 * 16])))
        )

    def parameters(self) -> List[ParamRef[F32]]:
        var params = self.conv1.parameters()
        params.extend(self.conv2.parameters())
        params.extend(self.conv3.parameters())
        params.extend(self.fc1.parameters())
        params.extend(self.fc2.parameters())
        return params^


def _relu(var x: Tensor[F32]) raises -> Tensor[F32]:
    """ReLU in place on a tensor that nothing else uses."""
    relu_(x)
    return x^


def train_step(
    model: CNN,
    mut opt: SGD[F32],
    mut tape: Tape[F32],
    x: Tensor[F32],
    labels: List[Int],
) raises -> Float64:
    """One SGD step on a batch; returns the batch loss."""
    opt.zero_grad()
    var loss = ag.cross_entropy(tape, model(tape, tape.input(x.view())), labels)
    tape.backward(loss)
    opt.step()
    var value = Float64(tape[loss].item())
    tape.reset()
    return value


def _mb(bytes: Int) -> Float64:
    return round(Float64(bytes) / 1e6, 1)


def profile_step(
    model: CNN,
    mut opt: SGD[F32],
    mut tape: Tape[F32],
    x: Tensor[F32],
    labels: List[Int],
) raises:
    """Print the memory that one training step holds, by phase.

    The tape counts its values and gradients; the process memory does not
    show them, because the allocator keeps freed memory for the next step.
    The backward pass frees values and gradients once it no longer needs
    them, so the peak is less than all of them together.
    """
    opt.zero_grad()
    var loss = ag.cross_entropy(tape, model(tape, tape.input(x.view())), labels)
    var values = tape.value_bytes()
    var kept = tape.kept_bytes()
    tape.backward(loss)
    var grads = tape.grad_bytes()
    var peak = tape.peak_bytes()
    opt.step()
    tape.reset()
    print("Memory of one step, batch", BATCH, "(MB):")
    print("  after forward: values on the tape  ", _mb(values))
    print("    of which the backward pass reads ", _mb(kept))
    print("  backward: gradients written        ", _mb(grads))
    print("  peak held at once                  ", _mb(peak))


def accuracy(
    model: CNN,
    x: Tensor[U8],
    labels: List[Int],
    scale: Float32,
    shift: Float32,
) raises -> Float64:
    """The share of correct predictions, EVAL_BATCH images at a time."""
    var batch = Tensor[F32](EVAL_BATCH, INPUTS)
    var correct = 0
    for start in range(0, len(labels), EVAL_BATCH):
        var count = min(EVAL_BATCH, len(labels) - start)
        var rows = List[Int](capacity=count)
        for i in range(count):
            rows.append(start + i)
        gather_rows(batch, x, rows, scale=scale, shift=shift)
        var images = batch.slice(0, 0, count, INPUTS).view(
            [count, 1, SIDE, SIDE]
        )
        var logits = model.predict(images)
        for i in range(count):
            var best = 0
            for j in range(1, 10):
                if logits[i, j] > logits[i, best]:
                    best = j
            if best == labels[start + i]:
                correct += 1
    return Float64(correct) / Float64(len(labels))


def main() raises:
    var np = Python.import_module("numpy")
    random.seed(SEED)
    np.random.seed(SEED)

    # Normalize bytes b to (b / 255 - mean) / std while gathering batches.
    var stats = np.load(DATA_DIR + "stats.npy")
    var scale = Float32(1.0 / (255.0 * Float64(py=stats[1])))
    var shift = Float32(-Float64(py=stats[0]) / Float64(py=stats[1]))
    var train_x = load_images(np, "train_images")
    var train_y = load_labels(np, "train_labels")
    var test_x = load_images(np, "test_images")
    var test_y = load_labels(np, "test_labels")
    var n = len(train_y)

    var model = CNN()
    var opt = SGD[F32](model.parameters(), lr=LR)
    var tape = Tape[F32]()
    var batch_x = Tensor[F32](BATCH, INPUTS)
    var images = batch_x.view([BATCH, 1, SIDE, SIDE])
    var batch_y = List[Int](length=BATCH, fill=0)
    var rows = List[Int](length=BATCH, fill=0)
    var steps = n // BATCH  # drop the last partial batch

    for epoch in range(1, EPOCHS + 1):
        var order = np.random.permutation(n).astype(np.int64)
        var perm = order.ctypes.data.unsafe_get_as_pointer[DType.int64]()
        var start = perf_counter()
        var total_loss = 0.0
        for step in range(steps):
            for i in range(BATCH):
                rows[i] = Int(perm.unsafe_load(step * BATCH + i))
                batch_y[i] = train_y[rows[i]]
            gather_rows(batch_x, train_x, rows, scale=scale, shift=shift)
            comptime if PROFILE != 0:
                if epoch == 1 and step == 20:
                    profile_step(model, opt, tape, images, batch_y)
            total_loss += train_step(model, opt, tape, images, batch_y)
        var seconds = perf_counter() - start
        _ = order  # keep the permutation alive while `perm` is in use
        print(
            "epoch",
            epoch,
            "| loss",
            round(total_loss / Float64(steps), 4),
            "| test accuracy",
            round(100.0 * accuracy(model, test_x, test_y, scale, shift), 2),
            "% |",
            round(seconds, 2),
            "s",
        )
