# Train a 16384-1024-10 MLP on 128x128 NIST SD19 digits with Ember.
#
#   uv run python experiments/sd19/download.py   # once, ~1 GB download
#   uv run mojo run -I . experiments/sd19/train.mojo
#
# The same task as MNIST with 21x more inputs per image, so the first layer's
# matmuls are large (128 x 16384 x 1024 per step with the defaults).
# Options: -D EPOCHS=n (default 5), -D HIDDEN=n (1024), -D BATCH=n (128).
# experiments/sd19/train_torch.py trains the same model in PyTorch.

from std.memory import unsafe_memcpy
from std.python import Python, PythonObject
from std.sys.defines import get_defined_int
import std.random as random
from std.time import perf_counter

from ember import Tensor, relu
from ember.autograd import Tape, Value
import ember.autograd as ag
from ember.interop import numpy_view
from ember.ops import gather_rows
from ember.nn import Linear, Module, ParamRef
from ember.optim import SGD

comptime F32 = DType.float32
comptime U8 = DType.uint8
comptime DATA_DIR = "data/sd19/"
comptime INPUTS = 128 * 128
comptime HIDDEN = get_defined_int["HIDDEN", 1024]()
comptime BATCH = get_defined_int["BATCH", 128]()
comptime EPOCHS = get_defined_int["EPOCHS", 5]()
comptime EVAL_BATCH = 512
comptime LR: Float32 = 0.01
comptime SEED = 42


def load_images(np: PythonObject, name: String) raises -> Tensor[U8]:
    """Map [N, 128, 128] uint8 images as [N, 16384] bytes, without a copy.

    The images stay bytes (1 GB for the training set, 4 GB as float32).
    `gather_rows` converts and normalizes each batch.
    """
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


struct MLP(Module):
    comptime dtype = F32
    var fc1: Linear[F32]
    var fc2: Linear[F32]

    def __init__(out self) raises:
        self.fc1 = Linear[F32](INPUTS, HIDDEN, name="fc1")
        self.fc2 = Linear[F32](HIDDEN, 10, name="fc2")

    def __call__[
        d: DType, //
    ](self, mut tape: Tape[d], x: Value) raises -> Value:
        return self.fc2(tape, ag.relu(tape, self.fc1(tape, x)))

    def predict(self, x: Tensor[F32]) raises -> Tensor[F32]:
        """The logits without a tape, for evaluation."""
        return self.fc2.forward(relu(self.fc1.forward(x)))

    def parameters(self) -> List[ParamRef[F32]]:
        var params = self.fc1.parameters()
        params.extend(self.fc2.parameters())
        return params^

    def train_step(
        self,
        mut opt: SGD[F32],
        mut tape: Tape[F32],
        x: Tensor[F32],
        labels: List[Int],
    ) raises -> Float64:
        """One SGD step on a batch; returns the batch loss."""
        opt.zero_grad()
        # The images need no gradient: `input`, not `leaf`.
        var loss = ag.cross_entropy(
            tape, self(tape, tape.input(x.view())), labels
        )
        tape.backward(loss)
        opt.step()
        var value = Float64(tape[loss].item())
        tape.reset()
        return value


def accuracy(
    model: MLP,
    x: Tensor[U8],
    labels: List[Int],
    scale: Float32,
    shift: Float32,
) raises -> Float64:
    """The share of correct predictions, converting EVAL_BATCH images at a
    time."""
    var batch = Tensor[F32](EVAL_BATCH, INPUTS)
    var correct = 0
    for start in range(0, len(labels), EVAL_BATCH):
        var count = min(EVAL_BATCH, len(labels) - start)
        var rows = List[Int](capacity=count)
        for i in range(count):
            rows.append(start + i)
        gather_rows(batch, x, rows, scale=scale, shift=shift)
        var logits = model.predict(batch.slice(0, 0, count, INPUTS))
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
    print("Train", train_x.layout.shape, "test", test_x.layout.shape)
    print("Hidden", HIDDEN, "batch", BATCH)

    var model = MLP()
    var opt = SGD[F32](model.parameters(), lr=LR)
    var tape = Tape[F32]()
    var batch_x = Tensor[F32](BATCH, INPUTS)
    var batch_y = List[Int](length=BATCH, fill=0)
    var rows = List[Int](length=BATCH, fill=0)
    var steps = n // BATCH  # drop the last partial batch

    for epoch in range(1, EPOCHS + 1):
        var order = np.random.permutation(n).astype(np.int64)
        var perm = order.ctypes.data.unsafe_get_as_pointer[DType.int64]()
        var start = perf_counter()
        var total_loss = 0.0
        for step in range(steps):
            # Gather the shuffled rows into the batch buffers.
            for i in range(BATCH):
                rows[i] = Int(perm.unsafe_load(step * BATCH + i))
                batch_y[i] = train_y[rows[i]]
            gather_rows(batch_x, train_x, rows, scale=scale, shift=shift)
            total_loss += model.train_step(opt, tape, batch_x, batch_y)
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
