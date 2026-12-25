# Record one training step of the SD19 network, print its summary, and write
# the graph as Graphviz DOT and as JSON for the tape viewer of the docs.
#
#   mojo run -I . examples/visualize.mojo [out_dir]
from std.sys import argv

from ember import Tensor
from ember.autograd import Tape, Value, cross_entropy, relu
from ember.nn import Linear, Module, ParamRef

comptime F32 = DType.float32


struct MLP(Module):
    comptime dtype = F32
    var fc1: Linear[F32]
    var fc2: Linear[F32]

    def __init__(out self) raises:
        self.fc1 = Linear[F32](128 * 128, 1024, name="fc1")
        self.fc2 = Linear[F32](1024, 10, name="fc2")

    def __call__[
        d: DType, //
    ](self, mut tape: Tape[d], x: Value) raises -> Value:
        return self.fc2(tape, relu(tape, self.fc1(tape, x)))

    def parameters(self) -> List[ParamRef[F32]]:
        var params = self.fc1.parameters()
        params.extend(self.fc2.parameters())
        return params^


def main() raises:
    var out_dir = String(argv()[1]) if len(argv()) > 1 else String(".")
    var model = MLP()
    var batch = Tensor[F32](128, 128 * 128)
    batch.rand()
    var labels = List[Int](length=128, fill=3)

    # --8<-- [start:record]
    var tape = Tape[F32]()
    var x = tape.input(batch.view(), name="x")
    var h = relu(tape, model.fc1(tape, x))
    tape.set_name(h, "h")
    var logits = model.fc2(tape, h)
    tape.set_name(logits, "logits")
    var loss = cross_entropy(tape, logits, labels)
    tape.set_name(loss, "loss")
    tape.backward(loss)

    print(tape.summary())
    tape.write_dot(out_dir + "/tape.dot")  # dot -Tsvg tape.dot -o tape.svg
    tape.write_json(out_dir + "/tape.json")  # for the tape viewer
    # --8<-- [end:record]
