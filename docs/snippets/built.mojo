# A program for `mojo build`. The training loop runs on a thread of the Mojo
# runtime, where a parallel region costs 2 to 5 µs and not 12 to 25 µs.
from max.algorithm import parallelize

from ember import Tensor
from ember.autograd import Tape, cross_entropy
from ember.nn import Linear
from ember.optim import SGD

comptime F32 = DType.float32


def train() raises:
    var model = Linear[F32](784, 10, name="fc")
    var opt = SGD[F32](model.parameters(), lr=0.1)
    var tape = Tape[F32]()
    var x = Tensor[F32](64, 784)
    x.rand()
    var labels = List[Int](length=64, fill=3)
    for _ in range(3):
        opt.zero_grad()
        var loss = cross_entropy(
            tape, model(tape, tape.input(x.view())), labels
        )
        tape.backward(loss)
        opt.step()
        print("loss", tape[loss].item())
        tape.reset()


# --8<-- [start:main]
def main():
    def on_runtime_thread(task: Int):
        # `parallelize` needs two tasks to leave the caller's thread. The
        # second task has no work.
        if task != 0:
            return
        try:
            train()
        except e:
            print("error:", e)

    parallelize(on_runtime_thread, 2, 2)


# --8<-- [end:main]
