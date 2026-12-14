from std.python import Python, PythonObject

from ember import Tensor
from ember import autograd as ag
from ember.autograd import Tape, Value
from ember.interop import from_numpy
from test.utils.compare import check_tensor, to_numpy
from test.utils.test_results import TensorTestResults

comptime F32 = DType.float32

# Two small operations, defined here and not in Ember: the tape core must
# work with operations that it does not know.


def _mul_backward(mut tape: Tape[F32], i: Int) raises:
    var a = tape.nodes[i].inputs[0]
    var b = tape.nodes[i].inputs[1]
    var y = tape.nodes[i].output
    tape.accumulate(a, tape.grad(y) * tape[b])
    tape.accumulate(b, tape.grad(y) * tape[a])


def mul(mut tape: Tape[F32], a: Value, b: Value) raises -> Value:
    """Elementwise product a * b."""
    return tape.record(
        "mul", [a, b], tape[a] * tape[b], _mul_backward, keeps=[a, b]
    )


def _sum_backward(mut tape: Tape[F32], i: Int) raises:
    var x = tape.nodes[i].inputs[0]
    var y = tape.nodes[i].output
    var dy = tape.grad(y).load(0)
    tape.accumulate(x, Tensor[F32](tape.shape(x), dy))


def sum(mut tape: Tape[F32], x: Value) raises -> Value:
    """Sum of all elements, as a one-element tensor."""
    var total = Float32(0)
    for k in range(tape[x].size):
        total += tape[x].load(k)
    return tape.record("sum", [x], Tensor[F32]([1], total), _sum_backward)


def _raises(mut tape: Tape[F32], loss: Value) -> Bool:
    try:
        tape.backward(loss)
    except:
        return True
    return False


def check_chain_against_torch(mut results: TensorTestResults) raises:
    """loss = sum(x * w * x * c): x is used twice, c needs no gradient."""
    print("\nTest: tape gradients vs torch.autograd")
    var np = Python.import_module("numpy")
    var torch = Python.import_module("torch")
    var shape = Python.list(5, 37)
    var x_np = np.random.standard_normal(shape).astype(np.float32)
    var w_np = np.random.standard_normal(shape).astype(np.float32)
    var c_np = np.random.standard_normal(shape).astype(np.float32)

    var tape = Tape[F32]()
    var x = tape.leaf(from_numpy[F32](x_np), name="x")
    var w = tape.leaf(from_numpy[F32](w_np), name="w")
    var c = tape.input(from_numpy[F32](c_np), name="c")
    var loss = sum(tape, mul(tape, mul(tape, mul(tape, x, w), x), c))
    # A branch that the loss does not use gets no gradient.
    var unused = mul(tape, w, w)
    tape.backward(loss)

    var param = Python.evaluate(
        "lambda a: __import__('torch').tensor(a, requires_grad=True)"
    )
    var tx = param(x_np)
    var tw = param(w_np)
    var t_loss = (tx * tw * tx * torch.from_numpy(c_np)).sum()
    t_loss.backward()

    results.assert_close(
        Float64(tape[loss].load(0)),
        Float64(py=t_loss.item()),
        "loss value",
        rtol=1e-4,
        atol=1e-4,
    )
    check_tensor(results, "grad x (used twice)", tape.grad(x), tx.grad)
    check_tensor(results, "grad w", tape.grad(w), tw.grad)
    results.assert_close(Float64(tape.has_grad(c)), 0, "input has no grad")
    results.assert_close(
        Float64(tape.has_grad(unused)), 0, "unused branch has no grad"
    )
    results.assert_close(Float64(len(tape.nodes)), 5, "five nodes recorded")
    var text = tape.summary()
    results.assert_close(
        Float64(text.find("mul  x, w") >= 0), 1, "summary names the inputs"
    )


def check_needs_grad(mut results: TensorTestResults) raises:
    """An operation on inputs only records no node."""
    print("\nTest: needs_grad propagation")
    var tape = Tape[F32]()
    var a = tape.input(Tensor[F32]([4], 2.0))
    var b = mul(tape, a, a)
    results.assert_close(Float64(tape.needs_grad(b)), 0, "output of inputs")
    results.assert_close(Float64(len(tape.nodes)), 0, "no node recorded")
    results.assert_close(
        Float64(_raises(tape, sum(tape, b))), 1, "backward without leaf raises"
    )


def check_errors_and_reset(mut results: TensorTestResults) raises:
    """Wrong shapes, a second backward pass, and reset."""
    print("\nTest: tape errors and reset")
    var tape = Tape[F32]()
    var x = tape.leaf(Tensor[F32]([2, 3], 1.0))
    var y = mul(tape, x, x)
    results.assert_close(
        Float64(_raises(tape, y)), 1, "loss with six elements raises"
    )

    var raised = False
    try:
        tape.accumulate(x, Tensor[F32]([3, 2], 1.0))
    except:
        raised = True
    results.assert_close(Float64(raised), 1, "wrong gradient shape raises")

    var loss = sum(tape, y)
    tape.backward(loss)
    results.assert_close(Float64(tape.grad(x).load(0)), 2, "d(x*x)/dx = 2x")
    results.assert_close(
        Float64(_raises(tape, loss)), 1, "second backward raises"
    )
    raised = False
    try:
        _ = mul(tape, x, x)
    except:
        raised = True
    results.assert_close(Float64(raised), 1, "record after backward raises")

    tape.reset()
    results.assert_close(Float64(len(tape)), 0, "reset removes values")
    var z = tape.leaf(Tensor[F32]([3], 3.0))
    tape.backward(sum(tape, mul(tape, z, z)))
    results.assert_close(
        Float64(tape.grad(z).load(2)), 6, "tape works after reset"
    )


def check_leaf_view(mut results: TensorTestResults) raises:
    """A leaf made from a view reads the memory of its owner."""
    print("\nTest: leaf from a view")
    var owner = Tensor[F32]([3], 2.0)
    var tape = Tape[F32]()
    var v = tape.leaf(owner.view())
    owner.store(0, 5)
    results.assert_close(Float64(tape[v].load(0)), 5, "leaf shares memory")


def _square(mut tape: Tape[F32], x: Value) raises -> Value:
    return ag.sum(tape, ag.mul(tape, x, x))


def _wrong(mut tape: Tape[F32], x: Value) raises -> Value:
    return ag.sum(tape, ag.mul(tape, x, ag.detach(tape, x)))


def check_reliability(mut results: TensorTestResults) raises:
    var tape = Tape[F32]()
    var other = Tape[F32]()
    var data = Tensor[F32]([2, 2], 0.25)
    var old = tape.leaf(data.view())
    var foreign = other.leaf(data.view())
    tape.reset()
    var x = tape.leaf(data.view())
    for invalid in [old, foreign]:
        var rejected = False
        try:
            _ = tape[invalid].size
        except:
            rejected = True
        results.assert_close(Float64(rejected), 1, "invalid handle")

    def forward(mut t: Tape[F32]) raises {imm x} -> Value:
        return _square(t, x)

    var stopped = tape.no_grad(forward)
    results.assert_close(Float64(tape.needs_grad(stopped)), 0, "no grad")
    var loss = _square(tape, x)
    var valid = ag.sum(tape, x)
    var alias = data.slice(0, 0, 1, 1)
    alias.store(0, 1)
    results.assert_close(Float64(_raises(tape, loss)), 1, "mutated alias")
    results.assert_close(Float64(tape.has_grad(loss)), 0, "no partial gradient")
    tape.backward(valid)
    results.assert_close(Float64(tape.grad(x).load(0)), 1, "independent branch")
    results.assert_close(Float64(ag.gradcheck[_square](data)), 1, "gradcheck")
    results.assert_close(
        Float64(ag.gradcheck[_wrong](data)), 0, "wrong derivative"
    )


def autograd_test() raises:
    var results = TensorTestResults()
    check_chain_against_torch(results)
    check_needs_grad(results)
    check_errors_and_reset(results)
    check_leaf_view(results)
    check_reliability(results)
    results.print_summary()
    if results.failed > 0:
        raise Error(String(results.failed) + " autograd checks failed")
