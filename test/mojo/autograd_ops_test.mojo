from std.python import Python, PythonObject

from ember.autograd import Tape, Value, add, mean, mul, reshape, sum
from ember.nn.functional import (
    conv2d,
    cross_entropy,
    linear,
    max_pool2d,
    mse_loss,
    relu,
    relu_,
    sigmoid,
    tanh,
)
from ember import Tensor
from ember.interop import from_numpy
from ember.nn import Linear
from test.utils.compare import check_tensor
from test.utils.test_results import TensorTestResults

comptime F32 = DType.float32
comptime OpFn = def(mut Tape[F32], List[Value]) raises thin -> Value


def check_op[
    f: OpFn
](
    mut results: TensorTestResults,
    name: String,
    torch_fn: PythonObject,
    arrays: PythonObject,
    leaves: List[Bool],
    atol: Float64 = 1e-5,
) raises:
    """Compare an operation with torch: the output and every input gradient.

    The backward pass starts from a random output gradient, so each element
    of the output gets a different weight.

    Args:
        results: The test results.
        name: The name of the test.
        torch_fn: The torch function that takes the same inputs.
        arrays: A Python list of NumPy float32 arrays, one per input.
        leaves: For each input, True if it needs a gradient.
        atol: The absolute tolerance of each element.
    """
    var np = Python.import_module("numpy")
    var torch = Python.import_module("torch")
    var call = Python.evaluate("lambda f, args: f(*args)")
    var leaf = Python.evaluate(
        "lambda a, g: __import__('torch').tensor(a, requires_grad=g)"
    )

    var tape = Tape[F32]()
    var values = List[Value]()
    var tensors = Python.list()
    for i in range(len(leaves)):
        var t = from_numpy[F32](arrays[i])
        if leaves[i]:
            values.append(tape.leaf(t^))
        else:
            values.append(tape.input(t^))
        tensors.append(leaf(arrays[i], leaves[i]))
    var out = f(tape, values)
    var t_out = call(torch_fn, tensors)
    check_tensor(results, name + ": forward", tape[out], t_out, atol)

    var shape = Python.list()
    for d in tape[out].layout.shape:
        shape.append(d)
    var seed = np.asarray(np.random.standard_normal(shape), dtype=np.float32)
    tape.backward(out, from_numpy[F32](seed))
    t_out.backward(torch.from_numpy(seed).reshape(t_out.shape))

    for i in range(len(leaves)):
        var label = String(name, ": grad of input ", i)
        if leaves[i]:
            check_tensor(
                results, label, tape.grad(values[i]), tensors[i].grad, atol
            )
        else:
            results.assert_close(
                Float64(tape.has_grad(values[i])), 0, label + " (none)"
            )


def _randn(*dims: Int) raises -> PythonObject:
    var np = Python.import_module("numpy")
    var shape = Python.list()
    for d in dims:
        shape.append(d)
    return np.random.standard_normal(shape).astype(np.float32)


def _list(a: PythonObject) raises -> PythonObject:
    return Python.list(a)


def _list(a: PythonObject, b: PythonObject) raises -> PythonObject:
    return Python.list(a, b)


def _list(
    a: PythonObject, b: PythonObject, c: PythonObject
) raises -> PythonObject:
    return Python.list(a, b, c)


# Each operation with the signature that `check_op` calls.


def _linear(mut t: Tape[F32], v: List[Value]) raises -> Value:
    return linear(t, v[0], v[1], v[2])


def _linear_no_bias(mut t: Tape[F32], v: List[Value]) raises -> Value:
    return linear(t, v[0], v[1])


def _relu(mut t: Tape[F32], v: List[Value]) raises -> Value:
    return relu(t, v[0])


def _sigmoid(mut t: Tape[F32], v: List[Value]) raises -> Value:
    return sigmoid(t, v[0])


def _tanh(mut t: Tape[F32], v: List[Value]) raises -> Value:
    return tanh(t, v[0])


def _add(mut t: Tape[F32], v: List[Value]) raises -> Value:
    return add(t, v[0], v[1])


def _mul(mut t: Tape[F32], v: List[Value]) raises -> Value:
    return mul(t, v[0], v[1])


def _sum(mut t: Tape[F32], v: List[Value]) raises -> Value:
    return sum(t, v[0])


def _mean(mut t: Tape[F32], v: List[Value]) raises -> Value:
    return mean(t, v[0])


def _mse(mut t: Tape[F32], v: List[Value]) raises -> Value:
    return mse_loss(t, v[0], v[1])


def _mse_sum(mut t: Tape[F32], v: List[Value]) raises -> Value:
    return mse_loss(t, v[0], v[1], reduction="sum")


def _mse_none(mut t: Tape[F32], v: List[Value]) raises -> Value:
    return mse_loss(t, v[0], v[1], reduction="none")


def _reshape(mut t: Tape[F32], v: List[Value]) raises -> Value:
    return reshape(t, v[0], [6, 10])


def _conv_pad1(mut t: Tape[F32], v: List[Value]) raises -> Value:
    return conv2d(t, v[0], v[1], v[2], padding=1)


def _conv_pad2(mut t: Tape[F32], v: List[Value]) raises -> Value:
    return conv2d(t, v[0], v[1], v[2], padding=2)


def _conv_1x1(mut t: Tape[F32], v: List[Value]) raises -> Value:
    return conv2d(t, v[0], v[1], v[2])


def _conv_stride2(mut t: Tape[F32], v: List[Value]) raises -> Value:
    return conv2d(t, v[0], v[1], stride=2)


def _conv_stride2_pad2(mut t: Tape[F32], v: List[Value]) raises -> Value:
    return conv2d(t, v[0], v[1], v[2], stride=2, padding=2)


def _pool2(mut t: Tape[F32], v: List[Value]) raises -> Value:
    return max_pool2d(t, v[0], 2)


def _pool3_stride2(mut t: Tape[F32], v: List[Value]) raises -> Value:
    return max_pool2d(t, v[0], 3, 2)


def _conv_pool_flatten(mut t: Tape[F32], v: List[Value]) raises -> Value:
    var y = max_pool2d(t, conv2d(t, v[0], v[1], v[2], padding=1), 2)
    var n = t[y].layout.shape[0]
    return reshape(t, y, [n, t[y].size // n])


def check_conv_ops(mut results: TensorTestResults) raises:
    """Convolution and max pooling against torch."""
    print("\nTest: conv2d and max_pool2d vs torch.autograd")
    var np = Python.import_module("numpy")
    var F = Python.import_module("torch.nn.functional")
    var ev = Python.evaluate

    check_op[_conv_pad1](
        results,
        "conv2d, 3x3, padding 1, bias",
        ev(
            "lambda x, w, b: __import__('torch').nn.functional.conv2d(x, w,"
            " b, padding=1)"
        ),
        _list(_randn(3, 2, 7, 9), _randn(5, 2, 3, 3), _randn(5)),
        [True, True, True],
    )
    # 9 patch elements, 12 output channels: the transposed weight gradient.
    check_op[_conv_pad1](
        results,
        "conv2d, one input channel",
        ev(
            "lambda x, w, b: __import__('torch').nn.functional.conv2d(x, w,"
            " b, padding=1)"
        ),
        _list(_randn(3, 1, 7, 9), _randn(12, 1, 3, 3), _randn(12)),
        [True, True, True],
    )
    check_op[_conv_stride2](
        results,
        "conv2d, 3x3, stride 2, no bias",
        ev(
            "lambda x, w: __import__('torch').nn.functional.conv2d(x, w,"
            " stride=2)"
        ),
        _list(_randn(2, 3, 8, 7), _randn(4, 3, 3, 3)),
        [True, True],
    )
    check_op[_conv_stride2_pad2](
        results,
        "conv2d, 5x5, stride 2, padding 2",
        ev(
            "lambda x, w, b: __import__('torch').nn.functional.conv2d(x, w,"
            " b, stride=2, padding=2)"
        ),
        _list(_randn(2, 2, 9, 10), _randn(3, 2, 5, 5), _randn(3)),
        [True, True, True],
    )
    check_op[_conv_pad1](
        results,
        "conv2d, input needs no grad",
        ev(
            "lambda x, w, b: __import__('torch').nn.functional.conv2d(x, w,"
            " b, padding=1)"
        ),
        _list(_randn(3, 2, 7, 9), _randn(5, 2, 3, 3), _randn(5)),
        [False, True, True],
    )
    # Size-keeping convolutions take the shifted-plane path of im2col and
    # col2im: two padding columns on each side, images narrower than the
    # kernel, and a 1x1 kernel.
    check_op[_conv_pad2](
        results,
        "conv2d, 5x5, padding 2",
        ev(
            "lambda x, w, b: __import__('torch').nn.functional.conv2d(x, w,"
            " b, padding=2)"
        ),
        _list(_randn(2, 3, 6, 7), _randn(4, 3, 5, 5), _randn(4)),
        [True, True, True],
    )
    check_op[_conv_pad1](
        results,
        "conv2d, 3x3, padding 1, 2 pixels wide",
        ev(
            "lambda x, w, b: __import__('torch').nn.functional.conv2d(x, w,"
            " b, padding=1)"
        ),
        _list(_randn(2, 2, 5, 2), _randn(3, 2, 3, 3), _randn(3)),
        [True, True, True],
    )
    check_op[_conv_1x1](
        results,
        "conv2d, 1x1",
        ev("lambda x, w, b: __import__('torch').nn.functional.conv2d(x, w, b)"),
        _list(_randn(2, 4, 5, 6), _randn(3, 4, 1, 1), _randn(3)),
        [True, True, True],
    )
    # A batch of 40 large images: several images per core, worked through
    # in chunks.
    # Each weight gradient sums 36,000 products of about 190 in size, so
    # float32 rounding allows about 1e-3 where they cancel; torch's own
    # float32 result differs from float64 by as much.
    check_op[_conv_pad1](
        results,
        "conv2d, three chunks",
        ev(
            "lambda x, w, b: __import__('torch').nn.functional.conv2d(x, w,"
            " b, padding=1)"
        ),
        _list(_randn(40, 8, 30, 30), _randn(6, 8, 3, 3), _randn(6)),
        [True, True, True],
        atol=1e-2,
    )
    # Bands of output rows. One image with 16 -> 32 channels: the forward
    # pass splits it across the cores, and the backward pass works through
    # its bands on one core. Then images whose buffers exceed the
    # 1 MB limit, with stride 2 (the general im2col path).
    check_op[_conv_pad1](
        results,
        "conv2d, batch 1 in bands",
        ev(
            "lambda x, w, b: __import__('torch').nn.functional.conv2d(x, w,"
            " b, padding=1)"
        ),
        _list(_randn(1, 16, 64, 61), _randn(32, 16, 3, 3), _randn(32)),
        [True, True, True],
        atol=1e-2,
    )
    check_op[_conv_stride2_pad2](
        results,
        "conv2d, stride 2 in bands",
        ev(
            "lambda x, w, b: __import__('torch').nn.functional.conv2d(x, w,"
            " b, stride=2, padding=2)"
        ),
        _list(_randn(2, 12, 97, 90), _randn(16, 12, 5, 5), _randn(16)),
        [True, True, True],
        atol=1e-2,
    )
    check_op[_pool2](
        results,
        "max_pool2d, 2x2, odd width",
        ev("lambda x: __import__('torch').nn.functional.max_pool2d(x, 2)"),
        _list(_randn(3, 4, 8, 9)),
        [True],
    )
    check_op[_pool3_stride2](
        results,
        "max_pool2d, 3x3, stride 2, overlapping",
        ev("lambda x: __import__('torch').nn.functional.max_pool2d(x, 3, 2)"),
        _list(_randn(2, 3, 9, 9)),
        [True],
    )
    # After ReLU many windows are all zero: the first one gets the gradient.
    check_op[_pool2](
        results,
        "max_pool2d, ties",
        ev("lambda x: __import__('torch').nn.functional.max_pool2d(x, 2)"),
        _list(np.maximum(_randn(3, 4, 8, 8), np.float32(0.8))),
        [True],
    )
    check_op[_conv_pool_flatten](
        results,
        "conv2d, max_pool2d and reshape",
        ev(
            "lambda x, w, b: __import__('torch').nn.functional.max_pool2d("
            "__import__('torch').nn.functional.conv2d(x, w, b, padding=1),"
            " 2).flatten(1)"
        ),
        _list(_randn(4, 3, 10, 10), _randn(8, 3, 3, 3), _randn(8)),
        [True, True, True],
    )


def check_all_ops(mut results: TensorTestResults) raises:
    """Every operation against torch, with inputs that are not a multiple of
    the SIMD width."""
    print("\nTest: autograd operations vs torch.autograd")
    var torch = Python.import_module("torch")
    var F = Python.import_module("torch.nn.functional")
    var ev = Python.evaluate

    check_op[_linear](
        results,
        "linear, bias [7]",
        F.linear,
        _list(_randn(5, 11), _randn(7, 11), _randn(7)),
        [True, True, True],
    )
    check_op[_linear](
        results,
        "linear, bias [1, 7]",
        ev(
            "lambda x, w, b: __import__('torch').nn.functional.linear(x, w,"
            " b.reshape(-1))"
        ),
        _list(_randn(5, 11), _randn(7, 11), _randn(1, 7)),
        [True, True, True],
    )
    check_op[_linear_no_bias](
        results,
        "linear, no bias",
        F.linear,
        _list(_randn(5, 11), _randn(7, 11)),
        [True, True],
    )
    check_op[_linear](
        results,
        "linear, input needs no grad",
        F.linear,
        _list(_randn(5, 11), _randn(7, 11), _randn(7)),
        [False, True, True],
    )
    check_op[_relu](results, "relu", torch.relu, _list(_randn(5, 37)), [True])
    check_op[_sigmoid](
        results, "sigmoid", torch.sigmoid, _list(_randn(5, 37)), [True]
    )
    check_op[_tanh](results, "tanh", torch.tanh, _list(_randn(5, 37)), [True])
    check_op[_add](
        results,
        "add, same shape",
        torch.add,
        _list(_randn(5, 37), _randn(5, 37)),
        [True, True],
    )
    check_op[_add](
        results,
        "add, row [37]",
        torch.add,
        _list(_randn(5, 37), _randn(37)),
        [True, True],
    )
    check_op[_add](
        results,
        "add, row [1, 37]",
        torch.add,
        _list(_randn(5, 37), _randn(1, 37)),
        [True, True],
    )
    check_op[_mul](
        results,
        "mul",
        torch.mul,
        _list(_randn(5, 37), _randn(5, 37)),
        [True, False],
    )
    check_op[_sum](results, "sum", torch.sum, _list(_randn(5, 37)), [True])
    check_op[_mean](results, "mean", torch.mean, _list(_randn(5, 37)), [True])
    check_op[_mse](
        results,
        "mse",
        F.mse_loss,
        _list(_randn(5, 37), _randn(5, 37)),
        [True, True],
    )
    check_op[_mse_sum](
        results,
        "mse, sum",
        ev(
            "lambda x, y: __import__('torch').nn.functional.mse_loss(x, y,"
            " reduction='sum')"
        ),
        _list(_randn(5, 37), _randn(5, 37)),
        [True, True],
        atol=1e-4,
    )
    check_op[_mse_none](
        results,
        "mse, none",
        ev(
            "lambda x, y: __import__('torch').nn.functional.mse_loss(x, y,"
            " reduction='none')"
        ),
        _list(_randn(5, 37), _randn(5, 37)),
        [True, True],
    )
    check_op[_reshape](
        results,
        "reshape",
        ev("lambda x: x.reshape(6, 10)"),
        _list(_randn(5, 12)),
        [True],
    )


def check_mlp(mut results: TensorTestResults) raises:
    """linear, relu, linear and cross_entropy together, against torch."""
    print("\nTest: MLP on the tape vs torch.autograd")
    var np = Python.import_module("numpy")
    var torch = Python.import_module("torch")
    var F = Python.import_module("torch.nn.functional")
    var x_np = _randn(9, 20)
    var w1_np = _randn(16, 20)
    var b1_np = _randn(16)
    var w2_np = _randn(10, 16)
    var b2_np = _randn(10)
    var labels_np = np.random.randint(0, 10, 9)
    var labels = List[Int]()
    for i in range(9):
        labels.append(Int(py=labels_np[i]))

    var tape = Tape[F32]()
    var x = tape.input(from_numpy[F32](x_np), name="x")
    var w1 = tape.leaf(from_numpy[F32](w1_np), name="fc1.W")
    var b1 = tape.leaf(from_numpy[F32](b1_np), name="fc1.b")
    var w2 = tape.leaf(from_numpy[F32](w2_np), name="fc2.W")
    var b2 = tape.leaf(from_numpy[F32](b2_np), name="fc2.b")
    var h = relu(tape, linear(tape, x, w1, b1))
    var loss = cross_entropy(tape, linear(tape, h, w2, b2), labels)
    tape.backward(loss)

    var param = Python.evaluate(
        "lambda a: __import__('torch').tensor(a, requires_grad=True)"
    )
    var tw1 = param(w1_np)
    var tb1 = param(b1_np)
    var tw2 = param(w2_np)
    var tb2 = param(b2_np)
    var t_logits = F.linear(
        F.relu(F.linear(torch.from_numpy(x_np), tw1, tb1)), tw2, tb2
    )
    var t_loss = F.cross_entropy(t_logits, torch.from_numpy(labels_np))
    t_loss.backward()

    check_tensor(results, "MLP loss", tape[loss], t_loss)
    check_tensor(results, "MLP grad fc1.W", tape.grad(w1), tw1.grad)
    check_tensor(results, "MLP grad fc1.b", tape.grad(b1), tb1.grad)
    check_tensor(results, "MLP grad fc2.W", tape.grad(w2), tw2.grad)
    check_tensor(results, "MLP grad fc2.b", tape.grad(b2), tb2.grad)
    results.assert_close(Float64(tape.has_grad(x)), 0, "MLP: x has no grad")
    results.assert_close(Float64(len(tape.nodes)), 4, "MLP: four nodes")


def check_shape_errors(mut results: TensorTestResults) raises:
    """Operations raise on shapes that do not fit."""
    print("\nTest: autograd shape errors")
    var tape = Tape[F32]()
    var a = tape.leaf(from_numpy[F32](_randn(5, 37)))
    var b = tape.leaf(from_numpy[F32](_randn(5, 36)))
    var c = tape.leaf(from_numpy[F32](_randn(2, 37)))
    var count = 0
    try:
        _ = add(tape, a, b)
    except:
        count += 1
    try:
        _ = add(tape, a, c)
    except:
        count += 1
    try:
        _ = mul(tape, a, b)
    except:
        count += 1
    try:
        _ = mse_loss(tape, a, b)
    except:
        count += 1
    try:
        _ = reshape(tape, a, [7, 7])
    except:
        count += 1
    try:
        _ = linear(tape, a, c, b)
    except:
        count += 1
    results.assert_close(Float64(count), 6, "six shape errors raised")


def check_graph_output(mut results: TensorTestResults) raises:
    """summary(), dot() and json() of a small recorded network."""
    print("\nTest: summary, dot and json")
    var json = Python.import_module("json")
    var layer = Linear[F32](3, 4, name="fc")
    var tape = Tape[F32]()
    var x = tape.input(Tensor[F32](2, 3), name="x")
    var h = relu(tape, layer(tape, x))
    tape.set_name(h, "h")
    var loss = sum(tape, h)
    tape.set_name(loss, "loss")
    tape.backward(loss)

    var want = String(
        "#  op      inputs                 output     keeps\n",
        "0  linear  x, fc.weight, fc.bias  %3 [2, 4]  x, fc.weight\n",
        "1  relu    %3                     h [2, 4]   h\n",
        "2  sum     h                      loss []\n",
        "parameters 16 | kept 0.0 MB | grads 0.0 MB\n",
    )
    var got = tape.summary()
    if got != want:
        print(got)
    results.assert_close(Float64(got == want), 1, "summary text")
    results.assert_close(Float64(tape.parameter_count()), 16, "parameter count")
    # Kept: x (6) and h (8) floats. The weight is kept too, but it is the
    # layer's memory, not the tape's.
    results.assert_close(Float64(tape.kept_bytes()), 56, "kept bytes")
    # Gradients: weight 12, bias 4, %3 8, h 8, loss 1.
    results.assert_close(Float64(tape.grad_bytes()), 132, "grad bytes")

    var dot = tape.dot()
    var kept_param = String(
        'v1 [shape=box, style=filled, fillcolor="#fde2c8", penwidth=2,',
        ' label="fc.weight\\n[4, 3]"];',
    )
    results.assert_close(Float64(kept_param in dot), 1, "dot: a kept parameter")
    results.assert_close(
        Float64("v0 -> n0;" in dot and "n2 -> v5;" in dot),
        1,
        "dot: edges",
    )

    var graph = json.loads(tape.json())
    results.assert_close(Float64(len(graph["values"])), 6, "json: six values")
    results.assert_close(
        Float64(String(graph["values"][1]["kind"]) == "param"), 1, "json: kind"
    )
    results.assert_close(
        Float64(String(graph["nodes"][0]["keeps"]) == "[0, 1]"),
        1,
        "json: keeps",
    )
    results.assert_close(
        Float64(
            Bool(graph["values"][4]["kept"])
            and Bool(graph["values"][4]["has_grad"])
        ),
        1,
        "json: flags",
    )

    var dir = String(Python.import_module("tempfile").mkdtemp())
    tape.write_json(dir + "/tape.json")
    tape.write_dot(dir + "/tape.dot")
    var builtins = Python.import_module("builtins")
    var same = (
        String(builtins.open(dir + "/tape.json").read()) == tape.json()
        and String(builtins.open(dir + "/tape.dot").read()) == dot
    )
    results.assert_close(Float64(same), 1, "write_json and write_dot")


def check_param_lifetime(mut results: TensorTestResults) raises:
    """The tape keeps a layer's parameters alive after the layer is gone."""
    print("\nTest: tape keeps parameters alive")
    var tape = Tape[F32]()
    var w: Value
    var y: Value
    var x = tape.input(Tensor[F32]([2, 3], 1.0), name="x")
    var layer = Linear[F32](3, 4, name="fc")
    layer.weight.value.fill(0.5)
    var params = layer.parameters()
    y = layer(tape, x)
    w = tape.param(params[0])
    # `layer` is not used after this point, so Mojo destroys it here.
    # Fill the freed memory with other allocations before the backward pass.
    var others = List[Tensor[F32]]()
    for i in range(64):
        others.append(Tensor[F32]([4 + i % 3, 3], 9.0))
    var loss = sum(tape, y)
    tape.backward(loss)
    # Each output row is 0.5 * 3 + bias 0 = 1.5; 4 outputs per row, 2 rows.
    results.assert_close(
        Float64(tape[loss].load(0)), 12, "loss after layer freed"
    )
    # d loss / d w[j, k] = sum over rows of x[r, k] = 2.
    results.assert_close(Float64(tape.grad(w).load(5)), 2, "weight gradient")
    results.assert_close(Float64(params[0].has_grad()), 1, "flag set")
    results.assert_close(
        Float64(params[0].grad_tensor().load(0)), 2, "shared grad"
    )
    tape.reset()
    # The optimizer's references alone still keep the memory valid.
    results.assert_close(Float64(params[0].tensor().load(0)), 0.5, "value kept")


def _linear_relu_(mut t: Tape[F32], v: List[Value]) raises -> Value:
    return relu_(t, linear(t, v[0], v[1], v[2]))


def _conv_relu_(mut t: Tape[F32], v: List[Value]) raises -> Value:
    return relu_(t, conv2d(t, v[0], v[1], v[2], padding=1))


def _freed(tape: Tape[F32], v: Value) -> Bool:
    """Whether reading `v` raises the error for freed values."""
    try:
        _ = tape[v].size
    except e:
        return "retain()" in String(e)
    return False


def check_relu_inplace(mut results: TensorTestResults) raises:
    """relu_ against torch, the memory it saves and the uses it refuses."""
    print("\nTest: relu_ in place")
    var ev = Python.evaluate
    check_op[_linear_relu_](
        results,
        "relu_ after linear",
        ev(
            "lambda x, w, b: __import__('torch').relu_("
            "__import__('torch').nn.functional.linear(x, w, b))"
        ),
        _list(_randn(5, 11), _randn(7, 11), _randn(7)),
        [True, True, True],
    )
    check_op[_conv_relu_](
        results,
        "relu_ after conv2d",
        ev(
            "lambda x, w, b: __import__('torch').relu_("
            "__import__('torch').nn.functional.conv2d(x, w, b, padding=1))"
        ),
        _list(_randn(2, 3, 6, 6), _randn(4, 3, 3, 3), _randn(4)),
        [True, True, True],
    )

    # The output shares the input's memory: one tensor instead of two.
    var tape = Tape[F32]()
    var x = tape.leaf(Tensor[F32]([4, 6], 1.0), name="x")
    var w = tape.leaf(Tensor[F32]([5, 6], -0.5), name="w")
    var z = linear(tape, x, w)
    var before = tape.peak_bytes()
    var y = relu_(tape, z)
    results.assert_close(
        Float64(tape.peak_bytes()), Float64(before), "no extra memory"
    )
    results.assert_close(Float64(_freed(tape, z)), 1, "input freed")
    results.assert_close(Float64(tape[y].load(3)), 0, "output relu'd")

    # Refused: an input or leaf, a kept value, a retained value, a used one.
    var refused = 0
    try:
        _ = relu_(tape, x)
    except:
        refused += 1
    var h = relu(tape, linear(tape, x, w))  # relu keeps h
    try:
        _ = relu_(tape, h)
    except:
        refused += 1
    var r = linear(tape, x, w)
    tape.retain(r)
    try:
        _ = relu_(tape, r)
    except:
        refused += 1
    try:
        _ = linear(tape, z, w)  # z was overwritten by relu_
    except:
        refused += 1
    # A view of a kept value: sigmoid keeps its output s.
    var s = sigmoid(tape, linear(tape, x, w))
    try:
        _ = relu_(tape, reshape(tape, s, [20]))
    except:
        refused += 1
    results.assert_close(Float64(refused), 5, "refused uses")


def check_grad_reuse(mut results: TensorTestResults) raises:
    """Backward functions reuse gradient memory but never change a gradient
    that another tensor still shares."""
    print("\nTest: gradient memory reuse")
    # A retained value's gradient stays right when its input's gradient is a
    # view of it and then gets a second gradient added.
    var tape = Tape[F32]()
    var x = tape.leaf(Tensor[F32]([2, 3], 1.0), name="x")
    var w = tape.leaf(Tensor[F32]([4, 6], 0.5), name="w")
    var flat = reshape(tape, x, [1, 6])
    var y = linear(tape, flat, w)
    var other = reshape(tape, y, [2, 2])
    # Recorded last, so its backward runs first: a view of its gradient
    # would become the gradient of y, and other's gradient would add to it.
    var z = reshape(tape, y, [2, 2])
    tape.retain(z)
    var both = add(tape, other, z)
    var loss = sum(tape, both)
    tape.backward(loss)
    results.assert_close(Float64(tape.grad(z).load(3)), 1, "retained grad kept")
    # d loss / d x = 2 * sum over rows of w = 2 * 4 * 0.5 = 4.
    results.assert_close(Float64(tape.grad(x).load(5)), 4, "leaf grad")

    # ReLU's backward writes into the gradient it got: the peak is the
    # values plus one gradient, not two.
    tape.reset()
    var a = tape.leaf(Tensor[F32]([1000], 1.0), name="a")
    var h = relu(tape, add(tape, a, a))
    var s = sum(tape, relu(tape, h))
    var forward = tape.peak_bytes()
    tape.backward(s)
    # A new gradient for h would add 4000 bytes at relu's backward.
    results.assert_close(
        Float64(tape.peak_bytes() < forward + 4000), 1, "in-place grads"
    )
    results.assert_close(Float64(tape.grad(a).load(7)), 2, "grad through relu")

    # take_grad refuses a value that is not the running node's output.
    var refused = False
    try:
        _ = tape.take_grad(a)
    except:
        refused = True
    results.assert_close(Float64(refused), 1, "take_grad outside backward")


def check_freeing(mut results: TensorTestResults) raises:
    """The backward pass frees what it no longer needs and keeps the rest."""
    print("\nTest: backward frees values and gradients")
    var np = Python.import_module("numpy")
    var x_np = _randn(6, 5)
    var w1_np = _randn(8, 5)
    var w2_np = _randn(3, 8)

    var tape = Tape[F32]()
    var x = tape.input(from_numpy[F32](x_np), name="x")
    var w1 = tape.leaf(from_numpy[F32](w1_np), name="w1")
    var w2 = tape.leaf(from_numpy[F32](w2_np), name="w2")
    var z = linear(tape, x, w1)  # read by nothing in the backward pass
    var h = relu(tape, z)  # kept by relu and by the second linear
    var out = linear(tape, h, w2)
    var kept = reshape(tape, out, [18])  # retained below
    tape.retain(kept)
    var loss = sum(tape, kept)
    var made = tape.value_bytes()
    tape.backward(loss)

    results.assert_close(Float64(_freed(tape, z)), 1, "unread value freed")
    results.assert_close(Float64(_freed(tape, h)), 1, "kept value freed")
    results.assert_close(Float64(tape.has_grad(h)), 0, "gradient freed")
    results.assert_shape_equal(tape.shape(h), [6, 8], "shape after free")
    results.assert_close(Float64(tape[kept].size), 18, "retained value")
    results.assert_close(Float64(tape.grad(kept).load(7)), 1, "retained grad")
    results.assert_close(Float64(tape[loss].size), 1, "loss stays")
    results.assert_close(Float64(tape[x].size), 30, "input stays")
    var empty = tape.input(Tensor[F32]([0, 3]))
    results.assert_close(Float64(tape[empty].size), 0, "empty value reads")
    results.assert_close(Float64(tape[w1].size), 40, "leaf stays")
    results.assert_close(
        Float64(tape.peak_bytes() < made + tape.grad_bytes()),
        1,
        "peak below all values and gradients",
    )

    # The leaf gradients are still right.
    var param = Python.evaluate(
        "lambda a: __import__('torch').tensor(a, requires_grad=True)"
    )
    var torch = Python.import_module("torch")
    var F = Python.import_module("torch.nn.functional")
    var tw1 = param(w1_np)
    var tw2 = param(w2_np)
    F.linear(
        F.relu(F.linear(torch.from_numpy(x_np), tw1)), tw2
    ).sum().backward()
    check_tensor(results, "freeing: grad w1", tape.grad(w1), tw1.grad)
    check_tensor(results, "freeing: grad w2", tape.grad(w2), tw2.grad)
    _ = np


def check_mse_blocks(mut results: TensorTestResults) raises:
    # SIMD tails, a partial second block and a parallel reduction.
    for n in [37, 65549, 1048589]:
        var a = Tensor[F32]([n])
        var b = Tensor[F32]([n])
        var total = Float64(0)
        for i in range(n):
            a.store(i, Float32(i % 23) / 7)
            b.store(i, Float32(i % 11) / 3)
            var d = Float64(a.load(i)) - Float64(b.load(i))
            total += d * d
        var tape = Tape[F32]()
        var p = tape.leaf(a^)
        var t = tape.input(b^)
        var loss = mse_loss(tape, p, t)
        results.assert_close(
            Float64(tape[loss].load(0)),
            total / Float64(n),
            String("mse over ", n, " elements"),
            atol=1e-7,
        )


def autograd_ops_test() raises:
    var results = TensorTestResults()
    check_mse_blocks(results)
    check_graph_output(results)
    check_param_lifetime(results)
    check_all_ops(results)
    check_conv_ops(results)
    check_freeing(results)
    check_relu_inplace(results)
    check_grad_reuse(results)
    check_mlp(results)
    check_shape_errors(results)
    results.print_summary()
    if results.failed > 0:
        raise Error(
            String(results.failed) + " autograd operation checks failed"
        )
