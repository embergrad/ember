from std.math import isnan
from std.memory import unsafe_memcpy
from std.python import Python, PythonObject

from ember import Tensor, relu, relu_backward
from ember.ops import gather_rows
from ember.ops import sum as sum_all
import ember.autograd as ag
import ember.nn.functional as functional
from ember.autograd import Tape, Value
from ember.interop import from_numpy, numpy_view
from ember.nn import (
    Conv2d,
    ELU,
    Flatten,
    GELU,
    Layer,
    LeakyReLU,
    Linear,
    MaxPool2d,
    Module,
    Parameter,
    ParamRef,
    ReLU,
    Sequential,
    Sigmoid,
    SiLU,
    Softplus,
    Tanh,
    cross_entropy,
    seed,
)
from ember.optim import SGD, Adam
from test.utils.compare import check_tensor as _check, to_numpy as _to_numpy
from test.utils.test_results import TensorTestResults

comptime F32 = DType.float32
comptime F64 = DType.float64
comptime BF16 = DType.bfloat16


def check_mlp_against_autograd(mut results: TensorTestResults) raises:
    """Linear-ReLU-Linear and cross entropy on the tape vs torch autograd."""
    print("\nTest: 2-layer MLP + cross entropy vs torch autograd")
    var np = Python.import_module("numpy")
    var torch = Python.import_module("torch")
    var F = Python.import_module("torch.nn.functional")

    comptime BATCH = 33
    var x_np = np.random.standard_normal(Python.list(BATCH, 20)).astype(
        np.float32
    )
    var labels_np = np.random.randint(0, 10, BATCH)
    var labels = List[Int]()
    for i in range(BATCH):
        labels.append(Int(py=labels_np[i]))

    var fc1 = Linear[F32](20, 16)
    var fc2 = Linear[F32](16, 10)
    fc1.bias.value.rand()  # non-zero biases so the bias path is exercised
    fc2.bias.value.rand()

    # Same network in torch, from the initial values.
    var param = Python.evaluate(
        "lambda a: __import__('torch').tensor(a, requires_grad=True)"
    )
    var tx = param(x_np)
    var w1 = param(_to_numpy(fc1.weight.value))
    var b1 = param(_to_numpy(fc1.bias.value).reshape(-1))
    var w2 = param(_to_numpy(fc2.weight.value))
    var b2 = param(_to_numpy(fc2.bias.value).reshape(-1))
    var t_logits = F.linear(F.relu(F.linear(tx, w1, b1)), w2, b2)
    var t_loss = F.cross_entropy(t_logits, torch.from_numpy(labels_np))
    t_loss.backward()

    # Ember on the tape. The input is a leaf, to check its gradient too.
    var tape = Tape[F32]()
    var x = tape.leaf(from_numpy[F32](x_np), name="x")
    var logits = fc2(tape, functional.relu(tape, fc1(tape, x)))
    var loss = functional.cross_entropy(tape, logits, labels)
    tape.backward(loss)

    _check(results, "logits", tape[logits], t_logits)
    results.assert_close(
        Float64(tape[loss].item()), Float64(py=t_loss.item()), "loss", rtol=1e-5
    )
    _check(results, "grad fc2.weight", fc2.weight.grad, w2.grad)
    _check(results, "grad fc2.bias", fc2.bias.grad, b2.grad.reshape(1, -1))
    _check(results, "grad fc1.weight", fc1.weight.grad, w1.grad)
    _check(results, "grad fc1.bias", fc1.bias.grad, b1.grad.reshape(1, -1))
    _check(results, "grad input", tape.grad(x), tx.grad)

    # One SGD step: w <- w - lr * grad.
    var opt = SGD[F32](fc1.parameters(), lr=0.1)
    opt.step()
    _check(
        results,
        "SGD step weight",
        fc1.weight.value,
        (w1 - w1.grad * 0.1).detach(),
    )
    _check(
        results,
        "SGD step bias",
        fc1.bias.value,
        (b1 - b1.grad * 0.1).detach().reshape(1, -1),
    )


def check_from_numpy(mut results: TensorTestResults) raises:
    """from_numpy converts dtype and handles non-contiguous input."""
    print("\nTest: from_numpy conversions")
    var np = Python.import_module("numpy")
    var a = np.arange(12, dtype=np.float64).reshape(3, 4)
    var t = from_numpy[F32](a.T)  # float64, Fortran order
    results.assert_shape_equal(t.layout.shape, [4, 3], "from_numpy shape")
    _check(results, "from_numpy values", t, a.T)
    var s = from_numpy[F32](np.asarray(np.float32(2.5)))  # a 0-d array
    results.assert_shape_equal(s.layout.shape, [], "from_numpy 0-d shape")
    results.assert_close(Float64(s.item()), 2.5, "from_numpy 0-d value")


def check_elementwise(mut results: TensorTestResults) raises:
    """Arithmetic and relu against numpy; 37 elements leave a SIMD tail."""
    print("\nTest: elementwise operators")
    var np = Python.import_module("numpy")
    var a_np = np.random.standard_normal(Python.list(37)).astype(np.float32)
    var b_np = (np.random.random(Python.list(37)) + 0.5).astype(np.float32)
    var a = from_numpy[F32](a_np)
    var b = from_numpy[F32](b_np)
    _check(results, "a + b", a + b, a_np + b_np)
    _check(results, "a - b", a - b, a_np - b_np)
    _check(results, "a * b", a * b, a_np * b_np)
    _check(results, "a / b", a / b, a_np / b_np)
    _check(results, "b ** a", b**a, b_np**a_np)
    # The exponents 0.5 and 2 take the square root and the product.
    _check(results, "b ** 0.5", b**0.5, np.sqrt(b_np))
    _check(results, "b.sqrt()", b.sqrt(), np.sqrt(b_np))
    _check(results, "a ** 2", a**2.0, a_np * a_np)
    _check(results, "b ** 1.5", b**1.5, b_np ** np.float32(1.5))
    var negative = (b * -1.0) ** 0.5
    results.assert_close(
        1.0 if negative.load(0) != negative.load(0) else 0.0,
        1.0,
        "the root of a negative number is a NaN",
    )
    _check(results, "a * 3", a * 3.0, a_np * np.float32(3.0))
    _check(results, "a - 0.5", a - 0.5, a_np - np.float32(0.5))
    var y = relu(a)
    _check(results, "relu", y, np.maximum(a_np, 0))
    _check(
        results,
        "relu_backward",
        relu_backward(y, b),
        np.where(a_np > 0, b_np, np.float32(0)),
    )


def _sum_of[dtype: DType](n: Int) raises -> Float64:
    """The sum of n small whole numbers minus their exact sum."""
    var x = Tensor[dtype]([n])
    var want = 0
    for i in range(n):
        var v = i % 7 - 3
        x.store(i, Scalar[dtype](v))
        want += v
    return Float64(sum_all(x).load(0)) - Float64(want)


def check_sum(mut results: TensorTestResults) raises:
    """The sum runs in blocks of 65,536 elements on several cores: sizes
    around one block, with a rest after the last vector, and with threads.
    Whole numbers make every order of the additions exact."""
    print("\nTest: sum of all elements")
    for n in [1, 5, 1000, 65536, 65537, 300001, (1 << 22) + 13]:
        results.assert_close(
            _sum_of[F32](n), 0, String("sum of ", n, " float32"), atol=0
        )
    results.assert_close(
        _sum_of[DType.float64](300001), 0, "sum of float64", atol=0
    )
    results.assert_close(
        _sum_of[DType.bfloat16](70001), 0, "sum of bfloat16", atol=0
    )
    # Float64 accumulation: 0.1 added 3 million times is within a float32
    # rounding of 300,000; a float32 accumulator is off by 2%.
    var tenths = Tensor[F32]([3_000_000])
    tenths.fill(0.1)
    results.assert_close(
        Float64(sum_all(tenths).load(0)),
        3_000_000 * Float64(Float32(0.1)),
        "sum accumulates in float64",
        rtol=1e-7,
    )


def check_numpy_view(mut results: TensorTestResults) raises:
    """numpy_view shares memory, keeps strides, and checks the dtype."""
    print("\nTest: numpy_view")
    var np = Python.import_module("numpy")
    var a_np = np.arange(12, dtype=np.float32).reshape(3, 4)
    var v = numpy_view[F32](a_np)
    results.assert_shape_equal(v.layout.shape, [3, 4], "view shape")
    v[1, 2] = 100.0  # writes through to the array
    results.assert_close(Float64(py=a_np[1][2]), 100, "view writes the array")
    # A transposed array is a strided view, not a copy.
    var t = numpy_view[F32](a_np.T)
    results.assert_shape_equal(t.layout.shape, [4, 3], "strided view shape")
    _check(results, "strided view T()", t.T(), a_np)
    var raised = False
    try:
        _ = numpy_view[F32](a_np.astype(np.float64))
    except:
        raised = True
    results.assert_close(Float64(raised), 1, "wrong dtype raises")


def _bottom_right(t: Tensor[F32]) raises -> Tensor[F32]:
    """A slice of a tensor that only this function owns."""
    var owner = t.copy()
    return owner.slice(1, 1, 2, 2)


def check_view_lifetime(mut results: TensorTestResults) raises:
    """Views keep their memory alive after the owner is gone."""
    print("\nTest: views keep memory alive")
    # The owner's last use is `view()`: Mojo destroys it right after.
    var owner = Tensor[F32]([4], 3.0)
    var v = owner.view()
    var others = List[Tensor[F32]]()
    for _ in range(64):
        others.append(Tensor[F32]([4], -1.0))
    results.assert_close(Float64(v.load(3)), 3, "view outlives its owner")
    # The owner inside the function is gone when the slice comes back.
    var src = Tensor[F32]([3, 3], 0.0)
    for i in range(9):
        src.store(i, Float32(i))
    var s = _bottom_right(src)
    for _ in range(64):
        others.append(Tensor[F32]([3, 3], -1.0))
    results.assert_close(Float64(s[0, 0]), 4, "returned slice [0, 0]")
    results.assert_close(Float64(s[1, 1]), 8, "returned slice [1, 1]")
    # A NumPy view keeps its array alive after Python drops it.
    var np = Python.import_module("numpy")
    var nv = numpy_view[F32](np.full(5, 7.0, dtype=np.float32))
    for _ in range(64):
        _ = np.full(5, -1.0, dtype=np.float32)
    results.assert_close(Float64(nv.load(4)), 7, "NumPy view outlives array")
    # A pointer from `unsafe_ptr()` keeps its tensor alive while it is used,
    # even when getting the pointer is the tensor's last use.
    var t = Tensor[F32]([4], 6.0)
    var p = t.unsafe_ptr()
    for _ in range(64):
        others.append(Tensor[F32]([4], -1.0))
    results.assert_close(Float64(p.unsafe_load(2)), 6, "pointer keeps tensor")


def check_constructors(mut results: TensorTestResults) raises:
    """A list literal shape works with every kind of fill."""
    print("\nTest: constructors with a list literal")
    results.assert_shape_equal(
        Tensor[F32]([4, 3], 0).layout.shape, [4, 3], "integer fill 0"
    )
    results.assert_shape_equal(
        Tensor[F32]([4, 3], 1).layout.shape, [4, 3], "integer fill 1"
    )
    results.assert_close(Float64(Tensor[F32]([4, 3], 7)[3, 2]), 7, "fill value")
    results.assert_shape_equal(
        Tensor[F32]([4, 3], 2.5).layout.shape, [4, 3], "float fill"
    )
    results.assert_shape_equal(
        Tensor[DType.uint8]([4, 3], 0).layout.shape, [4, 3], "byte tensor"
    )
    results.assert_shape_equal(
        Tensor[F32]([4, 3]).layout.shape, [4, 3], "no fill"
    )
    results.assert_shape_equal(Tensor[F32](4, 3).layout.shape, [4, 3], "dims")


def check_gather_rows(mut results: TensorTestResults) raises:
    """gather_rows converts, normalizes and reorders rows."""
    print("\nTest: gather_rows")
    var src = Tensor[DType.uint8]([4, 3], 0)
    for i in range(12):
        src.store(i, UInt8(i * 10))
    var dst = Tensor[F32]([3, 3], -1.0)
    gather_rows(dst, src, [2, 0], scale=0.5, shift=1.0)
    # Row 0 of dst is src row 2: 60, 70, 80 -> 31, 36, 41.
    results.assert_close(Float64(dst[0, 0]), 31, "first row converted")
    results.assert_close(Float64(dst[0, 2]), 41, "first row last column")
    results.assert_close(Float64(dst[1, 1]), 6, "second row is src row 0")
    results.assert_close(
        Float64(dst[2, 0]), -1, "rows past the batch untouched"
    )
    # A batch large enough to run on several cores.
    var big = Tensor[DType.uint8]([300, 4096], 0)
    for r in range(300):
        for c in range(4096):
            big[r, c] = UInt8((r + c) % 256)
    var rows = List[Int]()
    for i in range(256):
        rows.append(299 - i)
    var batch = Tensor[F32](256, 4096)
    gather_rows(batch, big, rows, scale=2.0)
    var wrong = 0
    for i in range(256):
        for c in range(4096):
            if batch[i, c] != Float32(((299 - i + c) % 256) * 2):
                wrong += 1
    results.assert_close(Float64(wrong), 0, "parallel gather")
    var raised = 0
    try:
        gather_rows(dst, src, [4])
    except:
        raised += 1
    try:
        gather_rows(dst, src, [0, 1, 2, 3])
    except:
        raised += 1
    try:
        gather_rows(dst, Tensor[DType.uint8](4, 2), [0])
    except:
        raised += 1
    results.assert_close(Float64(raised), 3, "bad rows and shapes raise")


def check_transpose(mut results: TensorTestResults) raises:
    """T() and N-D transpose against numpy, including a strided view."""
    print("\nTest: transpose")
    var np = Python.import_module("numpy")
    var a_np = np.random.standard_normal(Python.list(70, 45)).astype(np.float32)
    var a = from_numpy[F32](a_np)
    _check(results, "T() 70x45", a.T(), a_np.T)
    # Non-contiguous source: a 20x30 view into the 70x45 tensor.
    var view = a.slice(5, 7, 20, 30)
    _check(results, "T() of slice view", view.T(), a_np[5:25, 7:37].T)

    var b_np = np.random.standard_normal(Python.list(3, 4, 5, 6)).astype(
        np.float32
    )
    var b = from_numpy[F32](b_np)
    _check(
        results, "transpose(1, 3) 4D", b.transpose(1, 3), b_np.swapaxes(1, 3)
    )
    _check(
        results, "transpose(0, 2) 4D", b.transpose(0, 2), b_np.swapaxes(0, 2)
    )


def _linear_step(
    mut tape: Tape[F32], layer: Linear[F32], x: Tensor[F32], *, twice: Bool
) raises:
    """Record sum(layer(x)), or sum(layer(layer(x))), and run backward."""
    tape.reset()
    var y = layer(tape, tape.input(x.view()))
    if twice:
        y = layer(tape, y)
    tape.backward(ag.sum(tape, y))


def check_grad_accumulation(mut results: TensorTestResults) raises:
    """Gradients add up until zero_grad; a reused layer has one gradient."""
    print("\nTest: Parameter gradients, zero_grad and reuse")
    var np = Python.import_module("numpy")
    var layer = Linear[F32](4, 4)
    layer.bias.value.rand()
    var x = Tensor[F32](3, 4)
    x.rand()
    var opt = SGD[F32](layer.parameters(), lr=0.1)
    var tape = Tape[F32]()

    results.assert_close(
        Float64(layer.weight.has_grad()), 0, "no grad at start"
    )
    _linear_step(tape, layer, x, twice=False)
    results.assert_close(
        Float64(layer.weight.has_grad()), 1, "grad after backward"
    )
    var once = _to_numpy(layer.weight.grad)
    # dW of sum(x Wᵀ + b) is the column sums of x, for every output row.
    _check(
        results,
        "dW = column sums of x",
        layer.weight.grad,
        np.tile(_to_numpy(x).sum(0), Python.tuple(4, 1)),
    )
    _linear_step(tape, layer, x, twice=False)
    _check(results, "second backward adds", layer.weight.grad, once * 2)
    opt.zero_grad()
    results.assert_close(
        Float64(layer.weight.has_grad()), 0, "zero_grad clears"
    )
    _linear_step(tape, layer, x, twice=False)
    _check(results, "after zero_grad: overwritten", layer.weight.grad, once)

    # The same layer twice in one step: both uses add to one gradient.
    var torch = Python.import_module("torch")
    var param = Python.evaluate(
        "lambda a: __import__('torch').tensor(a, requires_grad=True)"
    )
    var w = param(_to_numpy(layer.weight.value))
    var b = param(_to_numpy(layer.bias.value).reshape(-1))
    var F = Python.import_module("torch.nn.functional")
    var tx = torch.from_numpy(_to_numpy(x))
    F.linear(F.linear(tx, w, b), w, b).sum().backward()
    opt.zero_grad()
    _linear_step(tape, layer, x, twice=True)
    _check(results, "layer used twice: weight grad", layer.weight.grad, w.grad)
    _check(
        results,
        "layer used twice: bias grad",
        layer.bias.grad,
        b.grad.reshape(1, -1),
    )
    # x, weight, bias, two outputs and the sum: no second weight or bias.
    results.assert_close(Float64(len(tape)), 6, "a reused layer adds no values")

    # A parameter without a gradient keeps its value.
    var other = Linear[F32](4, 2)
    var params = layer.parameters()
    params.extend(other.parameters())
    var opt2 = SGD[F32](params^, lr=0.1)
    opt2.zero_grad()
    var before = _to_numpy(other.weight.value)
    _linear_step(tape, layer, x, twice=False)
    opt2.step()
    _check(results, "no grad, no update", other.weight.value, before)
    var no_bias = Linear[F32](3, 2, bias=False)
    results.assert_close(
        Float64(len(no_bias.parameters())), 1, "no bias, one parameter"
    )


def check_cross_entropy_errors(mut results: TensorTestResults) raises:
    print("\nTest: cross_entropy rejects bad labels")
    var logits = Tensor[F32](2, 3)
    var raised = False
    try:
        _ = cross_entropy(logits, [0, 3])
    except:
        raised = True
    results.assert_close(Float64(raised), 1, "label out of range raises")


def _set_grad(var p: ParamRef[F32], g: Tensor[F32]):
    """Write a gradient into a parameter, as a backward pass would."""
    unsafe_memcpy(dest=p.grad_ptr(), src=g.unsafe_ptr(), count=p.size())
    p.set_has_grad(True)


def check_adam_against_torch(mut results: TensorTestResults) raises:
    """Five Adam steps on a Linear layer vs torch.optim.Adam."""
    print("\nTest: Adam vs torch.optim.Adam")
    var np = Python.import_module("numpy")
    var torch = Python.import_module("torch")

    # 37 inputs: not a multiple of the SIMD width, so the tail loop runs.
    var layer = Linear[F32](37, 5)
    layer.bias.value.rand()
    var param = Python.evaluate(
        "lambda a: __import__('torch').tensor(a, requires_grad=True)"
    )
    var w = param(_to_numpy(layer.weight.value))
    var b = param(_to_numpy(layer.bias.value))
    var t_opt = torch.optim.Adam(
        Python.list(w, b), lr=0.01, betas=Python.tuple(0.8, 0.99), eps=1e-6
    )
    var opt = Adam[F32](
        layer.parameters(), lr=0.01, beta1=0.8, beta2=0.99, eps=1e-6
    )

    for _ in range(5):
        var gw = np.random.standard_normal(Python.list(5, 37)).astype(
            np.float32
        )
        var gb = np.random.standard_normal(Python.list(1, 5)).astype(np.float32)
        w.grad = torch.from_numpy(gw)
        b.grad = torch.from_numpy(gb)
        t_opt.step()
        _set_grad(layer.parameters()[0].copy(), from_numpy[F32](gw))
        _set_grad(layer.parameters()[1].copy(), from_numpy[F32](gb))
        opt.step()

    results.assert_close(
        Float64(opt.state_dict().steps[0]), 5, "Adam step count"
    )
    _check(results, "Adam weight after 5 steps", layer.weight.value, w)
    _check(results, "Adam bias after 5 steps", layer.bias.value, b)


def _max_diff(a: Tensor[F32], b: Tensor[F32]) raises -> Float64:
    if a.layout.shape != b.layout.shape:
        return 1e9
    var ac = a.reshape(a.layout.shape.copy())
    var bc = b.reshape(b.layout.shape.copy())
    var worst = 0.0
    for i in range(ac.size):
        var d = abs(Float64(ac.load(i)) - Float64(bc.load(i)))
        # `max` drops a NaN.
        if isnan(d):
            return 1e9
        worst = max(worst, d)
    return worst


def _cnn() raises -> Sequential[F32]:
    var model = Sequential[F32]()
    model.append(Conv2d[F32](1, 4, 3, padding=1))
    model.append(ReLU[F32](inplace=True))
    model.append(MaxPool2d[F32](2))
    model.append(Flatten[F32]())
    model.append(Linear[F32](4 * 4 * 4, 8))
    model.append(Tanh[F32]())
    model.append(Linear[F32](8, 3))
    model.append(Sigmoid[F32]())
    return model^


def check_sequential(mut results: TensorTestResults) raises:
    """Sequential and the layers without parameters: tape vs eager, seed."""
    print("\nTest: Sequential, ReLU, Sigmoid, Tanh, MaxPool2d, Flatten, seed")
    seed(11)
    var model = _cnn()
    seed(11)
    var same = _cnn()
    results.assert_close(Float64(len(model)), 8, "Sequential length")
    results.assert_close(
        Float64(len(model.parameters())), 6, "Sequential parameters"
    )
    results.assert_close(
        _max_diff(
            model.parameters()[4].tensor(), same.parameters()[4].tensor()
        ),
        0,
        "seed gives the same weights",
    )

    var x = Tensor[F32]([5, 1, 8, 8])
    x.rand()
    x = x - 0.5
    var eager = model.forward(x)
    results.assert_shape_equal(eager.layout.shape, [5, 3], "eager shape")

    var tape = Tape[F32]()
    var y = model(tape, tape.input(x.copy()))
    results.assert_close(
        _max_diff(tape[y], eager), 0, "tape equals eager", atol=1e-6
    )

    # Gradients reach every parameter.
    tape.backward(ag.sum(tape, y))
    var with_grad = 0
    for p in model.parameters():
        if p.has_grad():
            with_grad += 1
    results.assert_close(
        Float64(with_grad), 6, "every parameter has a gradient"
    )

    var text = String(model)
    results.assert_close(
        Float64(
            Int(
                "ReLU(inplace=True)" in text
                and "MaxPool2d(2, stride=2)" in text
            )
        ),
        1,
        "Sequential text",
    )


def check_gelu_module(mut results: TensorTestResults) raises:
    """GELU keeps its form through calls, sequences, transfer and text."""
    print("\nTest: GELU module against the functions")
    from ember.ops import gelu
    from ember.tensor import Device

    var x = Tensor[F32]([4, 6])
    for i in range(24):
        x.store(i, Float32(i - 11) / 4)
    for form in [String("none"), String("tanh")]:
        var model = Sequential[F32]()
        model.append(Flatten[F32]())
        model.append(GELU[F32](approximate=form))
        model.eval()
        var moved = model.to(Device.cpu())
        moved.train()
        if (
            model.layers[1][GELU[F32]].training
            or not moved.layers[1][GELU[F32]].training
            or len(moved.parameters()) != 0
            or moved.layers[1][GELU[F32]].approximate != form
            or String("GELU(approximate='", form, "')") not in String(moved)
        ):
            raise Error("GELU lost its form, mode or text in a Sequential")
        var expected = gelu(x, approximate=form)
        results.assert_close(
            _max_diff(moved.forward(x), expected), 0, "GELU eager " + form
        )
        var tape = Tape[F32]()
        var a = tape.leaf(x.copy())
        var y = moved(tape, a)
        results.assert_close(
            _max_diff(tape[y], expected), 0, "GELU taped " + form
        )
        tape.backward(ag.sum(tape, y))
        var other = Tape[F32]()
        var b = other.leaf(x.copy())
        var z = functional.gelu(other, b, approximate=form)
        other.backward(ag.sum(other, z))
        results.assert_close(
            _max_diff(tape.grad(a), other.grad(b)), 0, "GELU gradient " + form
        )
    var rejected = False
    try:
        _ = GELU[F32](approximate="Tanh")
    except:
        rejected = True
    if not rejected:
        raise Error("GELU must reject an unknown form when it is built")


def _check_activation(
    mut results: TensorTestResults,
    var layer: Layer[F32],
    x: Tensor[F32],
    expected: Tensor[F32],
    text: String,
) raises:
    from ember.tensor import Device

    var model = Sequential[F32]()
    model.append(layer^)
    var moved = model.to(Device.cpu())
    results.assert_close(
        Float64(Int(text in String(moved))), 1, text + " text after a transfer"
    )
    results.assert_close(
        _max_diff(moved.forward(x), expected), 0, text + " eager"
    )
    var tape = Tape[F32]()
    var y = moved(tape, tape.input(x.copy()))
    results.assert_close(_max_diff(tape[y], expected), 0, text + " taped")


def check_activation_modules(mut results: TensorTestResults) raises:
    """Activation layers keep their options in a transferred Sequential."""
    print("\nTest: activation modules against the functions")
    import ember.ops as ops
    from ember.tensor import Device

    var x = Tensor[F32]([4, 6])
    for i in range(24):
        x.store(i, Float32(i - 11) / 4)
    _check_activation(
        results,
        LeakyReLU[F32](negative_slope=0.2),
        x,
        ops.leaky_relu(x, negative_slope=0.2),
        "LeakyReLU(negative_slope=0.2)",
    )
    _check_activation(results, SiLU[F32](), x, ops.silu(x), "SiLU()")
    _check_activation(
        results,
        ELU[F32](alpha=2.0),
        x,
        ops.elu(x, alpha=2.0),
        "ELU(alpha=2.0)",
    )
    _check_activation(
        results,
        Softplus[F32](beta=2.0, threshold=2.0),
        x,
        ops.softplus(x, beta=2.0, threshold=2.0),
        "Softplus(beta=2.0, threshold=2.0)",
    )

    var model = Sequential[F32]()
    model.append(LeakyReLU[F32](negative_slope=0.2))
    model.append(SiLU[F32]())
    model.append(ELU[F32](alpha=2.0))
    model.append(Softplus[F32](beta=2.0, threshold=2.0))
    model.eval()
    var moved = model.to(Device.cpu())
    moved.train()
    if (
        model.layers[0][LeakyReLU[F32]].training
        or model.layers[1][SiLU[F32]].training
        or model.layers[2][ELU[F32]].training
        or model.layers[3][Softplus[F32]].training
        or not moved.layers[0][LeakyReLU[F32]].training
        or not moved.layers[1][SiLU[F32]].training
        or not moved.layers[2][ELU[F32]].training
        or not moved.layers[3][Softplus[F32]].training
    ):
        raise Error("an activation layer lost its mode in a Sequential")
    var tape = Tape[F32]()
    var a = tape.leaf(x.copy())
    var y = moved(tape, a)
    tape.backward(ag.sum(tape, y))
    var other = Tape[F32]()
    var b = other.leaf(x.copy())
    var h = functional.leaky_relu(other, b, negative_slope=0.2)
    h = functional.elu(other, functional.silu(other, h), alpha=2.0)
    h = functional.softplus(other, h, beta=2.0, threshold=2.0)
    other.backward(ag.sum(other, h))
    results.assert_close(
        _max_diff(tape.grad(a), other.grad(b)),
        0,
        "gradient through the activation layers",
    )

    var rejected = 0
    try:
        _ = LeakyReLU[F32](negative_slope=1e60)
    except:
        rejected += 1
    try:
        _ = ELU[F32](alpha=1e60)
    except:
        rejected += 1
    try:
        _ = Softplus[F32](beta=0)
    except:
        rejected += 1
    results.assert_close(Float64(rejected), 3, "options checked when built")


def _forward[
    d: DType, //
](model: Some[Module], mut tape: Tape[d], x: Value) raises -> Value:
    """Call a model that is known only as a `Module`."""
    return model(tape, x)


def _check_rounding[
    d: DType
](
    mut results: TensorTestResults,
    model: Linear[F32],
    y_want: Float64,
    dw_want: Float64,
) raises:
    var x = Tensor[F32](1, 2)
    x.store(0, 1.001953125)
    x.store(1, -2.0)
    var tape = Tape[d]()
    var y = _forward(model, tape, tape.input(x.cast[d]()))
    var name = String(d)
    results.assert_close(
        Float64(tape[y].item()), y_want, name + " output", rtol=0, atol=0
    )
    tape.backward(y)
    results.assert_close(
        Float64(model.weight.grad.load(0)),
        dw_want,
        name + " weight gradient",
        rtol=0,
        atol=0,
    )
    results.assert_close(
        Float64(model.weight.value.load(0)),
        1.0009765625,
        name + " keeps the float32 weight",
        rtol=0,
        atol=0,
    )


def _check_refused[
    M: Module, //, d: DType
](mut results: TensorTestResults, model: M, name: String) raises:
    """`model` names itself and both types, and records nothing."""
    var tape = Tape[d]()
    var x = tape.input(Tensor[d]([2, 1, 4, 4]))
    var text = String()
    try:
        _ = model(tape, x)
    except e:
        text = String(e)
    var want = String(
        name, ": a ", M.dtype, " module cannot run on a ", d, " tape"
    )
    results.assert_close(Float64(Int(want in text)), 1, want)
    results.assert_close(Float64(len(tape)), 1, name + " records nothing")


def check_module_dtypes(mut results: TensorTestResults) raises:
    """Float32 modules on a bfloat16 tape, and the pairs they refuse."""
    print("\nTest: modules on tapes of another type")
    # 1 + 2^-10 and 1 + 2^-9 are exact in float32 and round to 1 in bfloat16.
    var fc = Linear[F32](2, 1)
    fc.weight.value.store(0, 1.0009765625)
    fc.weight.value.store(1, -0.5)
    fc.bias.value.store(0, 0.25)
    var exact = 1.0009765625 * 1.001953125 + 1.25
    _check_rounding[BF16](results, fc, 2.25, 1)
    # The next gradient adds to the first in float32: 1 + 1.001953125.
    _check_rounding[F32](results, fc, Float64(Float32(exact)), 2.001953125)

    # One weight in two layers: y = w (w x), dy/dw = 2 w x, all exact.
    var a = Linear[F32](1, 1, bias=False)
    var b = Linear[F32](1, 1, bias=False)
    a.weight.value.store(0, 1.5)
    b.weight = Parameter[F32](share=a.weight)
    var weight = ParamRef(a.weight)
    var tied = Sequential[F32]()
    tied.append(a^)
    tied.append(ReLU[F32]())
    tied.append(b^)
    var tape = Tape[BF16]()
    var y = _forward(tied, tape, tape.input(Tensor[BF16]([1, 1], 2.0)))
    results.assert_close(Float64(tape[y].item()), 4.5, "tied output", atol=0)
    # The input, one weight and three outputs.
    results.assert_close(Float64(len(tape)), 5, "a tied weight enters once")
    tape.backward(y)
    results.assert_close(
        Float64(weight.grad_tensor().item()), 6, "tied gradient", atol=0
    )

    # Every layer against its function, with parameters from `param_cast`.
    seed(5)
    var model = Sequential[F32]()
    model.append(Conv2d[F32](1, 4, 3, padding=1))
    model.append(ReLU[F32](inplace=True))
    model.append(MaxPool2d[F32](2))
    model.append(Flatten[F32]())
    model.append(Linear[F32](4 * 4 * 4, 8))
    model.append(GELU[F32](approximate="tanh"))
    model.append(LeakyReLU[F32](negative_slope=0.2))
    model.append(SiLU[F32]())
    model.append(ELU[F32](alpha=2.0))
    model.append(Softplus[F32](beta=2.0, threshold=2.0))
    model.append(Sigmoid[F32]())
    model.append(Tanh[F32]())
    var x = Tensor[F32]([5, 1, 8, 8])
    x.rand()
    x = x - 0.5
    var params = model.parameters()
    var t = Tape[BF16]()
    var out = model(t, t.input(x.cast[BF16]()))
    var got = t[out].cast[F32]()  # the backward pass frees the output
    t.backward(ag.sum(t, out))
    var grads = List[Tensor[F32]]()
    for p in params:
        grads.append(p.grad_tensor().clone())
        p.set_has_grad(False)
    var r = Tape[BF16]()
    var h = r.input(x.cast[BF16]())
    var w = r.param_cast(params[0])
    h = ag.conv2d(r, h, w, r.param_cast(params[1]), padding=1)
    h = ag.reshape(r, ag.max_pool2d(r, ag.relu(r, h), 2), [5, 64])
    w = r.param_cast(params[2])
    h = ag.linear(r, h, w, r.param_cast(params[3]))
    h = functional.gelu(r, h, approximate="tanh")
    h = functional.leaky_relu(r, h, negative_slope=0.2)
    h = functional.elu(r, functional.silu(r, h), alpha=2.0)
    h = functional.softplus(r, h, beta=2.0, threshold=2.0)
    h = ag.tanh(r, ag.sigmoid(r, h))
    results.assert_close(
        _max_diff(got, r[h].cast[F32]()),
        0,
        "every layer on a bfloat16 tape",
        atol=0,
    )
    r.backward(ag.sum(r, h))
    for i in range(len(params)):
        results.assert_close(
            _max_diff(grads[i], params[i].grad_tensor()),
            0,
            "bfloat16 gradient of parameter " + String(i),
            atol=0,
        )

    _check_refused[F32](results, Linear[F64](16, 2), "Linear")
    _check_refused[F32](results, Conv2d[F64](1, 2, 3), "Conv2d")
    _check_refused[F32](results, ReLU[F64](), "ReLU")
    _check_refused[F32](results, Sigmoid[F64](), "Sigmoid")
    _check_refused[F32](results, Tanh[F64](), "Tanh")
    _check_refused[F32](results, GELU[F64](), "GELU")
    _check_refused[F32](results, LeakyReLU[F64](), "LeakyReLU")
    _check_refused[F32](results, SiLU[F64](), "SiLU")
    _check_refused[F32](results, ELU[F64](), "ELU")
    _check_refused[F32](results, Softplus[F64](), "Softplus")
    _check_refused[F32](results, MaxPool2d[F64](2), "MaxPool2d")
    _check_refused[F32](results, Flatten[F64](), "Flatten")
    # The first layer has no parameters: it must not run before the refusal.
    var wide = Sequential[F64]()
    wide.append(ReLU[F64]())
    wide.append(Linear[F64](4, 2))
    _check_refused[F32](results, wide, "Sequential")
    # Only float32 parameters are cast, and only to bfloat16.
    _check_refused[F32](results, Linear[BF16](4, 2), "Linear")
    _check_refused[F64](results, Linear[F32](4, 2), "Linear")


def check_module_state() raises:
    from ember.nn import Buffers, ModuleState, get_rng_state
    from ember.tensor import Device

    var a = Linear[F32](2, 2)
    var b = Linear[F32](2, 2)
    b.weight = Parameter[F32](share=a.weight)
    a.weight.requires_grad_(False)
    var first = a.weight.value.load(0)
    var model = Sequential[F32]()
    model.append(a^)
    model.append(ReLU[F32]())
    model.append(b^)
    model.append(Conv2d[F32](1, 2, 3, bias=False))
    model.eval()
    var rng = get_rng_state()
    comptime D = DType.float64
    var copy = model.to[D](Device.cpu())
    var params = copy.named_parameters()
    if (
        copy.training
        or copy.layers[1][ReLU[D]].training
        or len(params) != 4
        or len(copy.parameters()) != 4
        or params[0][0] != "0.weight"
        or params[2][0] != "2.bias"
        or params[3][0] != "3.weight"
        or params[0][1].requires_grad()
        or params[0][1].tensor().load(0) != Float64(first)
        or rng != get_rng_state()
    ):
        raise Error("module conversion lost names, mode, ties or RNG state")
    copy.train()
    if not copy.layers[3][Conv2d[D]].training or model.training:
        raise Error("independent recursive mode")
    var buffers = Buffers[F32]()
    buffers.register_buffer("running", Tensor[F32](1, 2))
    var converted = buffers.to[D](Device.cpu())
    var saved = ModuleState[D](params, converted.named_buffers())
    var weight = params[0][1].tensor()
    weight.store(0, 7.0)
    var wrong = Buffers[D]()
    wrong.register_buffer("running", Tensor[D](2, 2))
    var rejected = False
    try:
        saved.restore(params, wrong.named_buffers())
    except:
        rejected = True
    if not rejected or weight.load(0) != 7.0:
        raise Error("restore must validate buffers before copying weights")
    saved.restore(params, converted.named_buffers())
    if weight.load(0) != Float64(first):
        raise Error("restoring weights must preserve references")


def nn_test() raises:
    # Mojo 1.3.0 loads its own LLVM into Mojo programs, and triton's LLVM then
    # aborts with "Option 'combined-index-memprof-context' registered more than
    # once". torch.optim.Adam.step() imports triton through torch._dynamo, so
    # block triton before torch is imported; torch then runs without it.
    _ = Python.import_module("builtins").exec(
        "import sys; sys.modules['triton'] = None",
        Python.import_module("builtins").dict(),
    )
    check_module_state()
    var results = TensorTestResults()
    check_mlp_against_autograd(results)
    check_from_numpy(results)
    check_elementwise(results)
    check_sum(results)
    check_numpy_view(results)
    check_view_lifetime(results)
    check_constructors(results)
    check_gather_rows(results)
    check_transpose(results)
    check_grad_accumulation(results)
    check_cross_entropy_errors(results)
    check_adam_against_torch(results)
    check_sequential(results)
    check_gelu_module(results)
    check_activation_modules(results)
    check_module_dtypes(results)
    results.print_summary()
    if results.failed > 0:
        raise Error(String(results.failed) + " nn checks failed")
