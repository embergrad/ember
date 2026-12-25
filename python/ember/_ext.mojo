"""Python bindings for Ember.

Matrix products: the Python package `ember` checks shapes, dtypes and memory
order, makes the output array, and calls `gemm` for each 2D product. `gemm`
wraps the memory of the NumPy arrays in tensors without a copy
(`ember.interop.numpy_view`) and runs the Ember kernel.

Training: the types `Tape`, `Parameter`, `SGD` and `Adam` hold the Mojo
objects. The Python classes in `ember` (`Value`, the layers, the optimizers)
call their methods. Values on a tape are passed as integer ids. Everything
here is float32, except labels, which may be an int32 `Tensor`, and the
values of a `TapeBF16`, a `Tape[DType.bfloat16]`: it takes float32 data and
parameters and casts them (`Tape.param_cast`), and returns float32 copies.

Devices: `Tensor` holds a Mojo tensor on the CPU or a GPU, and devices are
passed as strings: "cpu", "gpu" or "gpu:N". `capture` records a Python
function's GPU work as a `StepGraph`.
"""

from std.ffi import OwnedDLHandle, external_call
from std.memory import ArcPointer, unsafe_memcpy
from std.os import abort
from std.python import Python, PythonObject
from std.python.bindings import PythonModuleBuilder
from std.sys.defines import get_defined_int
from max.algorithm import parallelize

from ember import Tensor, matmul_into, matmul_nt_into
from ember.ops import matmul_tn_into
from ember.tensor import Device, Event, StepGraph, Stream, capture, gpu_count
from ember.tensor._gpu import _CONTEXTS, is_recording
from ember.tensor.stream import _Pinned
import ember.autograd as ag
import ember.gpu as gpu
import ember.ops as ops
from ember.autograd import Tape, Value
from ember.autograd.join import _product
from ember.ops.math_ops import _scalar
from ember.interop import from_numpy, numpy_view
from ember.kernels.cpu.parallel import PARALLEL_GRAIN, _POOL_OWNER
from ember.nn import Conv2d, Linear, Parameter, ParamRef
from ember.nn import seed as seed_layers
from ember.nn import get_rng_state as get_state, set_rng_state as set_state
from ember.ops import (
    get_float32_matmul_precision,
    set_float32_matmul_precision,
    conv2d as conv2d_eager,
    max_pool2d as max_pool2d_eager,
    relu as relu_eager,
    sigmoid as sigmoid_eager,
    tanh as tanh_eager,
)
from ember.optim import Adagrad, AdagradGroup
import ember.nn.utils as nn_utils
from ember.optim import (
    Adam,
    OptimizerState,
    RMSprop,
    RMSpropGroup,
    SGD,
    SGDGroup,
)
from ember.optim.state import _RMS_KEEP, _SGD_KEEP, _Schedulable, _adam_row

comptime F32 = DType.float32
comptime BF16 = DType.bfloat16


@export
def PyInit__ext() abi("C") -> PythonObject:
    """Create the `_ext` Python module.

    Returns:
        The module object.
    """
    try:
        var m = PythonModuleBuilder("_ext")
        m.def_function[gemm](
            "gemm",
            docstring=(
                "gemm(result, a, b, mode): write NN (0), NT (1) or TN (2) into"
                " result. All three must be C-contiguous 2D arrays of one"
                " dtype, float32 or float64."
            ),
        )
        # Eager functions on float32 arrays.
        m.def_function[relu]("relu")
        m.def_function[sigmoid]("sigmoid")
        m.def_function[tanh]("tanh")
        m.def_function[gelu]("gelu")
        m.def_function[leaky_relu]("leaky_relu")
        m.def_function[silu]("silu")
        m.def_function[elu]("elu")
        m.def_function[softplus]("softplus")
        m.def_function[conv2d]("conv2d")
        m.def_function[max_pool2d]("max_pool2d")
        m.def_function[seed]("seed")
        m.def_function[get_rng_state]("get_rng_state")
        m.def_function[set_rng_state]("set_rng_state")
        # Devices, tensors and step capture.
        m.def_function[gpus]("gpu_count")
        m.def_function[_formula_context]("_formula_context")
        m.def_function[set_precision]("set_float32_matmul_precision")
        m.def_function[get_precision]("get_float32_matmul_precision")
        m.def_function[tensor]("tensor")
        m.def_function[factory]("factory")
        m.def_function[tensor_zeros]("tensor_zeros")
        m.def_function[capture_step]("capture")
        m.def_function[pinned]("pinned")
        m.def_function[stream]("stream")
        m.def_function[autotune]("autotune")
        m.def_function[clear_autotune]("clear_autotune")
        _ = m.add_type[PyPinned]("Pinned").def_method[PyPinned.address](
            "address"
        )
        _ = m.add_type[PyEvent]("Event").def_method[PyEvent.synchronize](
            "synchronize"
        )
        _ = (
            m.add_type[PyStream]("Stream")
            .def_method[PyStream.synchronize]("synchronize")
            .def_method[PyStream.record_event]("record_event")
            .def_method[PyStream.wait_event]("wait_event")
            .def_method[PyStream.copy_from_async]("copy_from_async")
        )
        m.def_function[run_on_runtime]("run_on_runtime")
        # Constructors of the training types.
        m.def_function[parameter]("parameter")
        m.def_function[linear_parameters]("linear_parameters")
        m.def_function[conv2d_parameters]("conv2d_parameters")
        m.def_function[sgd]("sgd")
        m.def_function[adam]("adam")
        m.def_function[rmsprop]("rmsprop")
        m.def_function[adagrad]("adagrad")
        m.def_function[_clip_norm]("clip_grad_norm_")
        m.def_function[_clip_value]("clip_grad_value_")

        _ = (
            m.add_type[PyParameter]("Parameter")
            .def_method[PyParameter.numpy]("numpy")
            .def_method[PyParameter.grad]("grad")
            .def_method[PyParameter.grad_tensor]("grad_tensor")
            .def_method[PyParameter.formula_address]("_formula_address")
            .def_method[PyParameter.has_grad]("has_grad")
            .def_method[PyParameter.shape]("shape")
            .def_method[PyParameter.trainable]("trainable")
            .def_method[PyParameter.set_trainable]("set_trainable")
            .def_method[PyParameter.assign]("assign")
            .def_method[PyParameter.device]("device")
        )
        _ = (
            m.add_type[PyTensor]("Tensor")
            .def_method[PyTensor.formula_address]("_formula_address")
            .def_method[PyTensor.numpy]("numpy")
            .def_method[PyTensor.item]("item")
            .def_method[PyTensor.shape]("shape")
            .def_method[PyTensor.strides]("strides")
            .def_method[PyTensor.storage_offset]("storage_offset")
            .def_method[PyTensor.is_contiguous]("is_contiguous")
            .def_method[PyTensor.reduce]("reduce")
            .def_method[PyTensor.primitive]("primitive")
            .def_method[PyTensor.binary]("binary")
            .def_method[PyTensor.transform]("transform")
            .def_method[PyTensor.dtype]("dtype")
            .def_method[PyTensor.device]("device")
            .def_method[PyTensor.to]("to")
            .def_method[PyTensor.copy_from]("copy_from")
        )
        _ = m.add_type[PyStepGraph]("StepGraph").def_method[PyStepGraph.replay](
            "replay"
        )
        _register_tape[F32](m, "Tape")
        _register_tape[BF16](m, "TapeBF16")
        comptime test_optim = get_defined_int["EMBER_OPTIM_TEST", 0]() == 1
        ref sgd = (
            m.add_type[PySGD]("SGD")
            .def_method[PySGD.snapshot]("snapshot")
            .def_method[PySGD.rates]("rates")
            .def_method[PySGD.schedule]("schedule")
            .def_method[PySGD.incomplete]("incomplete")
            .def_method[PySGD.recover]("recover")
            .def_method[PySGD.restore]("restore")
            .def_method[PySGD.set_lr]("set_lr")
            .def_method[PySGD.set_group_lr]("set_group_lr")
            .def_method[PySGD.scale_lr]("scale_lr")
            .def_method[PySGD.set_group]("set_group")
            .def_method[PySGD.step]("step")
            .def_method[PySGD.zero_grad]("zero_grad")
        )
        comptime if test_optim:
            _ = sgd.def_method[PySGD.fail_after]("_fail_after")
        ref adam = (
            m.add_type[PyAdam]("Adam")
            .def_method[PyAdam.snapshot]("snapshot")
            .def_method[PyAdam.rates]("rates")
            .def_method[PyAdam.schedule]("schedule")
            .def_method[PyAdam.incomplete]("incomplete")
            .def_method[PyAdam.recover]("recover")
            .def_method[PyAdam.restore]("restore")
            .def_method[PyAdam.set_lr]("set_lr")
            .def_method[PyAdam.set_group_lr]("set_group_lr")
            .def_method[PyAdam.scale_lr]("scale_lr")
            .def_method[PyAdam.set_group]("set_group")
            .def_method[PyAdam.step]("step")
            .def_method[PyAdam.zero_grad]("zero_grad")
        )
        comptime if test_optim:
            _ = adam.def_method[PyAdam.fail_after]("_fail_after")
        ref rms = (
            m.add_type[PyRMSprop]("RMSprop")
            .def_method[PyRMSprop.snapshot]("snapshot")
            .def_method[PyRMSprop.rates]("rates")
            .def_method[PyRMSprop.schedule]("schedule")
            .def_method[PyRMSprop.incomplete]("incomplete")
            .def_method[PyRMSprop.recover]("recover")
            .def_method[PyRMSprop.restore]("restore")
            .def_method[PyRMSprop.set_lr]("set_lr")
            .def_method[PyRMSprop.set_group_lr]("set_group_lr")
            .def_method[PyRMSprop.scale_lr]("scale_lr")
            .def_method[PyRMSprop.set_group]("set_group")
            .def_method[PyRMSprop.step]("step")
            .def_method[PyRMSprop.zero_grad]("zero_grad")
        )
        comptime if test_optim:
            _ = rms.def_method[PyRMSprop.fail_after]("_fail_after")
        ref adagrad = (
            m.add_type[PyAdagrad]("Adagrad")
            .def_method[PyAdagrad.snapshot]("snapshot")
            .def_method[PyAdagrad.rates]("rates")
            .def_method[PyAdagrad.schedule]("schedule")
            .def_method[PyAdagrad.incomplete]("incomplete")
            .def_method[PyAdagrad.recover]("recover")
            .def_method[PyAdagrad.restore]("restore")
            .def_method[PyAdagrad.set_lr]("set_lr")
            .def_method[PyAdagrad.set_group_lr]("set_group_lr")
            .def_method[PyAdagrad.scale_lr]("scale_lr")
            .def_method[PyAdagrad.set_group]("set_group")
            .def_method[PyAdagrad.step]("step")
            .def_method[PyAdagrad.zero_grad]("zero_grad")
        )
        comptime if test_optim:
            _ = adagrad.def_method[PyAdagrad.fail_after]("_fail_after")
        return m.finalize()
    except e:
        abort(String("ember: cannot create the _ext module: ", e))


# --------------------------------------------------------------------------- #
# Matrix products
# --------------------------------------------------------------------------- #


def _gemm[
    dtype: DType
](result: PythonObject, a: PythonObject, b: PythonObject, mode: Int) raises:
    # Views without copies; the Python side made the arrays C-contiguous.
    var c = numpy_view[dtype](result)
    if mode == 2:
        matmul_tn_into(c, numpy_view[dtype](a), numpy_view[dtype](b))
    elif mode == 1:
        matmul_nt_into(c, numpy_view[dtype](a), numpy_view[dtype](b))
    else:
        matmul_into(c, numpy_view[dtype](a), numpy_view[dtype](b))


def gemm(
    result: PythonObject,
    a: PythonObject,
    b: PythonObject,
    mode: PythonObject,
) raises -> PythonObject:
    """Write `a @ b`, `a @ b.T` or `a.T @ b` into `result`.

    Args:
        result: The output array, C-contiguous, shape [m, n].
        a: The left operand, C-contiguous, shape [m, k] or [k, m].
        b: The right operand, C-contiguous, shape [k, n] or [n, k].
        mode: 0 for NN, 1 for NT, 2 for TN.

    Returns:
        None.

    Raises:
        An error if the dtype is not float32 or float64, or the shapes do not
        fit.
    """
    var dtype = String(result.dtype)
    var op = Int(py=mode)
    if op < 0 or op > 2:
        raise Error("ember: invalid GEMM mode")
    if dtype == "float32":
        _gemm[DType.float32](result, a, b, op)
    elif dtype == "float64":
        _gemm[DType.float64](result, a, b, op)
    else:
        raise Error("ember: unsupported dtype " + dtype)
    return PythonObject(None)


def _register_tape[
    dtype: DType
](mut m: PythonModuleBuilder, name: StaticString) raises:
    """Add the Python type of a `Tape[dtype]`."""
    _ = (
        m.add_type[PyTape[dtype]](name)
        .def_init_defaultable[PyTape[dtype]]()
        .def_method[PyTape[dtype].address]("address")
        .def_method[PyTape[dtype].input]("input")
        .def_method[PyTape[dtype].input_tensor]("input_tensor")
        .def_method[PyTape[dtype].copy_value]("copy_value")
        .def_method[PyTape[dtype].device]("device")
        .def_method[PyTape[dtype].leaf]("leaf")
        .def_method[PyTape[dtype].param]("param")
        .def_method[PyTape[dtype].primitive]("primitive")
        .def_method[PyTape[dtype].op1]("op1")
        .def_method[PyTape[dtype].op2]("op2")
        .def_method[PyTape[dtype].linear]("linear")
        .def_method[PyTape[dtype].conv2d]("conv2d")
        .def_method[PyTape[dtype].max_pool2d]("max_pool2d")
        .def_method[PyTape[dtype].reduce]("reduce")
        .def_method[PyTape[dtype].transform]("transform")
        .def_method[PyTape[dtype].needs_grad]("needs_grad")
        .def_method[PyTape[dtype].grad_mode]("grad_mode")
        .def_method[PyTape[dtype].cross_entropy]("cross_entropy")
        .def_method[PyTape[dtype].cross_entropy_tensor]("cross_entropy_tensor")
        .def_method[PyTape[dtype].elementwise_loss]("elementwise_loss")
        .def_method[PyTape[dtype].gelu]("gelu")
        .def_method[PyTape[dtype].leaky_relu]("leaky_relu")
        .def_method[PyTape[dtype].silu]("silu")
        .def_method[PyTape[dtype].elu]("elu")
        .def_method[PyTape[dtype].softplus]("softplus")
        .def_method[PyTape[dtype].nll_loss]("nll_loss")
        .def_method[PyTape[dtype].nll_loss_tensor]("nll_loss_tensor")
        .def_method[PyTape[dtype].backward]("backward")
        .def_method[PyTape[dtype].chain]("chain")
        .def_method[PyTape[dtype].large_values]("large_values")
        .def_method[PyTape[dtype].runtime_thread_min]("runtime_thread_min")
        .def_method[PyTape[dtype].reset]("reset")
        .def_method[PyTape[dtype].value]("value")
        .def_method[PyTape[dtype].grad]("grad")
        .def_method[PyTape[dtype].has_grad]("has_grad")
        .def_method[PyTape[dtype].shape]("shape")
        .def_method[PyTape[dtype].item]("item")
        .def_method[PyTape[dtype].retain]("retain")
        .def_method[PyTape[dtype].summary]("summary")
        .def_method[PyTape[dtype].memory]("memory")
        .def_method[PyTape[dtype].size]("size")
    )


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _host_to_numpy[dtype: DType](t: Tensor[dtype]) raises -> PythonObject:
    """A new array with a copy of `t`, which is in host memory."""
    var np = Python.import_module("numpy")
    var shape = Python.list()
    for d in t.layout.shape:
        shape.append(d)
    var out = np.empty(shape, dtype=String(dtype))
    if t.size == 0:
        return out
    var dst = numpy_view[dtype](out)
    if t.is_contiguous():
        unsafe_memcpy(dest=dst.unsafe_ptr(), src=t.unsafe_ptr(), count=t.size)
    else:
        var c = t.reshape(t.layout.shape.copy())
        unsafe_memcpy(dest=dst.unsafe_ptr(), src=c.unsafe_ptr(), count=c.size)
    return out


def _to_numpy[dtype: DType, //](t: Tensor[dtype]) raises -> PythonObject:
    """A new array with a copy of `t`, from any device. A copy from a GPU
    raises an error while a step is captured."""
    if t.device().is_gpu():
        return _host_to_numpy(t.cpu())
    return _host_to_numpy(t)


def _narrow[dtype: DType](var t: Tensor[F32]) raises -> Tensor[dtype]:
    """`t` as a tensor of `dtype`: itself for float32, else a cast copy."""
    comptime if dtype == F32:
        return rebind[Tensor[dtype]](t).view()
    else:
        if not t.is_contiguous():
            t = t.reshape(t.layout.shape.copy())
        return t.cast[dtype]()


def _wide[dtype: DType](t: Tensor[dtype]) raises -> Tensor[F32]:
    """`t` as float32: a view for float32, else a cast copy."""
    comptime if dtype == F32:
        return rebind[Tensor[F32]](t).view()
    else:
        if t.is_contiguous():
            return t.cast[F32]()
        return t.reshape(t.layout.shape.copy()).cast[F32]()


def _device(spec: PythonObject) raises -> Device:
    """A device from "cpu", "gpu" or "gpu:N"."""
    var s = String(spec)
    if s == "cpu":
        return Device.cpu()
    if s == "gpu":
        return Device.gpu()
    if s.startswith("gpu:"):
        return Device.gpu(atol(s[byte=4:]))
    raise Error("ember: unknown device '", s, "'; use 'cpu', 'gpu' or 'gpu:N'")


def _array(x: PythonObject) raises -> Tensor[F32]:
    """A view of a float32 C-contiguous array; the Python side converts."""
    return numpy_view[F32](x)


def _ints(shape: PythonObject) raises -> List[Int]:
    var out = List[Int]()
    for d in shape:
        out.append(Int(py=d))
    return out^


def _shape(shape: List[Int]) raises -> PythonObject:
    var out = Python.list()
    for d in shape:
        out.append(d)
    return out  # a list; the Python side makes it a tuple


def _param_list(params: PythonObject) raises -> List[ParamRef[F32]]:
    var out = List[ParamRef[F32]]()
    for p in params:
        out.append(p.downcast_value_ptr[PyParameter]()[].param.copy())
    return out^


# --------------------------------------------------------------------------- #
# Eager functions
# --------------------------------------------------------------------------- #


def relu(x: PythonObject) raises -> PythonObject:
    """`max(0, x)` of a float32 C-contiguous array, as a new array."""
    return _to_numpy(relu_eager(_array(x)))


def sigmoid(x: PythonObject) raises -> PythonObject:
    """The sigmoid of a float32 C-contiguous array, as a new array."""
    return _to_numpy(sigmoid_eager(_array(x)))


def tanh(x: PythonObject) raises -> PythonObject:
    """The tanh of a float32 C-contiguous array, as a new array."""
    return _to_numpy(tanh_eager(_array(x)))


def gelu(x: PythonObject, approximate: PythonObject) raises -> PythonObject:
    """The GELU of a float32 C-contiguous array, as a new array."""
    return _to_numpy(ops.gelu(_array(x), approximate=String(approximate)))


def leaky_relu(x: PythonObject, slope: PythonObject) raises -> PythonObject:
    """The leaky ReLU of a float32 C-contiguous array, as a new array."""
    return _to_numpy(
        ops.leaky_relu(_array(x), negative_slope=Float64(py=slope))
    )


def silu(x: PythonObject) raises -> PythonObject:
    """The SiLU of a float32 C-contiguous array, as a new array."""
    return _to_numpy(ops.silu(_array(x)))


def elu(x: PythonObject, alpha: PythonObject) raises -> PythonObject:
    """The ELU of a float32 C-contiguous array, as a new array."""
    return _to_numpy(ops.elu(_array(x), alpha=Float64(py=alpha)))


def softplus(
    x: PythonObject, beta: PythonObject, threshold: PythonObject
) raises -> PythonObject:
    """The softplus of a float32 C-contiguous array, as a new array."""
    return _to_numpy(
        ops.softplus(
            _array(x), beta=Float64(py=beta), threshold=Float64(py=threshold)
        )
    )


def conv2d(
    x: PythonObject,
    weight: PythonObject,
    bias: PythonObject,
    stride: PythonObject,
    padding: PythonObject,
) raises -> PythonObject:
    """A 2D convolution of float32 NCHW images; `bias` may be None."""
    var w = _array(weight)
    var s = Int(py=stride)
    var p = Int(py=padding)
    if bias is None:
        return _to_numpy(conv2d_eager(_array(x), w, stride=s, padding=p))
    return _to_numpy(
        conv2d_eager(_array(x), w, _array(bias), stride=s, padding=p)
    )


def max_pool2d(
    x: PythonObject, kernel: PythonObject, stride: PythonObject
) raises -> PythonObject:
    """Max pooling of float32 NCHW images over square windows."""
    return _to_numpy(
        max_pool2d_eager(_array(x), Int(py=kernel), Int(py=stride))
    )


def get_rng_state() raises -> PythonObject:
    return _shape(get_state())


def set_rng_state(words: PythonObject) raises -> PythonObject:
    set_state(_ints(words))
    return PythonObject(None)


def seed(value: PythonObject) raises -> PythonObject:
    """Seed the random numbers that initialize new layers."""
    seed_layers(Int(py=value))
    return PythonObject(None)


# --------------------------------------------------------------------------- #
# Parameters
# --------------------------------------------------------------------------- #


def _formula_context() raises -> PythonObject:
    # Identity token only. Generated modules check that they use the same
    # stream, capture context and graph ownership registry as this extension.
    return PythonObject(Int(_CONTEXTS.get_or_create_ptr()))


def _check_formula_tensor(t: Tensor[F32]) raises:
    # Borrow the descriptor, not just its data. The caller retains the native
    # Python owner for the entire call. GPU access still goes through
    # Tensor._gpu_ptr(), which retains storage for subsequent graph replays.
    if not t.is_contiguous():
        raise Error("ember.compile requires contiguous tensors")
    if is_recording():
        if not t.device().is_gpu() or (
            t.device().index != _CONTEXTS.get_or_create_ptr()[].recording_gpu
        ):
            raise Error("ember.compile must use the GPU being captured")


struct PyParameter(Movable, Writable):
    """A trainable tensor and its gradient, shared with the layer and the
    optimizer."""

    var param: ParamRef[F32]

    def __init__(out self, var param: ParamRef[F32]):
        self.param = param^

    def write_to(self, mut writer: Some[Writer]):
        writer.write("Parameter(", self.param.tensor().layout, ")")

    def write_repr_to(self, mut writer: Some[Writer]):
        writer.write("Parameter(", self.param.tensor().layout, ")")

    @staticmethod
    def numpy(py_self: PythonObject) raises -> PythonObject:
        return _to_numpy(py_self.downcast_value_ptr[Self]()[].param.tensor())

    @staticmethod
    def grad(py_self: PythonObject) raises -> PythonObject:
        ref p = py_self.downcast_value_ptr[Self]()[].param
        if not p.has_grad():
            return PythonObject(None)
        return _to_numpy(p.grad_tensor())

    @staticmethod
    def grad_tensor(py_self: PythonObject) raises -> PythonObject:
        ref p = py_self.downcast_value_ptr[Self]()[].param
        if not p.has_grad():
            return PythonObject(None)
        return PythonObject(alloc=PyTensor(p.grad_tensor()))

    @staticmethod
    def formula_address(py_self: PythonObject) raises -> PythonObject:
        ref t = py_self.downcast_value_ptr[Self]()[].param._value
        _check_formula_tensor(t)
        return PythonObject(Int(Pointer(to=t)))

    @staticmethod
    def has_grad(py_self: PythonObject) raises -> PythonObject:
        return PythonObject(
            py_self.downcast_value_ptr[Self]()[].param.has_grad()
        )

    @staticmethod
    def shape(py_self: PythonObject) raises -> PythonObject:
        return _shape(
            py_self.downcast_value_ptr[Self]()[].param.tensor().layout.shape
        )

    @staticmethod
    def trainable(py_self: PythonObject) raises -> PythonObject:
        return PythonObject(
            py_self.downcast_value_ptr[Self]()[].param.requires_grad()
        )

    @staticmethod
    def set_trainable(
        py_self: PythonObject, enabled: PythonObject
    ) raises -> PythonObject:
        py_self.downcast_value_ptr[Self]()[].param.requires_grad_(
            Bool(py=enabled)
        )
        return PythonObject(None)

    @staticmethod
    def assign(
        py_self: PythonObject, array: PythonObject
    ) raises -> PythonObject:
        var t = py_self.downcast_value_ptr[Self]()[].param.tensor()
        var src = _array(array)
        if src.layout.shape != t.layout.shape:
            raise Error(
                "Parameter.assign: shape ",
                src.layout,
                " does not match ",
                t.layout,
            )
        t.copy_from(src)  # on the CPU a memcpy, else a copy to the GPU
        return PythonObject(None)

    @staticmethod
    def device(py_self: PythonObject) raises -> PythonObject:
        return PythonObject(
            String(py_self.downcast_value_ptr[Self]()[].param.device())
        )


def _py_param(var param: ParamRef[F32]) raises -> PythonObject:
    return PythonObject(alloc=PyParameter(param^))


def parameter(array: PythonObject, device: PythonObject) raises -> PythonObject:
    """A new parameter on a device with a copy of a float32 array."""
    var p = Parameter[F32](from_numpy[F32](array).to(_device(device)))
    return _py_param(ParamRef(p))


def linear_parameters(
    in_features: PythonObject,
    out_features: PythonObject,
    bias: PythonObject,
    device: PythonObject,
) raises -> PythonObject:
    """The weight and bias of a new `Linear` layer on a device, initialized
    as in Ember: Xavier-uniform weights, a zero bias [1, out]. The bias is
    None if not requested."""
    var layer = Linear[F32](
        Int(py=in_features),
        Int(py=out_features),
        Bool(py=bias),
        device=_device(device),
    )
    var out = Python.list()
    out.append(_py_param(ParamRef(layer.weight)))
    if layer.has_bias:
        out.append(_py_param(ParamRef(layer.bias)))
    else:
        out.append(PythonObject(None))
    return out


def conv2d_parameters(
    in_channels: PythonObject,
    out_channels: PythonObject,
    kernel: PythonObject,
    bias: PythonObject,
    device: PythonObject,
) raises -> PythonObject:
    """The weight and bias of a new `Conv2d` layer on a device, initialized
    as in Ember: He-uniform weights, a zero bias. The bias is None if not
    requested."""
    var layer = Conv2d[F32](
        Int(py=in_channels),
        Int(py=out_channels),
        Int(py=kernel),
        bias=Bool(py=bias),
        device=_device(device),
    )
    var out = Python.list()
    out.append(_py_param(ParamRef(layer.weight)))
    if layer.has_bias:
        out.append(_py_param(ParamRef(layer.bias)))
    else:
        out.append(PythonObject(None))
    return out


# --------------------------------------------------------------------------- #
# Tensors on a device, and step capture
# --------------------------------------------------------------------------- #


comptime I32 = DType.int32


def _transform[
    dtype: DType
](t: Tensor[dtype], op: String, dims: List[Int]) raises -> Tensor[dtype]:
    if op == "expand":
        return t.expand(dims)
    if op == "broadcast_to":
        return t.broadcast_to(dims)
    if op == "alias":
        return t.view()
    if op == "view":
        return t.view(dims)
    if op == "reshape":
        return t.reshape(dims)
    if op == "permute":
        return t.permute(dims)
    if op == "squeeze" and len(dims) == 0:
        return t.squeeze()
    if op == "squeeze" and len(dims) == 1:
        return t.squeeze(dims[0])
    if op == "unsqueeze" and len(dims) == 1:
        return t.unsqueeze(dims[0])
    if op == "transpose" and len(dims) == 2:
        return t.transpose(dims[0], dims[1])
    if op == "slice" and len(dims) == 4:
        return t.slice(dims[0], dims[1], dims[2], dims[3])
    if op == "contiguous":
        return t.contiguous()
    if op == "clone":
        return t.clone()
    raise Error("Invalid tensor transform: ", op)


struct PyTensor(Movable, Writable):
    """A resident tensor with a single active storage field."""

    var f: Tensor[F32]
    var i: Tensor[I32]
    var wide: Optional[Tensor[DType.int64]]
    var mask: Optional[Tensor[DType.bool]]
    var is_int: Bool

    @staticmethod
    def formula_address(py_self: PythonObject) raises -> PythonObject:
        ref s = py_self.downcast_value_ptr[Self]()[]
        if s.is_int:
            raise Error("ember.compile requires float32 tensors")
        _check_formula_tensor(s.f)
        return PythonObject(Int(Pointer(to=s.f)))

    def __init__(out self, var x: Tensor[DType.float32]) raises:
        self.f = x^
        self.i = Tensor[DType.int32]([0])
        self.wide = None
        self.mask = None
        self.is_int = False

    def __init__(out self, var x: Tensor[DType.int32]) raises:
        self.f = Tensor[DType.float32]([0])
        self.i = x^
        self.wide = None
        self.mask = None
        self.is_int = True

    def __init__(out self, var x: Tensor[DType.int64]) raises:
        self.f = Tensor[DType.float32]([0])
        self.i = Tensor[DType.int32]([0])
        self.wide = x^
        self.mask = None
        self.is_int = True

    def __init__(out self, var x: Tensor[DType.bool]) raises:
        self.f = Tensor[DType.float32]([0])
        self.i = Tensor[DType.int32]([0])
        self.wide = None
        self.mask = x^
        self.is_int = True

    def write_to(self, mut writer: Some[Writer]):
        if self.wide:
            writer.write(
                "Tensor(",
                self.wide.value().layout,
                ", int64, ",
                self.wide.value().device(),
                ")",
            )
            return
        if self.mask:
            writer.write(
                "Tensor(",
                self.mask.value().layout,
                ", bool, ",
                self.mask.value().device(),
                ")",
            )
            return
        if self.is_int:
            writer.write("Tensor(", self.i.layout, ", int32, ", self.i.device())
        else:
            writer.write(
                "Tensor(", self.f.layout, ", float32, ", self.f.device()
            )
        writer.write(")")

    def write_repr_to(self, mut writer: Some[Writer]):
        self.write_to(writer)

    @staticmethod
    def primitive(
        py_self: PythonObject, op: PythonObject, args: PythonObject
    ) raises -> PythonObject:
        var name = String(op)
        ref s = py_self.downcast_value_ptr[Self]()[]
        if name == "one_hot":
            return PythonObject(
                alloc=Self(ops.one_hot(_indices(py_self), Int(py=args[0])))
            )
        if s.mask:
            if name == "float32":
                return PythonObject(alloc=Self(s.mask[].cast[DType.float32]()))
            if name == "int32":
                return PythonObject(alloc=Self(s.mask[].cast[DType.int32]()))
            if name == "int64":
                return PythonObject(alloc=Self(s.mask[].cast[DType.int64]()))
            if name == "select":
                return PythonObject(
                    alloc=Self(
                        ops.select(s.mask[], Int(py=args[0]), Int(py=args[1]))
                    )
                )
            if name == "narrow":
                return PythonObject(
                    alloc=Self(
                        ops.narrow(
                            s.mask[],
                            Int(py=args[0]),
                            Int(py=args[1]),
                            Int(py=args[2]),
                        )
                    )
                )
            raise Error("operation requires float32")
        if s.wide:
            if name == "float32":
                return PythonObject(alloc=Self(s.wide[].cast[DType.float32]()))
            if name == "int32":
                return PythonObject(alloc=Self(s.wide[].cast[DType.int32]()))
            if name == "bool":
                return PythonObject(alloc=Self(s.wide[].cast[DType.bool]()))
            if name == "select":
                return PythonObject(
                    alloc=Self(
                        ops.select(s.wide[], Int(py=args[0]), Int(py=args[1]))
                    )
                )
            if name == "narrow":
                return PythonObject(
                    alloc=Self(
                        ops.narrow(
                            s.wide[],
                            Int(py=args[0]),
                            Int(py=args[1]),
                            Int(py=args[2]),
                        )
                    )
                )
            raise Error("operation requires float32")
        if s.is_int:
            if name == "float32":
                return PythonObject(alloc=Self(s.i.cast[DType.float32]()))
            if name == "int64":
                return PythonObject(alloc=Self(s.i.cast[DType.int64]()))
            if name == "bool":
                return PythonObject(alloc=Self(s.i.cast[DType.bool]()))
            if name == "select":
                return PythonObject(
                    alloc=Self(
                        ops.select(s.i, Int(py=args[0]), Int(py=args[1]))
                    )
                )
            if name == "narrow":
                return PythonObject(
                    alloc=Self(
                        ops.narrow(
                            s.i,
                            Int(py=args[0]),
                            Int(py=args[1]),
                            Int(py=args[2]),
                        )
                    )
                )
            raise Error("operation requires float32")
        if not s.is_int:
            if name == "int32":
                return PythonObject(alloc=Self(s.f.cast[DType.int32]()))
            if name == "int64":
                return PythonObject(alloc=Self(s.f.cast[DType.int64]()))
            if name == "bool":
                return PythonObject(alloc=Self(s.f.cast[DType.bool]()))
            if name == "select":
                return PythonObject(
                    alloc=Self(
                        ops.select(s.f, Int(py=args[0]), Int(py=args[1]))
                    )
                )
            if name == "narrow":
                return PythonObject(
                    alloc=Self(
                        ops.narrow(
                            s.f,
                            Int(py=args[0]),
                            Int(py=args[1]),
                            Int(py=args[2]),
                        )
                    )
                )
        ref x = s.f
        if name == "neg":
            return PythonObject(alloc=PyTensor(ops.neg(x)))
        if name == "exp":
            return PythonObject(alloc=PyTensor(ops.exp(x)))
        if name == "log":
            return PythonObject(alloc=PyTensor(ops.log(x)))
        if name == "abs":
            return PythonObject(alloc=PyTensor(ops.abs(x)))
        if name == "sqrt":
            return PythonObject(alloc=PyTensor(ops.sqrt(x)))
        if name == "scalar":
            return PythonObject(alloc=PyTensor(_scalar(x, Float64(py=args[0]))))
        if name == "clamp":
            return PythonObject(
                alloc=PyTensor(
                    ops.clamp(x, Float64(py=args[0]), Float64(py=args[1]))
                )
            )
        if name == "tril":
            return PythonObject(alloc=PyTensor(ops.tril(x, Int(py=args[0]))))
        if name == "triu":
            return PythonObject(alloc=PyTensor(ops.triu(x, Int(py=args[0]))))
        if name == "gather":
            return PythonObject(
                alloc=PyTensor(
                    ops.gather(x, Int(py=args[0]), _indices(args[1]))
                )
            )
        if name == "index_select":
            return PythonObject(
                alloc=PyTensor(
                    ops.index_select(x, Int(py=args[0]), _indices(args[1]))
                )
            )
        if name == "matmul":
            return PythonObject(
                alloc=PyTensor(
                    _product(x, args[0].downcast_value_ptr[PyTensor]()[].f)
                )
            )
        if name == "lt":
            return PythonObject(
                alloc=PyTensor(
                    ops.lt(x, args[0].downcast_value_ptr[PyTensor]()[].f)
                )
            )
        if name == "le":
            return PythonObject(
                alloc=PyTensor(
                    ops.le(x, args[0].downcast_value_ptr[PyTensor]()[].f)
                )
            )
        if name == "gt":
            return PythonObject(
                alloc=PyTensor(
                    ops.gt(x, args[0].downcast_value_ptr[PyTensor]()[].f)
                )
            )
        if name == "ge":
            return PythonObject(
                alloc=PyTensor(
                    ops.ge(x, args[0].downcast_value_ptr[PyTensor]()[].f)
                )
            )
        if name == "equal":
            return PythonObject(
                alloc=PyTensor(
                    ops.equal(x, args[0].downcast_value_ptr[PyTensor]()[].f)
                )
            )
        if name == "not_equal":
            return PythonObject(
                alloc=PyTensor(
                    ops.not_equal(x, args[0].downcast_value_ptr[PyTensor]()[].f)
                )
            )
        if name == "where":
            return PythonObject(
                alloc=PyTensor(
                    ops.where(
                        args[0].downcast_value_ptr[PyTensor]()[].mask[].view(),
                        x,
                        args[1].downcast_value_ptr[PyTensor]()[].f,
                    )
                )
            )
        if name == "masked_fill":
            return PythonObject(
                alloc=PyTensor(
                    ops.masked_fill(
                        x,
                        args[0].downcast_value_ptr[PyTensor]()[].mask[].view(),
                        Float64(py=args[1]),
                    )
                )
            )
        if name == "topk":
            var pair = ops.topk(
                x, Int(py=args[0]), Int(py=args[1]), Bool(py=args[2])
            )
            var out = Python.list()
            out.append(PythonObject(alloc=PyTensor(pair[0].view())))
            out.append(PythonObject(alloc=PyTensor(pair[1].view())))
            return out
        if name == "sort":
            var pair = ops.sort(x, Int(py=args[0]), Bool(py=args[1]))
            var out = Python.list()
            out.append(PythonObject(alloc=PyTensor(pair[0].view())))
            out.append(PythonObject(alloc=PyTensor(pair[1].view())))
            return out
        if name == "cat":
            var xs = List[Tensor[F32]]()
            for i in range(Int(py=args[1])):
                xs.append(args[0][i].downcast_value_ptr[PyTensor]()[].f.view())
            return PythonObject(alloc=PyTensor(ops.cat(xs, Int(py=args[2]))))
        raise Error("unknown primitive ", name)

    @staticmethod
    def binary(
        py_self: PythonObject, op: PythonObject, rhs: PythonObject
    ) raises -> PythonObject:
        ref a = py_self.downcast_value_ptr[Self]()[]
        ref b = rhs.downcast_value_ptr[Self]()[]
        if a.is_int or b.is_int:
            raise Error("arithmetic requires float32 tensors")
        var name = String(op)
        if name == "add":
            return PythonObject(alloc=Self(a.f + b.f))
        if name == "sub":
            return PythonObject(alloc=Self(a.f - b.f))
        if name == "mul":
            return PythonObject(alloc=Self(a.f * b.f))
        if name == "div":
            return PythonObject(alloc=Self(a.f / b.f))
        if name == "pow":
            return PythonObject(alloc=Self(a.f**b.f))
        raise Error("unknown arithmetic operation")

    @staticmethod
    def reduce(
        py_self: PythonObject, op: PythonObject, settings: PythonObject
    ) raises -> PythonObject:
        var name = String(op)
        var dims = _ints(settings[0])
        var keep = Bool(py=settings[1])
        var correction = Int(py=settings[2])
        ref s = py_self.downcast_value_ptr[Self]()[]
        if s.is_int:
            raise Error("reduction requires a float32 tensor")
        if name == "argmax":
            return PythonObject(alloc=Self(ops.argmax(s.f, dims, keep)))
        if name == "sum_to_shape":
            return PythonObject(alloc=Self(ops.sum_to_shape(s.f, dims)))
        if name == "sum":
            return PythonObject(alloc=Self(ops.sum(s.f, dims, keep)))
        if name == "mean":
            return PythonObject(alloc=Self(ops.mean(s.f, dims, keep)))
        if name == "max":
            return PythonObject(alloc=Self(ops.max(s.f, dims, keep)))
        if name == "min":
            return PythonObject(alloc=Self(ops.min(s.f, dims, keep)))
        if name == "var":
            return PythonObject(
                alloc=Self(ops.variance(s.f, dims, keep, correction))
            )
        if name == "std":
            return PythonObject(
                alloc=Self(ops.stddev(s.f, dims, keep, correction))
            )
        raise Error("unknown reduction")

    @staticmethod
    def transform(
        py_self: PythonObject, op: PythonObject, dims: PythonObject
    ) raises -> PythonObject:
        """Transform the tensor while retaining its dtype and device."""
        ref s = py_self.downcast_value_ptr[Self]()[]
        var axes = _ints(dims)
        if s.wide:
            return PythonObject(
                alloc=Self(_transform(s.wide[], String(op), axes))
            )
        if s.mask:
            return PythonObject(
                alloc=Self(_transform(s.mask[], String(op), axes))
            )
        if s.is_int:
            return PythonObject(alloc=Self(_transform(s.i, String(op), axes)))
        return PythonObject(alloc=Self(_transform(s.f, String(op), axes)))

    @staticmethod
    def strides(py_self: PythonObject) raises -> PythonObject:
        """The strides in elements."""
        ref s = py_self.downcast_value_ptr[Self]()[]
        if s.wide:
            return _shape(s.wide[].layout.strides)
        if s.mask:
            return _shape(s.mask[].layout.strides)
        if s.is_int:
            return _shape(s.i.layout.strides)
        return _shape(s.f.layout.strides)

    @staticmethod
    def storage_offset(py_self: PythonObject) raises -> PythonObject:
        """The offset in elements."""
        ref s = py_self.downcast_value_ptr[Self]()[]
        if s.wide:
            return PythonObject(s.wide[].storage_offset())
        if s.mask:
            return PythonObject(s.mask[].storage_offset())
        if s.is_int:
            return PythonObject(s.i.storage_offset())
        return PythonObject(s.f.storage_offset())

    @staticmethod
    def is_contiguous(py_self: PythonObject) raises -> PythonObject:
        """Whether the tensor is row-major without gaps."""
        ref s = py_self.downcast_value_ptr[Self]()[]
        if s.wide:
            return PythonObject(s.wide[].is_contiguous())
        if s.mask:
            return PythonObject(s.mask[].is_contiguous())
        if s.is_int:
            return PythonObject(s.i.is_contiguous())
        return PythonObject(s.f.is_contiguous())

    @staticmethod
    def numpy(py_self: PythonObject) raises -> PythonObject:
        """A copy in a new array; it waits for the GPU."""
        ref s = py_self.downcast_value_ptr[Self]()[]
        if s.wide:
            return _to_numpy(s.wide[])
        if s.mask:
            return _to_numpy(s.mask[])
        if s.is_int:
            return _to_numpy(s.i)
        return _to_numpy(s.f)

    @staticmethod
    def item(py_self: PythonObject) raises -> PythonObject:
        """The one element as a Python number; it waits for the GPU."""
        ref s = py_self.downcast_value_ptr[Self]()[]
        if s.wide:
            if s.wide[].size != 1:
                raise Error("item requires one element")
            return PythonObject(Int(s.wide[].cpu().load(0)))
        if s.mask:
            if s.mask[].size != 1:
                raise Error("item requires one element")
            return PythonObject(Bool(s.mask[].cpu().load(0)))
        if s.is_int:
            if s.i.size != 1:
                raise Error(
                    "Tensor.item: the tensor has ", s.i.size, " elements"
                )
            return PythonObject(Int(s.i.cpu().load(0)))
        if s.f.size != 1:
            raise Error("Tensor.item: the tensor has ", s.f.size, " elements")
        return PythonObject(Float64(s.f.cpu().load(0)))

    @staticmethod
    def shape(py_self: PythonObject) raises -> PythonObject:
        ref s = py_self.downcast_value_ptr[Self]()[]
        if s.wide:
            return _shape(s.wide[].layout.shape)
        if s.mask:
            return _shape(s.mask[].layout.shape)
        if s.is_int:
            return _shape(s.i.layout.shape)
        return _shape(s.f.layout.shape)

    @staticmethod
    def dtype(py_self: PythonObject) raises -> PythonObject:
        ref s = py_self.downcast_value_ptr[Self]()[]
        if s.wide:
            return PythonObject("int64")
        if s.mask:
            return PythonObject("bool")
        return PythonObject("int32" if s.is_int else "float32")

    @staticmethod
    def device(py_self: PythonObject) raises -> PythonObject:
        ref s = py_self.downcast_value_ptr[Self]()[]
        if s.wide:
            return PythonObject(String(s.wide[].device()))
        if s.mask:
            return PythonObject(String(s.mask[].device()))
        if s.is_int:
            return PythonObject(String(s.i.device()))
        return PythonObject(String(s.f.device()))

    @staticmethod
    def to(py_self: PythonObject, device: PythonObject) raises -> PythonObject:
        """This tensor on `device`: a view if it is there, else a copy."""
        ref s = py_self.downcast_value_ptr[Self]()[]
        var d = _device(device)
        if s.wide:
            return PythonObject(alloc=PyTensor(s.wide[].to(d)))
        if s.mask:
            return PythonObject(alloc=PyTensor(s.mask[].to(d)))
        if s.is_int:
            return PythonObject(alloc=PyTensor(s.i.to(d)))
        return PythonObject(alloc=PyTensor(s.f.to(d)))

    @staticmethod
    def copy_from(
        py_self: PythonObject, src: PythonObject, is_tensor: PythonObject
    ) raises -> PythonObject:
        """Overwrite the elements with those of `src`: a `Tensor` if
        `is_tensor`, else a C-contiguous array of this tensor's dtype."""
        ref s = py_self.downcast_value_ptr[Self]()[]
        if Bool(py=is_tensor):
            ref o = src.downcast_value_ptr[Self]()[]
            if String(Self.dtype(src)) != String(Self.dtype(py_self)):
                raise Error("Tensor.copy_from: the dtypes differ")
            if s.wide:
                s.wide[].copy_from(o.wide[])
                return PythonObject(None)
            if s.mask:
                s.mask[].copy_from(o.mask[])
                return PythonObject(None)
            if s.is_int:
                s.i.copy_from(o.i)
            else:
                s.f.copy_from(o.f)
        elif s.wide:
            s.wide[].copy_from(numpy_view[DType.int64](src))
        elif s.mask:
            s.mask[].copy_from(numpy_view[DType.bool](src))
        elif s.is_int:
            s.i.copy_from(numpy_view[I32](src))
        else:
            s.f.copy_from(numpy_view[F32](src))
        return PythonObject(None)


struct PyPinned(Movable, Writable):
    var buffer: _Pinned

    def __init__(out self, var buffer: _Pinned):
        self.buffer = buffer^

    def write_to(self, mut writer: Some[Writer]):
        writer.write("Pinned(", self.buffer.device, ")")

    def write_repr_to(self, mut writer: Some[Writer]):
        self.write_to(writer)

    @staticmethod
    def address(py_self: PythonObject) raises -> PythonObject:
        ref s = py_self.downcast_value_ptr[Self]()[]
        return PythonObject(Int(s.buffer.memory[].ptr))


def pinned(
    shape: PythonObject, dtype: PythonObject, device: PythonObject
) raises -> PythonObject:
    var dims = _ints(shape)
    var d = _device(device)
    var name = String(dtype)
    if name == "float32":
        return PythonObject(alloc=PyPinned(_Pinned.allocate[F32](dims, d)))
    if name == "int32":
        return PythonObject(alloc=PyPinned(_Pinned.allocate[I32](dims, d)))
    if name == "int64":
        return PythonObject(
            alloc=PyPinned(_Pinned.allocate[DType.int64](dims, d))
        )
    if name == "bool":
        return PythonObject(
            alloc=PyPinned(_Pinned.allocate[DType.bool](dims, d))
        )
    raise Error("unsupported pinned dtype")


struct PyEvent(Movable, Writable):
    var event: Event

    def __init__(out self, var event: Event):
        self.event = event^

    def write_to(self, mut writer: Some[Writer]):
        writer.write("Event(", self.event._device, ")")

    def write_repr_to(self, mut writer: Some[Writer]):
        self.write_to(writer)

    @staticmethod
    def synchronize(py_self: PythonObject) raises -> PythonObject:
        py_self.downcast_value_ptr[Self]()[].event.synchronize()
        return PythonObject(None)


struct PyStream(Movable, Writable):
    var queue: Stream

    def __init__(out self, var queue: Stream):
        self.queue = queue^

    def write_to(self, mut writer: Some[Writer]):
        writer.write("Stream(", self.queue._device, ")")

    def write_repr_to(self, mut writer: Some[Writer]):
        self.write_to(writer)

    @staticmethod
    def synchronize(py_self: PythonObject) raises -> PythonObject:
        py_self.downcast_value_ptr[Self]()[].queue.synchronize()
        return PythonObject(None)

    @staticmethod
    def record_event(py_self: PythonObject) raises -> PythonObject:
        ref queue = py_self.downcast_value_ptr[Self]()[].queue
        return PythonObject(alloc=PyEvent(queue.record_event()))

    @staticmethod
    def wait_event(
        py_self: PythonObject, event: PythonObject
    ) raises -> PythonObject:
        ref queue = py_self.downcast_value_ptr[Self]()[].queue
        queue.wait_event(event.downcast_value_ptr[PyEvent]()[].event)
        return PythonObject(None)

    @staticmethod
    def copy_from_async(
        py_self: PythonObject, dst: PythonObject, src: PythonObject
    ) raises -> PythonObject:
        ref queue = py_self.downcast_value_ptr[Self]()[].queue
        ref d = dst.downcast_value_ptr[PyTensor]()[]
        ref p = src.downcast_value_ptr[PyPinned]()[].buffer
        if d.wide:
            return PythonObject(alloc=PyEvent(queue._upload(d.wide[], p)))
        if d.mask:
            return PythonObject(alloc=PyEvent(queue._upload(d.mask[], p)))
        if d.is_int:
            return PythonObject(alloc=PyEvent(queue._upload(d.i, p)))
        return PythonObject(alloc=PyEvent(queue._upload(d.f, p)))


def stream(device: PythonObject, index: PythonObject) raises -> PythonObject:
    return PythonObject(alloc=PyStream(Stream(_device(device), Int(py=index))))


def autotune(
    operation: PythonObject,
    shape: PythonObject,
    out_channels: PythonObject,
    bias: PythonObject,
    accumulate: PythonObject,
    device: PythonObject,
) raises -> PythonObject:
    var result = gpu.autotune(
        String(operation),
        _ints(shape),
        out_channels=Int(py=out_channels),
        bias=Bool(py=bias),
        accumulate=Bool(py=accumulate),
        device=_device(device),
    )
    return Python.tuple(
        result.source,
        result.specialized,
        result.generic_us,
        result.specialized_us,
    )


def clear_autotune(device: PythonObject) raises -> PythonObject:
    gpu.clear_autotune(_device(device))
    return PythonObject(None)


def tensor(array: PythonObject, device: PythonObject) raises -> PythonObject:
    """Copy a contiguous array onto the requested device."""
    var d = _device(device)
    if String(array.dtype) == "int64":
        return PythonObject(
            alloc=PyTensor(_owned(numpy_view[DType.int64](array), d))
        )
    if String(array.dtype) == "bool":
        return PythonObject(
            alloc=PyTensor(_owned(numpy_view[DType.bool](array), d))
        )
    if String(array.dtype) == "int32":
        return PythonObject(alloc=PyTensor(_owned(numpy_view[I32](array), d)))
    return PythonObject(alloc=PyTensor(_owned(numpy_view[F32](array), d)))


def _owned[
    dtype: DType, //
](view: Tensor[dtype], device: Device) raises -> Tensor[dtype]:
    """A copy of an array's view on `device`; on the CPU `to` would return
    the view itself, whose memory the array owns."""
    if device.is_cpu():
        return Tensor[dtype](copy=view)
    return view.to(device)


def factory(
    op: PythonObject,
    shape: PythonObject,
    device: PythonObject,
    value: PythonObject,
) raises -> PythonObject:
    var d = _device(device)
    var dims = _ints(shape)
    if String(op) == "rand":
        return PythonObject(alloc=PyTensor(ops.rand[F32](dims, d)))
    if String(op) == "randn":
        return PythonObject(alloc=PyTensor(ops.randn[F32](dims, d)))
    if String(op) == "arange":
        return PythonObject(
            alloc=PyTensor(ops.arange(dims[0], dims[1], dims[2], d))
        )
    return PythonObject(
        alloc=PyTensor(ops.full[F32](dims, Float32(Float64(py=value)), d))
    )


def _indices(obj: PythonObject) raises -> Tensor[DType.int64]:
    ref s = obj.downcast_value_ptr[PyTensor]()[]
    if s.wide:
        return s.wide[].view()
    if s.is_int and not s.mask:
        return s.i.cast[DType.int64]()
    raise Error("expected integer indices")


def tensor_zeros(
    shape: PythonObject, dtype: PythonObject, device: PythonObject
) raises -> PythonObject:
    """Allocate zeros on the requested device."""
    var d = _device(device)
    if String(dtype) == "int64":
        return PythonObject(
            alloc=PyTensor(Tensor[DType.int64].zeros(_ints(shape), d))
        )
    if String(dtype) == "bool":
        return PythonObject(
            alloc=PyTensor(Tensor[DType.bool].zeros(_ints(shape), d))
        )
    if String(dtype) == "int32":
        return PythonObject(alloc=PyTensor(Tensor[I32].zeros(_ints(shape), d)))
    return PythonObject(alloc=PyTensor(Tensor[F32].zeros(_ints(shape), d)))


def gpus() raises -> PythonObject:
    """The number of GPUs Ember can use."""
    return PythonObject(gpu_count())


def set_precision(precision: PythonObject) raises -> PythonObject:
    """Set the precision of float32 products on the GPU."""
    set_float32_matmul_precision(String(py=precision))
    return PythonObject(None)


def get_precision() raises -> PythonObject:
    """The precision of float32 products on the GPU."""
    return PythonObject(get_float32_matmul_precision())


struct PyStepGraph(Movable, Writable):
    """A recorded training step."""

    var graph: StepGraph

    def __init__(out self, var graph: StepGraph):
        self.graph = graph^

    def write_to(self, mut writer: Some[Writer]):
        writer.write("StepGraph(", self.graph.device, ")")

    def write_repr_to(self, mut writer: Some[Writer]):
        self.write_to(writer)

    @staticmethod
    def replay(py_self: PythonObject) raises -> PythonObject:
        """Queue the recorded step on the GPU."""
        py_self.downcast_value_ptr[Self]()[].graph.replay()
        return PythonObject(None)


def capture_step(
    step: PythonObject, device: PythonObject
) raises -> PythonObject:
    """Call `step()` once while the GPU records its work, and return the
    recording."""
    var d = _device(device)

    def body() raises {imm step}:
        _ = step()

    return PythonObject(alloc=PyStepGraph(capture(d, body)))


# --------------------------------------------------------------------------- #
# The tape
# --------------------------------------------------------------------------- #


def run_on_runtime(call: PythonObject) raises -> PythonObject:
    """Call `call()` on a thread of the Mojo runtime and wait for it.

    Every parallel region that Ember starts inside `call` is then the cheap
    kind (2 to 5 µs, not 12 to 26 µs): see `_on_runtime_thread`. The caller
    gives up the GIL, the runtime thread takes it for the call, and the
    caller takes it back.

    Args:
        call: A Python function without arguments that raises no error.

    Returns:
        None.

    Raises:
        An error if `call` raises one.
    """
    var thread = _POOL_OWNER.get_or_create_ptr()
    if thread[] != 0:
        _ = call()
        return PythonObject(None)
    # Resolve the hosting interpreter's API before dropping the GIL.
    # macOS links the Mojo extension without a specific libpython.
    var host = OwnedDLHandle()
    var ensure = host.get_function[Int32]("PyGILState_Ensure")
    var release = host.get_function("PyGILState_Release")
    var save = host.get_function[Int]("PyEval_SaveThread")
    var restore = host.get_function("PyEval_RestoreThread")
    var failed = False
    var message = String()
    var failed_ptr = Pointer(to=failed)
    var message_ptr = Pointer(to=message)

    def task(
        i: Int,
    ) {
        imm call,
        imm thread,
        imm failed_ptr,
        imm message_ptr,
        imm ensure,
        imm release,
    }:
        if i != 0:
            return
        var gil = ensure()
        thread[] = external_call["pthread_self", UInt]()
        try:
            _ = call()
        except e:
            failed_ptr[] = True
            message_ptr[] = String(e)
        thread[] = 1
        release(gil)

    # Reserve the pool during hand-off too, before a competing call can
    # acquire the GIL and wait on the worker that needs it.
    thread[] = 1
    var saved = save()
    parallelize(task, 2, 2)
    restore(saved)
    thread[] = 0
    if failed:
        raise Error(message)
    return PythonObject(None)


def _on_runtime_thread(body: Some[def() raises]) raises:
    """Run `body` on a thread of the Mojo runtime and wait for it.

    A parallel region costs 2 to 5 µs when a thread of the runtime starts
    it, because that thread runs one of the tasks. The thread that runs
    Python is not one of them: all tasks go to the pool, the caller waits,
    and a region costs 12 to 26 µs. This function pays that cost one time,
    and the regions inside `body` are then the cheap kind.

    The hand-off also wakes the threads of the runtime. In a step that has
    few parallel regions this costs more than the regions gain: 40 to 70 µs
    for a small model. So the callers use this function only for a large
    step: see `_RUNTIME_MIN`.

    `body` runs on a thread that does not hold the GIL: the Python thread
    holds it and waits. So `body` must not create, read or release a Python
    object. A tensor that `numpy_view` made releases its array when its
    last owner goes, so `body` must not drop the last owner of one.

    Args:
        body: The work. An error that it raises comes back to the caller.

    Raises:
        The error of `body`.
    """
    if _POOL_OWNER.get_or_create_ptr()[] != 0:
        body()
        return
    var failed = False
    var message = String()
    var failed_ptr = Pointer(to=failed)
    var message_ptr = Pointer(to=message)

    def task(i: Int) {imm body, imm failed_ptr, imm message_ptr}:
        if i != 0:
            return
        try:
            body()
        except e:
            failed_ptr[] = True
            message_ptr[] = String(e)

    # One task runs on the caller without a hand-off, so there are two.
    parallelize(task, 2, 2)
    if failed:
        raise Error(message)


comptime _RUNTIME_MIN = 2
"""The smallest step that goes to a thread of the runtime, as a number of
large values: see `_large_values`. A hand-off wakes the threads of the
runtime, and that costs a step about 110 µs for its two hand-offs. A step
with fewer large values has too few parallel regions to gain that much."""

comptime _LINEAR = 0
comptime _CONV2D = 1
comptime _RELU = 2
comptime _RELU_INPLACE = 3
comptime _SIGMOID = 4
comptime _TANH = 5
comptime _MAX_POOL2D = 6
comptime _FLATTEN = 7


def _large_values[dtype: DType](t: Tape[dtype]) raises -> Int:
    """How many values of a tape, parameters included, have
    `PARALLEL_GRAIN` elements or more, or -1 if a value is on a GPU.

    An operation that makes or reads such a value runs as a parallel
    region, so the number is a measure of the regions of a step. GPU work
    stays on the thread that made the launches before it."""
    var large = 0
    for i in range(len(t)):
        if t[t._handle(i)].device().is_gpu():
            return -1
        if t[t._handle(i)].size >= PARALLEL_GRAIN:
            large += 1
    return large


@fieldwise_init
struct _Layer(Copyable, Movable):
    """One layer of `Tape.chain`, read from Python before the work starts."""

    var kind: Int
    var weight: Int
    """The index of the weight in the list of parameters, or -1."""
    var bias: Int
    var weight_name: String
    var bias_name: String
    var a: Int
    """The stride of a convolution, or the kernel of a pooling."""
    var b: Int
    """The padding of a convolution, or the stride of a pooling."""


def _run_layers[
    dtype: DType
](
    mut t: Tape[dtype],
    x: Value,
    layers: List[_Layer],
    params: List[ParamRef[F32]],
) raises -> Value:
    """Record the layers one after another, as the Python layers do it call
    by call: the parameters of a layer first, then its operation."""
    var v = x
    for i in range(len(layers)):
        ref l = layers[i]
        if l.kind == _LINEAR or l.kind == _CONV2D:
            var w = t.param_cast(params[l.weight], name=l.weight_name)
            if l.bias < 0:
                if l.kind == _LINEAR:
                    v = ag.linear(t, v, w)
                else:
                    v = ag.conv2d(t, v, w, stride=l.a, padding=l.b)
            else:
                var b = t.param_cast(params[l.bias], name=l.bias_name)
                if l.kind == _LINEAR:
                    v = ag.linear(t, v, w, b)
                else:
                    v = ag.conv2d(t, v, w, b, stride=l.a, padding=l.b)
        elif l.kind == _RELU:
            v = ag.relu(t, v)
        elif l.kind == _RELU_INPLACE:
            v = ag.relu_(t, v)
        elif l.kind == _SIGMOID:
            v = ag.sigmoid(t, v)
        elif l.kind == _TANH:
            v = ag.tanh(t, v)
        elif l.kind == _MAX_POOL2D:
            v = ag.max_pool2d(t, v, l.a, l.b)
        elif l.kind == _FLATTEN:
            var shape = t.shape(v).copy()
            var rest = 1
            for d in range(1, len(shape)):
                rest *= shape[d]
            v = ag.reshape(t, v, [shape[0], rest])
        else:
            raise Error("Tape.chain: unknown layer kind ", l.kind)
    return v


def _id(v: Value) -> PythonObject:
    return PythonObject(v.id)


def _readable[
    dtype: DType, //
](t: Tape[dtype], v: PythonObject, reader: StaticString) raises -> Value:
    """The handle of a value; it raises an error if the backward pass freed
    the value. A freed value has no data, but its shape still has elements."""
    var id = t._handle(Int(py=v))
    if t[id].size == 0:
        var n = 1
        for d in t.shape(id):
            n *= d
        if n > 0:
            raise Error(
                reader,
                ": the backward pass freed ",
                t.name(id),
                "; call retain() before backward() to keep it",
            )
    return id


def _class_weight(weight: PythonObject) raises -> Optional[Tensor[F32]]:
    """A view of the class weights in a float32 `PyTensor`, or None."""
    if weight is None:
        return None
    ref s = weight.downcast_value_ptr[PyTensor]()[]
    if s.is_int:
        raise Error("ember: class weights must be a float32 tensor")
    return s.f.view()


def _labels(labels: PythonObject) raises -> List[Int]:
    """The labels of an int64 C-contiguous array."""
    var n = Int(py=labels.shape[0])
    var src = labels.ctypes.data.unsafe_get_as_pointer[DType.int64]()
    var list = List[Int](capacity=n)
    for i in range(n):
        list.append(Int(src.unsafe_load(i)))
    _ = labels
    return list^


def _ignored(index: PythonObject) raises -> Optional[Int]:
    """The ignored label, or None."""
    if index is None:
        return None
    return Int(py=index)


struct PyTape[dtype: DType](Defaultable, Movable, Writable):
    """A tape of float32 or bfloat16. Methods take and return value ids, and
    take and return float32 data."""

    var tape: Tape[Self.dtype]
    var runtime_min: Int
    """A step with this many large values, or more, runs its layers and its
    backward pass on a thread of the runtime."""
    var large: Int
    """The large values of the last step, or -1 for a GPU."""

    def __init__(out self):
        self.tape = Tape[Self.dtype]()
        self.runtime_min = _RUNTIME_MIN
        self.large = 0

    def write_to(self, mut writer: Some[Writer]):
        writer.write("Tape(", len(self.tape), " nodes)")

    def write_repr_to(self, mut writer: Some[Writer]):
        writer.write("Tape(", len(self.tape), " nodes)")

    @staticmethod
    def address(py_self: PythonObject) raises -> PythonObject:
        """The address of the Mojo tape, for the modules that
        `ember.compile` builds: they record on this tape from their own
        shared library. It is valid while the Python object lives."""
        ref t = py_self.downcast_value_ptr[Self]()[].tape
        return PythonObject(Int(Pointer(to=t)))

    @staticmethod
    def input(
        py_self: PythonObject, array: PythonObject, name: PythonObject
    ) raises -> PythonObject:
        """A value without a gradient, as a view of a float32 C-contiguous
        array: the array must not change until `reset`."""
        ref t = py_self.downcast_value_ptr[Self]()[].tape
        return _id(
            t.input(_narrow[Self.dtype](_array(array)), name=String(name))
        )

    @staticmethod
    def input_tensor(
        py_self: PythonObject, x: PythonObject, name: PythonObject
    ) raises -> PythonObject:
        """A value without a gradient, as a view of a float32 `Tensor`."""
        ref t = py_self.downcast_value_ptr[Self]()[].tape
        ref s = x.downcast_value_ptr[PyTensor]()[]
        if s.is_int:
            raise Error("Tape.input: the tensor must be float32")
        return _id(t.input(_narrow[Self.dtype](s.f.view()), name=String(name)))

    @staticmethod
    def copy_value(
        py_self: PythonObject, v: PythonObject, dst: PythonObject
    ) raises -> PythonObject:
        """Copy a value into a float32 `Tensor` of the same shape; between
        two tensors on one GPU the copy is queued, so a capture records it."""
        ref t = py_self.downcast_value_ptr[Self]()[].tape
        ref s = dst.downcast_value_ptr[PyTensor]()[]
        if s.is_int:
            raise Error("Tensor.copy_from: the tensor must be float32")
        s.f.copy_from(_wide(t[_readable(t, v, "Tensor.copy_from")]))
        return PythonObject(None)

    @staticmethod
    def device(py_self: PythonObject, v: PythonObject) raises -> PythonObject:
        ref t = py_self.downcast_value_ptr[Self]()[].tape
        return PythonObject(String(t[t._handle(Int(py=v))].device()))

    @staticmethod
    def leaf(
        py_self: PythonObject, array: PythonObject, name: PythonObject
    ) raises -> PythonObject:
        """A value with a gradient, as a copy of an array."""
        ref t = py_self.downcast_value_ptr[Self]()[].tape
        return _id(
            t.leaf(
                _narrow[Self.dtype](from_numpy[F32](array)), name=String(name)
            )
        )

    @staticmethod
    def param(
        py_self: PythonObject, p: PythonObject, name: PythonObject
    ) raises -> PythonObject:
        ref t = py_self.downcast_value_ptr[Self]()[].tape
        ref r = p.downcast_value_ptr[PyParameter]()[].param
        return _id(t.param_cast(r, name=String(name)))

    @staticmethod
    def primitive(
        py_self: PythonObject,
        ident: PythonObject,
        op: PythonObject,
        args: PythonObject,
    ) raises -> PythonObject:
        var name = String(op)
        ref t = py_self.downcast_value_ptr[Self]()[].tape
        var x = t._handle(Int(py=ident))
        if name == "neg":
            return _id(ag.neg(t, x))
        if name == "exp":
            return _id(ag.exp(t, x))
        if name == "log":
            return _id(ag.log(t, x))
        if name == "abs":
            return _id(ag.abs(t, x))
        if name == "sqrt":
            return _id(ag.sqrt(t, x))
        if name == "scalar":
            return _id(ag.scalar(t, x, Float64(py=args[0])))
        if name == "clamp":
            return _id(ag.clamp(t, x, Float64(py=args[0]), Float64(py=args[1])))
        if name == "tril":
            return _id(ag.tril(t, x, Int(py=args[0])))
        if name == "triu":
            return _id(ag.triu(t, x, Int(py=args[0])))
        if name == "gather":
            return _id(ag.gather(t, x, Int(py=args[0]), _indices(args[1])))
        if name == "index_select":
            return _id(
                ag.index_select(t, x, Int(py=args[0]), _indices(args[1]))
            )
        if name == "matmul":
            return _id(ag.matmul(t, x, t._handle(Int(py=args[0]))))
        if name == "select":
            return _id(ag.select(t, x, Int(py=args[0]), Int(py=args[1])))
        if name == "narrow":
            return _id(
                ag.narrow(
                    t, x, Int(py=args[0]), Int(py=args[1]), Int(py=args[2])
                )
            )
        if name == "lt":
            return PythonObject(
                alloc=PyTensor(ops.lt(t[x], t[t._handle(Int(py=args[0]))]))
            )
        if name == "le":
            return PythonObject(
                alloc=PyTensor(ops.le(t[x], t[t._handle(Int(py=args[0]))]))
            )
        if name == "gt":
            return PythonObject(
                alloc=PyTensor(ops.gt(t[x], t[t._handle(Int(py=args[0]))]))
            )
        if name == "ge":
            return PythonObject(
                alloc=PyTensor(ops.ge(t[x], t[t._handle(Int(py=args[0]))]))
            )
        if name == "equal":
            return PythonObject(
                alloc=PyTensor(ops.equal(t[x], t[t._handle(Int(py=args[0]))]))
            )
        if name == "not_equal":
            return PythonObject(
                alloc=PyTensor(
                    ops.not_equal(t[x], t[t._handle(Int(py=args[0]))])
                )
            )
        if name == "where":
            return _id(
                ag.where(
                    t,
                    args[0].downcast_value_ptr[PyTensor]()[].mask[].view(),
                    x,
                    t._handle(Int(py=args[1])),
                )
            )
        if name == "masked_fill":
            return _id(
                ag.masked_fill(
                    t,
                    x,
                    args[0].downcast_value_ptr[PyTensor]()[].mask[].view(),
                    Float64(py=args[1]),
                )
            )
        if name == "topk":
            var pair = ag.topk(
                t, x, Int(py=args[0]), Int(py=args[1]), Bool(py=args[2])
            )
            var out = Python.list()
            out.append(_id(pair[0]))
            out.append(PythonObject(alloc=PyTensor(pair[1].view())))
            return out
        if name == "sort":
            var pair = ag.sort(t, x, Int(py=args[0]), Bool(py=args[1]))
            var out = Python.list()
            out.append(_id(pair[0]))
            out.append(PythonObject(alloc=PyTensor(pair[1].view())))
            return out
        if name == "cat":
            var xs = List[ag.Value]()
            for i in range(Int(py=args[1])):
                xs.append(t._handle(Int(py=args[0][i])))
            return _id(ag.cat(t, xs, Int(py=args[2])))
        raise Error("unknown primitive ", name)

    @staticmethod
    def op1(
        py_self: PythonObject, op: PythonObject, x: PythonObject
    ) raises -> PythonObject:
        """A one-input operation by name: relu, relu_, sigmoid, tanh, sum,
        mean."""
        ref t = py_self.downcast_value_ptr[Self]()[].tape
        var name = String(op)
        var v = t._handle(Int(py=x))
        if name == "relu":
            return _id(ag.relu(t, v))
        if name == "relu_":
            return _id(ag.relu_(t, v))
        if name == "sigmoid":
            return _id(ag.sigmoid(t, v))
        if name == "tanh":
            return _id(ag.tanh(t, v))
        if name == "sum":
            return _id(ag.sum(t, v))
        if name == "mean":
            return _id(ag.mean(t, v))
        raise Error("Tape.op1: unknown operation ", name)

    @staticmethod
    def gelu(
        py_self: PythonObject, x: PythonObject, approximate: PythonObject
    ) raises -> PythonObject:
        """GELU, in the exact ("none") or the "tanh" form."""
        ref t = py_self.downcast_value_ptr[Self]()[].tape
        return _id(
            ag.gelu(t, t._handle(Int(py=x)), approximate=String(approximate))
        )

    @staticmethod
    def leaky_relu(
        py_self: PythonObject, x: PythonObject, slope: PythonObject
    ) raises -> PythonObject:
        """Leaky ReLU with the given slope for inputs that are not positive."""
        ref t = py_self.downcast_value_ptr[Self]()[].tape
        return _id(
            ag.leaky_relu(
                t, t._handle(Int(py=x)), negative_slope=Float64(py=slope)
            )
        )

    @staticmethod
    def silu(py_self: PythonObject, x: PythonObject) raises -> PythonObject:
        """The input times its sigmoid."""
        ref t = py_self.downcast_value_ptr[Self]()[].tape
        return _id(ag.silu(t, t._handle(Int(py=x))))

    @staticmethod
    def elu(
        py_self: PythonObject, x: PythonObject, alpha: PythonObject
    ) raises -> PythonObject:
        """ELU with the given scale for negative inputs."""
        ref t = py_self.downcast_value_ptr[Self]()[].tape
        return _id(ag.elu(t, t._handle(Int(py=x)), alpha=Float64(py=alpha)))

    @staticmethod
    def softplus(
        py_self: PythonObject,
        x: PythonObject,
        beta: PythonObject,
        threshold: PythonObject,
    ) raises -> PythonObject:
        """Softplus, linear where beta times the input passes the threshold."""
        ref t = py_self.downcast_value_ptr[Self]()[].tape
        return _id(
            ag.softplus(
                t,
                t._handle(Int(py=x)),
                beta=Float64(py=beta),
                threshold=Float64(py=threshold),
            )
        )

    @staticmethod
    def op2(
        py_self: PythonObject,
        op: PythonObject,
        a: PythonObject,
        b: PythonObject,
    ) raises -> PythonObject:
        """Record a binary arithmetic operation."""
        ref t = py_self.downcast_value_ptr[Self]()[].tape
        var name = String(op)
        if name == "add":
            return _id(ag.add(t, t._handle(Int(py=a)), t._handle(Int(py=b))))
        if name == "mul":
            return _id(ag.mul(t, t._handle(Int(py=a)), t._handle(Int(py=b))))
        if name == "sub":
            return _id(ag.sub(t, t._handle(Int(py=a)), t._handle(Int(py=b))))
        if name == "div":
            return _id(ag.div(t, t._handle(Int(py=a)), t._handle(Int(py=b))))
        if name == "pow":
            return _id(ag.pow(t, t._handle(Int(py=a)), t._handle(Int(py=b))))
        raise Error("Tape.op2: unknown operation ", name)

    @staticmethod
    def linear(
        py_self: PythonObject, x: PythonObject, w: PythonObject, b: PythonObject
    ) raises -> PythonObject:
        """The product x Wᵀ + b; `b` is -1 for no bias."""
        ref t = py_self.downcast_value_ptr[Self]()[].tape
        var bias = Int(py=b)
        if bias < 0:
            return _id(ag.linear(t, t._handle(Int(py=x)), t._handle(Int(py=w))))
        return _id(
            ag.linear(
                t, t._handle(Int(py=x)), t._handle(Int(py=w)), t._handle(bias)
            )
        )

    @staticmethod
    def conv2d(
        py_self: PythonObject,
        x: PythonObject,
        w: PythonObject,
        b: PythonObject,
        geometry: PythonObject,
    ) raises -> PythonObject:
        """A convolution; `b` is -1 for no bias, `geometry` is (stride,
        padding)."""
        ref t = py_self.downcast_value_ptr[Self]()[].tape
        var s = Int(py=geometry[0])
        var p = Int(py=geometry[1])
        var bias = Int(py=b)
        if bias < 0:
            return _id(
                ag.conv2d(
                    t,
                    t._handle(Int(py=x)),
                    t._handle(Int(py=w)),
                    stride=s,
                    padding=p,
                )
            )
        return _id(
            ag.conv2d(
                t,
                t._handle(Int(py=x)),
                t._handle(Int(py=w)),
                t._handle(bias),
                stride=s,
                padding=p,
            )
        )

    @staticmethod
    def max_pool2d(
        py_self: PythonObject,
        x: PythonObject,
        kernel: PythonObject,
        stride: PythonObject,
    ) raises -> PythonObject:
        ref t = py_self.downcast_value_ptr[Self]()[].tape
        return _id(
            ag.max_pool2d(
                t, t._handle(Int(py=x)), Int(py=kernel), Int(py=stride)
            )
        )

    @staticmethod
    def needs_grad(
        py_self: PythonObject, x: PythonObject
    ) raises -> PythonObject:
        ref t = py_self.downcast_value_ptr[Self]()[].tape
        return PythonObject(t.needs_grad(t._handle(Int(py=x))))

    @staticmethod
    def grad_mode(
        py_self: PythonObject, enabled: PythonObject
    ) raises -> PythonObject:
        py_self.downcast_value_ptr[Self]()[].tape._grad_enabled = Bool(
            py=enabled
        )
        return PythonObject(None)

    @staticmethod
    def reduce(
        py_self: PythonObject,
        x: PythonObject,
        op: PythonObject,
        settings: PythonObject,
    ) raises -> PythonObject:
        var name = String(op)
        var dims = _ints(settings[0])
        var keep = Bool(py=settings[1])
        var correction = Int(py=settings[2])
        ref t = py_self.downcast_value_ptr[Self]()[].tape
        var v = t._handle(Int(py=x))
        if name == "argmax":
            return PythonObject(alloc=PyTensor(ops.argmax(t[v], dims, keep)))
        if name == "sum":
            return _id(ag.sum(t, v, dims, keep))
        if name == "mean":
            return _id(ag.mean(t, v, dims, keep))
        if name == "max":
            return _id(ag.max(t, v, dims, keep))
        if name == "min":
            return _id(ag.min(t, v, dims, keep))
        if name == "var":
            return _id(ag.variance(t, v, dims, keep, correction))
        if name == "std":
            return _id(ag.stddev(t, v, dims, keep, correction))
        raise Error("unknown reduction")

    @staticmethod
    def transform(
        py_self: PythonObject,
        x: PythonObject,
        operation: PythonObject,
        shape: PythonObject,
    ) raises -> PythonObject:
        ref t = py_self.downcast_value_ptr[Self]()[].tape
        var v = t._handle(Int(py=x))
        var op = String(operation)
        var dims = _ints(shape)
        if op == "expand":
            return _id(ag.expand(t, v, dims))
        if op == "broadcast_to":
            return _id(ag.broadcast_to(t, v, dims))
        if op == "alias":
            return _id(ag.view(t, v))
        if op == "detach":
            return _id(ag.detach(t, v))
        if op == "view":
            return _id(ag.view(t, v, dims^))
        if op == "reshape":
            return _id(ag.reshape(t, v, dims))
        if op == "permute":
            return _id(ag.permute(t, v, dims))
        if op == "squeeze" and len(dims) == 0:
            return _id(ag.squeeze(t, v))
        if op == "squeeze" and len(dims) == 1:
            return _id(ag.squeeze(t, v, dims[0]))
        if op == "unsqueeze" and len(dims) == 1:
            return _id(ag.unsqueeze(t, v, dims[0]))
        if op == "transpose" and len(dims) == 2:
            return _id(ag.transpose(t, v, dims[0], dims[1]))
        if op == "slice" and len(dims) == 4:
            return _id(ag.slice(t, v, dims[0], dims[1], dims[2], dims[3]))
        if op == "contiguous":
            return _id(ag.contiguous(t, v))
        if op == "clone":
            return _id(ag.clone(t, v))
        raise Error("Invalid tensor transform: ", op)

    @staticmethod
    def cross_entropy(
        py_self: PythonObject,
        logits: PythonObject,
        labels: PythonObject,
        options: PythonObject,
    ) raises -> PythonObject:
        """Cross-entropy of logits [n, classes] and an int64 C-contiguous
        array of n labels. The options are a tuple (weight, ignored index,
        reduction, label smoothing)."""
        ref t = py_self.downcast_value_ptr[Self]()[].tape
        return _id(
            ag.cross_entropy(
                t,
                t._handle(Int(py=logits)),
                _labels(labels),
                weight=_class_weight(options[0]),
                ignore_index=_ignored(options[1]),
                reduction=String(options[2]),
                label_smoothing=Float64(py=options[3]),
            )
        )

    @staticmethod
    def cross_entropy_tensor(
        py_self: PythonObject,
        logits: PythonObject,
        labels: PythonObject,
        options: PythonObject,
    ) raises -> PythonObject:
        """Cross-entropy with int32 or int64 labels on the logits device and
        the options of `cross_entropy`."""
        ref t = py_self.downcast_value_ptr[Self]()[].tape
        ref s = labels.downcast_value_ptr[PyTensor]()[]
        if s.wide:
            return _id(
                ag.cross_entropy(
                    t,
                    t._handle(Int(py=logits)),
                    s.wide[].view(),
                    weight=_class_weight(options[0]),
                    ignore_index=_ignored(options[1]),
                    reduction=String(options[2]),
                    label_smoothing=Float64(py=options[3]),
                )
            )
        if not s.is_int or s.mask:
            raise Error(
                "cross_entropy: the labels must be an int32 or int64 tensor"
            )
        return _id(
            ag.cross_entropy(
                t,
                t._handle(Int(py=logits)),
                s.i.view(),
                weight=_class_weight(options[0]),
                ignore_index=_ignored(options[1]),
                reduction=String(options[2]),
                label_smoothing=Float64(py=options[3]),
            )
        )

    @staticmethod
    def elementwise_loss(
        py_self: PythonObject,
        op: PythonObject,
        input: PythonObject,
        target: PythonObject,
        options: PythonObject,
    ) raises -> PythonObject:
        """Record a loss on two values of one shape. The options are a tuple
        that starts with the reduction."""
        ref t = py_self.downcast_value_ptr[Self]()[].tape
        var name = String(op)
        var x = t._handle(Int(py=input))
        var y = t._handle(Int(py=target))
        var reduction = String(options[0])
        if name == "binary_cross_entropy_with_logits":
            return _id(
                ag.binary_cross_entropy_with_logits(
                    t, x, y, reduction=reduction
                )
            )
        if name == "mse_loss":
            return _id(ag.mse(t, x, y, reduction=reduction))
        if name == "l1_loss":
            return _id(ag.l1_loss(t, x, y, reduction=reduction))
        if name == "huber_loss":
            return _id(
                ag.huber_loss(
                    t,
                    x,
                    y,
                    reduction=reduction,
                    delta=Float64(py=options[1]),
                )
            )
        if name == "kl_div":
            return _id(
                ag.kl_div(
                    t,
                    x,
                    y,
                    reduction=reduction,
                    log_target=Bool(py=options[1]),
                )
            )
        raise Error("Tape.elementwise_loss: unknown loss ", name)

    @staticmethod
    def nll_loss(
        py_self: PythonObject,
        input: PythonObject,
        target: PythonObject,
        options: PythonObject,
    ) raises -> PythonObject:
        """Negative log-likelihood of log-probabilities [n, classes] and an
        int64 C-contiguous array of n labels. The options are a tuple (weight,
        ignored index, reduction)."""
        ref t = py_self.downcast_value_ptr[Self]()[].tape
        return _id(
            ag.nll_loss(
                t,
                t._handle(Int(py=input)),
                _labels(target),
                weight=_class_weight(options[0]),
                ignore_index=_ignored(options[1]),
                reduction=String(options[2]),
            )
        )

    @staticmethod
    def nll_loss_tensor(
        py_self: PythonObject,
        input: PythonObject,
        target: PythonObject,
        options: PythonObject,
    ) raises -> PythonObject:
        """Negative log-likelihood with int32 or int64 labels on the input
        device and the options of `nll_loss`."""
        ref t = py_self.downcast_value_ptr[Self]()[].tape
        ref s = target.downcast_value_ptr[PyTensor]()[]
        if s.wide:
            return _id(
                ag.nll_loss(
                    t,
                    t._handle(Int(py=input)),
                    s.wide[].view(),
                    weight=_class_weight(options[0]),
                    ignore_index=_ignored(options[1]),
                    reduction=String(options[2]),
                )
            )
        if not s.is_int or s.mask:
            raise Error("nll_loss: the labels must be an int32 or int64 tensor")
        return _id(
            ag.nll_loss(
                t,
                t._handle(Int(py=input)),
                s.i.view(),
                weight=_class_weight(options[0]),
                ignore_index=_ignored(options[1]),
                reduction=String(options[2]),
            )
        )

    @staticmethod
    def backward(
        py_self: PythonObject, loss: PythonObject
    ) raises -> PythonObject:
        ref s = py_self.downcast_value_ptr[Self]()[]
        ref t = s.tape
        var v = t._handle(Int(py=loss))
        s.large = _large_values(t)
        if s.large < s.runtime_min:
            t.backward(v)
            return PythonObject(None)
        # The backward pass frees outputs of operations, never an input, and
        # only an input holds a NumPy array: no Python object goes here.
        var tape = Pointer(to=t)

        def body() raises {imm tape, imm v}:
            tape[].backward(v)

        _on_runtime_thread(body)
        return PythonObject(None)

    @staticmethod
    def reset(py_self: PythonObject) raises -> PythonObject:
        ref s = py_self.downcast_value_ptr[Self]()[]
        if not s.tape._backward_done:
            s.large = _large_values(s.tape)  # no backward pass ran
        s.tape.reset()
        return PythonObject(None)

    @staticmethod
    def runtime_thread_min(
        py_self: PythonObject, elements: PythonObject
    ) raises -> PythonObject:
        """Set the number of large values from which a step runs its layers
        and its backward pass on a thread of the runtime. A negative number
        keeps the setting. It returns the setting before the call. The
        tests use it."""
        ref s = py_self.downcast_value_ptr[Self]()[]
        var before = s.runtime_min
        var n = Int(py=elements)
        if n >= 0:
            s.runtime_min = n
        return PythonObject(before)

    @staticmethod
    def large_values(py_self: PythonObject) raises -> PythonObject:
        """The number of large values of the last step, or -1 for a GPU."""
        return PythonObject(py_self.downcast_value_ptr[Self]()[].large)

    @staticmethod
    def chain(
        py_self: PythonObject, x: PythonObject, layers: PythonObject
    ) raises -> PythonObject:
        """Record a row of layers on `x` in one call. A layer is a tuple
        (kind, weight, weight name, bias, bias name, a, b): the parameters
        are `Parameter` objects or None, and `a` and `b` are the stride and
        padding of a convolution or the kernel and stride of a pooling.

        The call reads the tuples first. The work then needs no Python
        object, so a large step runs it on a thread of the runtime, where a
        parallel region costs less: see `_on_runtime_thread`. The size of
        the step before this one decides, because the values of this step
        do not exist yet."""
        ref s = py_self.downcast_value_ptr[Self]()[]
        ref t = s.tape
        var v = t._handle(Int(py=x))
        var list = List[_Layer]()
        var params = List[ParamRef[F32]]()
        var on_cpu = t[v].device().is_cpu()
        for layer in layers:
            var weight = -1
            var bias = -1
            if layer[1] is not None:
                weight = len(params)
                params.append(
                    layer[1].downcast_value_ptr[PyParameter]()[].param.copy()
                )
            if layer[3] is not None:
                bias = len(params)
                params.append(
                    layer[3].downcast_value_ptr[PyParameter]()[].param.copy()
                )
            list.append(
                _Layer(
                    Int(py=layer[0]),
                    weight,
                    bias,
                    String(layer[2]),
                    String(layer[4]),
                    Int(py=layer[5]),
                    Int(py=layer[6]),
                )
            )
        for i in range(len(params)):
            on_cpu = on_cpu and params[i].device().is_cpu()
        if not on_cpu or s.large < s.runtime_min:
            return _id(_run_layers(t, v, list, params))
        var out = Value(0, 0)
        var tape = Pointer(to=t)
        var out_ptr = Pointer(to=out)

        def body() raises {imm tape, imm out_ptr, imm v, imm list, imm params}:
            out_ptr[] = _run_layers(tape[], v, list, params)

        _on_runtime_thread(body)
        return _id(out)

    @staticmethod
    def value(py_self: PythonObject, v: PythonObject) raises -> PythonObject:
        """A copy of a value; it raises an error if the backward pass freed
        the value."""
        ref t = py_self.downcast_value_ptr[Self]()[].tape
        return _to_numpy(_wide(t[_readable(t, v, "Value.numpy")]))

    @staticmethod
    def grad(py_self: PythonObject, v: PythonObject) raises -> PythonObject:
        """A copy of a gradient, or None."""
        ref t = py_self.downcast_value_ptr[Self]()[].tape
        var id = t._handle(Int(py=v))
        if not t.has_grad(id):
            return PythonObject(None)
        return _to_numpy(_wide(t.grad(id)))

    @staticmethod
    def has_grad(py_self: PythonObject, v: PythonObject) raises -> PythonObject:
        ref t = py_self.downcast_value_ptr[Self]()[].tape
        return PythonObject(t.has_grad(t._handle(Int(py=v))))

    @staticmethod
    def shape(py_self: PythonObject, v: PythonObject) raises -> PythonObject:
        ref t = py_self.downcast_value_ptr[Self]()[].tape
        return _shape(t.shape(t._handle(Int(py=v))))

    @staticmethod
    def item(py_self: PythonObject, v: PythonObject) raises -> PythonObject:
        ref t = py_self.downcast_value_ptr[Self]()[].tape
        var id = _readable(t, v, "Value.item")
        if t[id].size != 1:
            raise Error(
                "Value.item: ", t.name(id), " has ", t[id].size, " elements"
            )
        return PythonObject(t[id].cpu().load(0).cast[DType.float64]())

    @staticmethod
    def retain(py_self: PythonObject, v: PythonObject) raises -> PythonObject:
        ref t = py_self.downcast_value_ptr[Self]()[].tape
        t.retain(t._handle(Int(py=v)))
        return PythonObject(None)

    @staticmethod
    def summary(py_self: PythonObject) raises -> PythonObject:
        return PythonObject(py_self.downcast_value_ptr[Self]()[].tape.summary())

    @staticmethod
    def memory(py_self: PythonObject) raises -> PythonObject:
        """(value_bytes, kept_bytes, grad_bytes, peak_bytes)."""
        ref t = py_self.downcast_value_ptr[Self]()[].tape
        return Python.tuple(
            t.value_bytes(), t.kept_bytes(), t.grad_bytes(), t.peak_bytes()
        )

    @staticmethod
    def size(py_self: PythonObject) raises -> PythonObject:
        return PythonObject(len(py_self.downcast_value_ptr[Self]()[].tape))


# --------------------------------------------------------------------------- #
# Optimizers
# --------------------------------------------------------------------------- #


def _clip_norm(
    params: PythonObject, limit: PythonObject
) raises -> PythonObject:
    return PythonObject(
        alloc=PyTensor(
            nn_utils.clip_grad_norm_[F32](
                _param_list(params), Float64(py=limit)
            )
        )
    )


def _clip_value(
    params: PythonObject, limit: PythonObject
) raises -> PythonObject:
    nn_utils.clip_grad_value_[F32](_param_list(params), Float64(py=limit))
    return PythonObject(None)


def _adam_rows(
    rows: PythonObject, mut exact: List[Float64], mut flags: List[Bool]
) raises:
    """Append the Python floats of (lr, beta1, beta2, eps, weight_decay,
    decoupled) rows, from which Adam computes its scalars as torch does."""
    for row in rows:
        for c in range(5):
            exact.append(Float64(py=row[c]))
        flags.append(Bool(py=row[5]))


def _sgd_rows(
    rows: PythonObject, mut values: List[Float32], mut flags: List[Bool]
) raises:
    """Append the settings rows of (lr, momentum, dampening, weight_decay,
    nesterov) tuples. 1 - dampening comes from the Python float and is
    rounded once, as torch does."""
    for row in rows:
        var dampening = Float64(py=row[2])
        var group = SGDGroup[F32](
            lr=Float32(Float64(py=row[0])),
            momentum=Float32(Float64(py=row[1])),
            dampening=Float32(dampening),
            weight_decay=Float32(Float64(py=row[3])),
            nesterov=Bool(py=row[4]),
        )
        var values_row = group._row()
        values_row[_SGD_KEEP] = Float32(1 - dampening)
        values.extend(values_row^)
        flags.append(group.nesterov)


def _rmsprop_rows(
    rows: PythonObject, mut values: List[Float32], mut flags: List[Bool]
) raises:
    """Append the settings rows of (lr, alpha, eps, weight_decay, momentum,
    centered) tuples. 1 - alpha comes from the Python float and is rounded
    once, as torch does."""
    for row in rows:
        var alpha = Float64(py=row[1])
        var group = RMSpropGroup[F32](
            lr=Float32(Float64(py=row[0])),
            alpha=Float32(alpha),
            eps=Float32(Float64(py=row[2])),
            weight_decay=Float32(Float64(py=row[3])),
            momentum=Float32(Float64(py=row[4])),
            centered=Bool(py=row[5]),
        )
        var values_row = group._row()
        values_row[_RMS_KEEP] = Float32(1 - alpha)
        values.extend(values_row^)
        flags.append(group.centered)


def _snapshot(state: OptimizerState[F32]) raises -> PythonObject:
    """[steps], then for each parameter its present buffers in the order
    of `state.names`."""
    var steps = Python.list()
    for step in state.steps:
        steps.append(step)
    var out = Python.list(steps)
    for i in range(len(state.shapes)):
        for ref name in state.names:
            if state.has_buffer(name, i):
                out.append(_to_numpy(state.buffer(name, i)))
    return out


def _rates_from_rows(rows: PythonObject) raises -> List[Float64]:
    var rates = List[Float64]()
    for row in rows:
        rates.append(Float64(py=row[0]))
    return rates^


trait _PyOptimizer(Deinitable, Movable, Writable):
    comptime Native: _Schedulable

    def _native(ref self) -> ref[self] Self.Native:
        ...

    @staticmethod
    def set_lr(
        py_self: PythonObject, rate: PythonObject
    ) raises -> PythonObject:
        py_self.downcast_value_ptr[Self]()[]._native()._broadcast(
            Float64(py=rate)
        )
        return PythonObject(None)

    @staticmethod
    def set_group_lr(
        py_self: PythonObject, index: PythonObject, rate: PythonObject
    ) raises -> PythonObject:
        py_self.downcast_value_ptr[Self]()[]._native().set_group_lr_exact(
            Int(py=index), Float64(py=rate)
        )
        return PythonObject(None)

    @staticmethod
    def scale_lr(
        py_self: PythonObject, factor: PythonObject
    ) raises -> PythonObject:
        py_self.downcast_value_ptr[Self]()[]._native().scale_lr(
            Float64(py=factor)
        )
        return PythonObject(None)

    @staticmethod
    def rates(py_self: PythonObject) raises -> PythonObject:
        ref opt = py_self.downcast_value_ptr[Self]()[]._native()
        var result = Python.list()
        for rate in opt._rates():
            result.append(rate)
        return result

    @staticmethod
    def schedule(
        py_self: PythonObject, rates: PythonObject, momentum: PythonObject
    ) raises -> PythonObject:
        ref opt = py_self.downcast_value_ptr[Self]()[]._native()
        var values = List[Float64]()
        var factors = List[Float64]()
        for rate in rates:
            values.append(Float64(py=rate))
        for m in momentum:
            factors.append(Float64(py=m))
        opt._set_rates(values, factors, ArcPointer(Int(0)))
        return PythonObject(None)

    @staticmethod
    def incomplete(py_self: PythonObject) raises -> PythonObject:
        ref opt = py_self.downcast_value_ptr[Self]()[]._native()
        return PythonObject(Bool(opt._table().pending))

    @staticmethod
    def recover(py_self: PythonObject) raises -> PythonObject:
        ref opt = py_self.downcast_value_ptr[Self]()[]._native()
        var owner = opt._table().pending_owner
        opt._recover(owner)
        return PythonObject(None)

    @staticmethod
    def fail_after(
        py_self: PythonObject, n: PythonObject
    ) raises -> PythonObject:
        ref opt = py_self.downcast_value_ptr[Self]()[]._native()
        opt._table()._fail_after = Int(py=n)
        return PythonObject(None)


struct PySGD(_PyOptimizer):
    comptime Native = SGD[F32]
    var opt: Self.Native

    def _native(ref self) -> ref[self] Self.Native:
        return Pointer(to=self.opt).unsafe_origin_cast[origin_of(self)]()[]

    def __init__(out self, var opt: SGD[F32]):
        self.opt = opt^

    @staticmethod
    def snapshot(py_self: PythonObject) raises -> PythonObject:
        """[steps], then the buffers that are present, in parameter order."""
        return _snapshot(py_self.downcast_value_ptr[Self]()[].opt.state_dict())

    @staticmethod
    def restore(
        py_self: PythonObject,
        sizes: PythonObject,
        rows: PythonObject,
        steps: PythonObject,
        buffers: PythonObject,
    ) raises -> PythonObject:
        """Rows as in `set_groups`; a momentum buffer or None for each
        parameter."""
        ref opt = py_self.downcast_value_ptr[Self]()[].opt
        var state = OptimizerState[F32](
            opt.params, kind=OptimizerState[F32].SGD
        )
        state.group_sizes = _ints(sizes)
        _sgd_rows(rows, state.settings, state.flags)
        var rates = _rates_from_rows(rows)
        state.steps = _ints(steps)
        for i in range(len(opt.params)):
            if not (buffers[i] is None):
                state.set_buffer(
                    "momentum_buffer", i, from_numpy[F32](buffers[i])
                )
        opt.load_state_dict(state)
        opt._groups.rates = rates^
        return PythonObject(None)

    @staticmethod
    def set_group(
        py_self: PythonObject, index: PythonObject, row: PythonObject
    ) raises -> PythonObject:
        var values = List[Float32]()
        var flags = List[Bool]()
        _sgd_rows(Python.list(row), values, flags)
        py_self.downcast_value_ptr[Self]()[].opt._set_row_exact(
            Int(py=index), values, flags, [], [], Float64(py=row[0])
        )
        return PythonObject(None)

    def write_to(self, mut writer: Some[Writer]):
        writer.write("SGD")

    def write_repr_to(self, mut writer: Some[Writer]):
        writer.write("SGD")

    @staticmethod
    def step(py_self: PythonObject) raises -> PythonObject:
        py_self.downcast_value_ptr[Self]()[].opt.step()
        return PythonObject(None)

    @staticmethod
    def zero_grad(py_self: PythonObject) raises -> PythonObject:
        py_self.downcast_value_ptr[Self]()[].opt.zero_grad()
        return PythonObject(None)


struct PyAdam(_PyOptimizer):
    comptime Native = Adam[F32]
    var opt: Self.Native

    def _native(ref self) -> ref[self] Self.Native:
        return Pointer(to=self.opt).unsafe_origin_cast[origin_of(self)]()[]

    def __init__(out self, var opt: Adam[F32]):
        self.opt = opt^

    @staticmethod
    def snapshot(py_self: PythonObject) raises -> PythonObject:
        """[steps, exp_avg.0, exp_avg_sq.0, exp_avg.1, ...]."""
        return _snapshot(py_self.downcast_value_ptr[Self]()[].opt.state_dict())

    @staticmethod
    def restore(
        py_self: PythonObject,
        sizes: PythonObject,
        rows: PythonObject,
        steps: PythonObject,
        moments: PythonObject,
    ) raises -> PythonObject:
        """Rows as in `adam`; moments as `snapshot` returns them."""
        ref opt = py_self.downcast_value_ptr[Self]()[].opt
        var state = OptimizerState[F32](
            opt.params, kind=OptimizerState[F32].ADAM
        )
        state.group_sizes = _ints(sizes)
        _adam_rows(rows, state.exact, state.flags)
        for g in range(len(state.flags)):
            state.settings.extend(_adam_row[F32](state.exact, 5 * g))
        state.steps = _ints(steps)
        for i in range(len(opt.params)):
            state.set_buffer("exp_avg", i, from_numpy[F32](moments[2 * i]))
            state.set_buffer(
                "exp_avg_sq", i, from_numpy[F32](moments[2 * i + 1])
            )
        opt.load_state_dict(state)
        return PythonObject(None)

    def write_to(self, mut writer: Some[Writer]):
        writer.write("Adam")

    def write_repr_to(self, mut writer: Some[Writer]):
        writer.write("Adam")

    @staticmethod
    def set_group(
        py_self: PythonObject, index: PythonObject, row: PythonObject
    ) raises -> PythonObject:
        var exact = List[Float64]()
        var flags = List[Bool]()
        _adam_rows(Python.list(row), exact, flags)
        py_self.downcast_value_ptr[Self]()[].opt._set_group_exact(
            Int(py=index), exact, flags[0]
        )
        return PythonObject(None)

    @staticmethod
    def step(py_self: PythonObject) raises -> PythonObject:
        py_self.downcast_value_ptr[Self]()[].opt.step()
        return PythonObject(None)

    @staticmethod
    def zero_grad(py_self: PythonObject) raises -> PythonObject:
        py_self.downcast_value_ptr[Self]()[].opt.zero_grad()
        return PythonObject(None)


struct PyRMSprop(_PyOptimizer):
    comptime Native = RMSprop[F32]
    var opt: Self.Native

    def _native(ref self) -> ref[self] Self.Native:
        return Pointer(to=self.opt).unsafe_origin_cast[origin_of(self)]()[]

    def __init__(out self, var opt: RMSprop[F32]):
        self.opt = opt^

    @staticmethod
    def snapshot(py_self: PythonObject) raises -> PythonObject:
        """[steps], then the buffers that are present, in parameter order."""
        return _snapshot(py_self.downcast_value_ptr[Self]()[].opt.state_dict())

    @staticmethod
    def restore(
        py_self: PythonObject,
        sizes: PythonObject,
        rows: PythonObject,
        steps: PythonObject,
        buffers: PythonObject,
    ) raises -> PythonObject:
        """Rows as in `rmsprop`; for each parameter a (square_avg,
        momentum_buffer, grad_avg) tuple, None for an absent buffer."""
        ref opt = py_self.downcast_value_ptr[Self]()[].opt
        var state = OptimizerState[F32](
            opt.params, kind=OptimizerState[F32].RMSPROP
        )
        state.group_sizes = _ints(sizes)
        _rmsprop_rows(rows, state.settings, state.flags)
        var rates = _rates_from_rows(rows)
        state.steps = _ints(steps)
        var names = state.names.copy()
        for i in range(len(opt.params)):
            for k in range(len(names)):
                var x = buffers[i][k]
                if not (x is None):
                    state.set_buffer(names[k], i, from_numpy[F32](x))
        opt.load_state_dict(state)
        opt._groups.rates = rates^
        return PythonObject(None)

    @staticmethod
    def set_group(
        py_self: PythonObject, index: PythonObject, row: PythonObject
    ) raises -> PythonObject:
        var values = List[Float32]()
        var flags = List[Bool]()
        _rmsprop_rows(Python.list(row), values, flags)
        py_self.downcast_value_ptr[Self]()[].opt._set_row_exact(
            Int(py=index), values, flags, [], [], Float64(py=row[0])
        )
        return PythonObject(None)

    def write_to(self, mut writer: Some[Writer]):
        writer.write("RMSprop")

    def write_repr_to(self, mut writer: Some[Writer]):
        writer.write("RMSprop")

    @staticmethod
    def step(py_self: PythonObject) raises -> PythonObject:
        py_self.downcast_value_ptr[Self]()[].opt.step()
        return PythonObject(None)

    @staticmethod
    def zero_grad(py_self: PythonObject) raises -> PythonObject:
        py_self.downcast_value_ptr[Self]()[].opt.zero_grad()
        return PythonObject(None)


def sgd(
    params: PythonObject, sizes: PythonObject, rows: PythonObject
) raises -> PythonObject:
    """SGD over a list of Parameter objects in consecutive groups of
    `sizes`, with rows of (lr, momentum, dampening, weight_decay,
    nesterov)."""
    var values = List[Float32]()
    var flags = List[Bool]()
    _sgd_rows(rows, values, flags)
    var opt = SGD[F32]._from_rows(
        _param_list(params), _ints(sizes), values, flags
    )
    opt._groups.rates = _rates_from_rows(rows)
    return PythonObject(alloc=PySGD(opt^))


def adam(
    params: PythonObject, sizes: PythonObject, rows: PythonObject
) raises -> PythonObject:
    """Adam over a list of Parameter objects in consecutive groups of
    `sizes`, with rows of (lr, beta1, beta2, eps, weight_decay,
    decoupled_weight_decay)."""
    var exact = List[Float64]()
    var flags = List[Bool]()
    _adam_rows(rows, exact, flags)
    return PythonObject(
        alloc=PyAdam(
            Adam[F32]._from_exact(
                _param_list(params), _ints(sizes), exact, flags
            )
        )
    )


def rmsprop(
    params: PythonObject, sizes: PythonObject, rows: PythonObject
) raises -> PythonObject:
    """RMSprop over a list of Parameter objects in consecutive groups of
    `sizes`, with rows of (lr, alpha, eps, weight_decay, momentum,
    centered)."""
    var values = List[Float32]()
    var flags = List[Bool]()
    _rmsprop_rows(rows, values, flags)
    var opt = RMSprop[F32]._from_rows(
        _param_list(params), _ints(sizes), values, flags
    )
    opt._groups.rates = _rates_from_rows(rows)
    return PythonObject(alloc=PyRMSprop(opt^))


def _adagrad_rows(
    rows: PythonObject,
    mut values: List[Float32],
    mut host: List[Float32],
    mut exact: List[Float64],
) raises:
    """Append the settings of (lr, lr_decay, weight_decay, eps,
    initial_accumulator_value) rows: each rounded once, and lr and lr_decay
    also as the Python floats, from which each step computes its learning
    rate as torch does."""
    for row in rows:
        var lr = Float64(py=row[0])
        var lr_decay = Float64(py=row[1])
        var group = AdagradGroup[F32](
            lr=Float32(lr),
            lr_decay=Float32(lr_decay),
            weight_decay=Float32(Float64(py=row[2])),
            eps=Float32(Float64(py=row[3])),
            initial_accumulator_value=Float32(Float64(py=row[4])),
        )
        values.extend(group._row())
        host.extend(group._host())
        exact.append(lr)
        exact.append(lr_decay)


struct PyAdagrad(_PyOptimizer):
    comptime Native = Adagrad[F32]
    var opt: Self.Native

    def _native(ref self) -> ref[self] Self.Native:
        return Pointer(to=self.opt).unsafe_origin_cast[origin_of(self)]()[]

    def __init__(out self, var opt: Adagrad[F32]):
        self.opt = opt^

    @staticmethod
    def snapshot(py_self: PythonObject) raises -> PythonObject:
        """[steps, sum.0, sum.1, ...]."""
        return _snapshot(py_self.downcast_value_ptr[Self]()[].opt.state_dict())

    @staticmethod
    def restore(
        py_self: PythonObject,
        sizes: PythonObject,
        rows: PythonObject,
        steps: PythonObject,
        sums: PythonObject,
    ) raises -> PythonObject:
        """Rows as in `adagrad`; a sum for each parameter."""
        ref opt = py_self.downcast_value_ptr[Self]()[].opt
        var state = OptimizerState[F32](
            opt.params, kind=OptimizerState[F32].ADAGRAD
        )
        state.group_sizes = _ints(sizes)
        _adagrad_rows(rows, state.settings, state.host, state.exact)
        state.steps = _ints(steps)
        for i in range(len(opt.params)):
            state.set_buffer("sum", i, from_numpy[F32](sums[i]))
        opt.load_state_dict(state)
        return PythonObject(None)

    @staticmethod
    def set_group(
        py_self: PythonObject, index: PythonObject, row: PythonObject
    ) raises -> PythonObject:
        var values = List[Float32]()
        var host = List[Float32]()
        var exact = List[Float64]()
        _adagrad_rows(Python.list(row), values, host, exact)
        py_self.downcast_value_ptr[Self]()[].opt._set_row_exact(
            Int(py=index), values, [], host, exact, exact[0]
        )
        return PythonObject(None)

    def write_to(self, mut writer: Some[Writer]):
        writer.write("Adagrad")

    def write_repr_to(self, mut writer: Some[Writer]):
        writer.write("Adagrad")

    @staticmethod
    def step(py_self: PythonObject) raises -> PythonObject:
        py_self.downcast_value_ptr[Self]()[].opt.step()
        return PythonObject(None)

    @staticmethod
    def zero_grad(py_self: PythonObject) raises -> PythonObject:
        py_self.downcast_value_ptr[Self]()[].opt.zero_grad()
        return PythonObject(None)


def adagrad(
    params: PythonObject, sizes: PythonObject, rows: PythonObject
) raises -> PythonObject:
    """Adagrad over a list of Parameter objects in consecutive groups of
    `sizes`, with rows of (lr, lr_decay, weight_decay, eps,
    initial_accumulator_value)."""
    var values = List[Float32]()
    var host = List[Float32]()
    var exact = List[Float64]()
    _adagrad_rows(rows, values, host, exact)
    return PythonObject(
        alloc=PyAdagrad(
            Adagrad[F32]._from_rows(
                _param_list(params), _ints(sizes), values, host, exact
            )
        )
    )
