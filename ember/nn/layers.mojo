"""Layers without parameters: activations, pooling and flattening.

They let a model be a list of layers, as in `Sequential`. Each one has the
`__call__(tape, x)` of the `Module` trait and a `forward(tensor)` for use
without a tape.
"""

from ember.autograd import (
    elu,
    gelu,
    leaky_relu,
    max_pool2d,
    relu,
    relu_,
    reshape,
    sigmoid,
    silu,
    softplus,
    tanh,
)
from ember.autograd.tape import Tape, Value
from ember.nn.module import Module, _check_tape
from ember.nn.param import ParamRef
from ember.ops.activation import relu as relu_eager
from ember.ops.activation import sigmoid as sigmoid_eager
from ember.ops.activation import tanh as tanh_eager
from ember.ops.conv import max_pool2d as max_pool2d_eager
from ember.ops.elu import _check_elu
from ember.ops.elu import elu as elu_eager
from ember.ops.gelu import _check_gelu
from ember.ops.gelu import gelu as gelu_eager
from ember.ops.leaky_relu import _check_leaky_relu
from ember.ops.leaky_relu import leaky_relu as leaky_relu_eager
from ember.ops.silu import silu as silu_eager
from ember.ops.softplus import _check_softplus
from ember.ops.softplus import softplus as softplus_eager
from ember.tensor import Tensor


struct ReLU[dtype_: DType](Copyable, Module, Writable):
    """The ReLU activation max(0, x), as `torch.nn.ReLU`.

    Parameters:
        dtype_: The element type.
    """

    comptime dtype = Self.dtype_
    """The element type."""

    var inplace: Bool
    """If True, the layer overwrites its input on a tape (`relu_`)."""

    var training: Bool
    """Whether the module is in training mode."""

    def train(mut self, mode: Bool = True):
        """Set the training flag independently of gradient recording.

        Args:
            mode: False for evaluation.
        """
        self.training = mode

    def eval(mut self):
        """Switch to evaluation mode."""
        self.train(False)

    def __init__(out self, *, inplace: Bool = False):
        """Create the layer.

        Args:
            inplace: If True, use `relu_` on a tape. It saves the memory of
                one activation, and refuses inputs that other operations
                still read.
        """
        self.training = True
        self.inplace = inplace

    def __call__[
        d: DType, //
    ](self, mut tape: Tape[d], x: Value) raises -> Value:
        """Apply the layer on a tape.

        Parameters:
            d: The element type of the tape.

        Args:
            tape: The tape.
            x: The input.

        Returns:
            The output.

        Raises:
            An error for an unsupported tape type, or if `inplace` is True and
            `relu_` refuses `x`.
        """
        _check_tape[Self.dtype, d]("ReLU")
        if self.inplace:
            return relu_(tape, x)
        return relu(tape, x)

    def forward(self, input: Tensor[Self.dtype]) raises -> Tensor[Self.dtype]:
        """Apply the layer without a tape.

        Args:
            input: The input.

        Returns:
            A new tensor.

        Raises:
            An error for a non-contiguous input or a failed device operation.
        """
        return relu_eager(input)

    def parameters(self) -> List[ParamRef[Self.dtype]]:
        """The layer has no parameters.

        Returns:
            An empty list.
        """
        return List[ParamRef[Self.dtype]]()

    def write_to(self, mut writer: Some[Writer]):
        """Write the layer as text.

        Args:
            writer: The destination.
        """
        writer.write("ReLU(inplace=True)" if self.inplace else "ReLU()")


struct Sigmoid[dtype_: DType](Copyable, Defaultable, Module, Writable):
    """The sigmoid activation 1 / (1 + exp(-x)), as `torch.nn.Sigmoid`.

    Parameters:
        dtype_: The element type.
    """

    comptime dtype = Self.dtype_
    """The element type."""

    var training: Bool
    """Whether the module is in training mode."""

    def train(mut self, mode: Bool = True):
        """Set the training flag independently of gradient recording.

        Args:
            mode: False for evaluation.
        """
        self.training = mode

    def eval(mut self):
        """Switch to evaluation mode."""
        self.train(False)

    def __init__(out self):
        """Create the layer."""
        self.training = True

    def __call__[
        d: DType, //
    ](self, mut tape: Tape[d], x: Value) raises -> Value:
        """Apply the layer on a tape.

        Parameters:
            d: The element type of the tape.

        Args:
            tape: The tape.
            x: The input.

        Returns:
            The output.

        Raises:
            An error for an unsupported tape type, or if `x` is not on the tape.
        """
        _check_tape[Self.dtype, d]("Sigmoid")
        return sigmoid(tape, x)

    def forward(self, input: Tensor[Self.dtype]) raises -> Tensor[Self.dtype]:
        """Apply the layer without a tape.

        Args:
            input: The input.

        Returns:
            A new tensor.

        Raises:
            An error for a non-contiguous input or a failed device operation.
        """
        return sigmoid_eager(input)

    def parameters(self) -> List[ParamRef[Self.dtype]]:
        """The layer has no parameters.

        Returns:
            An empty list.
        """
        return List[ParamRef[Self.dtype]]()

    def write_to(self, mut writer: Some[Writer]):
        """Write the layer as text.

        Args:
            writer: The destination.
        """
        writer.write("Sigmoid()")


struct Tanh[dtype_: DType](Copyable, Defaultable, Module, Writable):
    """The tanh activation, as `torch.nn.Tanh`.

    Parameters:
        dtype_: The element type.
    """

    comptime dtype = Self.dtype_
    """The element type."""

    var training: Bool
    """Whether the module is in training mode."""

    def train(mut self, mode: Bool = True):
        """Set the training flag independently of gradient recording.

        Args:
            mode: False for evaluation.
        """
        self.training = mode

    def eval(mut self):
        """Switch to evaluation mode."""
        self.train(False)

    def __init__(out self):
        """Create the layer."""
        self.training = True

    def __call__[
        d: DType, //
    ](self, mut tape: Tape[d], x: Value) raises -> Value:
        """Apply the layer on a tape.

        Parameters:
            d: The element type of the tape.

        Args:
            tape: The tape.
            x: The input.

        Returns:
            The output.

        Raises:
            An error for an unsupported tape type, or if `x` is not on the tape.
        """
        _check_tape[Self.dtype, d]("Tanh")
        return tanh(tape, x)

    def forward(self, input: Tensor[Self.dtype]) raises -> Tensor[Self.dtype]:
        """Apply the layer without a tape.

        Args:
            input: The input.

        Returns:
            A new tensor.

        Raises:
            An error for a non-contiguous input or a failed device operation.
        """
        return tanh_eager(input)

    def parameters(self) -> List[ParamRef[Self.dtype]]:
        """The layer has no parameters.

        Returns:
            An empty list.
        """
        return List[ParamRef[Self.dtype]]()

    def write_to(self, mut writer: Some[Writer]):
        """Write the layer as text.

        Args:
            writer: The destination.
        """
        writer.write("Tanh()")


struct GELU[dtype_: DType](Copyable, Module, Writable):
    """The GELU activation, as `torch.nn.GELU`.

    Parameters:
        dtype_: The element type.
    """

    comptime dtype = Self.dtype_
    """The element type."""

    var approximate: String
    """`"none"` for the exact form, `"tanh"` for the tanh approximation."""

    var training: Bool
    """Whether the module is in training mode."""

    def train(mut self, mode: Bool = True):
        """Set the training flag independently of gradient recording.

        Args:
            mode: False for evaluation.
        """
        self.training = mode

    def eval(mut self):
        """Switch to evaluation mode."""
        self.train(False)

    def __init__(out self, *, approximate: String = "none") raises:
        """Create the layer.

        Args:
            approximate: `"none"` for the exact form, `"tanh"` for the tanh
                approximation.

        Raises:
            An error for another `approximate`.
        """
        _check_gelu(approximate)
        self.approximate = approximate
        self.training = True

    def __call__[
        d: DType, //
    ](self, mut tape: Tape[d], x: Value) raises -> Value:
        """Apply the layer on a tape.

        Parameters:
            d: The element type of the tape.

        Args:
            tape: The tape.
            x: The input.

        Returns:
            The output.

        Raises:
            An error for an unsupported tape type, or if `x` is not on the tape.
        """
        _check_tape[Self.dtype, d]("GELU")
        return gelu(tape, x, approximate=self.approximate)

    def forward(self, input: Tensor[Self.dtype]) raises -> Tensor[Self.dtype]:
        """Apply the layer without a tape.

        Args:
            input: The input.

        Returns:
            A new tensor.

        Raises:
            An error if a device operation fails.
        """
        return gelu_eager(input, approximate=self.approximate)

    def parameters(self) -> List[ParamRef[Self.dtype]]:
        """The layer has no parameters.

        Returns:
            An empty list.
        """
        return List[ParamRef[Self.dtype]]()

    def write_to(self, mut writer: Some[Writer]):
        """Write the layer as text, e.g. `GELU(approximate='none')`.

        Args:
            writer: The destination.
        """
        writer.write("GELU(approximate='", self.approximate, "')")


struct LeakyReLU[dtype_: DType](Copyable, Module, Writable):
    """The leaky ReLU activation, as `torch.nn.LeakyReLU`.

    Parameters:
        dtype_: The element type.
    """

    comptime dtype = Self.dtype_
    """The element type."""

    var negative_slope: Float64
    """The multiplier for inputs that are not positive."""

    var training: Bool
    """Whether the module is in training mode."""

    def train(mut self, mode: Bool = True):
        """Set the training flag independently of gradient recording.

        Args:
            mode: False for evaluation.
        """
        self.training = mode

    def eval(mut self):
        """Switch to evaluation mode."""
        self.train(False)

    def __init__(out self, *, negative_slope: Float64 = 0.01) raises:
        """Create the layer.

        Args:
            negative_slope: The multiplier for inputs that are not positive,
                finite in float32.

        Raises:
            An error for a slope that is not finite in float32.
        """
        _check_leaky_relu(negative_slope)
        self.negative_slope = negative_slope
        self.training = True

    def __call__[
        d: DType, //
    ](self, mut tape: Tape[d], x: Value) raises -> Value:
        """Apply the layer on a tape.

        Parameters:
            d: The element type of the tape.

        Args:
            tape: The tape.
            x: The input.

        Returns:
            The output.

        Raises:
            An error for an unsupported tape type, or if `x` is not on the tape.
        """
        _check_tape[Self.dtype, d]("LeakyReLU")
        return leaky_relu(tape, x, negative_slope=self.negative_slope)

    def forward(self, input: Tensor[Self.dtype]) raises -> Tensor[Self.dtype]:
        """Apply the layer without a tape.

        Args:
            input: The input.

        Returns:
            A new tensor.

        Raises:
            An error if a device operation fails.
        """
        return leaky_relu_eager(input, negative_slope=self.negative_slope)

    def parameters(self) -> List[ParamRef[Self.dtype]]:
        """The layer has no parameters.

        Returns:
            An empty list.
        """
        return List[ParamRef[Self.dtype]]()

    def write_to(self, mut writer: Some[Writer]):
        """Write the layer as text, e.g. `LeakyReLU(negative_slope=0.01)`.

        Args:
            writer: The destination.
        """
        writer.write("LeakyReLU(negative_slope=", self.negative_slope, ")")


struct SiLU[dtype_: DType](Copyable, Defaultable, Module, Writable):
    """The SiLU activation x * sigmoid(x), as `torch.nn.SiLU`.

    Parameters:
        dtype_: The element type.
    """

    comptime dtype = Self.dtype_
    """The element type."""

    var training: Bool
    """Whether the module is in training mode."""

    def train(mut self, mode: Bool = True):
        """Set the training flag independently of gradient recording.

        Args:
            mode: False for evaluation.
        """
        self.training = mode

    def eval(mut self):
        """Switch to evaluation mode."""
        self.train(False)

    def __init__(out self):
        """Create the layer."""
        self.training = True

    def __call__[
        d: DType, //
    ](self, mut tape: Tape[d], x: Value) raises -> Value:
        """Apply the layer on a tape.

        Parameters:
            d: The element type of the tape.

        Args:
            tape: The tape.
            x: The input.

        Returns:
            The output.

        Raises:
            An error for an unsupported tape type, or if `x` is not on the tape.
        """
        _check_tape[Self.dtype, d]("SiLU")
        return silu(tape, x)

    def forward(self, input: Tensor[Self.dtype]) raises -> Tensor[Self.dtype]:
        """Apply the layer without a tape.

        Args:
            input: The input.

        Returns:
            A new tensor.

        Raises:
            An error if a device operation fails.
        """
        return silu_eager(input)

    def parameters(self) -> List[ParamRef[Self.dtype]]:
        """The layer has no parameters.

        Returns:
            An empty list.
        """
        return List[ParamRef[Self.dtype]]()

    def write_to(self, mut writer: Some[Writer]):
        """Write the layer as text.

        Args:
            writer: The destination.
        """
        writer.write("SiLU()")


struct ELU[dtype_: DType](Copyable, Module, Writable):
    """The exponential linear unit, as `torch.nn.ELU`.

    Parameters:
        dtype_: The element type.
    """

    comptime dtype = Self.dtype_
    """The element type."""

    var alpha: Float64
    """The scale of the curve for negative inputs."""

    var training: Bool
    """Whether the module is in training mode."""

    def train(mut self, mode: Bool = True):
        """Set the training flag independently of gradient recording.

        Args:
            mode: False for evaluation.
        """
        self.training = mode

    def eval(mut self):
        """Switch to evaluation mode."""
        self.train(False)

    def __init__(out self, *, alpha: Float64 = 1.0) raises:
        """Create the layer.

        Args:
            alpha: The scale of the curve for negative inputs, finite in
                float32.

        Raises:
            An error for an `alpha` that is not finite in float32.
        """
        _check_elu(alpha)
        self.alpha = alpha
        self.training = True

    def __call__[
        d: DType, //
    ](self, mut tape: Tape[d], x: Value) raises -> Value:
        """Apply the layer on a tape.

        Parameters:
            d: The element type of the tape.

        Args:
            tape: The tape.
            x: The input.

        Returns:
            The output.

        Raises:
            An error for an unsupported tape type, or if `x` is not on the tape.
        """
        _check_tape[Self.dtype, d]("ELU")
        return elu(tape, x, alpha=self.alpha)

    def forward(self, input: Tensor[Self.dtype]) raises -> Tensor[Self.dtype]:
        """Apply the layer without a tape.

        Args:
            input: The input.

        Returns:
            A new tensor.

        Raises:
            An error if a device operation fails.
        """
        return elu_eager(input, alpha=self.alpha)

    def parameters(self) -> List[ParamRef[Self.dtype]]:
        """The layer has no parameters.

        Returns:
            An empty list.
        """
        return List[ParamRef[Self.dtype]]()

    def write_to(self, mut writer: Some[Writer]):
        """Write the layer as text, e.g. `ELU(alpha=1.0)`.

        Args:
            writer: The destination.
        """
        writer.write("ELU(alpha=", self.alpha, ")")


struct Softplus[dtype_: DType](Copyable, Module, Writable):
    """The smooth ReLU log(1 + exp(beta * x)) / beta, as `torch.nn.Softplus`.

    Parameters:
        dtype_: The element type.
    """

    comptime dtype = Self.dtype_
    """The element type."""

    var beta: Float64
    """The sharpness of the curve."""

    var threshold: Float64
    """The value of `beta * x` above which the output is the input."""

    var training: Bool
    """Whether the module is in training mode."""

    def train(mut self, mode: Bool = True):
        """Set the training flag independently of gradient recording.

        Args:
            mode: False for evaluation.
        """
        self.training = mode

    def eval(mut self):
        """Switch to evaluation mode."""
        self.train(False)

    def __init__(
        out self, *, beta: Float64 = 1.0, threshold: Float64 = 20.0
    ) raises:
        """Create the layer.

        Args:
            beta: The sharpness of the curve, finite and positive in float32.
            threshold: The value of `beta * x` above which the output is
                the input, finite in float32.

        Raises:
            An error for a value outside these ranges.
        """
        _check_softplus(beta, threshold)
        self.beta = beta
        self.threshold = threshold
        self.training = True

    def __call__[
        d: DType, //
    ](self, mut tape: Tape[d], x: Value) raises -> Value:
        """Apply the layer on a tape.

        Parameters:
            d: The element type of the tape.

        Args:
            tape: The tape.
            x: The input.

        Returns:
            The output.

        Raises:
            An error for an unsupported tape type, or if `x` is not on the tape.
        """
        _check_tape[Self.dtype, d]("Softplus")
        return softplus(tape, x, beta=self.beta, threshold=self.threshold)

    def forward(self, input: Tensor[Self.dtype]) raises -> Tensor[Self.dtype]:
        """Apply the layer without a tape.

        Args:
            input: The input.

        Returns:
            A new tensor.

        Raises:
            An error if a device operation fails.
        """
        return softplus_eager(input, beta=self.beta, threshold=self.threshold)

    def parameters(self) -> List[ParamRef[Self.dtype]]:
        """The layer has no parameters.

        Returns:
            An empty list.
        """
        return List[ParamRef[Self.dtype]]()

    def write_to(self, mut writer: Some[Writer]):
        """Write the layer as text, e.g. `Softplus(beta=1.0, threshold=20.0)`.

        Args:
            writer: The destination.
        """
        writer.write(
            "Softplus(beta=", self.beta, ", threshold=", self.threshold, ")"
        )


struct MaxPool2d[dtype_: DType](Copyable, Module, Writable):
    """Max pooling over square windows of NCHW images, as
    `torch.nn.MaxPool2d` without padding.

    Parameters:
        dtype_: The element type.
    """

    comptime dtype = Self.dtype_
    """The element type."""

    var kernel: Int
    """The height and width of each window."""
    var stride: Int
    """The step between windows."""

    var training: Bool
    """Whether the module is in training mode."""

    def train(mut self, mode: Bool = True):
        """Set the training flag independently of gradient recording.

        Args:
            mode: False for evaluation.
        """
        self.training = mode

    def eval(mut self):
        """Switch to evaluation mode."""
        self.train(False)

    def __init__(out self, kernel: Int, stride: Int = 0) raises:
        """Create the layer.

        Args:
            kernel: The height and width of each window.
            stride: The step between windows; 0 means `kernel`.

        Raises:
            An error for a non-positive kernel or negative stride.
        """
        if kernel <= 0 or stride < 0:
            raise Error("max_pool2d: invalid kernel or stride")
        self.training = True
        self.kernel = kernel
        self.stride = stride if stride > 0 else kernel

    def __call__[
        d: DType, //
    ](self, mut tape: Tape[d], x: Value) raises -> Value:
        """Apply the layer on a tape.

        Parameters:
            d: The element type of the tape.

        Args:
            tape: The tape.
            x: The input, [batch, channels, height, width].

        Returns:
            The output, [batch, channels, out_h, out_w].

        Raises:
            An error for an unsupported tape type, or if `x` is not 4D or
            smaller than a window.
        """
        _check_tape[Self.dtype, d]("MaxPool2d")
        return max_pool2d(tape, x, self.kernel, self.stride)

    def forward(self, input: Tensor[Self.dtype]) raises -> Tensor[Self.dtype]:
        """Apply the layer without a tape.

        Args:
            input: The input, [batch, channels, height, width].

        Returns:
            A new tensor, [batch, channels, out_h, out_w].

        Raises:
            An error if `input` is not 4D or smaller than a window.
        """
        return max_pool2d_eager(input, self.kernel, self.stride)

    def parameters(self) -> List[ParamRef[Self.dtype]]:
        """The layer has no parameters.

        Returns:
            An empty list.
        """
        return List[ParamRef[Self.dtype]]()

    def write_to(self, mut writer: Some[Writer]):
        """Write the layer as text, e.g. `MaxPool2d(2, stride=2)`.

        Args:
            writer: The destination.
        """
        writer.write("MaxPool2d(", self.kernel, ", stride=", self.stride, ")")


def _flat_shape(shape: List[Int]) raises -> List[Int]:
    if len(shape) == 0:
        raise Error("Flatten: the input has no batch dimension")
    var features = 1
    for i in range(1, len(shape)):
        features *= shape[i]
    return [shape[0], features]


struct Flatten[dtype_: DType](Copyable, Defaultable, Module, Writable):
    """Reshape [batch, ...] to [batch, features], as `torch.nn.Flatten`.

    Parameters:
        dtype_: The element type.
    """

    comptime dtype = Self.dtype_
    """The element type."""

    var training: Bool
    """Whether the module is in training mode."""

    def train(mut self, mode: Bool = True):
        """Set the training flag independently of gradient recording.

        Args:
            mode: False for evaluation.
        """
        self.training = mode

    def eval(mut self):
        """Switch to evaluation mode."""
        self.train(False)

    def __init__(out self):
        """Create the layer."""
        self.training = True

    def __call__[
        d: DType, //
    ](self, mut tape: Tape[d], x: Value) raises -> Value:
        """Apply the layer on a tape.

        Parameters:
            d: The element type of the tape.

        Args:
            tape: The tape.
            x: The input, [batch, ...].

        Returns:
            The output, [batch, features].

        Raises:
            An error for an unsupported tape type, or if `x` has no dimensions.
        """
        _check_tape[Self.dtype, d]("Flatten")
        return reshape(tape, x, _flat_shape(tape.shape(x)))

    def forward(self, input: Tensor[Self.dtype]) raises -> Tensor[Self.dtype]:
        """Apply the layer without a tape.

        Args:
            input: The input, [batch, ...].

        Returns:
            A view of `input` if it is contiguous, else a copy.

        Raises:
            An error if `input` has no dimensions.
        """
        var shape = _flat_shape(input.layout.shape)
        if input.is_contiguous():
            return input.view(shape)
        return input.reshape(shape)

    def parameters(self) -> List[ParamRef[Self.dtype]]:
        """The layer has no parameters.

        Returns:
            An empty list.
        """
        return List[ParamRef[Self.dtype]]()

    def write_to(self, mut writer: Some[Writer]):
        """Write the layer as text.

        Args:
            writer: The destination.
        """
        writer.write("Flatten()")
