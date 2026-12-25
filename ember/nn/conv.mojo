"""The 2D convolution layer `Conv2d`."""

from std.math import sqrt
import std.random as random

from ember.autograd import conv2d
from ember.autograd.tape import Tape, Value
from ember.nn.module import Module, _check_tape, _param, _Transfer
from ember.nn.linear import _on
from ember.nn.param import Parameter, ParamRef
from ember.ops.conv import conv2d as conv2d_eager
from ember.tensor import Device, Tensor


struct Conv2d[dtype_: DType](Module, Writable):
    """2D convolution over NCHW images, as `torch.nn.Conv2d` with square
    kernels.

    `weight` has shape [out_channels, in_channels, kernel, kernel] and
    `bias` has shape [out_channels].

    ```mojo
    var conv = Conv2d[DType.float32](1, 32, 3, padding=1)
    var y = conv(tape, x)            # [batch, 1, 28, 28] -> [batch, 32, 28, 28]
    ```

    Parameters:
        dtype_: The element type.
    """

    comptime dtype = Self.dtype_
    """The element type."""

    var in_channels: Int
    """The channels of the input."""
    var out_channels: Int
    """The channels of the output."""
    var kernel: Int
    """The height and width of the kernel."""
    var stride: Int
    """The step between windows."""
    var padding: Int
    """The zero border on each side of the input."""
    var has_bias: Bool
    """True if the layer adds a bias."""
    var name: String
    """The name in summaries and graphs, e.g. `conv1`; may be empty."""
    var weight: Parameter[Self.dtype]
    """The weight, [out_channels, in_channels, kernel, kernel]."""
    var bias: Parameter[Self.dtype]
    """The bias, [out_channels]."""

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

    def __init__[
        src: DType
    ](
        out self, source: Conv2d[src], mut transfer: _Transfer[src, Self.dtype]
    ) raises:
        """Copy a layer using a shared parameter conversion.

        Parameters:
            src: Original element type.

        Args:
            source: Layer to copy.
            transfer: Conversion cache for tied parameters.

        Raises:
            An error if copying fails.
        """
        self.in_channels = source.in_channels
        self.out_channels = source.out_channels
        self.kernel = source.kernel
        self.stride = source.stride
        self.padding = source.padding
        self.has_bias = source.has_bias
        self.training = source.training
        self.name = source.name.copy()
        self.weight = transfer.convert(source.weight)
        self.bias = transfer.convert(source.bias)

    def to[dst: DType = Self.dtype](self, device: Device) raises -> Conv2d[dst]:
        """Copy parameters to a fresh model with empty gradients.

        Parameters:
            dst: Destination element type.

        Args:
            device: Destination device.

        Returns:
            An independent copy preserving training mode and frozen weights.

        Raises:
            An error if allocation or transfer fails.
        """
        var transfer = _Transfer[Self.dtype, dst](device)
        return Conv2d[dst](self, transfer)

    def named_parameters(self) -> List[Tuple[String, ParamRef[Self.dtype]]]:
        """List distinct parameters in declaration order.

        Returns:
            Local names and shared parameter references.
        """
        var result = List[Tuple[String, ParamRef[Self.dtype]]]()
        result.append(("weight", ParamRef(self.weight)))
        if self.has_bias and not ParamRef(self.weight).same_as(
            ParamRef(self.bias)
        ):
            result.append(("bias", ParamRef(self.bias)))
        return result^

    def __init__(
        out self,
        in_channels: Int,
        out_channels: Int,
        kernel: Int,
        *,
        stride: Int = 1,
        padding: Int = 0,
        bias: Bool = True,
        name: String = "",
        device: Device = Device.cpu(),
    ) raises:
        """Create a layer with He-uniform weights and a zero bias.

        Args:
            in_channels: The channels of the input.
            out_channels: The channels of the output.
            kernel: The height and width of the kernel.
            stride: The step between windows.
            padding: The zero border on each side of the input.
            bias: If True, the layer adds a learned bias.
            name: The name in summaries and graphs. The parameters show as
                `<name>.weight` and `<name>.bias`.
            device: Where the parameters are. The weights are drawn on the
                CPU, from the same random numbers, and copied there.

        Raises:
            An error for invalid dimensions or failed device allocation.
        """
        if (
            in_channels <= 0
            or out_channels <= 0
            or kernel <= 0
            or stride <= 0
            or padding < 0
        ):
            raise Error("conv: invalid layer dimensions")
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel = kernel
        self.stride = stride
        self.padding = padding
        self.training = True
        self.has_bias = bias
        self.name = name

        # He/Kaiming uniform initialization, for layers followed by ReLU.
        var bound = sqrt(6.0 / Float64(in_channels * kernel * kernel))
        var weight = Tensor[Self.dtype](
            [out_channels, in_channels, kernel, kernel]
        )
        random.rand(weight.unsafe_ptr(), weight.size, min=-bound, max=bound)
        self.weight = Parameter(_on(weight^, device))
        self.bias = Parameter(_on(Tensor[Self.dtype]([out_channels]), device))

    def __call__[
        d: DType, //
    ](self, mut tape: Tape[d], x: Value) raises -> Value:
        """Apply the layer on a tape.

        Parameters:
            d: The element type of the tape.

        Args:
            tape: The tape.
            x: The input, [batch, in_channels, height, width].

        Returns:
            The output, [batch, out_channels, out_h, out_w].

        Raises:
            An error for an unsupported tape type, or if the input does not fit
            the weight.
        """
        _check_tape[Self.dtype, d]("Conv2d")
        var prefix = self.name + "." if self.name else String()
        var w = _param(tape, ParamRef(self.weight), name=prefix + "weight")
        if not self.has_bias:
            return conv2d(tape, x, w, stride=self.stride, padding=self.padding)
        var b = _param(tape, ParamRef(self.bias), name=prefix + "bias")
        return conv2d(tape, x, w, b, stride=self.stride, padding=self.padding)

    def forward(self, input: Tensor[Self.dtype]) raises -> Tensor[Self.dtype]:
        """Apply the layer without a tape, e.g. for evaluation.

        Args:
            input: The input, [batch, in_channels, height, width].

        Returns:
            The output, [batch, out_channels, out_h, out_w].

        Raises:
            An error if the input does not fit the weight.
        """
        if self.has_bias:
            return conv2d_eager(
                input,
                self.weight.value,
                self.bias.value,
                stride=self.stride,
                padding=self.padding,
            )
        return conv2d_eager(
            input, self.weight.value, stride=self.stride, padding=self.padding
        )

    def parameters(self) -> List[ParamRef[Self.dtype]]:
        """References to the trainable parameters, for an optimizer.

        Returns:
            The weight and, if `has_bias`, the bias.
        """
        var params = List[ParamRef[Self.dtype]]()
        params.append(ParamRef(self.weight))
        if self.has_bias and not params[0].same_as(ParamRef(self.bias)):
            params.append(ParamRef(self.bias))
        return params^

    def write_to(self, mut writer: Some[Writer]):
        """Write the layer as text, e.g. `Conv2d(1, 32, kernel=3)`.

        Args:
            writer: The destination.
        """
        writer.write(
            "Conv2d(",
            self.in_channels,
            ", ",
            self.out_channels,
            ", kernel=",
            self.kernel,
            ", stride=",
            self.stride,
            ", padding=",
            self.padding,
            ")",
        )
