"""The fully connected `Linear` layer."""

from std.algorithm import vectorize
from std.math import sqrt
import std.random as random
from std.sys import simd_width_of

from ember.autograd import linear
from ember.autograd.tape import Tape, Value
from ember.nn.module import Module, _check_tape, _param, _Transfer
from ember.nn.param import Parameter, ParamRef
from ember.ops.matmul import matmul_nt
from ember.ops.scale import add_rows_
from ember.tensor import Device, Tensor


struct Linear[dtype_: DType](Module, Writable):
    """Fully connected layer: y = x @ W^T + b.

    `weight` has shape [out_features, in_features] and `bias` has shape
    [1, out_features], matching `torch.nn.Linear`.

    ```mojo
    var fc = Linear[DType.float32](784, 128)
    var y = fc(tape, x)             # on the tape, for training
    var out = fc.forward(batch)     # without a tape, for inference
    ```

    Parameters:
        dtype_: The element type.
    """

    comptime dtype = Self.dtype_
    """The element type."""
    comptime simd_width = simd_width_of[Self.dtype]()
    """SIMD width of `dtype` on this target, used by vectorized loops."""

    var in_features: Int
    """The size of each input row."""
    var out_features: Int
    """The size of each output row."""
    var has_bias: Bool
    """True if the layer adds a bias."""
    var name: String
    """The name in summaries and graphs, e.g. `fc1`; may be empty."""
    var weight: Parameter[Self.dtype]
    """The weight, shape [out_features, in_features]."""
    var bias: Parameter[Self.dtype]
    """The bias, shape [1, out_features]."""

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
        out self, source: Linear[src], mut transfer: _Transfer[src, Self.dtype]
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
        self.in_features = source.in_features
        self.out_features = source.out_features
        self.has_bias = source.has_bias
        self.training = source.training
        self.name = source.name.copy()
        self.weight = transfer.convert(source.weight)
        self.bias = transfer.convert(source.bias)

    def to[dst: DType = Self.dtype](self, device: Device) raises -> Linear[dst]:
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
        return Linear[dst](self, transfer)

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
        in_features: Int,
        out_features: Int,
        bias: Bool = True,
        *,
        name: String = "",
        device: Device = Device.cpu(),
    ) raises:
        """Create a layer with Xavier-uniform weights and a zero bias.

        Args:
            in_features: The size of each input row.
            out_features: The size of each output row.
            bias: If True, the layer adds a learned bias.
            name: The name in summaries and graphs. The parameters show as
                `<name>.weight` and `<name>.bias`.
            device: Where the parameters are. The weights are drawn on the
                CPU, from the same random numbers, and copied there.

        Raises:
            An error for invalid dimensions or failed device allocation.
        """
        if in_features <= 0 or out_features <= 0:
            raise Error("linear: invalid layer dimensions")
        self.in_features = in_features
        self.out_features = out_features
        self.training = True
        self.has_bias = bias
        self.name = name

        # Xavier/Glorot uniform initialization.
        var bound = sqrt(6.0 / Float64(in_features + out_features))
        var weight = Tensor[Self.dtype](out_features, in_features)
        random.rand(weight.unsafe_ptr(), weight.size, min=-bound, max=bound)
        self.weight = Parameter(_on(weight^, device))
        self.bias = Parameter(_on(Tensor[Self.dtype](1, out_features), device))

    def __call__[
        d: DType, //
    ](self, mut tape: Tape[d], x: Value) raises -> Value:
        """Apply the layer on a tape: [batch, in] -> [batch, out].

        Parameters:
            d: The element type of the tape.

        Args:
            tape: The tape.
            x: The input, shape [batch, in_features].

        Returns:
            The output, shape [batch, out_features].

        Raises:
            An error for an unsupported tape type, or if the input shape does
            not match the weight.
        """
        _check_tape[Self.dtype, d]("Linear")
        var prefix = self.name + "." if self.name else String()
        var w = _param(tape, ParamRef(self.weight), name=prefix + "weight")
        if not self.has_bias:
            return linear(tape, x, w)
        var b = _param(tape, ParamRef(self.bias), name=prefix + "bias")
        return linear(tape, x, w, b)

    def forward(self, input: Tensor[Self.dtype]) raises -> Tensor[Self.dtype]:
        """Apply the layer without a tape, e.g. for evaluation.

        Args:
            input: The input batch, shape [batch, in_features].

        Returns:
            The output batch, shape [batch, out_features].

        Raises:
            An error if the input shape does not match the weight.
        """
        var output = matmul_nt(input, self.weight.value)
        if self.has_bias and output.device().is_gpu():
            add_rows_(output, self.bias.value)
        elif self.has_bias:
            var cols = self.out_features
            var bias = self.bias.value.unsafe_ptr()
            for i in range(output.layout.shape[0]):
                var row = output.unsafe_ptr().unsafe_offset(i * cols)

                def add_bias[w: Int](j: Int) {imm bias, imm row}:
                    row.unsafe_store(
                        j,
                        row.unsafe_load[width=w](j)
                        + bias.unsafe_load[width=w](j),
                    )

                vectorize[Self.simd_width](cols, add_bias)
        return output^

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
        """Write the layer as text, e.g. `Linear(784, 128)`.

        Args:
            writer: The destination.
        """
        writer.write("Linear(", self.in_features, ", ", self.out_features, ")")


def _on[
    dtype: DType
](var tensor: Tensor[dtype], device: Device) raises -> Tensor[dtype]:
    """`tensor` moved to `device`, for a layer's new parameters."""
    if device.is_cpu():
        return tensor^
    return tensor.to(device)
