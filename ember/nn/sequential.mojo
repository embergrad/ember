"""`Sequential`: layers applied one after another."""

from std.utils import Variant

from ember.autograd.tape import Tape, Value
from ember.nn.conv import Conv2d
from ember.nn.layers import (
    ELU,
    Flatten,
    GELU,
    LeakyReLU,
    MaxPool2d,
    ReLU,
    Sigmoid,
    SiLU,
    Softplus,
    Tanh,
)
from ember.nn.linear import Linear
from ember.nn.module import Module, _check_tape, _Transfer
from ember.nn.param import ParamRef
from ember.tensor import Device, Tensor


comptime Layer[dtype: DType] = Variant[
    Linear[dtype],
    Conv2d[dtype],
    ReLU[dtype],
    Sigmoid[dtype],
    Tanh[dtype],
    MaxPool2d[dtype],
    Flatten[dtype],
    GELU[dtype],
    LeakyReLU[dtype],
    SiLU[dtype],
    ELU[dtype],
    Softplus[dtype],
]
"""One layer of a `Sequential`: any of the layers of `ember.nn`.

Parameters:
    dtype: The element type.
"""


struct Sequential[dtype_: DType](Defaultable, Module, Sized, Writable):
    """Layers applied one after another, as `torch.nn.Sequential`.

    ```mojo
    var model = Sequential[DType.float32]()
    model.append(Linear[DType.float32](784, 128))
    model.append(ReLU[DType.float32]())
    model.append(Linear[DType.float32](128, 10))
    var logits = model(tape, x)
    ```

    The layers are those of `ember.nn`. For other layers, write a struct
    that implements `Module`.

    Parameters:
        dtype_: The element type.
    """

    comptime dtype = Self.dtype_
    """The element type."""

    var layers: List[Layer[Self.dtype]]
    """The layers, in order."""

    var training: Bool
    """Whether the module is in training mode."""

    def train(mut self, mode: Bool = True):
        """Set the training flag independently of gradient recording.

        Args:
            mode: False for evaluation.
        """
        self.training = mode
        for i in range(len(self.layers)):
            ref layer = self.layers[i]
            if layer.isa[Linear[Self.dtype]]():
                layer[Linear[Self.dtype]].train(mode)
            elif layer.isa[Conv2d[Self.dtype]]():
                layer[Conv2d[Self.dtype]].train(mode)
            elif layer.isa[ReLU[Self.dtype]]():
                layer[ReLU[Self.dtype]].train(mode)
            elif layer.isa[Sigmoid[Self.dtype]]():
                layer[Sigmoid[Self.dtype]].train(mode)
            elif layer.isa[Tanh[Self.dtype]]():
                layer[Tanh[Self.dtype]].train(mode)
            elif layer.isa[MaxPool2d[Self.dtype]]():
                layer[MaxPool2d[Self.dtype]].train(mode)
            elif layer.isa[Flatten[Self.dtype]]():
                layer[Flatten[Self.dtype]].train(mode)
            elif layer.isa[GELU[Self.dtype]]():
                layer[GELU[Self.dtype]].train(mode)
            elif layer.isa[LeakyReLU[Self.dtype]]():
                layer[LeakyReLU[Self.dtype]].train(mode)
            elif layer.isa[SiLU[Self.dtype]]():
                layer[SiLU[Self.dtype]].train(mode)
            elif layer.isa[ELU[Self.dtype]]():
                layer[ELU[Self.dtype]].train(mode)
            elif layer.isa[Softplus[Self.dtype]]():
                layer[Softplus[Self.dtype]].train(mode)

    def eval(mut self):
        """Switch to evaluation mode."""
        self.train(False)

    def to[
        dst: DType = Self.dtype
    ](self, device: Device) raises -> Sequential[dst]:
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
        var result = Sequential[dst]()
        result.training = self.training
        for i in range(len(self.layers)):
            ref layer = self.layers[i]
            if layer.isa[Linear[Self.dtype]]():
                ref src = layer[Linear[Self.dtype]]
                var copied = Linear[dst](src, transfer)
                copied.training = src.training
                result.append(copied^)
            elif layer.isa[Conv2d[Self.dtype]]():
                ref src = layer[Conv2d[Self.dtype]]
                var copied = Conv2d[dst](src, transfer)
                copied.training = src.training
                result.append(copied^)
            elif layer.isa[ReLU[Self.dtype]]():
                ref src = layer[ReLU[Self.dtype]]
                var copied = ReLU[dst](inplace=src.inplace)
                copied.training = src.training
                result.append(copied^)
            elif layer.isa[Sigmoid[Self.dtype]]():
                ref src = layer[Sigmoid[Self.dtype]]
                var copied = Sigmoid[dst]()
                copied.training = src.training
                result.append(copied^)
            elif layer.isa[Tanh[Self.dtype]]():
                ref src = layer[Tanh[Self.dtype]]
                var copied = Tanh[dst]()
                copied.training = src.training
                result.append(copied^)
            elif layer.isa[MaxPool2d[Self.dtype]]():
                ref src = layer[MaxPool2d[Self.dtype]]
                var copied = MaxPool2d[dst](src.kernel, src.stride)
                copied.training = src.training
                result.append(copied^)
            elif layer.isa[Flatten[Self.dtype]]():
                ref src = layer[Flatten[Self.dtype]]
                var copied = Flatten[dst]()
                copied.training = src.training
                result.append(copied^)
            elif layer.isa[GELU[Self.dtype]]():
                ref src = layer[GELU[Self.dtype]]
                var copied = GELU[dst](approximate=src.approximate)
                copied.training = src.training
                result.append(copied^)
            elif layer.isa[LeakyReLU[Self.dtype]]():
                ref src = layer[LeakyReLU[Self.dtype]]
                var copied = LeakyReLU[dst](negative_slope=src.negative_slope)
                copied.training = src.training
                result.append(copied^)
            elif layer.isa[SiLU[Self.dtype]]():
                ref src = layer[SiLU[Self.dtype]]
                var copied = SiLU[dst]()
                copied.training = src.training
                result.append(copied^)
            elif layer.isa[ELU[Self.dtype]]():
                ref src = layer[ELU[Self.dtype]]
                var copied = ELU[dst](alpha=src.alpha)
                copied.training = src.training
                result.append(copied^)
            elif layer.isa[Softplus[Self.dtype]]():
                ref src = layer[Softplus[Self.dtype]]
                var copied = Softplus[dst](
                    beta=src.beta, threshold=src.threshold
                )
                copied.training = src.training
                result.append(copied^)
            else:
                raise Error("Sequential: cannot copy layer ", i)
        return result^

    def named_parameters(self) -> List[Tuple[String, ParamRef[Self.dtype]]]:
        """List distinct parameters in declaration order.

        Returns:
            Local names and shared parameter references.
        """
        var result = List[Tuple[String, ParamRef[Self.dtype]]]()
        for i in range(len(self.layers)):
            ref layer = self.layers[i]
            var params = List[Tuple[String, ParamRef[Self.dtype]]]()
            if layer.isa[Linear[Self.dtype]]():
                params = layer[Linear[Self.dtype]].named_parameters()
            elif layer.isa[Conv2d[Self.dtype]]():
                params = layer[Conv2d[Self.dtype]].named_parameters()
            for item in params:
                var seen = False
                for previous in result:
                    if previous[1].same_as(item[1]):
                        seen = True
                        break
                if not seen:
                    result.append((String(i) + "." + item[0], item[1].copy()))
        return result^

    def __init__(out self):
        """Create an empty model."""
        self.training = True
        self.layers = List[Layer[Self.dtype]]()

    def append(mut self, var layer: Layer[Self.dtype]):
        """Add a layer at the end.

        Args:
            layer: The layer; it is moved into the model.
        """
        self.layers.append(layer^)

    def __len__(self) -> Int:
        """The number of layers.

        Returns:
            The number of layers.
        """
        return len(self.layers)

    def __call__[
        d: DType, //
    ](self, mut tape: Tape[d], x: Value) raises -> Value:
        """Apply the layers on a tape.

        Parameters:
            d: The element type of the tape.

        Args:
            tape: The tape.
            x: The input of the first layer.

        Returns:
            The output of the last layer.

        Raises:
            An error for an unsupported tape type, or if a layer refuses its
            input.
        """
        _check_tape[Self.dtype, d]("Sequential")
        var h = x
        for i in range(len(self.layers)):
            ref layer = self.layers[i]
            if layer.isa[Linear[Self.dtype]]():
                h = layer[Linear[Self.dtype]](tape, h)
            elif layer.isa[Conv2d[Self.dtype]]():
                h = layer[Conv2d[Self.dtype]](tape, h)
            elif layer.isa[ReLU[Self.dtype]]():
                h = layer[ReLU[Self.dtype]](tape, h)
            elif layer.isa[Sigmoid[Self.dtype]]():
                h = layer[Sigmoid[Self.dtype]](tape, h)
            elif layer.isa[Tanh[Self.dtype]]():
                h = layer[Tanh[Self.dtype]](tape, h)
            elif layer.isa[MaxPool2d[Self.dtype]]():
                h = layer[MaxPool2d[Self.dtype]](tape, h)
            elif layer.isa[Flatten[Self.dtype]]():
                h = layer[Flatten[Self.dtype]](tape, h)
            elif layer.isa[GELU[Self.dtype]]():
                h = layer[GELU[Self.dtype]](tape, h)
            elif layer.isa[LeakyReLU[Self.dtype]]():
                h = layer[LeakyReLU[Self.dtype]](tape, h)
            elif layer.isa[SiLU[Self.dtype]]():
                h = layer[SiLU[Self.dtype]](tape, h)
            elif layer.isa[ELU[Self.dtype]]():
                h = layer[ELU[Self.dtype]](tape, h)
            elif layer.isa[Softplus[Self.dtype]]():
                h = layer[Softplus[Self.dtype]](tape, h)
            else:
                raise Error("Sequential: cannot call layer ", i)
        return h

    def forward(self, input: Tensor[Self.dtype]) raises -> Tensor[Self.dtype]:
        """Apply the layers without a tape.

        Args:
            input: The input of the first layer.

        Returns:
            The output of the last layer.

        Raises:
            An error if a layer refuses its input.
        """
        var h = input.view()  # no copy; each layer makes a new tensor
        for i in range(len(self.layers)):
            ref layer = self.layers[i]
            if layer.isa[Linear[Self.dtype]]():
                h = layer[Linear[Self.dtype]].forward(h)
            elif layer.isa[Conv2d[Self.dtype]]():
                h = layer[Conv2d[Self.dtype]].forward(h)
            elif layer.isa[ReLU[Self.dtype]]():
                h = layer[ReLU[Self.dtype]].forward(h)
            elif layer.isa[Sigmoid[Self.dtype]]():
                h = layer[Sigmoid[Self.dtype]].forward(h)
            elif layer.isa[Tanh[Self.dtype]]():
                h = layer[Tanh[Self.dtype]].forward(h)
            elif layer.isa[MaxPool2d[Self.dtype]]():
                h = layer[MaxPool2d[Self.dtype]].forward(h)
            elif layer.isa[Flatten[Self.dtype]]():
                h = layer[Flatten[Self.dtype]].forward(h)
            elif layer.isa[GELU[Self.dtype]]():
                h = layer[GELU[Self.dtype]].forward(h)
            elif layer.isa[LeakyReLU[Self.dtype]]():
                h = layer[LeakyReLU[Self.dtype]].forward(h)
            elif layer.isa[SiLU[Self.dtype]]():
                h = layer[SiLU[Self.dtype]].forward(h)
            elif layer.isa[ELU[Self.dtype]]():
                h = layer[ELU[Self.dtype]].forward(h)
            elif layer.isa[Softplus[Self.dtype]]():
                h = layer[Softplus[Self.dtype]].forward(h)
            else:
                raise Error("Sequential: cannot call layer ", i)
        return h^

    def parameters(self) -> List[ParamRef[Self.dtype]]:
        """References to the parameters of all layers, in order.

        Returns:
            The parameters.
        """
        var params = List[ParamRef[Self.dtype]]()
        for item in self.named_parameters():
            params.append(item[1].copy())
        return params^

    def write_to(self, mut writer: Some[Writer]):
        """Write the model as text, one layer per line.

        Args:
            writer: The destination.
        """
        writer.write("Sequential(")
        for i in range(len(self.layers)):
            ref layer = self.layers[i]
            writer.write("\n  (", i, ") ")
            if layer.isa[Linear[Self.dtype]]():
                writer.write(layer[Linear[Self.dtype]])
            elif layer.isa[Conv2d[Self.dtype]]():
                writer.write(layer[Conv2d[Self.dtype]])
            elif layer.isa[ReLU[Self.dtype]]():
                writer.write(layer[ReLU[Self.dtype]])
            elif layer.isa[Sigmoid[Self.dtype]]():
                writer.write(layer[Sigmoid[Self.dtype]])
            elif layer.isa[Tanh[Self.dtype]]():
                writer.write(layer[Tanh[Self.dtype]])
            elif layer.isa[MaxPool2d[Self.dtype]]():
                writer.write(layer[MaxPool2d[Self.dtype]])
            elif layer.isa[Flatten[Self.dtype]]():
                writer.write(layer[Flatten[Self.dtype]])
            elif layer.isa[GELU[Self.dtype]]():
                writer.write(layer[GELU[Self.dtype]])
            elif layer.isa[LeakyReLU[Self.dtype]]():
                writer.write(layer[LeakyReLU[Self.dtype]])
            elif layer.isa[SiLU[Self.dtype]]():
                writer.write(layer[SiLU[Self.dtype]])
            elif layer.isa[ELU[Self.dtype]]():
                writer.write(layer[ELU[Self.dtype]])
            elif layer.isa[Softplus[Self.dtype]]():
                writer.write(layer[Softplus[Self.dtype]])
        writer.write("\n)")
