"""The `Module` trait: a layer or a model with parameters."""

from ember.autograd.tape import Tape, Value
from ember.nn.param import Parameter, ParamRef
from ember.tensor import Device, Tensor


trait Module:
    """A layer or model that maps one value to another on a tape.

    A model is a struct of layers. It implements `__call__` by calling its
    layers in order, and `parameters` by collecting theirs:

    ```mojo
    struct MLP(Module):
        comptime dtype = DType.float32
        var fc1: Linear[Self.dtype]
        var fc2: Linear[Self.dtype]

        def __call__[d: DType, //](
            self, mut tape: Tape[d], x: Value
        ) raises -> Value:
            return self.fc2(tape, relu(tape, self.fc1(tape, x)))

        def parameters(self) -> List[ParamRef[Self.dtype]]:
            var params = self.fc1.parameters()
            params.extend(self.fc2.parameters())
            return params^
    ```

    `dtype` is the type of the parameters, and the tape's type is the type of
    the computation. The layers of `ember.nn` run on a tape of their own type,
    and float32 layers also run on a bfloat16 tape: their parameters, gradients
    and optimizer stay float32. Cast the input to the tape's type. A module
    that holds a float32 `Parameter` itself adds it with `Tape.param_cast`,
    which works on both tapes.
    """

    comptime dtype: DType
    """The element type of the parameters."""

    def __call__[
        d: DType, //
    ](self, mut tape: Tape[d], x: Value) raises -> Value:
        """Apply the module on a tape.

        Parameters:
            d: The element type of the tape.

        Args:
            tape: The tape.
            x: The input.

        Returns:
            The output.

        Raises:
            An error for an unsupported tape type, or if the input does not
            fit the module.
        """
        ...

    def parameters(self) -> List[ParamRef[Self.dtype]]:
        """References to the trainable parameters, for an optimizer.

        Returns:
            The parameters, in a fixed order.
        """
        ...


def _check_tape[dtype: DType, d: DType](name: StaticString) raises:
    """Reject a tape that a `dtype` module cannot run on. Each module calls
    this before it records anything."""
    comptime if dtype != d and not (
        dtype == DType.float32 and d == DType.bfloat16
    ):
        raise Error(
            name,
            ": a ",
            dtype,
            " module cannot run on a ",
            d,
            " tape; use a ",
            dtype,
            " tape, or a float32 module on a bfloat16 tape",
        )


def _param[
    dtype: DType, d: DType, //
](mut tape: Tape[d], p: ParamRef[dtype], *, name: String) raises -> Value:
    """Add a layer's parameter to a tape that passed `_check_tape`."""
    comptime if dtype == d:
        return tape.param(rebind[ParamRef[d]](p), name=name)
    elif dtype == DType.float32 and d == DType.bfloat16:
        return tape.param_cast(rebind[ParamRef[DType.float32]](p), name=name)
    else:
        raise Error("unsupported tape type")


struct Buffers[dtype: DType](Defaultable):
    """Named non-parameter tensors for a custom module.

    Parameters:
        dtype: Element type shared by the registered buffers.
    """

    var _items: List[Tuple[String, Tensor[Self.dtype]]]

    def __init__(out self):
        """Create an empty registry."""
        self._items = List[Tuple[String, Tensor[Self.dtype]]]()

    def register_buffer(
        mut self, name: String, tensor: Tensor[Self.dtype]
    ) raises:
        """Register a shared view of a buffer.

        Args:
            name: A unique, nonempty local name without a dot.
            tensor: Data to share.

        Raises:
            An error for an invalid or duplicate name.
        """
        if not name or "." in name:
            raise Error("invalid buffer name")
        for item in self._items:
            if item[0] == name:
                raise Error("duplicate buffer name")
        self._items.append((name.copy(), tensor.view()))

    def named_buffers(self) -> List[Tuple[String, Tensor[Self.dtype]]]:
        """List buffers in registration order.

        Returns:
            Names and shared tensor views.
        """
        var result = List[Tuple[String, Tensor[Self.dtype]]]()
        for item in self._items:
            result.append((item[0].copy(), item[1].view()))
        return result^

    def to[
        dst: DType = Self.dtype
    ](self, device: Device) raises -> Buffers[dst]:
        """Copy the registry to a device and element type.

        Parameters:
            dst: Destination element type.

        Args:
            device: Destination device.

        Returns:
            A new registry with independent storage.

        Raises:
            An error if copying fails.
        """
        var result = Buffers[dst]()
        for item in self._items:
            result.register_buffer(item[0], item[1].cast[dst]().to(device))
        return result^


struct _Transfer[src: DType, dst: DType]:
    """Keep weight tying within a single conversion, without consuming RNG."""

    var device: Device
    var original: List[ParamRef[Self.src]]
    var converted: List[Parameter[Self.dst]]

    def __init__(out self, device: Device):
        self.device = device
        self.original = List[ParamRef[Self.src]]()
        self.converted = List[Parameter[Self.dst]]()

    def convert(mut self, p: Parameter[Self.src]) raises -> Parameter[Self.dst]:
        var old = ParamRef(p)
        for i in range(len(self.original)):
            if self.original[i].same_as(old):
                return Parameter[Self.dst](share=self.converted[i])
        var new = Parameter(p.value.cast[Self.dst]().to(self.device))
        new.requires_grad_(p.requires_grad())
        self.original.append(old^)
        self.converted.append(Parameter[Self.dst](share=new))
        return new^


struct ModuleState[dtype: DType]:
    """An independent, typed model snapshot for use between steps.

    Parameters:
        dtype: Element type of the model and its buffers.
    """

    var _values: List[Tuple[String, Tensor[Self.dtype]]]
    var _count: Int

    def __init__(
        out self,
        parameters: List[Tuple[String, ParamRef[Self.dtype]]],
        buffers: List[Tuple[String, Tensor[Self.dtype]]],
    ) raises:
        """Save the current weights and buffers on their original devices.

        Args:
            parameters: Distinct weights with stable paths.
            buffers: Named non-parameter tensors, possibly empty.

        Raises:
            An error for invalid names, unsupported layout or copy failure.
        """
        self._count = len(parameters)
        self._values = List[Tuple[String, Tensor[Self.dtype]]]()
        for item in parameters:
            self._save(item[0], item[1].tensor())
        for item in buffers:
            self._save(item[0], item[1])

    def _save(mut self, name: String, value: Tensor[Self.dtype]) raises:
        if not name or not value.is_contiguous():
            raise Error("expected named contiguous tensors")
        for item in self._values:
            if name == item[0]:
                raise Error("duplicate model state name")
        self._values.append((name.copy(), value.clone()))

    def restore(
        self,
        parameters: List[Tuple[String, ParamRef[Self.dtype]]],
        buffers: List[Tuple[String, Tensor[Self.dtype]]],
    ) raises:
        """Validate all names, shapes and devices before restoring in place.

        Args:
            parameters: Named weights in the original order.
            buffers: Named buffers in the original order.

        Raises:
            An error on a mismatch or failed transfer.
        """
        if self._count != len(parameters) or len(
            self._values
        ) != self._count + len(buffers):
            raise Error("model state count mismatch")
        var targets = List[Tensor[Self.dtype]]()
        for i in range(len(self._values)):
            ref saved = self._values[i]
            var name = (
                parameters[i][0] if i
                < self._count else buffers[i - self._count][0]
            )
            var target = (
                parameters[i][1].tensor() if i
                < self._count else buffers[i - self._count][1].view()
            )
            if (
                name != saved[0]
                or target.layout.shape != saved[1].layout.shape
                or target.device() != saved[1].device()
                or not target.is_contiguous()
            ):
                raise Error("model state mismatch for ", name)
            targets.append(target^)
        for i in range(len(self._values)):
            targets[i].copy_from(self._values[i][1])
