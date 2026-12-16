"""`Parameter` and `ParamRef`: trainable tensors and references to them."""

from std.memory import ArcPointer
from std.memory.alloc import unsafe_alloc

from ember.tensor import Device, Tensor

comptime _Flag = Scalar[DType.bool]
comptime _FlagPointer = MutPointer[_Flag, MutUntrackedOrigin]


struct _GradFlag(Movable):
    """Whether a parameter's gradient buffer holds a gradient.

    `Parameter` and its `ParamRef`s share it, so the tape can set it and the
    optimizer can read and clear it.
    """

    var ptr: _FlagPointer

    def __init__(out self, value: Bool):
        self.ptr = unsafe_alloc[_Flag](2)
        self.ptr.unsafe_store(0, value)
        self.ptr.unsafe_store(1, True)

    def __deinit__(deinit self):
        self.ptr.unsafe_free()


struct Parameter[dtype: DType](Copyable):
    """A trainable tensor and its gradient.

    The gradient has the shape of the value. A flag records whether it holds
    a gradient: `zero_grad` clears the flag and does not write the buffer,
    like `set_to_none` in PyTorch. Then the next backward pass writes the
    gradient, and later passes add to it.

    Every `ParamRef` to the parameter shares its memory and its flag and
    keeps them alive. A tape or an optimizer that holds `ParamRef`s works
    even after the layer is destroyed.

    Parameters:
        dtype: The element type.
    """

    var value: Tensor[Self.dtype]
    """The trainable values. Change them in place: a new tensor here would
    not be seen by the existing `ParamRef`s."""
    var grad: Tensor[Self.dtype]
    """The gradient. Read it only if `has_grad()` is True."""
    var _flag: ArcPointer[_GradFlag]

    def __init__(out self, var value: Tensor[Self.dtype]) raises:
        """Wrap a tensor as a parameter, with no gradient yet.

        Args:
            value: The initial values.

        Raises:
            An error for a non-contiguous parameter or failed allocation.
        """
        if not value.is_contiguous():
            raise Error("Parameter: expected contiguous storage")
        self.grad = Tensor[Self.dtype].zeros(value.layout.shape, value.device())
        self.value = value^
        self._flag = ArcPointer(_GradFlag(False))

    def __init__(out self, *, share: Self):
        """Tie another layer to this parameter, including gradient storage.

        Args:
            share: The parameter whose values, gradient and flags to share.
        """
        self.value = share.value.view()
        self.grad = share.grad.view()
        self._flag = share._flag.copy()

    def __init__(out self, *, copy: Self):
        """Deep copy: the value, the gradient and the flag.

        Args:
            copy: The parameter to copy.
        """
        self.value = copy.value.copy()
        self.grad = copy.grad.copy()
        self._flag = ArcPointer(_GradFlag(copy.has_grad()))
        self.requires_grad_(copy.requires_grad())

    def requires_grad(self) -> Bool:
        """Whether new tapes track this parameter.

        Returns:
            False for frozen parameters.
        """
        return Bool(self._flag[].ptr.unsafe_load(1))

    def requires_grad_(self, enabled: Bool = True):
        """Freeze or unfreeze this parameter between training steps.

        Args:
            enabled: False to freeze and forget any accumulated gradient.
        """
        self._flag[].ptr.unsafe_store(1, enabled)
        if not enabled:
            self._flag[].ptr.unsafe_store(0, False)

    def has_grad(self) -> Bool:
        """Whether `grad` holds a gradient.

        Returns:
            True after a backward pass reached the parameter, until
            `zero_grad`.
        """
        return Bool(self._flag[].ptr.unsafe_load(0))

    def zero_grad(mut self):
        """Forget the gradient. The next backward pass overwrites it."""
        self._flag[].ptr.unsafe_store(0, False)


struct ParamRef[dtype: DType](Copyable):
    """A shared reference to a `Parameter`: its value, gradient and flag.

    Layers return these from `parameters()`. The tape uses them to make
    leaves that share memory with the layer, and optimizers use them to
    update the values in place. Copying a `ParamRef` copies the reference,
    not the data. The memory lives as long as the parameter or any
    `ParamRef` to it.

    Parameters:
        dtype: The element type.
    """

    var _value: Tensor[Self.dtype]
    var _grad: Tensor[Self.dtype]
    var _flag: ArcPointer[_GradFlag]

    def __init__(out self, param: Parameter[Self.dtype]):
        """Refer to a parameter.

        Args:
            param: The parameter.
        """
        self._value = param.value.view()
        self._grad = param.grad.view()
        self._flag = param._flag.copy()

    def __init__(out self, *, copy: Self):
        """Copy the reference, not the data.

        Args:
            copy: The reference to copy.
        """
        self._value = copy._value.view()
        self._grad = copy._grad.view()
        self._flag = copy._flag.copy()

    def tensor(self) -> Tensor[Self.dtype]:
        """A view of the value.

        Returns:
            A tensor that shares the parameter's memory.
        """
        return self._value.view()

    def grad_tensor(self) -> Tensor[Self.dtype]:
        """A view of the gradient buffer.

        Returns:
            A tensor that shares the parameter's gradient memory.
        """
        return self._grad.view()

    def requires_grad(self) -> Bool:
        """Whether new tapes track this parameter.

        Returns:
            False for frozen parameters.
        """
        return Bool(self._flag[].ptr.unsafe_load(1))

    def requires_grad_(self, enabled: Bool = True):
        """Freeze or unfreeze this parameter between training steps.

        Args:
            enabled: False to freeze and forget any accumulated gradient.
        """
        self._flag[].ptr.unsafe_store(1, enabled)
        if not enabled:
            self._flag[].ptr.unsafe_store(0, False)

    def has_grad(self) -> Bool:
        """Whether the gradient buffer holds a gradient.

        Returns:
            The flag of the parameter.
        """
        return Bool(self._flag[].ptr.unsafe_load(0))

    def set_has_grad(self, value: Bool):
        """Set the flag of the parameter.

        Args:
            value: True after a gradient was written, False to forget it.
        """
        self._flag[].ptr.unsafe_store(0, value)

    def shape(self) -> List[Int]:
        """The shape of the parameter.

        Returns:
            The size of each dimension.
        """
        return self._value.layout.shape.copy()

    def device(self) -> Device:
        """Where the parameter's memory is.

        Returns:
            The device of the value and the gradient.
        """
        return self._value.device()

    def same_as(self, other: Self) -> Bool:
        """Whether both refer to the same parameter.

        Args:
            other: The reference to compare with.

        Returns:
            True if the values share their first element.
        """
        return self._value._data == other._value._data

    def size(self) -> Int:
        """The number of elements.

        Returns:
            The product of the shape.
        """
        return self._value.size

    def unsafe_ptr(
        ref self,
    ) -> Pointer[Scalar[Self.dtype], origin_of(self._value)]:
        """The pointer to the first value, for kernels.

        Returns:
            The pointer to the value. Mojo keeps `self` alive while it is
                used.
        """
        return self._value.unsafe_ptr()

    def grad_ptr(
        ref self,
    ) -> Pointer[Scalar[Self.dtype], origin_of(self._grad)]:
        """The pointer to the first gradient element, for kernels.

        Returns:
            The pointer to the gradient. Mojo keeps `self` alive while it
                is used.
        """
        return self._grad.unsafe_ptr()
