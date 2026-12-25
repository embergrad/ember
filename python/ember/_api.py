"""The training API: a tape for automatic differentiation, layers and
optimizers, on float32 NumPy arrays.

The Mojo objects live in `_ext`; the classes here give them a Python shape:

    >>> import numpy as np, ember
    >>> model = ember.nn.Sequential(ember.nn.Linear(784, 128), ember.nn.ReLU(), ember.nn.Linear(128, 10))
    >>> opt = ember.optim.Adam(model.parameters(), lr=1e-3)
    >>> tape = ember.autograd.Tape()
    >>> x = tape.input(images)               # float32 [batch, 784]
    >>> loss = ember.nn.functional.cross_entropy(model(x), labels)
    >>> tape.backward(loss)
    >>> opt.step(); opt.zero_grad(); tape.reset()

Layers called on a NumPy array run without a tape, for inference.

On a GPU, create the layers with `device="gpu"` and put the batches in
`ember.Tensor`s there. `ember.capture` records a whole step once, and
`replay()` runs it again without Python:

    >>> model = ember.nn.Sequential(ember.nn.Linear(784, 128, device="gpu"), ...)
    >>> x = ember.Tensor.zeros((64, 784), device="gpu")
    >>> y = ember.Tensor.zeros((64,), dtype="int32", device="gpu")
    >>> loss = ember.Tensor.zeros((), device="gpu")
    >>> def step():
    ...     opt.zero_grad()
    ...     l = ember.nn.functional.cross_entropy(model(tape.input(x)), y)
    ...     tape.backward(l); opt.step(); loss.copy_from(l); tape.reset()
    >>> graph = ember.capture(step)
    >>> x.copy_from(images); y.copy_from(labels); graph.replay()
    >>> loss.item()
"""

from __future__ import annotations

import ctypes
import math
import operator
from numbers import Integral, Real
import threading
import weakref
from collections.abc import Iterable, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TypeVar

import numpy as np

from . import _ext
from ._compile import _Sym


def _f32(x) -> np.ndarray:
    if isinstance(x, Tensor):
        raise TypeError(
            "an ember.Tensor runs on a tape: pass it to tape.input(), or use"
            " tensor.numpy() for an array"
        )
    # ascontiguousarray promotes scalars to vectors, changing broadcast gradients.
    return np.asarray(x, dtype=np.float32, order="C")


def _integer(value, dtype) -> int:
    """A host number truncated to an integer that fits `dtype`."""
    if isinstance(value, (float, np.floating)) and not math.isfinite(value):
        raise OverflowError(f"{value} does not fit in {dtype}")
    value = int(value)
    bits = 31 if dtype == "int32" else 63
    if not -(1 << bits) <= value < 1 << bits:
        raise OverflowError(
            f"integer {value} does not fit in {dtype}"
            + ("; use an int64 tensor" if dtype == "int32" else "")
        )
    return value


def _host_array(data, dtype=None) -> np.ndarray:
    """A C-ordered host array of `dtype`, inferred from the data if omitted.
    Numbers outside an integer `dtype` raise. NumPy 1.26 would wrap some."""
    a = np.asarray(data)
    kind = a.dtype.kind
    if dtype is None:
        # NumPy stores Python integers beyond 64 bits as objects.
        if kind in "iu" or (
            kind == "O" and a.size and all(isinstance(v, Integral) for v in a.flat)
        ):
            dtype = "int32"
        else:
            dtype = "bool" if kind == "b" else "float32"
    if dtype in ("int32", "int64"):
        if kind == "f" and isinstance(data, (list, tuple)):
            # A list that mixes integers and floats became float64 above,
            # which rounds wide integers. Go back to the original numbers.
            a = np.asarray(data, dtype=object)
            kind = "O"
        if kind not in "biuf":  # objects, and strings such as CSV labels
            values = [_integer(v, dtype) for v in a.astype(object).flat]
            return np.array(values, dtype=dtype).reshape(a.shape)
        if kind in "iuf" and a.size and not np.can_cast(a.dtype, dtype):
            _integer(a.min(), dtype)
            _integer(a.max(), dtype)
    return np.asarray(a, dtype=dtype, order="C")


def _device(device) -> str:
    """A device string: "cpu", "gpu" or "gpu:N"; also "cuda" and "cuda:N"."""
    d = str(device)
    if d == "cuda" or d.startswith("cuda:"):
        d = "gpu" + d[4:]
    if d in ("cpu", "gpu") or (d.startswith("gpu:") and d[4:].isdigit()):
        return d
    raise ValueError(f"unknown device {device!r}; use 'cpu', 'gpu' or 'gpu:N'")


# --------------------------------------------------------------------------- #
# Devices, tensors and step capture
# --------------------------------------------------------------------------- #


def gpu_count() -> int:
    """The number of GPUs Ember can use; 0 without one."""
    return int(_ext.gpu_count())


def set_float32_matmul_precision(precision: str) -> None:
    """Set the precision of float32 matrix products and convolutions on the
    GPU, as `torch.set_float32_matmul_precision`.

    :param precision: ``"highest"`` (the default) computes in float32;
        ``"high"`` and ``"medium"`` allow TF32 tensor cores.
    """
    _ext.set_float32_matmul_precision(str(precision))


def get_float32_matmul_precision() -> str:
    """The precision of float32 products on the GPU: "highest" or "high"."""
    return str(_ext.get_float32_matmul_precision())


def _dimensions(args):
    if len(args) == 1 and isinstance(args[0], (list, tuple)):
        args = args[0]
    return [operator.index(d) for d in args]


_LayoutType = TypeVar("_LayoutType", bound="_Layout")


def _settings(dim, keepdim, correction=0):
    dims = [] if dim is None else _dimensions((dim,))
    return dims, bool(keepdim), operator.index(correction)


class _Layout:
    """Shape operations shared by tensors and differentiable values."""

    __slots__ = ()

    def _operand(self, other):
        return (
            self._primitive("scalar", float(other))
            if isinstance(other, Real)
            else other
        )

    def _handle(self, other):
        if isinstance(self, Value):
            self._tape._check(self, other)
            return other._id
        if not isinstance(other, Tensor) or other.dtype != "float32":
            raise TypeError("expected a float32 Tensor")
        return other._t

    def _primitive(self, op, *args):
        if isinstance(self, Value):
            self._tape._check(self)
            raw = self._tape._tape.primitive(self._id, op, args)
        else:
            raw = self._t.primitive(op, args)

        def wrap(v):
            return Tensor(v) if isinstance(v, _ext.Tensor) else Value(self._tape, v)

        if op in ("sort", "topk"):
            return wrap(raw[0]), Tensor(raw[1])
        return wrap(raw)

    def __getitem__(self, key):
        """Select elements along one or more axes.

        :param key: An index or tuple of integers, slices, new axes
            (``None``) and at most one ellipsis.
        """
        keys = key if isinstance(key, tuple) else (key,)
        missing = len(self.shape) - sum(
            k is not None and k is not Ellipsis for k in keys
        )
        if missing < 0 or sum(k is Ellipsis for k in keys) > 1:
            raise IndexError("invalid number of tensor indices")
        x = self
        dim = 0
        for k in keys:
            if k is None:
                x = x.unsqueeze(dim)
            elif k is Ellipsis:
                dim += missing
                continue
            elif isinstance(k, slice):
                n = x.shape[dim]
                start, stop, step = k.indices(n)
                if step != 1:
                    x = x.index_select(dim, arange(start, stop, step, device=x.device))
                elif start or stop != n:
                    x = x.narrow(dim, start, max(0, stop - start))
            else:
                x = x.select(dim, operator.index(k))
                continue
            dim += 1
        return x

    def select(self, dim, index):
        """Remove one axis by choosing an element along it.

        :param dim: Axis to remove.
        :param index: Position along that axis.
        """
        return self._primitive("select", operator.index(dim), operator.index(index))

    def narrow(self, dim, start, length):
        """Share a consecutive range of an axis.

        :param dim: Axis to narrow.
        :param start: First position to include.
        :param length: Number of positions to keep.
        """
        return self._primitive(
            "narrow", operator.index(dim), operator.index(start), operator.index(length)
        )

    def split(self, split_size, dim=0):
        """Split into chunks, allowing a shorter last chunk.

        :param split_size: Positive number of elements per chunk along the axis.
        :param dim: Axis to split.
        :return: Tuple of views in input order.
        """
        size = operator.index(split_size)
        if size <= 0:
            raise ValueError("split_size must be positive")
        n = self.shape[dim]
        return tuple(
            self.narrow(dim, i, min(n - i, size)) for i in range(0, max(n, 1), size)
        )

    def __matmul__(self, other):
        """Multiply matrices with broadcast batch axes and vector promotion.

        :param other: Right operand of ``@``.
        """
        return self._primitive("matmul", self._handle(other))

    def matmul(self, other):
        """Multiply vectors or batches of matrices.

        :param other: Right operand with compatible inner and batch dimensions.
        """
        return self @ other

    def __neg__(self):
        """Change the sign of each element."""
        return self._primitive("neg")

    def __abs__(self):
        """Take the magnitude of each element."""
        return self.abs()

    def clamp(self, min=None, max=None):
        """Clip to inclusive lower and upper bounds.

        :param min: Optional lower bound.
        :param max: Optional upper bound.
        :raises ValueError: If neither bound is supplied.
        """
        if min is None and max is None:
            raise ValueError("clamp needs at least one bound")
        return self._primitive(
            "clamp",
            float("-inf") if min is None else float(min),
            float("inf") if max is None else float(max),
        )

    def where(self, condition, other):
        """Choose this value where the boolean condition is true.

        :param condition: Boolean tensor selecting elements.
        :param other: Operand to use where the condition is false.
        """
        return self._primitive(
            "where", _mask(condition), self._handle(self._operand(other))
        )

    def masked_fill(self, mask, value):
        """Replace masked elements with a scalar.

        :param mask: Boolean tensor marking elements to replace.
        :param value: Replacement scalar.
        """
        return self._primitive("masked_fill", _mask(mask), float(value))

    def topk(self, k, dim=-1, largest=True):
        """Return ordered extreme values and their int64 indices.

        :param k: Number of elements to select.
        :param dim: Axis to select along.
        :param largest: Select the largest values if true, the smallest otherwise.
        """
        return self._primitive(
            "topk", operator.index(k), operator.index(dim), bool(largest)
        )

    def sort(self, dim=-1, descending=False):
        """Return stable sorted values and their int64 indices.

        :param dim: Axis to sort.
        :param descending: Sort from largest to smallest if true.
        """
        return self._primitive("sort", operator.index(dim), bool(descending))

    def __radd__(self, other):
        """Apply add with a scalar on the left.

        :param other: Scalar addend.
        """
        if not isinstance(other, Real):
            return NotImplemented
        return self._operand(other) + self

    def __rsub__(self, other):
        """Apply sub with a scalar on the left.

        :param other: Scalar to subtract each element from.
        """
        if not isinstance(other, Real):
            return NotImplemented
        return self._operand(other) - self

    def __rmul__(self, other):
        """Apply mul with a scalar on the left.

        :param other: Scalar multiplier.
        """
        if not isinstance(other, Real):
            return NotImplemented
        return self._operand(other) * self

    def __rtruediv__(self, other):
        """Apply truediv with a scalar on the left.

        :param other: Scalar numerator.
        """
        if not isinstance(other, Real):
            return NotImplemented
        return self._operand(other) / self

    def __rpow__(self, other):
        """Apply pow with a scalar on the left.

        :param other: Scalar base.
        """
        if not isinstance(other, Real):
            return NotImplemented
        return self._operand(other) ** self

    def __lt__(self, other):
        """Compare elementwise and return a boolean tensor.

        :param other: Right operand of ``<``.
        """
        return self._primitive("lt", self._handle(self._operand(other)))

    def __le__(self, other):
        """Compare elementwise and return a boolean tensor.

        :param other: Right operand of ``<=``.
        """
        return self._primitive("le", self._handle(self._operand(other)))

    def __gt__(self, other):
        """Compare elementwise and return a boolean tensor.

        :param other: Right operand of ``>``.
        """
        return self._primitive("gt", self._handle(self._operand(other)))

    def __ge__(self, other):
        """Compare elementwise and return a boolean tensor.

        :param other: Right operand of ``>=``.
        """
        return self._primitive("ge", self._handle(self._operand(other)))

    def __eq__(self, other):
        """Compare elementwise and return a boolean tensor.

        :param other: Right operand of ``==``.
        """
        return self._primitive("equal", self._handle(self._operand(other)))

    def __ne__(self, other):
        """Compare elementwise and return a boolean tensor.

        :param other: Right operand of ``!=``.
        """
        return self._primitive("not_equal", self._handle(self._operand(other)))

    def exp(
        self,
    ):
        """Compute the exponential."""
        return self._primitive("exp")

    def log(
        self,
    ):
        """Compute the natural logarithm."""
        return self._primitive("log")

    def sqrt(
        self,
    ):
        """Take the square root."""
        return self._primitive("sqrt")

    def abs(
        self,
    ):
        """Take the absolute value."""
        return self._primitive("abs")

    def tril(self, diagonal=0):
        """Keep the lower triangle.

        :param diagonal: Last diagonal to keep, positive above the main diagonal.
        """
        return self._primitive("tril", operator.index(diagonal))

    def triu(self, diagonal=0):
        """Keep the upper triangle.

        :param diagonal: First diagonal to keep, positive above the main diagonal.
        """
        return self._primitive("triu", operator.index(diagonal))

    def gather(self, dim, index):
        """Read elements at matching integer indices.

        :param dim: Axis to index.
        :param index: Integer tensor specifying a position per output element.
        """
        return self._primitive("gather", operator.index(dim), index._t)

    def index_select(self, dim, index):
        """Select along one axis using a vector of indices.

        :param dim: Axis to index.
        :param index: One-dimensional integer tensor of positions to select.
        """
        return self._primitive("index_select", operator.index(dim), index._t)

    def _new_shape(self, shape):
        dims = _dimensions(shape)
        if any(d < -1 for d in dims) or dims.count(-1) > 1:
            raise ValueError("expected nonnegative sizes and at most one -1")
        size = math.prod(self.shape)
        if -1 in dims:
            known = -math.prod(dims)
            if not known or size % known:
                raise ValueError("cannot infer dimension for this shape")
            dims[dims.index(-1)] = size // known
        if math.prod(dims) != size:
            raise ValueError("shape must preserve the element count")
        return dims

    def expand(self: _LayoutType, *shape) -> _LayoutType:
        """Expand singleton axes as a shared view.

        :param shape: Target sizes. Use -1 to keep a size.
        """
        return self._transform("expand", *shape)

    def broadcast_to(self: _LayoutType, shape) -> _LayoutType:
        """Share storage with a compatible explicit shape.

        :param shape: Target sizes after broadcasting.
        """
        return self._transform("broadcast_to", shape)

    def sum(self: _LayoutType, dim=None, keepdim: bool = False) -> _LayoutType:
        """Sum over the given axes or all elements.

        :param dim: Axis or axes to reduce, or ``None`` for all axes.
        :param keepdim: Retain reduced axes with size one.
        """
        return self._reduce("sum", _settings(dim, keepdim))

    def mean(self: _LayoutType, dim=None, keepdim: bool = False) -> _LayoutType:
        """Average over the given axes or all elements.

        :param dim: Axis or axes to reduce, or ``None`` for all axes.
        :param keepdim: Retain reduced axes with size one.
        """
        return self._reduce("mean", _settings(dim, keepdim))

    def max(self: _LayoutType, dim=None, keepdim: bool = False) -> _LayoutType:
        """Maximum values. Tied elements share gradients equally.

        :param dim: Axis or axes to reduce, or ``None`` for all axes.
        :param keepdim: Retain reduced axes with size one.
        """
        return self._reduce("max", _settings(dim, keepdim))

    def min(self: _LayoutType, dim=None, keepdim: bool = False) -> _LayoutType:
        """Minimum values. Tied elements share gradients equally.

        :param dim: Axis or axes to reduce, or ``None`` for all axes.
        :param keepdim: Retain reduced axes with size one.
        """
        return self._reduce("min", _settings(dim, keepdim))

    def var(
        self: _LayoutType, dim=None, keepdim: bool = False, *, correction: int = 1
    ) -> _LayoutType:
        """Variance with divisor N minus correction.

        :param dim: Axis or axes to reduce, or ``None`` for all axes.
        :param keepdim: Retain reduced axes with size one.
        :param correction: Degrees of freedom to subtract from the count.
        """
        return self._reduce("var", _settings(dim, keepdim, correction))

    def std(
        self: _LayoutType, dim=None, keepdim: bool = False, *, correction: int = 1
    ) -> _LayoutType:
        """Standard deviation with divisor N minus correction.

        :param dim: Axis or axes to reduce, or ``None`` for all axes.
        :param keepdim: Retain reduced axes with size one.
        :param correction: Degrees of freedom to subtract from the count.
        """
        return self._reduce("std", _settings(dim, keepdim, correction))

    def argmax(self: _LayoutType, dim=None, keepdim: bool = False) -> Tensor:
        """First maximum index along one axis or in flattened order, as int32.

        :param dim: Axis to search, or ``None`` for flattened order.
        :param keepdim: Retain reduced axes with size one.
        """
        return self._reduce("argmax", _settings(dim, keepdim))

    def view(self: _LayoutType, *shape) -> _LayoutType:
        """Share storage, optionally giving a contiguous tensor a new shape.

        :param shape: Optional target sizes, with at most one -1 to infer.
        """
        if not shape:
            return self._transform("alias")
        return self._transform("view", self._new_shape(shape))

    def reshape(self: _LayoutType, *shape) -> _LayoutType:
        """Reshape with at most one inferred size. Tape values may share storage.

        :param shape: Target sizes preserving the element count. Use -1 to infer a size.
        """
        return self._transform("reshape", self._new_shape(shape))

    def clone(self: _LayoutType) -> _LayoutType:
        """Return an independent contiguous copy on the same device."""
        return self._transform("clone")

    def contiguous(self: _LayoutType) -> _LayoutType:
        """Share storage when already contiguous, otherwise copy."""
        return self._transform("contiguous")

    def slice(self: _LayoutType, i: int, j: int, rows: int, cols: int) -> _LayoutType:
        """Share a rectangle starting at row i and column j.

        :param i: First row.
        :param j: First column.
        :param rows: Number of rows.
        :param cols: Number of columns.
        """
        return self._transform("slice", i, j, rows, cols)

    def permute(self: _LayoutType, *dims) -> _LayoutType:
        """Share storage with axes in the requested order.

        :param dims: Permutation of the input axes.
        """
        return self._transform("permute", *dims)

    def squeeze(self: _LayoutType, dim: int | None = None) -> _LayoutType:
        """Share storage and remove singleton axes, optionally just one.

        :param dim: Axis to squeeze, or ``None`` for all singleton axes.
        """
        return self._transform("squeeze", [] if dim is None else [dim])

    def unsqueeze(self: _LayoutType, dim: int) -> _LayoutType:
        """Share storage and insert a singleton dimension.

        :param dim: Position of the inserted axis.
        """
        return self._transform("unsqueeze", operator.index(dim))

    def transpose(self: _LayoutType, dim0: int, dim1: int) -> _LayoutType:
        """Return an independent contiguous copy with two axes swapped.

        :param dim0: First axis to swap.
        :param dim1: Second axis to swap.
        """
        return self._transform("transpose", dim0, dim1)

    @property
    def T(self: _LayoutType) -> _LayoutType:
        """A contiguous copy of the transpose of a matrix."""
        if len(self.shape) != 2:
            raise ValueError("T requires a matrix")
        return self.transpose(0, 1)


class Tensor(_Layout):
    """A float32, int32, int64 or bool tensor on the CPU or a GPU, e.g. a batch that a
    captured step reads, or the loss it writes.

    `Tensor(array, device="gpu")` copies an array there; integer arrays
    default to int32. Use dtype="int64" for wide labels: an integer that does
    not fit raises an error. On a tape, `tape.input(tensor)` uses it without a
    copy.

    :param data: Array-like data to copy.
    :param device: Destination CPU or GPU.
    :param dtype: Optional element type, inferred from the data if omitted.
    :raises OverflowError: If a number does not fit an integer element type.
    """

    __slots__ = ("_t", "_shape", "_dtype")

    def __init__(self, data, device: str = "cpu", *, dtype=None) -> None:
        # A tensor can change its contents in place, but never its metadata.
        self._shape = None
        self._dtype = None
        if isinstance(data, _ext.Tensor):
            self._t = data
            return
        a = _host_array(data, None if dtype is None else _dtype(dtype))
        self._t = _ext.tensor(a, _device(device))

    @staticmethod
    def zeros(shape, dtype: str = "float32", device: str = "cpu") -> Tensor:
        """A tensor of zeros.

        :param shape: Length or sequence of axis sizes.
        :param dtype: ``"float32"``, ``"int32"``, ``"int64"`` or ``"bool"``.
        :param device: Device on which to allocate the tensor.
        """
        dtype = _dtype(dtype)
        shape = (shape,) if isinstance(shape, int) else tuple(shape)
        return Tensor(_ext.tensor_zeros(list(shape), dtype, _device(device)))

    @property
    def shape(self) -> tuple:
        """The size of each dimension."""
        if self._shape is None:
            self._shape = tuple(self._t.shape())
        return self._shape

    @property
    def dtype(self) -> str:
        """The element type: "float32", "int32", "int64" or "bool"."""
        if self._dtype is None:
            self._dtype = str(self._t.dtype())
        return self._dtype

    @property
    def device(self) -> str:
        """Where the data is: "cpu" or "gpu:N"."""
        return str(self._t.device())

    def numpy(self) -> np.ndarray:
        """A copy in a new array. From a GPU it waits for the queued work."""
        return self._t.numpy()

    def item(self) -> float:
        """The value of a one-element tensor, e.g. a loss."""
        if math.prod(self.shape) != 1:
            raise ValueError(f"item() needs one element, the shape is {self.shape}")
        return self._t.item()

    def to(self, device=None, *, dtype=None) -> Tensor:
        """Move to a device and optionally convert the element type.

        :param device: Destination device, or ``None`` to stay on this device.
        :param dtype: Target element type, or ``None`` to keep the current type.
        """
        x = self if device is None else Tensor(self._t.to(_device(device)))
        return (
            x
            if dtype is None or x.dtype == _dtype(dtype)
            else x._primitive(_dtype(dtype))
        )

    def cast(self, dtype) -> Tensor:
        """Convert elements on the current device.

        :param dtype: Target element type.
        """
        return self.to(dtype=dtype)

    def stride(self, dim: int | None = None) -> tuple | int:
        """Element steps for all dimensions or one selected dimension.

        :param dim: Axis to inspect, or ``None`` for all axes.
        """
        strides = tuple(self._t.strides())
        return strides if dim is None else strides[operator.index(dim)]

    def storage_offset(self) -> int:
        """Offset in elements from the start of the shared buffer."""
        return self._t.storage_offset()

    def is_contiguous(self) -> bool:
        """Whether the tensor is row-major without gaps."""
        return self._t.is_contiguous()

    def _reduce(self, op, settings):
        return Tensor(self._t.reduce(op, settings))

    def sum_to_shape(self, shape) -> Tensor:
        """Sum over axes introduced or repeated by broadcasting.

        :param shape: Original shape before broadcasting.
        """
        return self._reduce("sum_to_shape", _settings(shape, False))

    def _binary(self, op, other):
        other = self._operand(other)
        if not isinstance(other, Tensor):
            return NotImplemented
        return Tensor(self._t.binary(op, other._t))

    def __add__(self, other: Tensor) -> Tensor:
        """`x + y` on broadcastable float32 tensors.

        :param other: Right addend.
        """
        return self._binary("add", other)

    def __sub__(self, other: Tensor) -> Tensor:
        """`x - y` on broadcastable float32 tensors.

        :param other: Operand to subtract.
        """
        return self._binary("sub", other)

    def __mul__(self, other: Tensor) -> Tensor:
        """`x * y` on broadcastable float32 tensors.

        :param other: Elementwise multiplier.
        """
        return self._binary("mul", other)

    def __truediv__(self, other: Tensor) -> Tensor:
        """`x / y` on broadcastable float32 tensors.

        :param other: Elementwise divisor.
        """
        return self._binary("div", other)

    def __pow__(self, other: Tensor) -> Tensor:
        """`x ** y` on broadcastable float32 tensors.

        :param other: Elementwise exponent.
        """
        return self._binary("pow", other)

    def _transform(self, op, *dims):
        return Tensor(self._t.transform(op, _dimensions(dims)))

    def copy_from(self, src) -> None:
        """Overwrite the elements with those of an array, a `Tensor` or a
        `Value` of the same shape.

        A copy between the host and a GPU waits until it is done. In a
        captured step, a copy from a `Value` on the same GPU is recorded
        with the step: the way to keep the loss of each replay.

        :param src: Array, tensor or tape value with the same shape.
        :raises OverflowError: If a host number does not fit an integer element
            type. The tensor keeps its contents.
        """
        if isinstance(src, Value):
            src._tape._check(src)
            if self.dtype != "float32":
                raise TypeError("a Value is float32; this tensor is non-floating")
            if tuple(src.shape) != self.shape:
                raise ValueError(f"shape {src.shape} does not match {self.shape}")
            src._tape._tape.copy_value(src._id, self._t)
        elif isinstance(src, Tensor):
            self._t.copy_from(src._t, True)
        else:
            a = _host_array(src, self.dtype)
            if a.shape != self.shape:
                raise ValueError(f"shape {a.shape} does not match {self.shape}")
            self._t.copy_from(a, False)

    def __repr__(self) -> str:
        return f"Tensor(shape={self.shape}, dtype={self.dtype}, device={self.device})"


class StepGraph:
    """A training step recorded by `capture`. `replay()` queues all of its
    GPU work with one call and returns without waiting.

    The graph keeps the memory of the tensors that the step uses: a replay
    is valid after the model, the optimizer and the tape are gone.

    :param graph: Native graph recorded by ``capture``.
    :param device: GPU on which the step was recorded.
    """

    __slots__ = ("_g", "device")

    def __init__(self, graph, device: str) -> None:
        self._g = graph
        self.device = device

    def replay(self) -> None:
        """Queue the recorded GPU work once more, on the same tensors. It
        returns without waiting: `numpy()` or `item()` of an output waits.

        :raises RuntimeError: If a recorded optimizer has an incomplete
            settings update or was restored. Recapture after a restore.
        """
        self._g.replay()

    def __repr__(self) -> str:
        return f"StepGraph(device={self.device})"


def capture(step, device: str = "gpu") -> StepGraph:
    """Record the GPU work of `step()`, a function without arguments, for
    `StepGraph.replay`.

    `step` runs once, now, but its GPU work does not: it is recorded, and
    the first `replay()` does it. Only the GPU work is replayed, not the
    Python code, so:

    - Inputs and outputs are `Tensor`s on the GPU made before the capture.
      Fill the inputs with `copy_from` before each replay; copy the loss
      into an output with `out.copy_from(loss)` inside `step`.
    - Shapes and which parameters get gradients are fixed at capture.
      SGD and Adam read their current learning rates on each replay.
      Scalars passed to compiled formulas keep their captured values.
    - `step` cannot copy between the host and the GPU: `numpy()`, `item()`
      and arrays as inputs raise an error while it is recorded.

    :param step: Function without arguments to record.
    :param device: GPU on which to record the step.
    :return: Graph ready to replay.
    :raises ValueError: If the device is not a GPU.
    """
    d = _device(device)
    if not d.startswith("gpu"):
        raise ValueError("capture records GPU work; use device='gpu'")
    return StepGraph(_ext.capture(step, d), d)


_run_lock = threading.Lock()


def run(fn, *args, **kwargs):
    """Call `fn(*args, **kwargs)` on a thread of the Mojo runtime and
    return its result.

    Give it the function that holds your training loop: `ember.run(train)`.
    On the CPU this can reduce the overhead of starting parallel regions.
    The gain depends on how often the loop dispatches parallel work.
    Small models and GPU work are unlikely to benefit.

    `fn` runs on another thread while the caller waits. An error that `fn`
    raises comes back to the caller. Ctrl-C requests an interrupt in
    `fn` when it returns to Python. Code that needs the main thread, such as
    `signal.signal`, does not work inside `fn`. A call of `run` inside
    `fn`, or while another thread uses `run`, calls `fn` directly. Other
    Python threads run Ember's CPU kernels serially during the callback.

    :param fn: Callable to run.
    :param args: Positional arguments for the callable.
    :param kwargs: Keyword arguments for the callable.
    :return: The callable's result.
    """
    if not _run_lock.acquire(blocking=False):
        return fn(*args, **kwargs)
    box = {}
    done = threading.Event()

    def call():
        try:
            box["thread"] = threading.get_ident()
            box["value"] = fn(*args, **kwargs)
        except BaseException as e:  # noqa: BLE001 - relay even Ctrl-C and SystemExit
            box["error"] = e
        finally:
            box.pop("thread", None)

    def dispatch():
        try:
            _ext.run_on_runtime(call)
        except BaseException as e:  # noqa: BLE001 - re-raised on the calling thread
            box["error"] = e
        finally:
            done.set()

    interrupted = False
    try:
        # The helper thread waits inside the extension. The caller waits
        # here, in Python, so it can receive Ctrl-C and pass it on.
        helper = threading.Thread(target=dispatch, name="ember-run")
        helper.start()
        # An interrupted Thread.join can mark a running thread as stopped
        # on CPython 3.12. Wait for explicit completion before releasing the pool.
        while True:
            try:
                if done.wait(0.1):
                    break
            except KeyboardInterrupt:
                interrupted = True
                ident = box.get("thread")
                if ident is not None:
                    ctypes.pythonapi.PyThreadState_SetAsyncExc(
                        ctypes.c_ulong(ident), ctypes.py_object(KeyboardInterrupt)
                    )
    finally:
        _run_lock.release()
    if "error" in box:
        raise box["error"]
    if interrupted:
        raise KeyboardInterrupt
    return box["value"]


# --------------------------------------------------------------------------- #
# Tape and values
# --------------------------------------------------------------------------- #


_grad_enabled = ContextVar("ember_grad_enabled", default=True)


@contextmanager
def no_grad():
    """Disable recording for operations in this context, including nested calls."""
    token = _grad_enabled.set(False)
    try:
        yield
    finally:
        _grad_enabled.reset(token)


class Tape:
    """Records operations on values, then calculates the gradients of a loss.

    One tape is used for one training step: `backward`, then `reset` before
    the next step. The backward pass frees each intermediate value and
    gradient as soon as nothing needs it any more, so only inputs, leaves,
    parameters, the loss and values marked with `Value.retain` can be read
    afterwards.

    `dtype="bfloat16"` computes the step in bfloat16, as `torch.autocast`
    (it wraps the Mojo `Tape[DType.bfloat16]`): data and parameters stay
    float32 and are rounded as they enter the tape, products accumulate in
    float32, parameter gradients are widened to float32 for the optimizer,
    and `Value.numpy` returns float32.

    :param dtype: Computation type, ``"float32"`` or ``"bfloat16"``.
    """

    def __init__(self, dtype: str = "float32") -> None:
        if dtype not in ("float32", "bfloat16"):
            raise ValueError(f"dtype must be 'float32' or 'bfloat16', not {dtype!r}")
        self.dtype = dtype
        self._tape = _ext.Tape() if dtype == "float32" else _ext.TapeBF16()
        self._step = 0
        self._recording = True
        self._arrays: list[np.ndarray] = []

    def input(self, array, name: str = "") -> Value:
        """Add data that needs no gradient, e.g. a batch of images.

        A float32 C-contiguous array is used without a copy, so it must not
        change until `reset`. Other arrays are converted first. A float32
        `Tensor` is used without a copy, on its device.

        :param array: Input array or float32 tensor.
        :param name: Optional name on the tape.
        """
        if isinstance(array, Tensor):
            self._arrays.append(array)
            return Value(self, self._tape.input_tensor(array._t, name))
        a = _f32(array)
        self._arrays.append(a)
        return Value(self, self._tape.input(a, name))

    def leaf(self, array, name: str = "") -> Value:
        """Add a copy of `array` as a value that gets a gradient.

        :param array: Data to copy into the leaf.
        :param name: Optional name on the tape.
        """
        return Value(self, self._tape.leaf(_f32(array), name))

    def param(self, p: Parameter, name: str = "") -> Value:
        """Add a parameter. Its gradient goes into the parameter, where an
        optimizer reads it.

        :param p: Parameter to record.
        :param name: Name on the tape, defaulting to the parameter's name.
        """
        return Value(self, self._tape.param(p._p, name or p.name))

    def backward(self, loss: Value) -> None:
        """Calculate the gradients of a scalar `loss`.

        :param loss: Scalar value on this tape to differentiate.
        """
        self._check(loss)
        self._tape.backward(loss._id)

    def reset(self) -> None:
        """Clear the tape for the next step. Values from earlier steps can no
        longer be used. Parameter gradients stay until `zero_grad`."""
        self._tape.reset()
        self._arrays.clear()
        self._step += 1

    def summary(self) -> str:
        """A table of the recorded operations, shapes and sizes."""
        return str(self._tape.summary())

    def memory(self) -> dict:
        """Bytes of the step: values, values kept for backward, gradients,
        and the most held at once (`peak`)."""
        values, kept, grads, peak = self._tape.memory()
        return {
            "values": int(values),
            "kept": int(kept),
            "grads": int(grads),
            "peak": int(peak),
        }

    def __len__(self) -> int:
        """`len(tape)`: the number of values on the tape."""
        return int(self._tape.size())

    def _check(self, *values: Value) -> None:
        enabled = _grad_enabled.get()
        if enabled != self._recording:
            self._tape.grad_mode(enabled)
            self._recording = enabled
        for v in values:
            if not isinstance(v, Value):
                raise TypeError(
                    f"expected an ember.autograd.Value, got {type(v).__name__}"
                )
            if v._tape is not self:
                raise ValueError("the values are on different tapes")
            if v._step != self._step:
                raise ValueError("the value is from before the last Tape.reset()")


class Value(_Layout):
    """A tensor on a tape. Operations on values are recorded for `backward`.

    :param tape: Tape that owns the value.
    :param id: Identifier of the value on the current tape step.
    """

    __slots__ = ("_id", "_step", "_tape")

    def __init__(self, tape: Tape, id) -> None:
        self._tape = tape
        self._id = int(id)
        self._step = tape._step

    @property
    def shape(self) -> tuple:
        """The size of each dimension. It can be read after the backward
        pass freed the value."""
        self._tape._check(self)
        return tuple(self._tape._tape.shape(self._id))

    @property
    def device(self) -> str:
        """Where the data is: "cpu" or "gpu:N"."""
        self._tape._check(self)
        return str(self._tape._tape.device(self._id))

    def numpy(self) -> np.ndarray:
        """A copy of the data."""
        self._tape._check(self)
        return self._tape._tape.value(self._id)

    def item(self) -> float:
        """The value of a one-element tensor, e.g. a loss."""
        self._tape._check(self)
        return float(self._tape._tape.item(self._id))

    @property
    def grad(self) -> np.ndarray | None:
        """A copy of the gradient after `backward`, or None."""
        self._tape._check(self)
        return self._tape._tape.grad(self._id)

    def retain(self) -> Value:
        """Keep this value and its gradient through `backward`."""
        self._tape._check(self)
        self._tape._tape.retain(self._id)
        return self

    def backward(self) -> None:
        """Same as `tape.backward(self)`."""
        self._tape.backward(self)

    def _op1(self, op: str) -> Value:
        self._tape._check(self)
        return Value(self._tape, self._tape._tape.op1(op, self._id))

    def _op2(self, op: str, other: Value) -> Value:
        other = self._operand(other)
        self._tape._check(self, other)
        return Value(self._tape, self._tape._tape.op2(op, self._id, other._id))

    def relu(self) -> Value:
        """max(0, x) for each element, as a new value."""
        return self._op1("relu")

    def relu_(self) -> Value:
        """ReLU that overwrites this value instead of making a new one. Use
        the result, not this value, afterwards."""
        return self._op1("relu_")

    def sigmoid(self) -> Value:
        """1 / (1 + exp(-x)) for each element."""
        return self._op1("sigmoid")

    def tanh(self) -> Value:
        """The hyperbolic tangent of each element."""
        return self._op1("tanh")

    def _reduce(self, op, settings):
        if op in ("sum", "mean") and settings == ([], False, 0):
            return self._op1(op)
        self._tape._check(self)
        result = self._tape._tape.reduce(self._id, op, settings)
        return Tensor(result) if op == "argmax" else Value(self._tape, result)

    @property
    def requires_grad(self) -> bool:
        """Whether this value has a gradient path."""
        self._tape._check(self)
        return bool(self._tape._tape.needs_grad(self._id))

    def _transform(self, op, *dims):
        self._tape._check(self)
        return Value(
            self._tape, self._tape._tape.transform(self._id, op, _dimensions(dims))
        )

    def detach(self) -> Value:
        """Share this value as an input with no path back to its producer."""
        return self._transform("detach")

    def flatten(self) -> Value:
        """[batch, ...] to [batch, features]."""
        return self.reshape(self.shape[0], -1)

    def __add__(self, other: Value) -> Value:
        """`x + y` for broadcastable values on one tape.

        :param other: Right addend.
        """
        return self._op2("add", other)

    def __sub__(self, other):
        """Subtract a scalar or broadcastable value.

        :param other: Operand to subtract.
        """
        return self._op2("sub", other)

    def __truediv__(self, other):
        """Divide by a scalar or broadcastable value.

        :param other: Elementwise divisor.
        """
        return self._op2("div", other)

    def __pow__(self, other):
        """Raise each element to a scalar or broadcastable exponent.

        :param other: Elementwise exponent.
        """
        return self._op2("pow", other)

    def __mul__(self, other: Value) -> Value:
        """`x * y`, element by element, for two values of one shape.

        :param other: Multiplier on the same tape.
        """
        return self._op2("mul", other)

    def __repr__(self) -> str:
        if self._step != self._tape._step:
            return "Value(stale)"
        return f"Value(shape={self.shape})"


# --------------------------------------------------------------------------- #
# Functions: on values they are recorded, on arrays they run directly
# --------------------------------------------------------------------------- #


def relu(x):
    """max(0, x) of a Value or an array.

    :param x: Tape value or array to transform elementwise.
    """
    if isinstance(x, (Value, _Sym)):
        return x.relu()
    return _ext.relu(_f32(x))


def relu_(x: Value) -> Value:
    """ReLU in place on a tape: saves the memory of one activation.

    :param x: Tape value to overwrite.
    :return: Value to use in place of the input.
    """
    return x.relu_()


def sigmoid(x):
    """The sigmoid of a Value or an array.

    :param x: Tape value or array to transform elementwise.
    """
    if isinstance(x, (Value, _Sym)):
        return x.sigmoid()
    return _ext.sigmoid(_f32(x))


def tanh(x):
    """The tanh of a Value or an array.

    :param x: Tape value or array to transform elementwise.
    """
    if isinstance(x, (Value, _Sym)):
        return x.tanh()
    return _ext.tanh(_f32(x))


def _activation(name, input, *options):
    """Run the native activation `name`, on the tape of a Value or directly."""
    if isinstance(input, _Sym):
        raise TypeError(f"ember.compile: {name} is not supported in a formula")
    if isinstance(input, Value):
        t = input._tape
        t._check(input)
        return Value(t, getattr(t._tape, name)(input._id, *options))
    return getattr(_ext, name)(_f32(input), *options)


def _finite_option(name, option, value) -> float:
    if not isinstance(value, Real):
        raise TypeError(
            f"{name}: {option} must be a number, not {type(value).__name__}"
        )
    value = float(value)
    if not math.fabs(value) < _F32_LIMIT:
        raise ValueError(f"{name}: {option} must be finite in float32")
    return value


def _gelu_mode(approximate) -> str:
    if approximate not in ("none", "tanh"):
        raise ValueError(
            f"gelu: approximate must be 'none' or 'tanh', not {approximate!r}"
        )
    return approximate


def gelu(input, *, approximate: str = "none"):
    """The GELU of a Value or an array, as `torch.nn.functional.gelu`.

    `ember.compile` formulas do not support it. Positive infinity stays
    infinite, while the exact form in PyTorch gives NaN there on the CPU.

    :param input: Tape value of any layout or array to transform elementwise.
    :param approximate: ``"none"`` for the exact form, ``"tanh"`` for the tanh
        approximation.
    """
    return _activation("gelu", input, _gelu_mode(approximate))


def leaky_relu(input, *, negative_slope: float = 0.01):
    """`x` where it is positive and `negative_slope * x` elsewhere, as
    `torch.nn.functional.leaky_relu`.

    `ember.compile` formulas do not support it.

    :param input: Tape value of any layout or array to transform elementwise.
    :param negative_slope: Multiplier for inputs that are not positive, finite
        in float32. A captured step keeps the value it had at capture.
    """
    slope = _finite_option("leaky_relu", "negative_slope", negative_slope)
    return _activation("leaky_relu", input, slope)


def silu(input):
    """`x * sigmoid(x)` of a Value or an array, as `torch.nn.functional.silu`.

    `ember.compile` formulas do not support it.

    :param input: Tape value of any layout or array to transform elementwise.
    """
    return _activation("silu", input)


def elu(input, *, alpha: float = 1.0):
    """`x` where it is positive and `alpha * (exp(x) - 1)` elsewhere, as
    `torch.nn.functional.elu`.

    `ember.compile` formulas do not support it. The gradient at NaN is NaN,
    while PyTorch can give 1 there.

    :param input: Tape value of any layout or array to transform elementwise.
    :param alpha: Scale of the curve for negative inputs, finite in float32. A
        captured step keeps the value it had at capture.
    """
    return _activation("elu", input, _finite_option("elu", "alpha", alpha))


def _softplus_options(beta, threshold) -> tuple[float, float]:
    beta = _finite_option("softplus", "beta", beta)
    if not np.float32(beta) > 0:
        raise ValueError("softplus: beta must be positive in float32")
    return beta, _finite_option("softplus", "threshold", threshold)


def softplus(input, *, beta: float = 1.0, threshold: float = 20.0):
    """`log(1 + exp(beta * x)) / beta`, a smooth ReLU, as
    `torch.nn.functional.softplus`.

    `ember.compile` formulas do not support it. Unlike PyTorch, `beta` must be
    positive, and a high `threshold` does not overflow.

    :param input: Tape value of any layout or array to transform elementwise.
    :param beta: Sharpness of the curve, finite and positive in float32.
    :param threshold: Value of ``beta * x`` above which the output is the
        input, finite in float32. A captured step keeps the `beta` and
        `threshold` it had at capture.
    """
    return _activation("softplus", input, *_softplus_options(beta, threshold))


def _as_value(tape: Tape, p) -> Value:
    if isinstance(p, Value):
        tape._check(p)
        return p
    if isinstance(p, Parameter):
        return tape.param(p)
    raise TypeError(f"expected a Value or a Parameter, got {type(p).__name__}")


def linear(x, weight, bias=None):
    """x @ weight.T + bias, as `torch.nn.functional.linear`.

    On a Value, `weight` and `bias` are Parameters or Values; on an array,
    they are arrays or Parameters.

    :param x: Input batch.
    :param weight: Matrix with one row per output feature.
    :param bias: Optional offset per output feature.
    """
    if isinstance(x, Value):
        t = x._tape
        w = _as_value(t, weight)
        b = -1 if bias is None else _as_value(t, bias)._id
        t._check(x, w)
        return Value(t, t._tape.linear(x._id, w._id, b))
    from . import matmul_nt  # the 2D product of ember/__init__.py

    w = weight.numpy() if isinstance(weight, Parameter) else weight
    y = matmul_nt(_f32(x), _f32(w))
    if bias is not None:
        b = bias.numpy() if isinstance(bias, Parameter) else _f32(bias)
        if b.shape not in ((y.shape[1],), (1, y.shape[1])):
            raise ValueError("linear bias must have one entry per output feature")
        y += b
    return y


def conv2d(x, weight, bias=None, stride: int = 1, padding: int = 0):
    """A 2D convolution of NCHW images, as `torch.nn.functional.conv2d`.

    :param x: Batch of NCHW images.
    :param weight: Filters indexed by output channel, input channel, row and column.
    :param bias: Optional offset per output channel.
    :param stride: Step between adjacent windows along each spatial axis.
    :param padding: Zero padding on each side.
    """
    if isinstance(x, Value):
        t = x._tape
        w = _as_value(t, weight)
        b = -1 if bias is None else _as_value(t, bias)._id
        t._check(x, w)
        return Value(t, t._tape.conv2d(x._id, w._id, b, (stride, padding)))
    w = weight.numpy() if isinstance(weight, Parameter) else _f32(weight)
    if isinstance(bias, Parameter):
        bias = bias.numpy()
    b = None if bias is None else _f32(bias).reshape(-1)
    return _ext.conv2d(_f32(x), w, b, stride, padding)


def max_pool2d(x, kernel: int, stride: int | None = None):
    """Max pooling of NCHW images over square windows, without padding.

    :param x: Batch of NCHW images.
    :param kernel: Side length of the pooling window.
    :param stride: Step between windows, defaulting to ``kernel``.
    """
    if kernel <= 0 or (stride is not None and stride <= 0):
        raise ValueError("max_pool2d requires positive kernel and stride")
    s = kernel if stride is None else stride
    if isinstance(x, Value):
        x._tape._check(x)
        return Value(x._tape, x._tape._tape.max_pool2d(x._id, kernel, s))
    return _ext.max_pool2d(_f32(x), kernel, s)


def _class_options(name, taped, weight, ignore_index):
    """The class weights as a raw tensor and the ignored index as an int64."""
    if ignore_index is not None:
        ignore_index = operator.index(ignore_index)
        if not -(2**63) <= ignore_index < 2**63:
            raise ValueError(f"{name}: ignore_index must fit in int64")
    if weight is None:
        return None, ignore_index
    if taped:
        if not isinstance(weight, Tensor) or weight.dtype != "float32":
            raise TypeError(f"{name}: a taped call needs weight as a float32 Tensor")
    elif isinstance(weight, (Tensor, Value, Parameter)):
        raise TypeError(f"{name}: an array call needs weight as an array")
    else:
        weight = Tensor(weight, dtype="float32")
    return weight._t, ignore_index


def _class_labels(name, labels):
    """Host labels as int64, without wrapping large unsigned labels."""
    labels = np.asarray(labels)
    if labels.ndim != 1 or labels.dtype.kind not in "iu":
        raise ValueError(f"{name} requires a vector of integer labels")
    if labels.dtype.kind == "u" and labels.size and int(labels.max()) > 2**63 - 1:
        raise ValueError(f"{name}: label {labels.max()} out of range")
    return np.ascontiguousarray(labels, dtype=np.int64)


def _class_loss(name, input, target, options):
    """Run the native loss `name` on one integer class per row."""
    taped = isinstance(input, Value)
    if isinstance(target, Tensor):
        if not taped:
            scores = "logits" if name == "cross_entropy" else "log-probabilities"
            raise TypeError(f"{name}: labels in a Tensor need {scores} on a tape")
        input._tape._check(input)
        t = input._tape
        op = getattr(t._tape, f"{name}_tensor")
        return Value(t, op(input._id, target._t, options))
    target = _class_labels(name, target)
    if taped:
        input._tape._check(input)
        t = input._tape
        return Value(t, getattr(t._tape, name)(input._id, target, options))
    t = Tape()._tape
    loss = getattr(t, name)(t.input(_f32(input), ""), target, options)
    return t.value(loss) if options[2] == "none" else t.item(loss)


def cross_entropy(
    logits,
    labels,
    *,
    weight=None,
    ignore_index: int | None = None,
    reduction: str = "mean",
    label_smoothing: float = 0.0,
):
    """The cross-entropy of logits [n, classes] and n integer labels, as
    `torch.nn.functional.cross_entropy` with class indices.

    Two defaults differ from PyTorch: no label is ignored unless
    `ignore_index` is given, so pass -100 for padding, and the options are
    keyword-only.

    On a GPU, labels in an int32 or int64 `Tensor` there stay on the GPU; an array of
    labels is copied there at each call, which a captured step cannot do. A
    label out of range raises an error on the CPU and gives an infinite loss on
    the GPU.

    Integer tensors default to int32: use ``dtype="int64"`` when you create a
    `Tensor` for wider labels.

    :param logits: Scores of shape (n, classes).
    :param labels: Vector of n integer class indices.
    :param weight: Optional weight of each class: an array for array logits, or
        a float32 `Tensor` on the device of taped logits. It gets no gradient.
    :param ignore_index: Label whose rows add no loss, gradient or weight.
    :param reduction: ``"mean"`` divides by the summed weights of the labels
        that count, ``"sum"`` adds the rows and ``"none"`` returns each row.
    :param label_smoothing: Share of each target spread evenly over all
        classes, from 0 to 1.
    :return: Tape value for taped logits. For arrays, a float, or a float32
        array of n losses with ``reduction="none"``.
    """
    taped = isinstance(logits, Value)
    weight, ignore_index = _class_options("cross_entropy", taped, weight, ignore_index)
    options = (weight, ignore_index, reduction, float(label_smoothing))
    return _class_loss("cross_entropy", logits, labels, options)


def nll_loss(
    input,
    target,
    *,
    weight=None,
    ignore_index: int | None = None,
    reduction: str = "mean",
):
    """The negative log-likelihood of log-probabilities [n, classes] and n
    integer labels, as `torch.nn.functional.nll_loss` with class indices.

    Use `cross_entropy` for raw scores. As there, no label is ignored unless
    `ignore_index` is given, a label out of range raises an error on the CPU
    and gives an infinite loss on the GPU, and wide labels need a `Tensor`
    created with ``dtype="int64"``.

    :param input: Log-probabilities of shape (n, classes).
    :param target: Vector of n integer class indices.
    :param weight: Optional weight of each class: an array for array input, or
        a float32 `Tensor` on the device of a taped input. It gets no gradient.
    :param ignore_index: Label whose rows add no loss, gradient or weight.
    :param reduction: ``"mean"`` divides by the summed weights of the labels
        that count, ``"sum"`` adds the rows and ``"none"`` returns each row.
    :return: Tape value for a taped input. For arrays, a float, or a float32
        array of n losses with ``reduction="none"``.
    """
    weight, ignore_index = _class_options(
        "nll_loss", isinstance(input, Value), weight, ignore_index
    )
    return _class_loss("nll_loss", input, target, (weight, ignore_index, reduction))


def _elementwise_loss(name, input, target, *options):
    """Run the native loss `name` on two operands of one shape. The first
    option is the reduction."""
    operands = (input, target)
    values = [v for v in operands if isinstance(v, Value)]
    if not values:
        if any(isinstance(v, (Tensor, Parameter)) for v in operands):
            raise TypeError(f"{name}: a Tensor or Parameter needs a Value on a tape")
        t = Tape()
        ids = [t.input(_f32(v))._id for v in operands]
        loss = t._tape.elementwise_loss(name, *ids, options)
        return t._tape.value(loss) if options[0] == "none" else t._tape.item(loss)
    t = values[0]._tape
    t._check(*values)

    def record(v):
        if isinstance(v, (Value, Parameter)):
            return _as_value(t, v)
        if not isinstance(v, Tensor) and values[0].device != "cpu":
            v = Tensor(_f32(v), values[0].device)
        return t.input(v)

    ids = [record(v)._id for v in operands]
    return Value(t, t._tape.elementwise_loss(name, *ids, options))


def binary_cross_entropy_with_logits(input, target, *, reduction: str = "mean"):
    """The binary cross-entropy of raw scores and target probabilities, as
    `torch.nn.functional.binary_cross_entropy_with_logits` without its weights.

    It works on the scores directly, so large scores do not overflow and small
    losses do not round to zero. The shapes must match exactly.

    If one operand is a tape value, the other can be a value on that tape, a
    `Parameter`, a float32 `Tensor` or an array. Values and parameters can get
    gradients, also as the target. On a GPU an array is copied there at each
    call, which a captured step cannot do.

    :param input: Raw scores of any shape.
    :param target: Probabilities from 0 to 1, of the same shape. The range is
        not checked.
    :param reduction: ``"mean"`` over all elements, ``"sum"`` or ``"none"``.
    :return: Tape value if an operand is one. For arrays, a float, or a float32
        array with ``reduction="none"``.
    """
    return _elementwise_loss(
        "binary_cross_entropy_with_logits", input, target, reduction
    )


def l1_loss(input, target, *, reduction: str = "mean"):
    """The absolute difference of each element, as
    `torch.nn.functional.l1_loss`. Equal elements get a zero gradient.

    The operands follow `binary_cross_entropy_with_logits`: if one is a tape
    value, the other can be a value, `Parameter`, float32 `Tensor` or array of
    the same shape, and both can get gradients.

    :param input: Predictions of any shape.
    :param target: Values of the same shape.
    :param reduction: ``"mean"`` over all elements, ``"sum"`` or ``"none"``.
    :return: Tape value if an operand is one. For arrays, a float, or a float32
        array with ``reduction="none"``.
    """
    return _elementwise_loss("l1_loss", input, target, reduction)


def huber_loss(input, target, *, reduction: str = "mean", delta: float = 1.0):
    """Half the squared error up to `delta` and a linear error beyond it, as
    `torch.nn.functional.huber_loss`.

    The operands follow `binary_cross_entropy_with_logits`: if one is a tape
    value, the other can be a value, `Parameter`, float32 `Tensor` or array of
    the same shape, and both can get gradients.

    :param input: Predictions of any shape.
    :param target: Values of the same shape.
    :param reduction: ``"mean"`` over all elements, ``"sum"`` or ``"none"``.
    :param delta: Error at which the loss turns linear, finite and positive.
        A captured step keeps the value it had at capture.
    :return: Tape value if an operand is one. For arrays, a float, or a float32
        array with ``reduction="none"``.
    """
    return _elementwise_loss("huber_loss", input, target, reduction, float(delta))


def kl_div(input, target, *, reduction: str = "mean", log_target: bool = False):
    """The Kullback-Leibler divergence of log-probabilities `input` from the
    distribution `target`, as `torch.nn.functional.kl_div`.

    The operands follow `binary_cross_entropy_with_logits`: if one is a tape
    value, the other can be a value, `Parameter`, float32 `Tensor` or array of
    the same shape, and both can get gradients.

    :param input: Log-probabilities of any shape.
    :param target: Probabilities of the same shape, or log-probabilities with
        `log_target`.
    :param reduction: ``"mean"`` over all elements, ``"batchmean"`` to divide the
        sum by the first dimension, which is the mathematical definition,
        ``"sum"`` or ``"none"``.
    :param log_target: Whether `target` holds log-probabilities.
    :return: Tape value if an operand is one. For arrays, a float, or a float32
        array with ``reduction="none"``.
    """
    return _elementwise_loss("kl_div", input, target, reduction, bool(log_target))


def mse_loss(prediction, target, *, reduction: str = "mean"):
    """The squared difference of each element, as
    `torch.nn.functional.mse_loss`.

    The operands follow `binary_cross_entropy_with_logits`: if one is a tape
    value, the other can be a value, `Parameter`, float32 `Tensor` or array of
    the same shape, and both can get gradients.

    :param prediction: Predictions of any shape.
    :param target: Values of the same shape.
    :param reduction: ``"mean"`` over all elements, ``"sum"`` or ``"none"``.
    :return: Tape value if an operand is one. For arrays, a float, or a float32
        array with ``reduction="none"``.
    """
    if isinstance(prediction, Value) or isinstance(target, Value):
        return _elementwise_loss("mse_loss", prediction, target, reduction)
    _loss_reduction("mse_loss", reduction)
    p, t = _f32(prediction), _f32(target)
    if p.shape != t.shape or not p.size:
        raise ValueError("mse_loss requires matching, non-empty shapes")
    d = p - t
    if reduction == "none":
        return np.asarray(d * d)
    return float(np.sum(d * d) if reduction == "sum" else np.mean(d * d))


def seed(value: int) -> None:
    """Seed the random numbers that initialize new layers.

    :param value: Integer seed for the shared random stream.
    """
    _ext.seed(int(value))


def get_rng_state() -> np.ndarray:
    """Return a detached uint32 snapshot of Ember's shared host Philox stream."""
    return np.array(_ext.get_rng_state(), dtype=np.uint32)


def _validate_rng_state(state):
    if (
        not isinstance(state, np.ndarray)
        or state.dtype != np.uint32
        or state.shape != (11,)
        or state[10] > 4
    ):
        raise ValueError("expected 11 uint32 Philox words with cache index 0..4")


def set_rng_state(state: np.ndarray) -> None:
    """Restore a get_rng_state() snapshot between random operations.

    :param state: Snapshot of 11 uint32 Philox words, including the cache index.
    """
    _validate_rng_state(state)
    _ext.set_rng_state(state.tolist())


# --------------------------------------------------------------------------- #
# Parameters and layers
# --------------------------------------------------------------------------- #


class Parameter:
    """A trainable float32 tensor and its gradient, shared between a layer,
    the tapes it is used on and an optimizer.

    :param data: Initial parameter values.
    :param name: Optional name used when recording the parameter on a tape.
    :param device: Device on which to store the parameter.
    """

    def __init__(self, data, name: str = "", device: str = "cpu") -> None:
        self._p = (
            data
            if isinstance(data, _ext.Parameter)
            else _ext.parameter(_f32(data), _device(device))
        )
        self.name = name
        self._optimizers = weakref.WeakSet()

    @property
    def dtype(self) -> str:
        """The master weight dtype. Mixed-precision tapes also keep float32 masters."""
        return "float32"

    @property
    def shape(self) -> tuple:
        """The size of each dimension."""
        return tuple(self._p.shape())

    @property
    def device(self) -> str:
        """Where the data is: "cpu" or "gpu:N"."""
        return str(self._p.device())

    def numpy(self) -> np.ndarray:
        """A copy of the data."""
        return self._p.numpy()

    @property
    def grad(self) -> np.ndarray | None:
        """A copy of the gradient, or None if there is none."""
        return self._p.grad()

    def grad_tensor(self) -> Tensor | None:
        """Return a writable float32 view of the current gradient, or None.

        The view stays on the parameter's device and owns a reference to the
        buffer. Later backward passes can reuse that buffer. Check this method
        again after zero_grad() to see whether a new gradient exists. Use
        `grad` for a NumPy snapshot.
        """
        grad = self._p.grad_tensor()
        return None if grad is None else Tensor(grad)

    @property
    def requires_grad(self) -> bool:
        """Whether a new tape tracks this parameter."""
        return bool(self._p.trainable())

    def requires_grad_(self, enabled: bool = True) -> Parameter:
        """Freeze or unfreeze between steps. Freezing clears accumulated gradients.

        :param enabled: Track gradients if true, freeze otherwise.
        :return: This parameter.
        """
        self._p.set_trainable(bool(enabled))
        return self

    def assign(self, array) -> None:
        """Overwrite the data with an array of the same shape.

        :param array: Replacement parameter values.
        :raises ValueError: If the shapes differ.
        """
        a = _f32(array)
        if a.shape != self.shape:
            raise ValueError(
                f"cannot assign an array of shape {a.shape} to a parameter of shape {self.shape}"
            )
        self._p.assign(a)

    def __repr__(self) -> str:
        return f"Parameter(shape={self.shape})"


class Module:
    """Base class of layers. A subclass sets `forward`, with any arguments;
    calling the module on a Value records it on that value's tape, calling it
    on an array runs it directly."""

    training = True

    def forward(self, *args, **kwargs):
        """The output for the inputs. A `Value` is recorded on its tape and
        gives a `Value`; an array runs directly and gives an array. A subclass
        writes this method with the arguments it needs; call the module
        itself, such as `model(x)` or `model(x, mask=m)`, to use it.

        :param args: Input arrays or tape values.
        :param kwargs: Inputs and options passed by name.
        """
        raise NotImplementedError

    def __call__(self, *args, **kwargs):
        """`model(x)`: the same as `forward(x)`, with any arguments.

        :param args: Positional arguments passed to ``forward``.
        :param kwargs: Keyword arguments passed to ``forward``.
        """
        return self.forward(*args, **kwargs)

    def requires_grad_(self, enabled: bool = True) -> Module:
        """Set gradient tracking on every parameter between steps.

        :param enabled: Track gradients if true, freeze otherwise.
        :return: This module.
        """
        for parameter in self.parameters():
            parameter.requires_grad_(enabled)
        return self

    def _walk(self, *, persistent_only=False):
        # Parameters and buffers can be shared through several module paths.
        # Keep the first path and break cycles, even through Python containers.
        seen = set()

        def visit(value, path, persistent=None):
            if (
                not isinstance(value, (Parameter, Module, list, tuple, dict))
                and persistent is None
            ):
                return
            if id(value) in seen:
                return
            seen.add(id(value))
            if isinstance(value, Module):
                yield path, value, None
                buffers = vars(value).get("_registered_buffers", {})
                for key, child in vars(value).items():
                    if key == "_registered_buffers":
                        continue
                    if isinstance(value, Sequential) and key == "modules":
                        yield from visit(child, path)
                        continue
                    flag = buffers.get(key)
                    if flag is not None and not isinstance(child, Tensor):
                        raise TypeError(f"registered buffer {key!r} must be a Tensor")
                    if flag is not None and not child.is_contiguous():
                        raise ValueError(
                            f"registered buffer {key!r} must be contiguous"
                        )
                    if persistent_only and flag is False:
                        continue
                    yield from visit(child, f"{path}.{key}" if path else key, flag)
            elif isinstance(value, (list, tuple, dict)):
                pairs = value.items() if isinstance(value, dict) else enumerate(value)
                for key, child in pairs:
                    if isinstance(child, (Parameter, Module, list, tuple, dict)):
                        if (
                            not isinstance(key, (int, str))
                            or not str(key)
                            or "." in str(key)
                        ):
                            raise ValueError(
                                "expected a nonempty module key without dots"
                            )
                        yield from visit(child, f"{path}.{key}" if path else str(key))
            else:
                yield path, value, persistent

        paths = set()
        for path, obj, flag in visit(self, ""):
            if path in paths:
                raise ValueError(f"duplicate module path {path!r}")
            paths.add(path)
            yield path, obj, flag

    def named_modules(self) -> list[tuple[str, Module]]:
        """Unique modules in depth-first order, including self at the empty path."""
        return [(n, v) for n, v, _ in self._walk() if isinstance(v, Module)]

    def named_parameters(self) -> list[tuple[str, Parameter]]:
        """Unique parameters, including frozen ones, by dotted attribute path."""
        return [(n, v) for n, v, _ in self._walk() if isinstance(v, Parameter)]

    def parameters(self) -> list[Parameter]:
        """All parameters once, in the order of `named_parameters()`."""
        return [v for _, v in self.named_parameters()]

    def register_buffer(
        self, name: str, tensor: Tensor, persistent: bool = True
    ) -> None:
        """Attach a non-parameter tensor. Nonpersistent buffers move but are not saved.

        :param name: Attribute name for the buffer.
        :param tensor: Contiguous tensor to register.
        :param persistent: Include the buffer in the module state.
        """
        if (
            not isinstance(name, str)
            or not name.isidentifier()
            or name == "_registered_buffers"
        ):
            raise ValueError("a buffer name must be an attribute name")
        if not isinstance(tensor, Tensor) or type(persistent) is not bool:
            raise TypeError("expected a Tensor and a boolean persistence flag")
        if not tensor.is_contiguous():
            raise ValueError("registered buffers must be contiguous")
        buffers = vars(self).get("_registered_buffers", {})
        if name not in buffers and hasattr(self, name):
            raise ValueError(f"attribute {name!r} already exists")
        setattr(self, name, tensor)
        buffers[name] = persistent
        self._registered_buffers = buffers

    def named_buffers(self) -> list[tuple[str, Tensor]]:
        """Unique registered buffers, including nonpersistent ones, by path."""
        return [(n, v) for n, v, flag in self._walk() if flag is not None]

    def buffers(self) -> list[Tensor]:
        """All buffers once, in the order of `named_buffers()`."""
        return [v for _, v in self.named_buffers()]

    def train(self, mode: bool = True) -> Module:
        """Set `training` recursively. Gradient recording is independent of this flag.

        :param mode: Use training mode if true, evaluation mode otherwise.
        :return: This module.
        """
        if type(mode) is not bool:
            raise TypeError("training mode must be a bool")
        for _, module in self.named_modules():
            module.training = mode
        return self

    def eval(self) -> Module:
        """Set evaluation mode recursively, equivalent to `train(False)`."""
        return self.train(False)

    def to(self, device=None, *, dtype=None) -> Module:
        """Move parameters and buffers in place before optimizer setup and capture.

        Only float32 master weights are supported. Integer and boolean buffers
        keep their dtype. Use a bfloat16 tape for mixed-precision computation.

        :param device: Destination device, or ``None`` to keep the current devices.
        :param dtype: Optional master weight type, restricted to float32.
        :return: This module.
        """
        if dtype is not None and _dtype(dtype) != "float32":
            raise TypeError("modules require float32 master weights")
        if device is None:
            return self
        target = _device(device)
        if target == "gpu":
            target = "gpu:0"
        if target.startswith("gpu:") and int(target[4:]) >= gpu_count():
            raise ValueError(f"unavailable device {target!r}")
        items = [
            v
            for _, v, _ in self._walk()
            if isinstance(v, (Parameter, Tensor)) and v.device != target
        ]
        for v in items:
            if isinstance(v, Parameter) and (v._optimizers or v.grad is not None):
                raise RuntimeError(
                    "move the model before optimizer construction and before backward"
                )
        replacements = []
        for v in items:
            if isinstance(v, Parameter):
                moved = Parameter(v.numpy(), v.name, device=target)
                moved.requires_grad_(v.requires_grad)
                replacements.append((v, "_p", moved._p))
            else:
                replacements.append((v, "_t", v.to(target)._t))
        for obj, attr, handle in replacements:
            setattr(obj, attr, handle)
        return self

    def _state(self, named):
        state = {}
        index = 0
        for path, obj, persistent in self._walk(persistent_only=True):
            if isinstance(obj, Parameter):
                key = path if named else f"p{index}"
                index += 1
            elif persistent:
                key = path if named else f"buffer.{path}"
            else:
                continue
            state[key] = obj
        return state

    def _legacy_parameters(self, limit):
        # 0.4.x traversed direct parameters and modules (including modules
        # in lists), writing tied values more than once. Reject truncated
        # states, cycles and aliases with contradictory arrays.
        params = []
        stack = set()

        def append(module):
            if id(module) in stack:
                raise ValueError("cyclic legacy module")
            stack.add(id(module))
            for value in vars(module).values():
                if isinstance(value, Parameter):
                    params.append(value)
                    if len(params) > limit:
                        raise ValueError("incomplete legacy state")
                elif isinstance(value, Module):
                    append(value)
                elif isinstance(value, (list, tuple)):
                    for child in value:
                        if isinstance(child, Module):
                            append(child)
            stack.remove(id(module))

        append(self)
        return {f"p{i}": p for i, p in enumerate(params)}

    def state_dict(self, *, named: bool = False) -> dict[str, np.ndarray]:
        """Copy weights and persistent buffers to host arrays.

        :param named: Use dotted paths if true. The default keeps the positional
            ``p0``, ``p1``, … keys and prefixes buffer paths with ``buffer.``.
        :return: Mapping from keys to independent arrays.
        """
        return {k: v.numpy() for k, v in self._state(named).items()}

    def _validate_state_dict(self, state, *, named=None):
        if named is not None and type(named) is not bool:
            raise TypeError("named must be a bool or None")
        targets = self._state(named is True)
        keys = set(state.keys())
        if named is None and keys != targets.keys():
            targets = self._state(True)
        if (
            named is not True
            and len(keys) > len(targets)
            and keys == {f"p{i}" for i in range(len(keys))}
        ):
            legacy = self._legacy_parameters(len(keys))
            if set(map(id, legacy.values())) == set(map(id, targets.values())):
                targets = legacy
        if keys != targets.keys():
            raise ValueError(
                f"state keys do not match: missing {targets.keys() - keys}, unexpected {keys - targets.keys()}"
            )
        copies = {}
        for key, obj in targets.items():
            value = np.asarray(state[key])
            if value.shape != obj.shape or value.dtype != np.dtype(obj.dtype):
                raise ValueError(
                    f"{key}: expected {obj.dtype} {obj.shape}, got {value.dtype} {value.shape}"
                )
            if id(obj) in copies:
                if copies[id(obj)][1].tobytes() != value.tobytes():
                    raise ValueError(f"{key}: conflicting values for a tied parameter")
            else:
                copies[id(obj)] = (obj, value.copy(order="C"))
        return list(copies.values())

    def load_state_dict(self, state: dict, *, named: bool | None = None) -> None:
        """Validate all keys, shapes and dtypes before restoring in place.

        :param state: Mapping from keys to weight and buffer arrays.
        :param named: By default positional keys are tried first, then dotted names.
            Set ``True`` to require dotted names, including for fields named ``p0``.
        """
        for obj, value in self._validate_state_dict(state, named=named):
            if isinstance(obj, Parameter):
                obj.assign(value)
            else:
                obj.copy_from(value)


class Linear(Module):
    """y = x @ weight.T + bias, as `torch.nn.Linear`. The weight is
    [out_features, in_features], Xavier-uniform; the bias is zero. The
    weights are drawn on the CPU and copied to `device`, so a seed gives the
    same model on every device.

    :param in_features: Number of input features.
    :param out_features: Number of output features.
    :param bias: Include a trainable bias.
    :param device: Device on which to store the parameters.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        device: str = "cpu",
    ) -> None:
        w, b = _ext.linear_parameters(in_features, out_features, bias, _device(device))
        self.in_features = in_features
        self.out_features = out_features
        self.weight = Parameter(w, "weight")
        self.bias = None if b is None else Parameter(b, "bias")

    def forward(self, x):
        return linear(x, self.weight, self.bias)

    def __repr__(self) -> str:
        dev = "" if self.weight.device == "cpu" else f", device={self.weight.device!r}"
        return f"Linear({self.in_features}, {self.out_features}, bias={self.bias is not None}{dev})"


def _loss_reduction(name, reduction, allowed=("none", "sum", "mean")) -> str:
    if reduction not in allowed:
        raise ValueError(f"{name}: invalid loss reduction: {reduction}")
    return reduction


class _ClassLoss(Module):
    """The options that `NLLLoss` and `CrossEntropyLoss` share."""

    def __init__(self, weight, ignore_index, reduction) -> None:
        name = type(self).__name__
        self.reduction = _loss_reduction(name, reduction)
        _, self.ignore_index = _class_options(name, True, None, ignore_index)
        if weight is None:
            self.weight = None
            return
        if not isinstance(weight, Tensor) or weight.dtype != "float32":
            raise TypeError(f"{name} needs weight as a float32 Tensor")
        if len(weight.shape) != 1 or not weight.shape[0]:
            raise ValueError(f"{name}: expected nonempty class weights [classes]")
        # A second wrapper, so moving the module leaves the caller's tensor.
        self.register_buffer("weight", Tensor(weight._t))

    def _options(self, input) -> dict:
        weight = self.weight
        if weight is not None and not isinstance(input, Value):
            weight = weight.numpy()
        return dict(
            weight=weight, ignore_index=self.ignore_index, reduction=self.reduction
        )


class NLLLoss(_ClassLoss):
    """`nn.functional.nll_loss` with fixed options, as `torch.nn.NLLLoss`.

    The weights are the buffer `weight`. It shares the memory of the tensor
    you pass until `to` moves the module.

    :param weight: Optional float32 `Tensor` with the weight of each class.
    :param ignore_index: Label whose rows add no loss, gradient or weight.
        Unlike PyTorch, no label is ignored by default.
    :param reduction: ``"mean"``, ``"sum"`` or ``"none"``.
    """

    def __init__(
        self,
        *,
        weight: Tensor | None = None,
        ignore_index: int | None = None,
        reduction: str = "mean",
    ) -> None:
        super().__init__(weight, ignore_index, reduction)

    def forward(self, input, target):
        """The loss of log-probabilities and integer labels.

        :param input: Log-probabilities of shape (n, classes).
        :param target: Vector of n integer class indices.
        """
        return nll_loss(input, target, **self._options(input))


class CrossEntropyLoss(_ClassLoss):
    """`nn.functional.cross_entropy` with fixed options, as
    `torch.nn.CrossEntropyLoss` with class indices.

    The weights are the buffer `weight`. It shares the memory of the tensor
    you pass until `to` moves the module.

    :param weight: Optional float32 `Tensor` with the weight of each class.
    :param ignore_index: Label whose rows add no loss, gradient or weight.
        Unlike PyTorch, no label is ignored by default.
    :param reduction: ``"mean"``, ``"sum"`` or ``"none"``.
    :param label_smoothing: Share of each target spread evenly over all
        classes, from 0 to 1.
    """

    def __init__(
        self,
        *,
        weight: Tensor | None = None,
        ignore_index: int | None = None,
        reduction: str = "mean",
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__(weight, ignore_index, reduction)
        self.label_smoothing = _finite_option(
            "CrossEntropyLoss", "label_smoothing", label_smoothing
        )
        if not 0 <= self.label_smoothing <= 1:
            raise ValueError("CrossEntropyLoss: label_smoothing must be in [0, 1]")

    def forward(self, input, target):
        """The loss of raw scores and integer labels.

        :param input: Scores of shape (n, classes).
        :param target: Vector of n integer class indices.
        """
        return cross_entropy(
            input,
            target,
            label_smoothing=self.label_smoothing,
            **self._options(input),
        )


class BCEWithLogitsLoss(Module):
    """`nn.functional.binary_cross_entropy_with_logits` with a fixed
    reduction, as `torch.nn.BCEWithLogitsLoss` without its weights.

    :param reduction: ``"mean"``, ``"sum"`` or ``"none"``.
    """

    def __init__(self, *, reduction: str = "mean") -> None:
        self.reduction = _loss_reduction("BCEWithLogitsLoss", reduction)

    def forward(self, input, target):
        """The loss of raw scores and target probabilities.

        :param input: Raw scores of any shape.
        :param target: Probabilities from 0 to 1, of the same shape.
        """
        return binary_cross_entropy_with_logits(input, target, reduction=self.reduction)


class MSELoss(Module):
    """`nn.functional.mse_loss` with a fixed reduction, as `torch.nn.MSELoss`.

    :param reduction: ``"mean"``, ``"sum"`` or ``"none"``.
    """

    def __init__(self, *, reduction: str = "mean") -> None:
        self.reduction = _loss_reduction("MSELoss", reduction)

    def forward(self, input, target):
        """The squared error of the predictions.

        :param input: Predictions of any shape.
        :param target: Values of the same shape.
        """
        return mse_loss(input, target, reduction=self.reduction)


class L1Loss(Module):
    """`nn.functional.l1_loss` with a fixed reduction, as `torch.nn.L1Loss`.

    :param reduction: ``"mean"``, ``"sum"`` or ``"none"``.
    """

    def __init__(self, *, reduction: str = "mean") -> None:
        self.reduction = _loss_reduction("L1Loss", reduction)

    def forward(self, input, target):
        """The absolute error of the predictions.

        :param input: Predictions of any shape.
        :param target: Values of the same shape.
        """
        return l1_loss(input, target, reduction=self.reduction)


class HuberLoss(Module):
    """`nn.functional.huber_loss` with fixed options, as `torch.nn.HuberLoss`.

    :param reduction: ``"mean"``, ``"sum"`` or ``"none"``.
    :param delta: Error at which the loss turns linear, finite and positive in
        float32.
    """

    def __init__(self, *, reduction: str = "mean", delta: float = 1.0) -> None:
        self.reduction = _loss_reduction("HuberLoss", reduction)
        self.delta = _finite_option("HuberLoss", "delta", delta)
        if not np.float32(self.delta) > 0:
            raise ValueError("HuberLoss: delta must be positive in float32")

    def forward(self, input, target):
        """The Huber loss of the predictions.

        :param input: Predictions of any shape.
        :param target: Values of the same shape.
        """
        return huber_loss(input, target, reduction=self.reduction, delta=self.delta)


class KLDivLoss(Module):
    """`nn.functional.kl_div` with fixed options, as `torch.nn.KLDivLoss`.

    :param reduction: ``"mean"`` over all elements, ``"batchmean"`` to divide
        the sum by the first dimension, ``"sum"`` or ``"none"``.
    :param log_target: Whether the target holds log-probabilities.
    """

    def __init__(self, *, reduction: str = "mean", log_target: bool = False) -> None:
        self.reduction = _loss_reduction(
            "KLDivLoss", reduction, ("none", "sum", "mean", "batchmean")
        )
        if not isinstance(log_target, (bool, np.bool_)):
            raise TypeError("KLDivLoss: log_target must be a bool")
        self.log_target = bool(log_target)

    def forward(self, input, target):
        """The divergence of the input from the target.

        :param input: Log-probabilities of any shape.
        :param target: Probabilities of the same shape, or log-probabilities
            with `log_target`.
        """
        return kl_div(
            input, target, reduction=self.reduction, log_target=self.log_target
        )


class Conv2d(Module):
    """A 2D convolution over NCHW images, as `torch.nn.Conv2d` with square
    kernels. He-uniform weights, a zero bias.

    :param in_channels: Number of input channels.
    :param out_channels: Number of output channels.
    :param kernel_size: Side length of each square kernel.
    :param stride: Step between windows along each spatial axis.
    :param padding: Zero padding on each side.
    :param bias: Include a trainable bias per output channel.
    :param device: Device on which to store the parameters.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        bias: bool = True,
        device: str = "cpu",
    ) -> None:
        if stride <= 0 or padding < 0:
            raise ValueError("Conv2d requires positive stride and non-negative padding")
        w, b = _ext.conv2d_parameters(
            in_channels, out_channels, kernel_size, bias, _device(device)
        )
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.weight = Parameter(w, "weight")
        self.bias = None if b is None else Parameter(b, "bias")

    def forward(self, x):
        return conv2d(x, self.weight, self.bias, self.stride, self.padding)

    def __repr__(self) -> str:
        dev = "" if self.weight.device == "cpu" else f", device={self.weight.device!r}"
        return (
            f"Conv2d({self.in_channels}, {self.out_channels}, {self.kernel_size},"
            f" stride={self.stride}, padding={self.padding}{dev})"
        )


class ReLU(Module):
    """max(0, x).

    :param inplace: Overwrite the input on a tape if true.
    """

    def __init__(self, inplace: bool = False) -> None:
        self.inplace = inplace

    def forward(self, x):
        if self.inplace and isinstance(x, Value):
            return x.relu_()
        return relu(x)

    def __repr__(self) -> str:
        return "ReLU(inplace=True)" if self.inplace else "ReLU()"


class Sigmoid(Module):
    """1 / (1 + exp(-x)), as `torch.nn.Sigmoid`."""

    def forward(self, x):
        return sigmoid(x)

    def __repr__(self) -> str:
        return "Sigmoid()"


class Tanh(Module):
    """The hyperbolic tangent, as `torch.nn.Tanh`."""

    def forward(self, x):
        return tanh(x)

    def __repr__(self) -> str:
        return "Tanh()"


class GELU(Module):
    """`nn.functional.gelu` with a fixed form, as `torch.nn.GELU`.

    :param approximate: ``"none"`` for the exact form, ``"tanh"`` for the tanh
        approximation.
    """

    def __init__(self, *, approximate: str = "none") -> None:
        self.approximate = _gelu_mode(approximate)

    def forward(self, x):
        return gelu(x, approximate=self.approximate)

    def __repr__(self) -> str:
        return f"GELU(approximate={self.approximate!r})"


class LeakyReLU(Module):
    """`nn.functional.leaky_relu` with a fixed slope, as `torch.nn.LeakyReLU`.

    :param negative_slope: Multiplier for inputs that are not positive, finite
        in float32.
    """

    def __init__(self, *, negative_slope: float = 0.01) -> None:
        self.negative_slope = _finite_option(
            "leaky_relu", "negative_slope", negative_slope
        )

    def forward(self, x):
        return leaky_relu(x, negative_slope=self.negative_slope)

    def __repr__(self) -> str:
        return f"LeakyReLU(negative_slope={self.negative_slope})"


class SiLU(Module):
    """`x * sigmoid(x)`, as `torch.nn.SiLU`."""

    def forward(self, x):
        return silu(x)

    def __repr__(self) -> str:
        return "SiLU()"


class ELU(Module):
    """`nn.functional.elu` with a fixed scale, as `torch.nn.ELU`.

    :param alpha: Scale of the curve for negative inputs, finite in float32.
    """

    def __init__(self, *, alpha: float = 1.0) -> None:
        self.alpha = _finite_option("elu", "alpha", alpha)

    def forward(self, x):
        return elu(x, alpha=self.alpha)

    def __repr__(self) -> str:
        return f"ELU(alpha={self.alpha})"


class Softplus(Module):
    """`nn.functional.softplus` with fixed options, as `torch.nn.Softplus`.

    :param beta: Sharpness of the curve, finite and positive in float32.
    :param threshold: Value of ``beta * x`` above which the output is the
        input, finite in float32.
    """

    def __init__(self, *, beta: float = 1.0, threshold: float = 20.0) -> None:
        self.beta, self.threshold = _softplus_options(beta, threshold)

    def forward(self, x):
        return softplus(x, beta=self.beta, threshold=self.threshold)

    def __repr__(self) -> str:
        return f"Softplus(beta={self.beta}, threshold={self.threshold})"


class MaxPool2d(Module):
    """Max pooling of NCHW images over square windows, without padding, as
    `torch.nn.MaxPool2d`.

    :param kernel_size: Side length of the pooling window.
    :param stride: Step between windows, defaulting to ``kernel_size``.
    """

    def __init__(self, kernel_size: int, stride: int | None = None) -> None:
        if kernel_size <= 0 or (stride is not None and stride <= 0):
            raise ValueError("MaxPool2d requires positive kernel size and stride")
        self.kernel_size = kernel_size
        self.stride = stride

    def forward(self, x):
        return max_pool2d(x, self.kernel_size, self.stride)

    def __repr__(self) -> str:
        return (
            f"MaxPool2d({self.kernel_size}, stride={self.stride or self.kernel_size})"
        )


class Flatten(Module):
    """[batch, ...] to [batch, features]."""

    def forward(self, x):
        if isinstance(x, Value):
            return x.flatten()
        x = np.asarray(x)
        return x.reshape(x.shape[0], -1)

    def __repr__(self) -> str:
        return "Flatten()"


# The layer kinds of `Tape.chain` in the extension.
_LINEAR, _CONV2D, _RELU, _RELU_INPLACE, _SIGMOID, _TANH, _MAX_POOL2D, _FLATTEN = range(
    8
)
_PLAIN = {Sigmoid: _SIGMOID, Tanh: _TANH, Flatten: _FLATTEN}


def _layer(m: Module) -> tuple | None:
    """The record of a built-in layer for `Tape.chain`: (kind, weight, its
    name, bias, its name, a, b). None for every other module, also for a
    subclass, which can have its own `forward`."""
    kind = type(m)
    if kind is Linear or kind is Conv2d:
        w, b = m.weight, m.bias
        if type(w) is not Parameter or (b is not None and type(b) is not Parameter):
            return None
        return (
            _LINEAR if kind is Linear else _CONV2D,
            w._p,
            w.name,
            None if b is None else b._p,
            "" if b is None else b.name,
            m.stride if kind is Conv2d else 0,
            m.padding if kind is Conv2d else 0,
        )
    if kind is ReLU:
        return (_RELU_INPLACE if m.inplace else _RELU, None, "", None, "", 0, 0)
    if kind is MaxPool2d:
        stride = m.kernel_size if m.stride is None else m.stride
        return (_MAX_POOL2D, None, "", None, "", m.kernel_size, stride)
    if kind in _PLAIN:
        return (_PLAIN[kind], None, "", None, "", 0, 0)
    return None


def _chain(x, row: list[tuple[Module, tuple]]):
    """Record a row of built-in layers on `x` with one call into the
    extension. If a module before the row returned an array, the layers run
    one after another on it."""
    if not row:
        return x
    if not isinstance(x, Value):
        for m, _ in row:
            x = m(x)
        return x
    x._tape._check(x)
    return Value(x._tape, x._tape._tape.chain(x._id, [layer for _, layer in row]))


class Sequential(Module):
    """Modules applied one after another.

    :param modules: Layers in execution order.
    """

    def __init__(self, *modules: Module) -> None:
        self.modules = list(modules)

    def forward(self, x):
        if not isinstance(x, Value):
            for m in self.modules:
                x = m(x)
            return x
        # On a tape, each row of built-in layers is one call into the
        # extension. Another module, or a subclass of a layer, runs itself.
        row: list[tuple[Module, tuple]] = []
        for m in self.modules:
            layer = _layer(m)
            if layer is None:
                x = m(_chain(x, row))
                row = []
            else:
                row.append((m, layer))
        return _chain(x, row)

    def __getitem__(self, i: int) -> Module:
        """`model[i]`: the module at position `i`.

        :param i: Zero-based position, or a negative index from the end.
        """
        return self.modules[i]

    def __len__(self) -> int:
        """`len(model)`: the number of modules."""
        return len(self.modules)

    def __repr__(self) -> str:
        inner = "\n".join(f"  ({i}) {m!r}" for i, m in enumerate(self.modules))
        return f"Sequential(\n{inner}\n)"


# --------------------------------------------------------------------------- #
# Optimizers
# --------------------------------------------------------------------------- #


def _params(params: Iterable[Parameter]) -> list:
    params = list(params)
    if not params:
        raise ValueError("expected at least one parameter")
    for p in params:
        if not isinstance(p, Parameter):
            raise TypeError(f"expected ember.nn.Parameter, got {type(p).__name__}")
    if len({id(p._p) for p in params}) != len(params):
        raise ValueError("duplicate parameter")
    return [p._p for p in params]


def clip_grad_norm_(parameters: Iterable[Parameter], max_norm: float) -> Tensor:
    """Clip the global L2 gradient norm in place and return its original value.

    Parameters without a gradient are skipped. Call after backward and before step.

    :param parameters: Nonempty collection of parameters on one device.
    :param max_norm: Finite nonnegative limit on the global L2 norm.
    :return: Original norm as a scalar float32 tensor on the parameters' device.
    """
    return Tensor(_ext.clip_grad_norm_(_params(parameters), float(max_norm)))


def clip_grad_value_(parameters: Iterable[Parameter], clip_value: float) -> None:
    """Clamp each gradient in place to the range [-clip_value, clip_value].

    Parameters without gradients are skipped. Call after backward and before step.

    :param parameters: Nonempty collection of parameters to clip.
    :param clip_value: Finite nonnegative limit on each gradient's magnitude.
    """
    _ext.clip_grad_value_(_params(parameters), float(clip_value))


_F32_MAX = float(np.finfo(np.float32).max)
# The smallest double that rounds to float32 infinity: the midpoint between
# the largest float32 and 2**128, which rounds to the even 2**128.
_F32_LIMIT = 2.0**128 - 2.0**103


def _rate(value):
    rate = float(value)
    if not 0 <= rate <= _F32_MAX:
        raise ValueError("invalid optimizer learning rate")
    return rate


def _adam_settings(lr, betas, eps, weight_decay, decoupled_weight_decay):
    lr = _rate(lr)
    try:
        b1, b2 = (float(b) for b in betas)
    except (TypeError, ValueError):
        raise ValueError("Adam betas must be two numbers") from None
    # As in torch, 1 - beta comes from the float, so a beta that rounds to
    # 1 in float32 still has a weight.
    if not all(0 <= b < 1 for b in (b1, b2)):
        raise ValueError("Adam betas must be in [0, 1)")
    eps, weight_decay = float(eps), float(weight_decay)
    if not (0 < eps <= _F32_MAX and np.float32(eps) > 0):
        raise ValueError("Adam epsilon must be finite and positive")
    # Whether the decay is 0 decides whether it applies, also in float32.
    if not (
        0 <= weight_decay <= _F32_MAX
        and (weight_decay == 0) == (np.float32(weight_decay) == 0)
    ):
        raise ValueError("Adam weight decay must be finite and nonnegative")
    if not isinstance(decoupled_weight_decay, (bool, np.bool_)):
        raise ValueError("decoupled_weight_decay must be a bool")
    # The step rounds these doubles to float32. The step size
    # lr / (1 - beta1**t) is largest at t = 1, and the decay factor
    # 1 - lr * weight_decay is at most 1, the negative of lr * weight_decay - 1.
    if not lr / (1 - b1) < _F32_LIMIT:
        raise ValueError("Adam step size lr / (1 - beta1) must be finite in float32")
    if decoupled_weight_decay and not lr * weight_decay - 1 < _F32_LIMIT:
        raise ValueError(
            "Adam decay factor 1 - lr * weight_decay must be finite in float32"
        )
    return {
        "lr": lr,
        "betas": (b1, b2),
        "eps": eps,
        "weight_decay": weight_decay,
        "decoupled_weight_decay": bool(decoupled_weight_decay),
    }


def _sgd_settings(lr, momentum, dampening, weight_decay, nesterov):
    lr = _rate(lr)
    momentum, dampening = float(momentum), float(dampening)
    weight_decay = float(weight_decay)
    # Whether momentum is 0 decides the buffers, also in float32.
    if not (
        0 <= momentum <= _F32_MAX and (momentum == 0) == (np.float32(momentum) == 0)
    ):
        raise ValueError("SGD momentum must be finite and nonnegative")
    if not -_F32_MAX <= dampening <= _F32_MAX:
        raise ValueError("SGD dampening must be finite")
    if not 0 <= weight_decay <= _F32_MAX:
        raise ValueError("SGD weight decay must be finite and nonnegative")
    if not isinstance(nesterov, (bool, np.bool_)):
        raise ValueError("nesterov must be a bool")
    if nesterov and (momentum <= 0 or dampening != 0):
        raise ValueError("Nesterov momentum requires a momentum and zero dampening")
    return {
        "lr": lr,
        "momentum": momentum,
        "dampening": dampening,
        "weight_decay": weight_decay,
        "nesterov": bool(nesterov),
    }


def _rmsprop_settings(lr, alpha, eps, weight_decay, momentum, centered):
    lr = _rate(lr)
    alpha, eps = float(alpha), float(eps)
    weight_decay, momentum = float(weight_decay), float(momentum)
    if not 0 <= alpha <= _F32_MAX:
        raise ValueError("RMSprop alpha must be finite and nonnegative")
    if not 0 <= eps <= _F32_MAX:
        raise ValueError("RMSprop epsilon must be finite and nonnegative")
    if not 0 <= weight_decay <= _F32_MAX:
        raise ValueError("RMSprop weight decay must be finite and nonnegative")
    # Whether momentum is 0 decides the buffers, also in float32.
    if not (
        0 <= momentum <= _F32_MAX and (momentum == 0) == (np.float32(momentum) == 0)
    ):
        raise ValueError("RMSprop momentum must be finite and nonnegative")
    if not isinstance(centered, (bool, np.bool_)):
        raise ValueError("centered must be a bool")
    return {
        "lr": lr,
        "alpha": alpha,
        "eps": eps,
        "weight_decay": weight_decay,
        "momentum": momentum,
        "centered": bool(centered),
    }


def _adagrad_settings(lr, lr_decay, weight_decay, eps, initial_accumulator_value):
    lr = _rate(lr)
    lr_decay, weight_decay = float(lr_decay), float(weight_decay)
    eps, initial = float(eps), float(initial_accumulator_value)
    if not 0 <= lr_decay <= _F32_MAX:
        raise ValueError("Adagrad lr_decay must be finite and nonnegative")
    # Whether the decay is 0 decides whether it applies, also in float32.
    if not (
        0 <= weight_decay <= _F32_MAX
        and (weight_decay == 0) == (np.float32(weight_decay) == 0)
    ):
        raise ValueError("Adagrad weight decay must be finite and nonnegative")
    if not 0 <= eps <= _F32_MAX:
        raise ValueError("Adagrad epsilon must be finite and nonnegative")
    if not 0 <= initial <= _F32_MAX:
        raise ValueError(
            "Adagrad initial_accumulator_value must be finite and nonnegative"
        )
    return {
        "lr": lr,
        "lr_decay": lr_decay,
        "weight_decay": weight_decay,
        "eps": eps,
        "initial_accumulator_value": initial,
    }


_KIND_NAMES = ("SGD", "Adam", "RMSprop", "Adagrad")
"""The optimizer name of each kind code in states and checkpoints. Adam
covers AdamW, which is Adam with decoupled_weight_decay=True."""


def _group_layout(kind, groups):
    """The (dtype, shape) of each per-group setting of version 3."""
    f64 = np.dtype(np.float64)
    layout = {"lr": (f64, (groups,))}
    if kind == 0:
        for key in ("momentum", "dampening", "weight_decay"):
            layout[key] = (f64, (groups,))
        layout["nesterov"] = (np.dtype(np.bool_), (groups,))
    if kind == 1:
        layout["betas"] = (f64, (groups, 2))
        layout["eps"] = (f64, (groups,))
        layout["weight_decay"] = (f64, (groups,))
        layout["decoupled_weight_decay"] = (np.dtype(np.bool_), (groups,))
    if kind == 2:
        for key in ("alpha", "eps", "weight_decay", "momentum"):
            layout[key] = (f64, (groups,))
        layout["centered"] = (np.dtype(np.bool_), (groups,))
    if kind == 3:
        for key in ("lr_decay", "weight_decay", "eps", "initial_accumulator_value"):
            layout[key] = (f64, (groups,))
    return layout


def _buffer_names(kind, settings):
    """The buffers of each parameter of a group with these settings, named
    as in torch and in the order of the native state. SGD holds
    momentum_buffer only with momentum. RMSprop holds square_avg, and
    momentum_buffer with momentum and grad_avg when centered. Adagrad
    holds sum."""
    if kind == 0:
        return ("momentum_buffer",) if settings["momentum"] != 0 else ()
    if kind == 2:
        return (
            "square_avg",
            *(("momentum_buffer",) if settings["momentum"] != 0 else ()),
            *(("grad_avg",) if settings["centered"] else ()),
        )
    if kind == 3:
        return ("sum",)
    return ("exp_avg", "exp_avg_sq") if kind == 1 else ()


def _counts_steps(kind, settings):
    """Whether the parameters of a group count their steps. SGD counts
    only with momentum; its steps are 0 otherwise."""
    return kind != 0 or settings["momentum"] != 0


_NONNEGATIVE = ("exp_avg_sq", "square_avg", "sum")
"""Buffers of squares."""


def _slots(sizes):
    return [g for g, size in enumerate(sizes) for _ in range(size)]


def _state_layout(params, sizes, kind, version, settings=None):
    """The (dtype, shape) of each entry of an optimizer state version.

    Version 3 has per-group settings, a step count for each parameter and
    the buffers that the settings of its group need. Versions 1 (one
    group) and 2 (several) are the 0.5.2 layouts, with shared Adam
    settings and step count.
    """
    groups, i64, f64 = len(sizes), np.dtype(np.int64), np.dtype(np.float64)
    f32 = np.dtype(np.float32)
    layout = {"version": (i64, ()), "kind": (i64, ())}
    if version == 3 or version == 2:
        layout["group_sizes"] = (i64, (groups,))
    if version == 3:
        layout.update(_group_layout(kind, groups))
        for i, (p, slot) in enumerate(zip(params, _slots(sizes))):
            layout[f"shape.{i}"] = (i64, (len(p.shape),))
            layout[f"step.{i}"] = (i64, ())
            for name in _buffer_names(kind, settings[slot]):
                layout[f"{name}.{i}"] = (f32, tuple(p.shape))
        return layout
    layout["lr"] = (f64, () if version == 1 else (groups,))
    for i, p in enumerate(params):
        layout[f"shape.{i}"] = (i64, (len(p.shape),))
    if kind == 0:
        return layout
    for key in ("beta1", "beta2", "eps"):
        layout[key] = (f64, ())
    layout["steps"] = (i64, ())
    for i, p in enumerate(params):
        layout[f"m.{i}"] = (f32, tuple(p.shape))
        layout[f"v.{i}"] = (f32, tuple(p.shape))
    return layout


def _array(state, key, dtype, shape):
    x = state[key]
    if not isinstance(x, np.ndarray) or x.dtype != dtype or x.shape != shape:
        raise ValueError(f"invalid optimizer array {key}")
    return x


def _group_settings(kind, state, groups):
    """The settings of each group of a version 3 state, validated."""
    layout = _group_layout(kind, groups)
    if not set(layout) <= set(state):
        raise ValueError("optimizer state has missing or unexpected entries")
    x = {k: _array(state, k, *layout[k]) for k in layout}
    rates = [_rate(r) for r in x["lr"]]
    if kind == 0:
        try:
            return [
                _sgd_settings(
                    rates[g],
                    x["momentum"][g],
                    x["dampening"][g],
                    x["weight_decay"][g],
                    bool(x["nesterov"][g]),
                )
                for g in range(groups)
            ]
        except ValueError:
            raise ValueError("invalid SGD settings") from None
    if kind == 2:
        try:
            return [
                _rmsprop_settings(
                    rates[g],
                    x["alpha"][g],
                    x["eps"][g],
                    x["weight_decay"][g],
                    x["momentum"][g],
                    bool(x["centered"][g]),
                )
                for g in range(groups)
            ]
        except ValueError:
            raise ValueError("invalid RMSprop settings") from None
    if kind == 3:
        try:
            return [
                _adagrad_settings(
                    rates[g],
                    x["lr_decay"][g],
                    x["weight_decay"][g],
                    x["eps"][g],
                    x["initial_accumulator_value"][g],
                )
                for g in range(groups)
            ]
        except ValueError:
            raise ValueError("invalid Adagrad settings") from None
    try:
        return [
            _adam_settings(
                rates[g],
                x["betas"][g],
                x["eps"][g],
                x["weight_decay"][g],
                bool(x["decoupled_weight_decay"][g]),
            )
            for g in range(groups)
        ]
    except ValueError:
        raise ValueError("invalid Adam settings") from None


def _checked_optimizer_state(params, state, sizes, kind, current):
    """Validate a state of version 3, 1 or 2 completely, before any change.

    Returns the group settings, the step of each parameter and the buffers
    of each parameter by name. Versions 1 and 2 record only the learning
    rate, and for Adam the betas and epsilon. The groups keep their other
    current settings, and SGD momentum starts with step 0 and zero buffers.
    """
    version = state.get("version")
    if (
        not isinstance(version, np.ndarray)
        or version.dtype != np.int64
        or version.shape != ()
    ):
        raise ValueError("invalid optimizer state version")
    version = int(version)
    # Ember 0.5.2 wrote versions 1 and 2, for SGD and Adam only.
    if version not in ((3, 2 if len(sizes) > 1 else 1) if kind < 2 else (3,)):
        raise ValueError(f"unsupported optimizer state version {version}")
    groups, n = len(sizes), len(params)
    settings = _group_settings(kind, state, groups) if version == 3 else None
    layout = _state_layout(params, sizes, kind, version, settings)
    if set(state) != set(layout):
        raise ValueError("optimizer state has missing or unexpected entries")

    def array(key):
        return _array(state, key, *layout[key])

    expected = {"kind": kind, **{f"shape.{i}": p.shape for i, p in enumerate(params)}}
    if "group_sizes" in layout:
        expected["group_sizes"] = sizes
    for key, value in expected.items():
        if not np.array_equal(array(key), value):
            raise ValueError(f"incompatible optimizer state {key}")
    slots = _slots(sizes)
    if version == 3:
        steps = [int(array(f"step.{i}")) for i in range(n)]
        names = {}
    else:
        rates = [_rate(x) for x in array("lr").reshape(groups)]
        if kind == 0:
            try:
                settings = [
                    _sgd_settings(**{**current[g], "lr": rates[g]})
                    for g in range(groups)
                ]
            except ValueError:
                raise ValueError("invalid SGD settings") from None
            steps = [0] * n
        else:
            b1, b2, e = (float(array(k)) for k in ("beta1", "beta2", "eps"))
            try:
                settings = [
                    _adam_settings(
                        rates[g],
                        (b1, b2),
                        e,
                        current[g]["weight_decay"],
                        current[g]["decoupled_weight_decay"],
                    )
                    for g in range(groups)
                ]
            except ValueError:
                raise ValueError("invalid Adam settings") from None
            steps = [int(array("steps"))] * n
        names = {"exp_avg": "m", "exp_avg_sq": "v"}
    for step, slot in zip(steps, slots):
        if not 0 <= step < 2**53 or (step and not _counts_steps(kind, settings[slot])):
            raise ValueError("invalid optimizer step count")
    buffers = []
    for i, slot in enumerate(slots):
        held = {}
        for name in _buffer_names(kind, settings[slot]):
            if kind == 0 and version != 3:
                held[name] = np.zeros(tuple(params[i].shape), np.float32)
                continue
            x = array(f"{names.get(name, name)}.{i}")
            if not np.isfinite(x).all() or (name in _NONNEGATIVE and (x < 0).any()):
                raise ValueError(f"invalid optimizer buffer {name}.{i}")
            # A momentum buffer starts at the first step, so it is zero
            # before.
            if kind == 0 and steps[i] == 0 and x.any():
                raise ValueError(f"momentum buffer {i} before the first step")
            held[name] = np.require(x, requirements=["C", "A"])
        buffers.append(held)
    return settings, steps, buffers


class _Group(Mapping):
    """Fixed membership with setting writes forwarded to the native optimizer."""

    def __init__(self, opt, index):
        self._optimizer = opt
        self._index = index

    def __iter__(self):
        return iter(("params", *self._optimizer._keys))

    def __len__(self):
        return 1 + len(self._optimizer._keys)

    def __getitem__(self, key):
        if key == "params":
            return self._optimizer._groups[self._index]
        if key in self._optimizer._keys:
            return self._optimizer._settings[self._index][key]
        raise KeyError(key)

    def __setitem__(self, key, value):
        self._optimizer._set(self._index, key, value)


class _Optimizer:
    _kind = 0
    _keys = ("lr",)
    _bases = None
    _pending = None
    _started = False
    """Whether the optimizer stepped, was captured or loaded a state. The
    structural settings are fixed from then on."""

    def _init(self, params, defaults):
        params = tuple(params)
        defaults = self._check(defaults)
        groups, settings = [], []
        if params and isinstance(params[0], Mapping):
            for spec in params:
                if not isinstance(spec, Mapping):
                    raise TypeError("cannot mix parameters and parameter groups")
                if "params" not in spec or spec.keys() - {"params", *self._keys}:
                    raise ValueError(
                        "each group requires params and optionally "
                        + ", ".join(self._keys)
                    )
                members = spec["params"]
                if isinstance(members, Parameter):
                    members = (members,)
                group = tuple(members)
                if not group:
                    raise ValueError("empty parameter group")
                groups.append(group)
                overrides = {k: spec[k] for k in self._keys if k in spec}
                settings.append(self._check({**defaults, **overrides}))
        else:
            groups.append(params)
            settings.append(dict(defaults))
        self._groups = tuple(groups)
        self._sizes = tuple(map(len, groups))
        self._settings = settings
        self._params = tuple(p for group in groups for p in group)
        rows = [self._row(h) for h in settings]
        self._opt = self._create(_params(self._params), self._sizes, rows)
        for p in self._params:
            p._optimizers.add(self)

    @staticmethod
    def _structure(settings):
        """The settings that decide kernels and buffers, fixed after the
        first step."""
        return ()

    def _transition(
        self, settings, write, *args, scheduler=None, progress=None, initializing=False
    ):
        if self._pending is not None:
            raise RuntimeError("incomplete optimizer update: recover or restore")
        try:
            write(*args)
        except Exception:
            if self._opt.incomplete():
                if initializing:
                    scheduler = progress = None
                self._pending = (settings, scheduler, progress)
            raise
        if scheduler is not None:
            scheduler._progress = progress
        self._settings = settings

    def _recover(self, owner):
        if self._pending is None or self._pending[1] is not owner:
            raise RuntimeError("no matching incomplete optimizer update")
        settings, scheduler, progress = self._pending
        self._opt.recover()
        if scheduler is not None:
            scheduler._progress = progress
        self._settings = settings
        self._pending = None

    def recover(self) -> None:
        """Finish a failed manual write or scheduler construction enqueue.
        Use the scheduler's ``recover`` for a failed tick after construction.

        After failed construction, recovery applies the tick-zero rates
        without creating a scheduler. Reset the original rates or restore
        the optimizer before constructing again to avoid applying tick zero twice.
        A later error at a wait or readback instead requires
        restoring every optimizer on that GPU and recapturing its graphs.

        :raises RuntimeError: If there is no pending optimizer-owned write, during
            capture or if the retry fails.
        """
        self._recover(None)

    def _set(self, index, key, value):
        if key not in self._keys:
            raise KeyError(f"cannot change {key!r} of a parameter group")
        settings = self._check({**self._settings[index], key: value})
        if self._started and self._structure(settings) != self._structure(
            self._settings[index]
        ):
            raise ValueError(f"{key} is fixed after the first step")
        staged = self._settings.copy()
        staged[index] = settings
        if key == "lr":
            self._transition(staged, self._opt.set_group_lr, index, settings["lr"])
        else:
            self._transition(staged, self._opt.set_group, index, self._row(settings))

    @property
    def param_groups(self) -> tuple:
        """Ordered group views. Assign a setting such as group["lr"] between
        steps to change it for both eager execution and existing captures.
        Membership is fixed. Structural settings, such as Adam's
        decoupled_weight_decay, can change until the first step only.
        """
        return tuple(_Group(self, i) for i in range(len(self._groups)))

    @property
    def lr(self) -> float:
        """The learning rate that all groups share. Assign a finite nonnegative
        value to update all groups, including the next replay of existing graphs.

        :raises RuntimeError: On a read while the groups have different rates.
            Read each rate through ``param_groups``.
        """
        rates = [group["lr"] for group in self._settings]
        if any(rate != rates[0] for rate in rates):
            raise RuntimeError(
                f"the parameter groups have different learning rates {rates};"
                ' read opt.param_groups[i]["lr"], or use opt.scale_lr(factor)'
            )
        return rates[0]

    @lr.setter
    def lr(self, value: float) -> None:
        rate = _rate(value)
        staged = [self._check({**group, "lr": rate}) for group in self._settings]
        self._transition(staged, self._opt.set_lr, rate)

    def scale_lr(self, factor: float) -> None:
        """Multiply the current learning rate of every group by one factor, so
        that the groups keep their ratios. The next step and the next replay of
        existing graphs use the new rates.

        The base rates of a scheduler do not change. A schedule that decays
        the current rate, such as `StepLR`, continues from the scaled rates. A
        schedule that computes rates from the bases, such as `LambdaLR`,
        replaces them at its next tick.

        :param factor: Finite positive multiplier.
        :raises ValueError: If the factor or a scaled rate is invalid. No group
            changes then.
        """
        factor = float(factor)
        if not 0 < factor < math.inf:
            raise ValueError("scale_lr: factor must be finite and positive")
        staged = [
            self._check({**group, "lr": group["lr"] * factor})
            for group in self._settings
        ]
        self._transition(staged, self._opt.scale_lr, factor)

    def _group_template(self):
        """Zeroed arrays of the per-group settings of version 3."""
        layout = _group_layout(self._kind, len(self._sizes))
        return {k: np.zeros(shape, dtype) for k, (dtype, shape) in layout.items()}

    def _group_settings(self, state):
        """The validated group settings of a version 3 state."""
        return _group_settings(self._kind, state, len(self._sizes))

    def _state_template(self, version, settings=None):
        """Zeroed arrays of a state version. Version 3 has the buffers that
        `settings`, by default the current ones, need."""
        layout = _state_layout(
            self._params, self._sizes, self._kind, version, settings or self._settings
        )
        return {k: np.zeros(shape, dtype) for k, (dtype, shape) in layout.items()}

    def state_dict(self) -> dict[str, np.ndarray]:
        """Copy settings, parameter shapes and any optimizer buffers to CPU arrays.

        The layout is version 3: per-group settings, and the step and the
        buffers (for Adam exp_avg and exp_avg_sq, for SGD with momentum
        momentum_buffer, for RMSprop square_avg and as the settings need
        momentum_buffer and grad_avg, for Adagrad sum) of each parameter.

        :return: A version 3 snapshot keyed by setting and parameter slot.
        """
        groups = self._settings
        state = {
            "version": np.array(3, dtype=np.int64),
            "kind": np.array(self._kind, dtype=np.int64),
            "group_sizes": np.array(self._sizes, dtype=np.int64),
        }
        for key, (dtype, shape) in _group_layout(self._kind, len(groups)).items():
            state[key] = np.array([h[key] for h in groups], dtype=dtype).reshape(shape)
        steps, *buffers = self._opt.snapshot()
        buffers = iter(buffers)
        for i, (p, slot) in enumerate(zip(self._params, _slots(self._sizes))):
            state[f"shape.{i}"] = np.asarray(p.shape, dtype=np.int64)
            state[f"step.{i}"] = np.array(steps[i], dtype=np.int64)
            for name in _buffer_names(self._kind, groups[slot]):
                state[f"{name}.{i}"] = next(buffers)
        return state

    def _validate_state_dict(self, state):
        return _checked_optimizer_state(
            self._params, state, self._sizes, self._kind, self._settings
        )

    def load_state_dict(self, state) -> None:
        """Restore after model weights, with the original group and parameter order.

        Accepts this version's layout and the layouts of Ember 0.5.2, whose
        Adam betas, epsilon and step count apply to every group and
        parameter. They record no other settings, so the groups keep their
        weight decay and SGD momentum settings, and SGD momentum starts
        fresh.
        Recapture training graphs after restoring a checkpoint. Changing
        group settings alone does not require recapture.

        :param state: Optimizer snapshot returned by ``state_dict``.
        :type state: dict[str, np.ndarray]
        :raises ValueError: If the state is invalid or incompatible.
        """
        settings, steps, buffers = self._validate_state_dict(state)
        self._restore(settings, steps, buffers)
        self._settings = settings
        self._bases = None
        self._pending = None
        self._started = True

    def step(self) -> None:
        """Update each parameter that has a gradient."""
        self._started = True
        self._opt.step()

    def zero_grad(self) -> None:
        """Forget gradients so the next backward pass starts fresh."""
        self._opt.zero_grad()


class SGD(_Optimizer):
    """Stochastic gradient descent, with the update of torch.optim.SGD.

    Without momentum or weight decay, ``p -= lr * grad``. A group's nesterov,
    and whether its momentum is 0, can change until the first step and are
    fixed after it.

    :param params: Parameters or groups such as ``[{"params": weights},
        {"params": biases, "lr": 0.01}]``. Each group can override the
        remaining arguments.
    :param lr: Learning rate.
    :param momentum: Momentum factor. Zero disables momentum.
    :param dampening: Dampening of the gradient contribution to momentum
        after the first update.
    :param weight_decay: Coefficient of the parameter added to the gradient.
    :param nesterov: Use Nesterov momentum. Each group that enables it
        needs positive momentum and zero dampening.
    """

    _keys = ("lr", "momentum", "dampening", "weight_decay", "nesterov")

    def __init__(
        self,
        params: Iterable[Parameter] | Iterable[dict],
        lr: float,
        momentum: float = 0,
        dampening: float = 0,
        weight_decay: float = 0,
        nesterov: bool = False,
    ) -> None:
        self._init(
            params,
            {
                "lr": lr,
                "momentum": momentum,
                "dampening": dampening,
                "weight_decay": weight_decay,
                "nesterov": nesterov,
            },
        )

    @staticmethod
    def _check(settings):
        return _sgd_settings(**settings)

    @staticmethod
    def _row(settings):
        return tuple(settings[k] for k in SGD._keys)

    @staticmethod
    def _structure(settings):
        return (settings["nesterov"], settings["momentum"] != 0)

    @staticmethod
    def _create(native, sizes, rows):
        # All groups at once, so that each momentum buffer is allocated once.
        return _ext.sgd(native, sizes, rows)

    def _restore(self, settings, steps, buffers):
        rows = [self._row(h) for h in settings]
        momentum = [b.get("momentum_buffer") for b in buffers]
        self._opt.restore(self._sizes, rows, steps, momentum)


class Adam(_Optimizer):
    """Adam, with the defaults and the update of torch.optim.Adam.

    Each parameter counts the steps in which it had a gradient, as in torch.
    On every device the update rounds as torch's does on the CPU, with
    ``1 - beta``, the bias corrections and the step size computed in double
    from these floats,
    except that Ember's float32 square root, ``beta**step`` and the square root
    of the second bias correction are correctly rounded. torch's ``beta**step``,
    from the C library's pow, is one double step off in rare cases, and
    torch takes that square root as ``pow(x, 0.5)``, so a float32 update can
    differ by one float32 step in rare cases. Only a ``beta**step`` within a
    factor of ``1 + 2**-1993`` of a rounding midpoint could round otherwise:
    Ember then rounds down, one double step low, the same way on every
    device; no such power is known.

    torch's float32 step counter stops at ``2**24`` and its bias corrections
    with it; Ember counts on, but a state loads only with step counts
    below ``2**53``.

    :param params: Parameters or groups with ``"params"`` and optional
        overrides of the remaining arguments.
    :param lr: Learning rate.
    :param betas: Decay rates for the first and second moments, each in [0, 1).
    :param eps: Positive constant added to the denominator.
    :param weight_decay: Adds ``weight_decay * p`` to the gradient unless
        decay is decoupled.
    :param decoupled_weight_decay: Scale ``p`` by ``1 - lr * weight_decay``
        instead, as torch.optim.AdamW. A group's decoupled_weight_decay can
        change until the first step and is fixed after it.
    :raises ValueError: When given settings whose step size ``lr / (1 - beta1)``
        or decoupled factor ``1 - lr * weight_decay`` would not be finite in
        float32. torch raises at the step instead, and for any step size
        above the largest float32, which Ember accepts when it rounds to it.
    """

    _kind = 1
    _keys = ("lr", "betas", "eps", "weight_decay", "decoupled_weight_decay")

    def __init__(
        self,
        params: Iterable[Parameter] | Iterable[dict],
        lr: float = 1e-3,
        betas: Sequence[float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0,
        *,
        decoupled_weight_decay: bool = False,
    ) -> None:
        self._init(
            params,
            {
                "lr": lr,
                "betas": betas,
                "eps": eps,
                "weight_decay": weight_decay,
                "decoupled_weight_decay": decoupled_weight_decay,
            },
        )

    @staticmethod
    def _check(settings):
        return _adam_settings(**settings)

    @staticmethod
    def _row(settings):
        return (
            settings["lr"],
            *settings["betas"],
            settings["eps"],
            settings["weight_decay"],
            settings["decoupled_weight_decay"],
        )

    @staticmethod
    def _structure(settings):
        return (settings["decoupled_weight_decay"],)

    @staticmethod
    def _create(native, sizes, rows):
        # The Python floats go to the native optimizer, which computes
        # 1 - beta, the bias corrections and the step size from them.
        return _ext.adam(native, sizes, rows)

    def _restore(self, settings, steps, buffers):
        rows = [self._row(h) for h in settings]
        moments = [b[name] for b in buffers for name in ("exp_avg", "exp_avg_sq")]
        self._opt.restore(self._sizes, rows, steps, moments)


class AdamW(Adam):
    """AdamW, with the defaults and the update of torch.optim.AdamW.

    This is Adam with decoupled_weight_decay=True and a default weight_decay
    of 0.01: each step scales ``p`` by ``1 - lr * weight_decay`` before the Adam
    update, and rounds as Adam does. The constructor takes no
    decoupled_weight_decay, as torch's does not, but a group may still set
    ``"decoupled_weight_decay": False``, as in torch. load_state_dict and
    checkpoint loads set decoupled_weight_decay=True on every group, as
    torch.optim.AdamW does when it loads a state. States and checkpoints
    name the kind Adam, so Adam and AdamW read each other's; an Adam loads
    an AdamW state with its decoupled_weight_decay unchanged.

    :param params: Parameters or groups with ``"params"`` and optional
        overrides of the remaining arguments and ``decoupled_weight_decay``.
    :param lr: Learning rate.
    :param betas: Decay rates for the first and second moments, each in [0, 1).
    :param eps: Positive constant added to the denominator.
    :param weight_decay: Weight decay coefficient, decoupled by default.
    :raises ValueError: If the step size ``lr / (1 - beta1)`` or decoupled
        factor ``1 - lr * weight_decay`` would not be finite in float32.
    """

    def __init__(
        self,
        params: Iterable[Parameter] | Iterable[dict],
        lr: float = 1e-3,
        betas: Sequence[float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-2,
    ) -> None:
        super().__init__(
            params, lr, betas, eps, weight_decay, decoupled_weight_decay=True
        )

    def _validate_state_dict(self, state):
        # Both load_state_dict and checkpoint loads validate here first.
        settings, steps, buffers = super()._validate_state_dict(state)
        try:
            settings = [
                self._check({**h, "decoupled_weight_decay": True}) for h in settings
            ]
        except ValueError:
            raise ValueError("invalid Adam settings") from None
        return settings, steps, buffers


class RMSprop(_Optimizer):
    """RMSprop, with the defaults and the update of torch.optim.RMSprop.

    Each parameter keeps square_avg, the running mean of its squared gradient,
    with momentum a momentum_buffer and when centered grad_avg, the
    running mean of its gradient. Each parameter counts the steps in which
    it had a gradient, as in torch. A group's centered, and whether its
    momentum is 0, can change until the first step and are fixed after it.

    :param params: Parameters or groups with ``"params"`` and optional
        overrides of the remaining arguments.
    :param lr: Learning rate.
    :param alpha: Smoothing factor for the running averages.
    :param eps: Constant added after the square root in the denominator.
    :param weight_decay: Coefficient of the parameter added to the gradient.
    :param momentum: Momentum factor. Zero disables momentum.
    :param centered: Subtract the squared running mean of the gradient
        from the running mean of its square before taking the square root.
    """

    _kind = 2
    _keys = ("lr", "alpha", "eps", "weight_decay", "momentum", "centered")

    def __init__(
        self,
        params: Iterable[Parameter] | Iterable[dict],
        lr: float = 1e-2,
        alpha: float = 0.99,
        eps: float = 1e-8,
        weight_decay: float = 0,
        momentum: float = 0,
        centered: bool = False,
    ) -> None:
        self._init(
            params,
            {
                "lr": lr,
                "alpha": alpha,
                "eps": eps,
                "weight_decay": weight_decay,
                "momentum": momentum,
                "centered": centered,
            },
        )

    @staticmethod
    def _check(settings):
        return _rmsprop_settings(**settings)

    @staticmethod
    def _row(settings):
        return tuple(settings[k] for k in RMSprop._keys)

    @staticmethod
    def _structure(settings):
        return (settings["centered"], settings["momentum"] != 0)

    @staticmethod
    def _create(native, sizes, rows):
        # All groups at once, so that each buffer is allocated once.
        return _ext.rmsprop(native, sizes, rows)

    def _restore(self, settings, steps, buffers):
        rows = [self._row(h) for h in settings]
        names = ("square_avg", "momentum_buffer", "grad_avg")
        held = [tuple(b.get(name) for name in names) for b in buffers]
        self._opt.restore(self._sizes, rows, steps, held)


class Adagrad(_Optimizer):
    """Adagrad, with the defaults and the update of torch.optim.Adagrad.

    Each parameter keeps sum, the sum of its squared gradients, which starts at
    initial_accumulator_value, and counts the steps in which it had a
    gradient, as in torch. Step t of a parameter uses the learning rate
    ``lr / (1 + (t - 1) * lr_decay)``, computed in double from these floats as
    torch computes it. On every device the update rounds as torch's does
    on the CPU, except that Ember's float32 square root is correctly
    rounded.

    :param params: Parameters or groups with ``"params"`` and optional
        overrides of the remaining arguments.
    :param lr: Learning rate before decay.
    :param lr_decay: Learning rate decay per parameter step.
    :param weight_decay: Coefficient of the parameter added to the gradient.
    :param initial_accumulator_value: Starting sum of squared gradients.
        A group's value applies to its own parameters (torch gives every
        parameter the optimizer's) and can change until the first step,
        which refills their sums; it is fixed after it.
    :param eps: Constant added after the square root in the denominator.
    """

    _kind = 3
    _keys = ("lr", "lr_decay", "weight_decay", "eps", "initial_accumulator_value")

    def __init__(
        self,
        params: Iterable[Parameter] | Iterable[dict],
        lr: float = 1e-2,
        lr_decay: float = 0,
        weight_decay: float = 0,
        initial_accumulator_value: float = 0,
        eps: float = 1e-10,
    ) -> None:
        self._init(
            params,
            {
                "lr": lr,
                "lr_decay": lr_decay,
                "weight_decay": weight_decay,
                "eps": eps,
                "initial_accumulator_value": initial_accumulator_value,
            },
        )

    @staticmethod
    def _check(settings):
        return _adagrad_settings(**settings)

    @staticmethod
    def _row(settings):
        return tuple(settings[k] for k in Adagrad._keys)

    @staticmethod
    def _structure(settings):
        return (settings["initial_accumulator_value"],)

    @staticmethod
    def _create(native, sizes, rows):
        # The Python floats go to the native optimizer, which computes each
        # step's learning rate from them.
        return _ext.adagrad(native, sizes, rows)

    def _restore(self, settings, steps, buffers):
        rows = [self._row(h) for h in settings]
        self._opt.restore(self._sizes, rows, steps, [b["sum"] for b in buffers])


def _dtype(dtype):
    name = np.dtype(dtype).name
    if name not in ("float32", "int32", "int64", "bool"):
        raise ValueError(f"unsupported tensor dtype {dtype!r}")
    return name


def _mask(x):
    if not isinstance(x, Tensor) or x.dtype != "bool":
        raise TypeError("expected a boolean tensor")
    return x._t


def _factory(op, shape, device, value=0):
    dims = [shape] if isinstance(shape, int) else list(shape)
    return Tensor(
        _ext.factory(op, [operator.index(d) for d in dims], _device(device), value)
    )


def zeros(shape, *, device="cpu", dtype="float32"):
    """Create a tensor filled with zeros.

    :param shape: Length or sequence of axis sizes.
    :param device: Destination device.
    :param dtype: Element type.
    :rtype: Tensor
    """
    return Tensor.zeros(shape, dtype, device)


def ones(shape, *, device="cpu", dtype="float32"):
    """Create a tensor filled with ones.

    :param shape: Length or sequence of axis sizes.
    :param device: Destination device.
    :param dtype: Element type.
    :rtype: Tensor
    """
    return full(shape, 1, device=device, dtype=dtype)


def full(shape, fill_value, *, device="cpu", dtype="float32"):
    """Create a constant tensor with the requested shape.

    :param shape: Length or sequence of axis sizes.
    :param fill_value: Scalar to repeat.
    :param device: Destination device.
    :param dtype: Element type.
    :rtype: Tensor
    :raises OverflowError: If the value does not fit an integer element type.
    """
    if _dtype(dtype) != "float32":
        dtype = _dtype(dtype)
        value = _host_array(fill_value, dtype)
        return Tensor(np.full(shape, value, dtype=dtype), device, dtype=dtype)
    return _factory("full", shape, device, float(fill_value))


def zeros_like(x):
    """Allocate zeros with the same shape, dtype and device as a tensor.

    :param x: Tensor to match.
    :rtype: Tensor
    """
    return Tensor.zeros(x.shape, x.dtype, x.device)


def arange(start, stop=None, step=1, *, device="cpu", dtype="int64"):
    """Create an integer range with an exclusive stop.

    :param start: First integer, or the exclusive stop if passed alone.
    :param stop: Exclusive end. If omitted, the range starts at zero.
    :param step: Increment between successive integers.
    :param device: Destination device.
    :param dtype: Output element type.
    :rtype: Tensor
    :raises OverflowError: If an integer in the range does not fit an integer
        element type.
    """
    if stop is None:
        start, stop = 0, start
    dtype = _dtype(dtype)
    if step and dtype in ("int32", "int64"):
        values = range(start, stop, step)
        if values:  # the exclusive stop may lie outside the limits
            _integer(values[0], dtype)
            _integer(values[-1], dtype)
    return _factory("arange", (start, stop, step), device).cast(dtype)


def rand(shape, *, device="cpu"):
    """Sample uniform float32 values on the host and move to the device.

    :param shape: Length or sequence of axis sizes.
    :param device: Destination device.
    :rtype: Tensor
    """
    return _factory("rand", shape, device)


def randn(shape, *, device="cpu"):
    """Sample standard normal float32 values using the layer RNG.

    :param shape: Length or sequence of axis sizes.
    :param device: Destination device.
    :rtype: Tensor
    """
    return _factory("randn", shape, device)


def where(condition, x, y):
    """Choose between two broadcastable operands using a boolean tensor.

    :param condition: Boolean tensor selecting elements.
    :param x: Operand to use where the condition is true.
    :param y: Operand to use where the condition is false.
    """
    if isinstance(x, Real) and isinstance(y, _Layout):
        x = y._operand(x)
    return x.where(condition, y)


def cat(tensors, dim=0):
    """Concatenate along an existing dimension.

    :param tensors: Nonempty sequence with matching sizes on the other axes.
    :param dim: Axis along which to concatenate.
    """
    xs = tuple(tensors)
    if not xs:
        raise ValueError("cat requires at least one input")
    return xs[0]._primitive(
        "cat", [xs[0]._handle(v) for v in xs], len(xs), operator.index(dim)
    )


def stack(tensors, dim=0):
    """Join equal shapes along a new dimension.

    :param tensors: Nonempty sequence of inputs of the same shape.
    :param dim: Position of the new axis.
    """
    return cat([v.unsqueeze(dim) for v in tensors], dim)


def one_hot(indices, num_classes=-1):
    """Encode integer labels with a final int64 class axis.

    :param indices: Integer tensor of class labels.
    :param num_classes: Size of the class axis, or -1 to infer it from the labels.
    :rtype: Tensor
    """
    if not isinstance(indices, Tensor):
        raise TypeError("expected an integer tensor")
    return indices._primitive("one_hot", operator.index(num_classes))


def exp(
    x,
):
    """Compute the exponential.

    :param x: Tensor or tape value to transform elementwise.
    """
    return x.exp()


def log(
    x,
):
    """Compute the natural logarithm.

    :param x: Tensor or tape value to transform elementwise.
    """
    return x.log()


def sqrt(
    x,
):
    """Take the square root.

    :param x: Tensor or tape value to transform elementwise.
    """
    return x.sqrt()


def abs(
    x,
):
    """Take the absolute value.

    :param x: Tensor or tape value to transform elementwise.
    """
    return x.abs()


def tril(x, diagonal=0):
    """Keep the lower triangle.

    :param x: Tensor or tape value with matrix axes last.
    :param diagonal: Last diagonal to keep, positive above the main diagonal.
    """
    return x.tril(diagonal)


def triu(x, diagonal=0):
    """Keep the upper triangle.

    :param x: Tensor or tape value with matrix axes last.
    :param diagonal: First diagonal to keep, positive above the main diagonal.
    """
    return x.triu(diagonal)


def gather(x, dim, index):
    """Read elements at matching integer indices.

    :param x: Tensor or tape value to read.
    :param dim: Axis to index.
    :param index: Integer tensor specifying a position per output element.
    """
    return x.gather(dim, index)


def index_select(x, dim, index):
    """Select along one axis using a vector of indices.

    :param x: Tensor or tape value to read.
    :param dim: Axis to index.
    :param index: One-dimensional integer tensor of positions to select.
    """
    return x.index_select(dim, index)


def clamp(x, min=None, max=None):
    """Clip to inclusive bounds.

    :param x: Tensor or tape value to clip.
    :param min: Optional lower bound.
    :param max: Optional upper bound.
    :raises ValueError: If neither bound is supplied.
    """
    return x.clamp(min, max)


def split(x, split_size, dim=0):
    """Split along an axis.

    :param x: Tensor or tape value to split.
    :param split_size: Positive chunk size. The last chunk may be shorter.
    :param dim: Axis to split.
    :return: Tuple of views in input order.
    """
    return x.split(split_size, dim)


def topk(x, k, dim=-1, largest=True):
    """Return ordered extreme values and indices.

    :param x: Tensor or tape value to search.
    :param k: Number of elements to select.
    :param dim: Axis to select along.
    :param largest: Select the largest values if true, the smallest otherwise.
    """
    return x.topk(k, dim, largest)


def sort(x, dim=-1, descending=False):
    """Return sorted values and indices.

    :param x: Tensor or tape value to sort.
    :param dim: Axis to sort.
    :param descending: Sort from largest to smallest if true.
    """
    return x.sort(dim, descending)


def masked_fill(x, mask, value):
    """Replace masked elements with a scalar.

    :param x: Tensor or tape value to fill.
    :param mask: Boolean tensor marking elements to replace.
    :param value: Replacement scalar.
    """
    return x.masked_fill(mask, value)
