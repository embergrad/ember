"""The `Tensor` type: storage, element access, arithmetic and shapes.

The loops that do the work are in `ember.kernels.cpu`; the shape and
strides are a `TensorLayout` from `ember.tensor.layout`.
"""

from std.atomic import Atomic
from std.collections import Set
from std.memory import ArcPointer, unsafe_memcpy, unsafe_memset_zero
from std.os import abort
from std.python import PythonObject
from std.sys import has_accelerator, simd_width_of, size_of
import std.random as random

from ember.tensor._pointer import DataPointer
from ember.tensor._alloc import alloc_data
from ember.tensor._gpu import (
    GpuMemory,
    allocate_gpu,
    gpu_context,
    is_recording,
    keep_for_graph,
)
from ember.tensor.device import Device
import ember.kernels.gpu.elementwise as gpu_elementwise

from max.gpu.host import DeviceBuffer, DeviceContext
from ember.tensor.layout import TensorLayout
from ember.tensor._shape import _broadcast_shape
from ember.kernels.cpu.elementwise import (
    BinaryFn,
    UnaryFn,
    add,
    binary,
    binary_inplace,
    binary_scalar,
    convert,
    div,
    mul,
    pow,
    root,
    square,
    sub,
    unary,
    unary_inplace,
)
from ember.kernels.cpu.transpose import copy_strided, transpose_2d


struct _Buffer[dtype: DType](Movable):
    """A block of tensor memory, shared by a tensor and its views.

    Either Ember allocated it and frees it, or it belongs to a Python object
    (a NumPy array) that the buffer keeps alive. GPU memory is a
    `GpuMemory`, which the GPU frees in stream order: after the work
    already queued on it. A recorded step that uses the memory shares it.
    """

    var ptr: DataPointer[Self.dtype]
    var version: Int64
    var owned: Bool
    var keeper: Optional[PythonObject]
    var device: Device
    var gpu: Optional[GpuMemory]

    def __init__(
        out self,
        ptr: DataPointer[Self.dtype],
        owned: Bool,
        var keeper: Optional[PythonObject] = None,
    ):
        self.ptr = ptr
        self.version = 0
        self.owned = owned
        self.keeper = keeper^
        self.device = Device.cpu()
        self.gpu = None

    def __init__(out self, var gpu: GpuMemory, device: Device):
        self.ptr = (
            gpu[]
            .buffer.unsafe_ptr()
            .unsafe_bitcast[Scalar[Self.dtype]]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        self.version = 0
        self.owned = True
        self.keeper = None
        self.device = device
        self.gpu = gpu^

    def __deinit__(deinit self):
        if self.owned and not self.gpu:
            self.ptr.unsafe_free()


comptime _Shared[dtype: DType] = Optional[ArcPointer[_Buffer[dtype]]]


struct Tensor[dtype: DType](Copyable):
    """N-dimensional row-major tensor.

    The memory is reference-counted. `view()` and `slice()` share it with
    `self`, and it is freed when the last tensor that uses it is destroyed,
    so a view stays valid after its owner is gone. `.copy()` makes a deep
    copy.

    Only `unsafe_from_pointer` makes a tensor that does not keep its memory
    alive. Kernels use it, and `unsafe_ptr()`, for raw access.

    Parameters:
        dtype: The element type.
    """

    comptime simd_width = simd_width_of[Self.dtype]()
    """SIMD width of `dtype` on this target, used by vectorized loops."""

    var _data: DataPointer[Self.dtype]
    var size: Int
    """Number of elements."""
    var layout: TensorLayout
    """Shape and strides."""
    var _buffer: _Shared[Self.dtype]

    # ===------------------------------------------------------------------=== #
    # Construction and lifecycle
    # ===------------------------------------------------------------------=== #

    def __init__(out self, var layout: TensorLayout) raises:
        """Allocate a zero-initialized tensor with the given layout.

        Args:
            layout: The shape and strides.

        Raises:
            An error for an invalid tensor shape or layout.
        """
        Self._validate_shape(layout.shape)
        if layout.strides != TensorLayout(layout.shape).strides:
            raise Error("allocation requires row-major strides")
        self = Self._allocate(layout^)
        unsafe_memset_zero(self._data, max(self.size, 1))

    def __init__(out self, shape: List[Int]) raises:
        """Allocate a zero-initialized row-major tensor.

        Args:
            shape: The size of each dimension.

        Raises:
            An error for an invalid tensor shape or layout.
        """
        Self._validate_shape(shape)
        self = Self._allocate(TensorLayout(shape))
        unsafe_memset_zero(self._data, max(self.size, 1))

    def __init__(out self, *dims: Int) raises:
        """Allocate a zero-initialized row-major tensor, e.g. `Tensor[F32](2, 3)`.

        Args:
            dims: The size of each dimension.

        Raises:
            An error for invalid dimensions.
        """
        var shape = List[Int]()
        for dim in dims:
            shape.append(dim)
        Self._validate_shape(shape)
        self = Self._allocate(TensorLayout(shape))
        unsafe_memset_zero(self._data, max(self.size, 1))

    def __init__(out self, shape: List[Int], fill: Scalar[Self.dtype]) raises:
        """Allocate a row-major tensor with every element set to one value.

        Args:
            shape: The size of each dimension.
            fill: The value of each element.

        Raises:
            An error for an invalid tensor shape or layout.
        """
        self = Self(shape)
        for i in range(self.size):
            self._data.unsafe_store(i, fill)

    def __init__(out self, shape: List[Int], fill: IntLiteral[_]) raises:
        """Allocate a row-major tensor filled with an integer literal.

        Without this overload, Mojo would pick `Tensor(*dims)` for
        `Tensor([4, 3], 0)` and turn the list literal into its first element,
        which makes a [4, 0] tensor.

        Args:
            shape: The size of each dimension.
            fill: The value of each element.

        Raises:
            An error for an invalid tensor shape or layout.
        """
        self = Self(shape, Scalar[Self.dtype](fill))

    def __init__(out self, *, copy: Self):
        """Deep copy: the result always owns a contiguous copy of the data.

        Args:
            copy: The tensor to copy.
        """
        # Mojo copy constructors cannot raise. Use clone() for fallible copies.
        try:
            self = copy.clone()
        except e:
            abort(String("tensor copy failed: ", e))

    def clone(self) raises -> Self:
        """Make an independent contiguous copy on the original device.

        Returns:
            The copied elements in row-major order.

        Raises:
            An error if the layout is unsupported or the device copy fails.
        """
        var result = Self.uninitialized(self.layout.shape, self.device())
        if self.size == 0:
            return result^
        if self.is_contiguous():
            result.copy_from(self)
        elif not self._on_gpu():
            copy_strided(
                result._data, self._data, self.layout.shape, self.layout.strides
            )
        else:
            result.copy_from(self)
        return result^

    def __init__(
        out self,
        *,
        _data: DataPointer[Self.dtype],
        var _layout: TensorLayout,
        var _buffer: _Shared[Self.dtype],
    ):
        """Assemble a tensor from its parts. Internal.

        Args:
            _data: Pointer to the first element.
            _layout: The shape and strides.
            _buffer: The shared memory that `_data` points into, or None.
        """
        self._data = _data
        self.size = _layout.size()
        self.layout = _layout^
        self._buffer = _buffer^

    @staticmethod
    def _allocate(var layout: TensorLayout) -> Self:
        # Always allocate at least one element so scalar tensors work.
        var ptr = alloc_data[Self.dtype](max(layout.size(), 1))
        return Self(
            _data=ptr,
            _layout=layout^,
            _buffer=ArcPointer(_Buffer[Self.dtype](ptr, True)),
        )

    @staticmethod
    def _allocate_on(var layout: TensorLayout, device: Device) raises -> Self:
        """Uninitialized memory on a device, for at least one element."""
        if device.is_cpu():
            return Self._allocate(layout^)
        comptime if not has_accelerator():
            raise Error(_NO_GPU)
        else:
            var memory = allocate_gpu(
                device, max(layout.size(), 1) * size_of[Self.dtype]()
            )
            var buf = _Buffer[Self.dtype](memory^, device)
            var ptr = buf.ptr
            return Self(_data=ptr, _layout=layout^, _buffer=ArcPointer(buf^))

    @staticmethod
    def zeros(shape: List[Int], device: Device) raises -> Self:
        """A zero-filled row-major tensor on a device.

        Args:
            shape: The size of each dimension.
            device: Where the memory is.

        Returns:
            The new tensor.

        Raises:
            An error if `device` is a GPU that Ember cannot use.
        """
        Self._validate_shape(shape)
        if device.is_cpu():
            return Self(shape)
        var tensor = Self._allocate_on(TensorLayout(shape), device)
        tensor.fill(0)
        return tensor^

    @staticmethod
    def uninitialized(shape: List[Int]) raises -> Self:
        """Allocate a tensor without zeroing it; every element must be written
        before it is read. Used for outputs that a kernel fully overwrites.

        Args:
            shape: The size of each dimension.

        Returns:
            A new row-major tensor with undefined contents.

        Raises:
            An error for invalid dimensions.
        """
        Self._validate_shape(shape)
        return Self._allocate(TensorLayout(shape))

    @staticmethod
    def uninitialized(shape: List[Int], device: Device) raises -> Self:
        """Allocate a tensor on a device without zeroing it, for outputs
        that a kernel fully overwrites.

        Args:
            shape: The size of each dimension.
            device: Where the memory is.

        Returns:
            A new row-major tensor with undefined contents.

        Raises:
            An error if `device` is a GPU that Ember cannot use.
        """
        Self._validate_shape(shape)
        return Self._allocate_on(TensorLayout(shape), device)

    @staticmethod
    def unsafe_from_pointer(
        data: Pointer[Scalar[Self.dtype], _], var layout: TensorLayout
    ) -> Self:
        """Wrap memory that the tensor does not own and does not keep alive.

        The memory must stay valid while the tensor, or any view of it, is
        used. Kernels use it for views inside a call; elsewhere prefer
        `view()` and `slice()`, which keep the memory alive.

        Args:
            data: Pointer to the first element.
            layout: The shape and strides.

        Returns:
            A tensor over `data`.
        """
        return Self(
            _data=data.unsafe_mut_cast[True]().unsafe_origin_cast[
                MutUntrackedOrigin
            ](),
            _layout=layout^,
            _buffer=None,
        )

    @staticmethod
    def unsafe_from_pointer(
        data: Pointer[Scalar[Self.dtype], _], shape: Tuple[Int, Int]
    ) -> Self:
        """Wrap row-major 2D memory that the tensor does not keep alive.

        Args:
            data: Pointer to the first element.
            shape: The rows and columns.

        Returns:
            A tensor over `data`.
        """
        return Self.unsafe_from_pointer(data, TensorLayout(shape))

    @staticmethod
    def _external(
        data: DataPointer[Self.dtype],
        var layout: TensorLayout,
        var keeper: PythonObject,
    ) -> Self:
        """A tensor over memory that a Python object owns, which it keeps
        alive. Internal: `ember.interop.numpy_view` uses it.

        Args:
            data: Pointer to the first element.
            layout: The shape and strides.
            keeper: The object that owns the memory.

        Returns:
            A tensor over `data`.
        """
        return Self(
            _data=data,
            _layout=layout^,
            _buffer=ArcPointer(_Buffer[Self.dtype](data, False, keeper^)),
        )

    @staticmethod
    def scalar(value: Scalar[Self.dtype]) -> Self:
        """Create a 0-dimensional (scalar) tensor.

        Args:
            value: The value of the single element.

        Returns:
            A new tensor with shape [].
        """
        var tensor = Self._allocate(TensorLayout(List[Int]()))
        tensor._data.unsafe_store(0, value)
        return tensor^

    def _version(self) -> Int64:
        if not self._buffer:
            return 0
        return Atomic[Int64].load(Pointer(to=self._buffer.value()[].version))

    def _mark_write(self):
        # The counter belongs to the allocation, including all its aliases.
        if self._buffer:
            var ptr = Pointer(to=self._buffer.value()[].version)
            _ = Atomic[Int64].fetch_add(ptr.unsafe_mut_cast[True](), 1)

    def fill(mut self, value: Scalar[Self.dtype]) raises:
        """Set every element to one value, on the tensor's device.

        Args:
            value: The new value of each element.

        Raises:
            An error for a strided tensor or failed device operation.
        """
        if not self.is_contiguous():
            raise Error("fill: expected contiguous storage")
        if self.size == 0:
            return
        self._mark_write()
        if self._on_gpu():
            comptime if not has_accelerator():
                raise Error(_NO_GPU)
            elif Self.dtype == DType.bool:
                # DeviceBuffer.enqueue_fill cannot lower a boolean kernel
                # argument on CUDA. Tensor masks store one byte per element.
                self._keep_for_graph()
                var bytes = DeviceBuffer[DType.uint8](
                    gpu_context(self.device()),
                    self._data.unsafe_bitcast[UInt8](),
                    self.size,
                    owning=False,
                )
                bytes.enqueue_fill(UInt8(value))
            else:
                self._gpu_buffer(gpu_context(self.device())).enqueue_fill(value)
            return
        for i in range(self.size):
            self._data.unsafe_store(i, value)

    def rand(mut self) raises:
        """Fill with uniform random values in [0, 1).

        Raises:
            An error unless the tensor is contiguous and on the CPU.
        """
        if self._on_gpu() or not self.is_contiguous():
            raise Error("rand: expected a contiguous CPU tensor")
        self._mark_write()
        random.rand(self._host(), self.size)

    # ===------------------------------------------------------------------=== #
    # Devices
    # ===------------------------------------------------------------------=== #

    def device(self) -> Device:
        """Where the memory of this tensor is.

        Returns:
            The CPU, or the GPU that holds the memory.
        """
        if self._buffer:
            return self._buffer.value()[].device
        return Device.cpu()

    @always_inline
    def _on_gpu(self) -> Bool:
        if self._buffer:
            return self._buffer.value()[].device.is_gpu()
        return False

    @always_inline
    def _host(self) -> DataPointer[Self.dtype]:
        """`_data`, after checking that it is host memory. Host code reads
        the memory only through this or `unsafe_ptr()`."""
        if self._on_gpu():
            _not_on_gpu()
        return self._data

    @always_inline
    def _keep_for_graph(self):
        """During a recording, let the graph share the memory of this GPU
        tensor: the graph keeps the address. All GPU code takes the address
        through `_gpu_ptr` or `_gpu_buffer`, which call this."""
        comptime if has_accelerator():
            if self._buffer:
                if self._buffer.value()[].gpu:
                    keep_for_graph(self._buffer.value()[].gpu.value())

    def _gpu_buffer(
        self, ctx: DeviceContext
    ) raises -> DeviceBuffer[Self.dtype]:
        """A non-owning `DeviceBuffer` over the elements of a contiguous GPU
        tensor, for copies and kernels."""
        self._keep_for_graph()
        return DeviceBuffer[Self.dtype](
            ctx, self._data, max(self.size, 1), owning=False
        )

    def to(self, device: Device) raises -> Self:
        """This tensor on a device: itself (a view) if it is there, else a
        copy.

        The copy finishes before `to` returns, so the source may change
        afterwards.

        Args:
            device: Where the result should be.

        Returns:
            A view on the same device, otherwise a row-major copy.

        Raises:
            An error if the device is unavailable or the transfer is unsupported.
        """
        var source = self.device()
        if source == device:
            return self.view()
        if is_recording():
            raise Error(
                "to: a captured step cannot copy between the host and the GPU;"
                " copy into the step's input tensors before replay()"
            )
        if source.is_gpu() and device.is_gpu():
            raise Error(
                "to: copies between GPUs are not supported; copy to the CPU"
                " first"
            )
        if not self.is_contiguous():
            return self.clone().to(device)
        var result = Self._allocate_on(TensorLayout(self.layout.shape), device)
        if self.size == 0:
            return result^
        comptime if not has_accelerator():
            raise Error(_NO_GPU)
        else:
            var gpu = device if device.is_gpu() else source
            var ctx = gpu_context(gpu)
            if device.is_gpu():
                ctx.enqueue_copy(result._gpu_buffer(ctx), self._data)
            else:
                ctx.enqueue_copy(result._data, self._gpu_buffer(ctx))
            ctx.synchronize()
            return result^

    @always_inline
    def _overlaps(self, other: Self) -> Bool:
        """Check two contiguous ranges on the same device."""
        if self.size == 0 or other.size == 0:
            return False
        var distance = Int(other._data) - Int(self._data)
        return (
            -other.size * size_of[Self.dtype]()
            < distance
            < self.size * size_of[Self.dtype]()
        )

    def _flat_offset(self, var flat: Int) -> Int:
        var offset = 0
        for d in reversed(range(self.rank())):
            var extent = self.layout.shape[d]
            offset += (flat % extent) * self.layout.strides[d]
            flat //= extent
        return offset

    def _span(self) -> Tuple[Int, Int]:
        var low = 0
        var high = 0
        for d in range(self.rank()):
            var step = (self.layout.shape[d] - 1) * self.layout.strides[d]
            low += min(0, step)
            high += max(0, step)
        return Int(self._data.unsafe_offset(low)), Int(
            self._data.unsafe_offset(high)
        )

    def _copy_strided(mut self, src: Self) raises:
        if self.device() != src.device():
            # Transfer a dense buffer, then scatter on the receiving device.
            var local = src.to(self.device())
            self.copy_from(local)
            return
        if self._data == src._data:
            # The first element already overlaps. Singleton strides never
            # affect an address, so ignore them for the identity check.
            for d in range(self.rank()):
                if (
                    self.layout.shape[d] > 1
                    and self.layout.strides[d] != src.layout.strides[d]
                ):
                    raise Error("copy_from: source and destination overlap")
            return
        var a = self._span()
        var b = src._span()
        var intersects = a[0] <= b[1] and b[0] <= a[1]
        # Ember views are injective by construction. External layouts can
        # repeat addresses. Check those and ambiguous spans before writing.
        if intersects or not self._buffer or not self._buffer.value()[].owned:
            var addresses = Set[Int]()
            for i in range(self.size):
                var addr = Int(self._data.unsafe_offset(self._flat_offset(i)))
                if addr in addresses:
                    raise Error("copy_from: overlapping destination elements")
                addresses.add(addr)
            if intersects:
                for i in range(self.size):
                    if (
                        Int(src._data.unsafe_offset(src._flat_offset(i)))
                        in addresses
                    ):
                        raise Error("copy_from: source and destination overlap")
        self._mark_write()
        if not self._on_gpu():
            for i in range(self.size):
                self._data.unsafe_store(
                    self._flat_offset(i),
                    src._data.unsafe_load(src._flat_offset(i)),
                )
            return
        comptime if has_accelerator():
            var ctx = gpu_context(self.device())
            if self.rank() <= 8:
                gpu_elementwise._copy_strided[8](
                    ctx,
                    self._gpu_ptr(),
                    src._gpu_ptr(),
                    self.size,
                    self.layout.shape,
                    self.layout.strides,
                    src.layout.strides,
                )
            else:
                # Fewer than 64 non-singleton axes fit in an Int-sized tensor.
                gpu_elementwise._copy_strided[64](
                    ctx,
                    self._gpu_ptr(),
                    src._gpu_ptr(),
                    self.size,
                    self.layout.shape,
                    self.layout.strides,
                    src.layout.strides,
                )
        else:
            raise Error(_NO_GPU)

    def _copy_rectangle(mut self, src: Self) raises:
        # The shapes match and at least one operand is non-contiguous.
        var rows = self.layout.shape[0]
        var cols = self.layout.shape[1]
        var ds = self.layout.strides[0]
        var ss = src.layout.strides[0]
        if (
            ds < cols
            or ss < cols
            or (
                cols > 1
                and (self.layout.strides[1] != 1 or src.layout.strides[1] != 1)
            )
        ):
            self._copy_strided(src)
            return
        if self.device() == src.device():
            if self._data == src._data and ds == ss:
                return
            # Merge the two sorted sequences of row intervals. Checking only
            # corresponding rows misses writes into a later source row.
            var i = 0
            var j = 0
            var width = cols * size_of[Self.dtype]()
            while i < rows and j < rows:
                var dst = Int(self._data.unsafe_offset(i * ds))
                var start = Int(src._data.unsafe_offset(j * ss))
                if dst + width <= start:
                    i += 1
                elif start + width <= dst:
                    j += 1
                else:
                    raise Error("copy_from: source and destination overlap")
        for r in range(rows):
            var row = self.slice(r, 0, 1, cols)
            row._copy_contiguous(src.slice(r, 0, 1, cols))

    def copy_from(mut self, src: Self) raises:
        """Overwrite the elements with those of `src`, which may be on another
        device: the way to feed new inputs to a captured step.

        A copy from or to the host finishes before `copy_from` returns. A
        copy between two tensors on the same GPU is queued on its stream, so
        a captured step can record it, e.g. to save a result.

        Strided sources and destinations are supported. Identical views
        are a no-op. Other overlaps are rejected
        before any write, even across different rows.

        Args:
            src: A tensor with the same shape.

        Raises:
            An error if the shapes differ, layouts overlap or are unsupported, the
            tensors are on two GPUs, or a captured step is being recorded
            and one tensor is on the host.
        """
        if src.layout.shape != self.layout.shape:
            raise Error(
                "copy_from: shape ", src.layout, " does not match ", self.layout
            )
        if not self.is_contiguous() or not src.is_contiguous():
            self._check_expanded_write()
            if self.rank() == 2:
                self._copy_rectangle(src)
            else:
                self._copy_strided(src)
            return
        self._copy_contiguous(src)

    def _copy_contiguous(mut self, src: Self) raises:
        var dst_device = self.device()
        var src_device = src.device()
        if dst_device == src_device:
            if self._data == src._data:
                return
            if self._overlaps(src):
                raise Error("copy_from: source and destination overlap")
        if dst_device.is_cpu() and src_device.is_cpu():
            self._mark_write()
            unsafe_memcpy(dest=self._data, src=src._data, count=self.size)
            return
        if dst_device.is_gpu() and src_device.is_gpu():
            if dst_device != src_device:
                raise Error("copy_from: copies between GPUs are not supported")
        elif is_recording():
            raise Error(
                "copy_from: a captured step cannot copy between the host and"
                " the GPU; copy into the step's input tensors before replay()"
            )
        if self.size == 0:
            return
        comptime if not has_accelerator():
            raise Error(_NO_GPU)
        else:
            var gpu = dst_device if dst_device.is_gpu() else src_device
            var ctx = gpu_context(gpu)
            self._mark_write()
            if dst_device.is_gpu() and src_device.is_gpu():
                ctx.enqueue_copy(self._gpu_buffer(ctx), src._gpu_buffer(ctx))
                return
            if dst_device.is_gpu():
                ctx.enqueue_copy(self._gpu_buffer(ctx), src._data)
            else:
                ctx.enqueue_copy(self._data, src._gpu_buffer(ctx))
            ctx.synchronize()

    def cast[dst: DType](self) raises -> Tensor[dst]:
        """A copy with every element converted to `dst`, on the same device.

        Floats narrow to nearest, ties to even (float32 to bfloat16 keeps
        8 bits of mantissa); widening is exact. On a GPU the copy is queued
        on the stream, so a captured step can record it.

        Parameters:
            dst: The element type of the copy.

        Returns:
            A row-major tensor of `dst` with the same shape.

        Raises:
            An error if the input cannot be packed or a launch fails.
        """
        if not self.is_contiguous():
            return self.clone().cast[dst]()
        var device = self.device()
        var result = Tensor[dst]._allocate_on(
            TensorLayout(self.layout.shape), device
        )
        self._cast_into(result)
        return result^

    def _cast_into[dst: DType](self, mut result: Tensor[dst]) raises:
        """Convert into independent storage owned by the caller."""
        var device = self.device()
        if (
            self.layout.shape != result.layout.shape
            or device != result.device()
            or not self.is_contiguous()
            or not result.is_contiguous()
        ):
            raise Error(
                "cast: expected contiguous tensors with matching shape and"
                " device"
            )
        if self.size == 0:
            return
        if device.is_gpu():
            comptime if not has_accelerator():
                raise Error(_NO_GPU)
            else:
                gpu_elementwise.cast(
                    gpu_context(device),
                    result._gpu_ptr(),
                    self._gpu_ptr(),
                    self.size,
                )
            return
        var src = self._data
        var out_ = result._data
        comptime W = 8
        var i = 0
        while i + W <= self.size:
            out_.unsafe_store(
                i, convert[dst, Self.dtype, W](src.unsafe_load[width=W](i))
            )
            i += W
        while i < self.size:
            out_.unsafe_store(
                i, convert[dst, Self.dtype, 1](src.unsafe_load(i))
            )
            i += 1

    def cpu(self) raises -> Self:
        """This tensor in host memory: `to(Device.cpu())`.

        Returns:
            A view if the tensor is on the CPU, else a copy.

        Raises:
            An error if the transfer fails or is attempted during capture.
        """
        return self.to(Device.cpu())

    def gpu(self, index: Int = 0) raises -> Self:
        """This tensor on a GPU: `to(Device.gpu(index))`.

        Args:
            index: The number of the GPU.

        Returns:
            A view if the tensor is on that GPU, else a copy.

        Raises:
            An error if the transfer fails or Ember cannot use the GPU.
        """
        return self.to(Device.gpu(index))

    # ===------------------------------------------------------------------=== #
    # Indexing
    # ===------------------------------------------------------------------=== #

    @always_inline
    def unsafe_ptr(
        ref self,
    ) -> Pointer[Scalar[Self.dtype], origin_of(self)]:
        """The pointer to the first element, for kernels.

        The pointer carries the origin of the tensor, so Mojo keeps the
        tensor alive while the pointer is used. It is mutable if the tensor
        is. There is no bounds check. The process stops if the tensor is on
        a GPU: host code cannot read GPU memory.

        Returns:
            The pointer.
        """
        return (
            self._host()
            .unsafe_mut_cast[origin_of(self).mut]()
            .unsafe_origin_cast[origin_of(self)]()
        )

    @always_inline
    def rank(self) -> Int:
        """Number of dimensions.

        Returns:
            The length of the shape.
        """
        return self.layout.rank()

    @always_inline
    def shape(self) -> ref[self.layout.shape] List[Int]:
        """The size of each dimension.

        Returns:
            A reference to the shape list.
        """
        return self.layout.shape

    @always_inline
    def view(self) -> Self:
        """A view of the whole tensor, with the same layout, without a copy.

        The view shares the memory of `self` and keeps it alive, so it stays
        valid after `self` is destroyed. Use it to pass a tensor to
        `Tape.input` without a copy.

        Returns:
            A tensor that shares the memory of `self`.
        """
        return Self(
            _data=self._data,
            _layout=self.layout.copy(),
            _buffer=self._buffer.copy(),
        )

    @always_inline
    def slice(self, i: Int, j: Int, rows: Int, cols: Int) raises -> Self:
        """A 2D view of `rows x cols` elements starting at (i, j).

        The view keeps the strides of `self`, shares its memory and keeps it
        alive.

        Args:
            i: The first row.
            j: The first column.
            rows: The number of rows.
            cols: The number of columns.

        Returns:
            A tensor that shares the memory of `self`.

        Raises:
            An error for an invalid rank, origin or extent.
        """
        if self.rank() != 2:
            raise Error("slice: expected a matrix")
        if (
            i < 0
            or j < 0
            or rows < 0
            or cols < 0
            or i > self.layout.shape[0]
            or j > self.layout.shape[1]
            or rows > self.layout.shape[0] - i
            or cols > self.layout.shape[1] - j
        ):
            raise Error("slice: rectangle outside ", self.layout)
        var offset = 0 if rows == 0 or cols == 0 else self.layout([i, j])
        return Self(
            _data=self._data.unsafe_offset(offset),
            _layout=TensorLayout(
                (rows, cols), (self.layout.strides[0], self.layout.strides[1])
            ),
            _buffer=self._buffer.copy(),
        )

    def _is_sole_owner(self) -> Bool:
        """Whether Ember owns this memory and no other tensor shares it.

        Returns:
            True if writing to the memory changes no other tensor.
        """
        if not self._buffer:
            return False
        ref buffer = self._buffer.value()
        return buffer.count() == 1 and buffer[].owned

    def storage_offset(self) raises -> Int:
        """Return the first element's offset in the shared buffer.

        Nested slices measure from the original buffer. An empty slice
        keeps its parent's offset because it has no first element.

        Returns:
            The offset in elements on the tensor's device.

        Raises:
            An error for an unsafe pointer without a tracked storage base.
        """
        if not self._buffer:
            raise Error("storage_offset: untracked storage")
        var base = self._buffer.value()[].ptr
        return (Int(self._data) - Int(base)) // size_of[Self.dtype]()

    def contiguous(self) raises -> Self:
        """Return this tensor in row-major order on its original device.

        Returns:
            A shared view if already contiguous, otherwise an independent copy.

        Raises:
            An error if the layout cannot be copied or the device copy fails.
        """
        if self.is_contiguous():
            return self.view()
        return self.clone()

    def is_contiguous(self) -> Bool:
        """Whether the elements are row-major with no gaps.

        Returns:
            True for an empty tensor or when non-singleton axes have
            row-major strides.
        """
        if self.size == 0:
            return True
        var stride = 1
        for d in reversed(range(self.rank())):
            if self.layout.shape[d] != 1 and self.layout.strides[d] != stride:
                return False
            stride *= self.layout.shape[d]
        return True

    def view(self, shape: List[Int]) raises -> Self:
        """The same elements in a new shape, without a copy.

        As `torch.Tensor.view`: the view shares the memory of `self` and
        keeps it alive.

        Args:
            shape: The new size of each dimension, with the same number of
                elements.

        Returns:
            A row-major tensor that shares the memory of `self`.

        Raises:
            An error if `self` is not contiguous or the number of elements
            differs.
        """
        Self._validate_shape(shape)
        var layout = TensorLayout(shape)
        if layout.size() != self.size:
            raise Error(
                "view: cannot view ",
                self.size,
                " elements as a tensor of ",
                layout.size(),
            )
        if not self.is_contiguous():
            raise Error("view: the tensor is not contiguous")
        return Self(
            _data=self._data, _layout=layout^, _buffer=self._buffer.copy()
        )

    def _prefix_view(self, shape: List[Int]) -> Self:
        """A row-major view of the first elements of a contiguous tensor.

        Internal: lets kernels reuse one buffer for chunks of different
        sizes. The caller ensures that `self` is contiguous and holds at
        least the elements of `shape`.
        """
        return Self(
            _data=self._data,
            _layout=TensorLayout(shape),
            _buffer=self._buffer.copy(),
        )

    @always_inline
    def _unsafe_slice(self, i: Int, j: Int, rows: Int, cols: Int) -> Self:
        """Like `slice`, but the view does not keep the memory alive.

        For kernels: no reference count changes, so threads that slice the
        same tensor do not contend for its counter. The caller must use
        `self` after the view.
        """
        return Self.unsafe_from_pointer(
            self._data.unsafe_offset(self.layout([i, j])),
            TensorLayout(
                (rows, cols), (self.layout.strides[0], self.layout.strides[1])
            ),
        )

    def __getitem__(self, *indices: Int) raises -> Scalar[Self.dtype]:
        """Read one element, e.g. `t[i, j]`.

        Args:
            indices: One index for each dimension.

        Returns:
            The element value.

        Raises:
            An error for invalid indices or a tensor on a GPU.
        """
        if self._on_gpu() or len(indices) != self.rank():
            raise Error(
                "indexing requires a CPU tensor and one index per dimension"
            )
        var offset = 0
        for i in range(len(indices)):
            if indices[i] < 0 or indices[i] >= self.layout.shape[i]:
                raise Error(
                    "index ", indices[i], " out of range for dimension ", i
                )
            offset += indices[i] * self.layout.strides[i]
        return self._host().unsafe_load(offset)

    def __setitem__(mut self, *indices: Int, val: Scalar[Self.dtype]) raises:
        """Write one element, e.g. `t[i, j] = v`.

        Args:
            indices: One index for each dimension.
            val: The new value.

        Raises:
            An error for invalid indices or a tensor on a GPU.
        """
        if self._on_gpu() or len(indices) != self.rank():
            raise Error(
                "indexing requires a CPU tensor and one index per dimension"
            )
        var offset = 0
        for i in range(len(indices)):
            if indices[i] < 0 or indices[i] >= self.layout.shape[i]:
                raise Error(
                    "index ", indices[i], " out of range for dimension ", i
                )
            offset += indices[i] * self.layout.strides[i]
        self._check_expanded_write()
        self._mark_write()
        self._host().unsafe_store(offset, val)

    @always_inline
    def load(self, i: Int) raises -> Scalar[Self.dtype]:
        """Read the element at offset `i` from the first element.

        For a contiguous tensor, this is the element at row-major index `i`.
        Unlike `unsafe_ptr().unsafe_load(i)`, it uses the tensor, so the
        memory cannot be freed before the read.

        Args:
            i: The offset in elements.

        Returns:
            The element value.

        Raises:
            An error for an invalid flat index or a non-contiguous or GPU tensor.
        """
        if (
            self._on_gpu()
            or i < 0
            or i >= self.size
            or not self.is_contiguous()
        ):
            raise Error(
                "flat index requires a contiguous CPU tensor and an in-range"
                " offset"
            )
        return self._host().unsafe_load(i)

    @always_inline
    def store(mut self, i: Int, value: Scalar[Self.dtype]) raises:
        """Write the element at offset `i` from the first element.

        Args:
            i: The offset in elements.
            value: The new value.

        Raises:
            An error for an invalid flat index or a non-contiguous or GPU tensor.
        """
        if (
            self._on_gpu()
            or i < 0
            or i >= self.size
            or not self.is_contiguous()
        ):
            raise Error(
                "flat index requires a contiguous CPU tensor and an in-range"
                " offset"
            )
        self._mark_write()
        self._host().unsafe_store(i, value)

    def __len__(self) -> Int:
        """Number of elements.

        Returns:
            The total element count, as `size`.
        """
        return self.size

    def item(self) raises -> Scalar[Self.dtype]:
        """Value of a single-element CPU tensor.

        Returns:
            The only element.

        Raises:
            An error on a GPU or when the tensor does not have one element.
        """
        if self.size != 1 or self._on_gpu():
            raise Error("item requires exactly one element on the CPU")
        return self._data.unsafe_load(0)

    # ===------------------------------------------------------------------=== #
    # Comparison
    # ===------------------------------------------------------------------=== #

    def __eq__(self, rhs: Self) raises -> Bool:
        """Compare shapes and all elements exactly.

        Args:
            rhs: The other tensor.

        Returns:
            True if the shapes and all elements are equal.

        Raises:
            An error for GPU operands of equal shape.
        """
        if self.layout.shape != rhs.layout.shape:
            return False
        if self._on_gpu() or rhs._on_gpu():
            raise Error("equality requires CPU tensors")
        if not self.is_contiguous() or not rhs.is_contiguous():
            return self.contiguous() == rhs.contiguous()
        var a = self._host()
        var b = rhs._host()
        for i in range(self.size):
            if a.unsafe_load(i) != b.unsafe_load(i):
                return False
        return True

    def __ne__(self, rhs: Self) raises -> Bool:
        """Negation of `__eq__`.

        Args:
            rhs: The other tensor.

        Returns:
            True if the shapes or any elements differ.

        Raises:
            An error for GPU operands of equal shape.
        """
        return not self == rhs

    # ===------------------------------------------------------------------=== #
    # Elementwise arithmetic
    # ===------------------------------------------------------------------=== #

    # Validate once on the host before allocation, a write or a kernel launch.
    @always_inline
    def _check_elementwise(self) raises:
        if not self.is_contiguous():
            raise Error("elementwise operation requires contiguous tensors")

    @always_inline
    def _check_pair(self, rhs: Self) raises:
        if self.layout.shape != rhs.layout.shape:
            raise Error(
                "elementwise shapes differ: ", self.layout, " and ", rhs.layout
            )
        if self.device() != rhs.device():
            raise Error(
                "elementwise devices differ: ",
                self.device(),
                " and ",
                rhs.device(),
            )

    @always_inline
    def _check_binary(self, rhs: Self) raises:
        self._check_pair(rhs)
        self._check_elementwise()
        rhs._check_elementwise()

    @always_inline
    def _map[f: UnaryFn[Self.dtype]](self) raises -> Self:
        """f(x) for each element, into a new tensor on the same device."""
        if not self.is_contiguous():
            return self.clone()._map_dense[f]()
        return self._map_dense[f]()

    @always_inline
    def _map_dense[f: UnaryFn[Self.dtype]](self) raises -> Self:
        if not self._on_gpu():
            var result = Self.uninitialized(self.layout.shape)
            unary[f](result._data, self._data, self.size)
            return result^
        return self._map_gpu[f]()

    @always_inline
    def _map_inplace[f: UnaryFn[Self.dtype]](mut self) raises:
        """x = f(x) for each element, on the tensor's device."""
        self._check_elementwise()
        self._mark_write()
        if not self._on_gpu():
            unary_inplace[f](self._data, self.size)
            return
        self._map_inplace_gpu[f]()

    @always_inline
    def _zip[f: BinaryFn[Self.dtype]](self, rhs: Self) raises -> Self:
        """f(a, b) for each pair of elements, into a new tensor."""
        if self.device() != rhs.device():
            raise Error(
                "elementwise devices differ: ",
                self.device(),
                " and ",
                rhs.device(),
            )
        if (
            self.shape() == rhs.shape()
            and self.is_contiguous()
            and rhs.is_contiguous()
        ):
            return self._zip_dense[f](rhs)
        var shape = _broadcast_shape(self.shape(), rhs.shape())
        var a = self.broadcast_to(shape)
        var b = rhs.broadcast_to(shape)
        var out = Self.uninitialized(shape, self.device())
        if out.size == 0:
            return out^
        if not self._on_gpu():
            for i in range(out.size):
                out._data.unsafe_store(
                    i,
                    f[1](
                        a._data.unsafe_load(a._flat_offset(i)),
                        b._data.unsafe_load(b._flat_offset(i)),
                    ),
                )
        else:
            comptime if has_accelerator():
                var ctx = gpu_context(self.device())
                if len(shape) <= 8:
                    gpu_elementwise._broadcast[8, f](
                        ctx,
                        out._gpu_ptr(),
                        a._gpu_ptr(),
                        b._gpu_ptr(),
                        out.size,
                        shape,
                        a.layout.strides,
                        b.layout.strides,
                    )
                else:
                    gpu_elementwise._broadcast[64, f](
                        ctx,
                        out._gpu_ptr(),
                        a._gpu_ptr(),
                        b._gpu_ptr(),
                        out.size,
                        shape,
                        a.layout.strides,
                        b.layout.strides,
                    )
            else:
                raise Error(_NO_GPU)
        return out^

    @always_inline
    def _zip_dense[f: BinaryFn[Self.dtype]](self, rhs: Self) raises -> Self:
        if not self._on_gpu():
            var result = Self.uninitialized(self.layout.shape)
            binary[f](result._data, self._data, rhs._data, self.size)
            return result^
        return self._zip_gpu[f](rhs)

    @always_inline
    def _zip_scalar[
        f: BinaryFn[Self.dtype]
    ](self, rhs: Scalar[Self.dtype]) raises -> Self:
        """f(a, rhs) for each element, into a new tensor."""
        if not self.is_contiguous():
            return self.clone()._zip_scalar_dense[f](rhs)
        return self._zip_scalar_dense[f](rhs)

    @always_inline
    def _zip_scalar_dense[
        f: BinaryFn[Self.dtype]
    ](self, rhs: Scalar[Self.dtype]) raises -> Self:
        if not self._on_gpu():
            var result = Self.uninitialized(self.layout.shape)
            binary_scalar[f](result._data, self._data, rhs, self.size)
            return result^
        return self._zip_scalar_gpu[f](rhs)

    @always_inline
    def _zip_inplace[f: BinaryFn[Self.dtype]](mut self, rhs: Self) raises:
        """self = f(self, rhs) for each pair of elements, in place."""
        self._check_binary(rhs)
        self._mark_write()
        if not self._on_gpu():
            binary_inplace[f](self._data, rhs._data, self.size)
            return
        self._zip_inplace_gpu[f](rhs)

    @no_inline
    def _zip_inplace_gpu[f: BinaryFn[Self.dtype]](mut self, rhs: Self) raises:
        var device = self.device()
        comptime if not has_accelerator():
            raise Error(_NO_GPU)
        else:
            var ptr = self._gpu_ptr()
            gpu_elementwise.binary[f](
                gpu_context(device), ptr, ptr, rhs._gpu_ptr(), self.size
            )

    def add_(mut self, other: Self) raises:
        """Add `other` to this tensor in place, on their device.

        Args:
            other: A contiguous tensor with the same shape and device.

        Raises:
            An error for incompatible shapes, layouts, devices, partial overlap
            or a failed launch.
        """
        if self.device() == other.device() and self._data != other._data:
            if self._overlaps(other):
                raise Error("add_: operands partially overlap")
        self._zip_inplace[add[Self.dtype, ...]](other)

    @no_inline
    def _map_gpu[f: UnaryFn[Self.dtype]](self) raises -> Self:
        comptime if not has_accelerator():
            raise Error(_NO_GPU)
        else:
            var device = self.device()
            var result = Self._allocate_on(
                TensorLayout(self.layout.shape), device
            )
            gpu_elementwise.unary[f](
                gpu_context(device),
                result._gpu_ptr(),
                self._gpu_ptr(),
                self.size,
            )
            return result^

    @no_inline
    def _map_inplace_gpu[f: UnaryFn[Self.dtype]](mut self) raises:
        comptime if not has_accelerator():
            raise Error(_NO_GPU)
        else:
            var ptr = self._gpu_ptr()
            gpu_elementwise.unary[f](
                gpu_context(self.device()), ptr, ptr, self.size
            )

    @no_inline
    def _zip_gpu[f: BinaryFn[Self.dtype]](self, rhs: Self) raises -> Self:
        var device = self.device()
        comptime if not has_accelerator():
            raise Error(_NO_GPU)
        else:
            var result = Self._allocate_on(
                TensorLayout(self.layout.shape), device
            )
            gpu_elementwise.binary[f](
                gpu_context(device),
                result._gpu_ptr(),
                self._gpu_ptr(),
                rhs._gpu_ptr(),
                self.size,
            )
            return result^

    @no_inline
    def _zip_scalar_gpu[
        f: BinaryFn[Self.dtype]
    ](self, rhs: Scalar[Self.dtype]) raises -> Self:
        comptime if not has_accelerator():
            raise Error(_NO_GPU)
        else:
            var device = self.device()
            var result = Self._allocate_on(
                TensorLayout(self.layout.shape), device
            )
            gpu_elementwise.binary_scalar[f](
                gpu_context(device),
                result._gpu_ptr(),
                self._gpu_ptr(),
                rhs,
                self.size,
            )
            return result^

    @always_inline
    def _gpu_ptr(self) -> MutPointer[Scalar[Self.dtype], MutAnyOrigin]:
        """The data pointer, as GPU kernels take it."""
        self._keep_for_graph()
        return self._data.unsafe_origin_cast[MutAnyOrigin]()

    @always_inline
    def _binary[f: BinaryFn[Self.dtype]](self, rhs: Self) raises -> Self:
        return self._zip[f](rhs)

    @always_inline
    def _binary_scalar[
        f: BinaryFn[Self.dtype]
    ](self, rhs: Scalar[Self.dtype]) raises -> Self:
        return self._zip_scalar[f](rhs)

    def __add__(self, rhs: Self) raises -> Self:
        """Add elementwise. Both tensors must have broadcastable shapes
        and the same device.

        Args:
            rhs: The right operand.

        Returns:
            A new tensor with the broadcast shape.

        Raises:
            An error for incompatible shapes, layouts, devices or a failed launch.
        """
        return self._binary[add[Self.dtype, ...]](rhs)

    def __sub__(self, rhs: Self) raises -> Self:
        """Subtract elementwise. Both tensors must have broadcastable shapes
        and the same device.

        Args:
            rhs: The right operand.

        Returns:
            A new tensor with the broadcast shape.

        Raises:
            An error for incompatible shapes, layouts, devices or a failed launch.
        """
        return self._binary[sub[Self.dtype, ...]](rhs)

    def __mul__(self, rhs: Self) raises -> Self:
        """Multiply elementwise. Both tensors must have broadcastable shapes
        and the same device.

        Args:
            rhs: The right operand.

        Returns:
            A new tensor with the broadcast shape.

        Raises:
            An error for incompatible shapes, layouts, devices or a failed launch.
        """
        return self._binary[mul[Self.dtype, ...]](rhs)

    def __truediv__(self, rhs: Self) raises -> Self:
        """Divide elementwise. Both tensors must have broadcastable shapes
        and the same device.

        Args:
            rhs: The right operand.

        Returns:
            A new tensor with the broadcast shape.

        Raises:
            An error for incompatible shapes, layouts, devices or a failed launch.
        """
        return self._binary[div[Self.dtype, ...]](rhs)

    def __pow__(self, rhs: Self) raises -> Self:
        """Raise to the power of elementwise. Both tensors must have broadcastable shapes
        and the same device.

        Args:
            rhs: The right operand.

        Returns:
            A new tensor with the broadcast shape.

        Raises:
            An error for incompatible shapes, layouts, devices or a failed launch.
        """
        return self._binary[pow[Self.dtype, ...]](rhs)

    def __add__(self, rhs: Scalar[Self.dtype]) raises -> Self:
        """Add each element and one scalar.

        Args:
            rhs: The scalar right operand.

        Returns:
            A new tensor with the shape of `self`.

        Raises:
            An error if packing or a device operation fails.
        """
        return self._binary_scalar[add[Self.dtype, ...]](rhs)

    def __sub__(self, rhs: Scalar[Self.dtype]) raises -> Self:
        """Subtract each element and one scalar.

        Args:
            rhs: The scalar right operand.

        Returns:
            A new tensor with the shape of `self`.

        Raises:
            An error if packing or a device operation fails.
        """
        return self._binary_scalar[sub[Self.dtype, ...]](rhs)

    def __mul__(self, rhs: Scalar[Self.dtype]) raises -> Self:
        """Multiply each element and one scalar.

        Args:
            rhs: The scalar right operand.

        Returns:
            A new tensor with the shape of `self`.

        Raises:
            An error if packing or a device operation fails.
        """
        return self._binary_scalar[mul[Self.dtype, ...]](rhs)

    def __truediv__(self, rhs: Scalar[Self.dtype]) raises -> Self:
        """Divide each element and one scalar.

        Args:
            rhs: The scalar right operand.

        Returns:
            A new tensor with the shape of `self`.

        Raises:
            An error if packing or a device operation fails.
        """
        return self._binary_scalar[div[Self.dtype, ...]](rhs)

    def __pow__(self, rhs: Scalar[Self.dtype]) raises -> Self:
        """Raise each element to the power of one scalar.

        The exponents 0.5 and 2 run a square root and a product, as in
        PyTorch: the general power takes 10 ns for an element on the CPU.
        With the exponent 0.5, -0.0 therefore stays -0.0 and -infinity
        gives a NaN, where the power gives 0.0 and infinity.

        Args:
            rhs: The scalar right operand.

        Returns:
            A new tensor with the shape of `self`.

        Raises:
            An error if packing or a device operation fails.
        """
        comptime if Self.dtype.is_floating_point():
            if rhs == 0.5:
                return self._binary_scalar[root[Self.dtype, ...]](rhs)
            if rhs == 2:
                return self._binary_scalar[square[Self.dtype, ...]](rhs)
        return self._binary_scalar[pow[Self.dtype, ...]](rhs)

    def sqrt(self) raises -> Self:
        """The square root of each element.

        Returns:
            A new tensor with the shape of `self`.

        Raises:
            An error if packing or a device operation fails.
        """
        comptime assert Self.dtype.is_floating_point(), "needs a float type"
        return self._binary_scalar[root[Self.dtype, ...]](Scalar[Self.dtype](0))

    # ===------------------------------------------------------------------=== #
    # Shape manipulation
    # ===------------------------------------------------------------------=== #

    @staticmethod
    def _validate_shape(shape: List[Int]) raises:
        var remaining = Int.MAX // size_of[Self.dtype]()
        for dim in shape:
            if dim < 0 or dim > remaining:
                raise Error("invalid tensor extent: ", dim)
            remaining //= max(dim, 1)

    def _layout_view(self, shape: List[Int], strides: List[Int]) -> Self:
        return Self(
            _data=self._data,
            _layout=TensorLayout(shape, strides),
            _buffer=self._buffer.copy(),
        )

    @staticmethod
    def _axis(axis: Int, rank: Int) raises -> Int:
        if axis < -rank or axis >= rank:
            raise Error("axis ", axis, " out of range for rank ", rank)
        return axis + rank if axis < 0 else axis

    def _check_expanded_write(self) raises:
        if self.size > 0:
            for d in range(self.rank()):
                if self.layout.shape[d] > 1 and self.layout.strides[d] == 0:
                    raise Error("cannot write overlapping expanded elements")

    def _expand(self, shape: List[Int], infer: Bool) raises -> Self:
        var lead = len(shape) - self.rank()
        if lead < 0:
            raise Error("expand: cannot remove axes")
        var dims = shape.copy()
        var strides = List[Int](length=len(shape), fill=0)
        for i in range(len(shape)):
            var j = i - lead
            if j < 0:
                continue
            var size = self.layout.shape[j]
            if infer and dims[i] == -1:
                dims[i] = size
            if dims[i] == size:
                strides[i] = self.layout.strides[j]
            elif size != 1:
                raise Error("expand: incompatible shapes at axis ", i)
        Self._validate_shape(dims)
        return self._layout_view(dims, strides)

    def expand(self, shape: List[Int]) raises -> Self:
        """Expand singleton or missing leading axes without copying.

        Args:
            shape: Target dimensions. Use -1 to preserve an existing dimension.

        Returns:
            A shared view with zero strides along expanded axes.

        Raises:
            An error for an incompatible target.
        """
        return self._expand(shape, True)

    def broadcast_to(self, shape: List[Int]) raises -> Self:
        """Share storage with an explicit broadcast shape.

        Args:
            shape: Nonnegative target dimensions.

        Returns:
            A view that repeats elements without allocating data.

        Raises:
            An error for an incompatible target.
        """
        return self._expand(shape, False)

    def permute(self, axes: List[Int]) raises -> Self:
        """Reorder axes without copying any data.

        Args:
            axes: Each input axis once, in output order. Negative axes count
                from the end.

        Returns:
            A view sharing this tensor's storage.

        Raises:
            An error for missing, repeated or out-of-range axes.
        """
        var n = self.rank()
        if len(axes) != n:
            raise Error("permute: expected ", n, " axes")
        var seen = List[Bool](length=n, fill=False)
        var shape = List[Int]()
        var strides = List[Int]()
        for axis in axes:
            var d = Self._axis(axis, n)
            if seen[d]:
                raise Error("permute: repeated axis ", d)
            seen[d] = True
            shape.append(self.layout.shape[d])
            strides.append(self.layout.strides[d])
        return self._layout_view(shape, strides)

    def squeeze(self, axis: Optional[Int] = None) raises -> Self:
        """Remove singleton axes without copying.

        Args:
            axis: Limit removal to this axis. A non-singleton is unchanged.

        Returns:
            A shared view, possibly a scalar.

        Raises:
            An error if the requested axis is out of range.
        """
        var selected = -1
        if axis:
            selected = Self._axis(axis.value(), max(1, self.rank()))
        var shape = List[Int]()
        var strides = List[Int]()
        for d in range(self.rank()):
            if self.layout.shape[d] == 1 and (selected == -1 or d == selected):
                continue
            shape.append(self.layout.shape[d])
            strides.append(self.layout.strides[d])
        return self._layout_view(shape, strides)

    def unsqueeze(self, axis: Int) raises -> Self:
        """Insert a singleton axis without copying.

        Args:
            axis: Position in the output, counting from the end if negative.

        Returns:
            A shared view with one more dimension.

        Raises:
            An error if the axis is outside the output rank.
        """
        var d = Self._axis(axis, self.rank() + 1)
        var shape = self.layout.shape.copy()
        var strides = self.layout.strides.copy()
        var stride = 1 if d == self.rank() else strides[d] * shape[d]
        shape.insert(d, 1)
        strides.insert(d, stride)
        return self._layout_view(shape, strides)

    def reshape(self, shape: List[Int]) raises -> Self:
        """Return a contiguous copy with a new shape of the same size.

        Args:
            shape: The new size of each dimension.

        Returns:
            A new tensor that owns a copy of the data.

        Raises:
            An error if the new shape has a different number of elements.
        """
        Self._validate_shape(shape)
        if TensorLayout(shape).size() != self.size:
            raise Error("reshape: element counts differ")
        return self.clone().view(shape)

    def T(self) raises -> Self:
        """Transpose of a 2D tensor, returned as a contiguous tensor.

        Returns:
            A new tensor that owns the transposed data.

        Raises:
            An error if the tensor is not 2D.
        """
        if self.rank() != 2:
            raise Error("T() is only defined for 2D tensors")
        return self.transpose(0, 1)

    def transpose(self, var axis1: Int, var axis2: Int) raises -> Self:
        """Swap two axes, returning a contiguous (row-major) tensor.

        Args:
            axis1: The first axis.
            axis2: The second axis.

        Returns:
            A new tensor that owns the data in the new order.

        Raises:
            An error if an axis is out of range.
        """
        var rank = self.rank()
        axis1 = Self._axis(axis1, rank)
        axis2 = Self._axis(axis2, rank)

        var new_shape = self.layout.shape.copy()
        new_shape[axis1] = self.layout.shape[axis2]
        new_shape[axis2] = self.layout.shape[axis1]

        # Strides to read `self` in the order of the transposed tensor.
        var src_strides = self.layout.strides.copy()
        src_strides[axis1] = self.layout.strides[axis2]
        src_strides[axis2] = self.layout.strides[axis1]

        if self._on_gpu():
            return self._layout_view(new_shape, src_strides).clone()
        var result = Self.uninitialized(new_shape)
        if result.size == 0:
            return result^
        if rank == 2:
            transpose_2d(
                result._data,
                self._host(),
                new_shape[0],
                new_shape[1],
                src_strides[0],
                src_strides[1],
            )
        else:
            copy_strided(result._data, self._host(), new_shape, src_strides)
        return result^


comptime _NO_GPU = (
    "Ember was compiled without GPU support: Mojo found no GPU when it"
    " compiled Ember"
)


@no_inline
def _not_on_gpu():
    abort(
        "host code read a GPU tensor: this operation runs on the CPU only."
        " Copy the tensor with .cpu() first."
    )
