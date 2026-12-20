"""Pinned host storage and explicit GPU copy streams.

Stream zero is Ember's ordinary kernel and graph stream. Order the first
write to an existing destination after its allocation and any previous
users with a stream event. Before consuming that destination, wait for
the copy on the consumer stream. Wait on the host before refilling the
source. Neither ordinary tensor operations nor graph replay change stream.
"""

from std.ffi import external_call
from std.memory import ArcPointer
from std.sys import CompilationTarget, size_of
from max.gpu.host import DeviceBuffer, DeviceContext, DeviceEvent, HostBuffer
from ember.tensor._gpu import (
    GpuMemory,
    _transfer_context,
    gpu_context,
    is_recording,
)
from ember.tensor._pointer import DataPointer
from ember.tensor.device import Device
from ember.tensor.layout import TensorLayout
from ember.tensor.tensor import Tensor


def _outside_capture() raises:
    if is_recording():
        raise Error(
            "pinned memory, streams and events require running outside capture"
        )


struct _HostStorage(Movable):
    """Keep the pages and their registration together through the last copy."""

    var ptr: DataPointer[DType.uint8]
    var _ctx: DeviceContext[]
    var _registration: Optional[DeviceBuffer[DType.uint8]]
    var _owned: Optional[HostBuffer[DType.uint8]]

    def __init__(out self, device: Device, n: Int) raises:
        var ctx = gpu_context(device)
        self._registration = None
        self._owned = None
        comptime if CompilationTarget.is_linux():
            if ctx.api() == "cuda":
                # The first MAX HostBuffer initializes a large pinned pool.
                # Register only dedicated, whole pages for this allocation.
                # Use a non-compute queue to retire the registration.
                self._ctx = _transfer_context(device, 1)
                var page = Int(external_call["getpagesize", Int32]())
                if page <= 0 or n > Int.MAX - (page - 1):
                    raise Error("pinned allocation size overflow")
                var bytes = ((n + (page - 1)) // page) * page
                var address = Int(0)
                if (
                    external_call["posix_memalign", Int32](
                        Pointer(to=address), page, bytes
                    )
                    != 0
                ):
                    raise Error("cannot allocate host pages for upload")
                self.ptr = DataPointer[DType.uint8](unsafe_from_address=address)
                try:
                    self._registration = self._ctx.wrap_host_memory(
                        self.ptr, bytes
                    )
                except e:
                    external_call["free", NoneType](self.ptr)
                    raise e^
                return
        self._ctx = ctx
        self._owned = ctx.enqueue_create_host_buffer[DType.uint8](n)
        self.ptr = self._owned.value().unsafe_ptr()

    def __deinit__(deinit self):
        comptime if CompilationTarget.is_linux():
            if self._registration:
                # MAX queues unregistration on drop. All copy events owning
                # these pages have already completed on their own streams.
                _ = self._registration^
                try:
                    self._ctx.synchronize()
                    external_call["free", NoneType](self.ptr)
                except:
                    # Do not recycle pages if unregistration could still be pending.
                    pass


comptime _HostMemory = ArcPointer[_HostStorage]


struct _Pinned(Movable):
    """Type-erased allocation for the Python bridge and generic Mojo wrapper."""

    var memory: _HostMemory
    var device: Device
    var shape: List[Int]
    var dtype: DType

    def __init__(
        out self,
        var memory: _HostMemory,
        device: Device,
        shape: List[Int],
        dtype: DType,
    ):
        self.memory = memory^
        self.device = device
        self.shape = shape.copy()
        self.dtype = dtype

    @staticmethod
    def allocate[dtype: DType](shape: List[Int], device: Device) raises -> Self:
        _outside_capture()
        Tensor[dtype]._validate_shape(shape)
        var n = max(1, TensorLayout(shape).size() * size_of[dtype]())
        return Self(ArcPointer(_HostStorage(device, n)), device, shape, dtype)


struct PinnedBuffer[dtype: DType](Movable):
    """Page-locked, uninitialized row-major input storage for one GPU.

    Parameters:
        dtype: Scalar type of each element.
    """

    var _storage: _Pinned

    def __init__(out self, shape: List[Int], device: Device) raises:
        """Allocate page-locked host memory for uploads.

        Args:
            shape: Nonnegative dimensions of the input.
            device: GPU that will receive the data.

        Raises:
            If the shape or GPU is invalid, allocation fails or capture is active.
        """
        self._storage = _Pinned.allocate[Self.dtype](shape, device)

    def unsafe_ptr(ref self) -> Pointer[Scalar[Self.dtype], origin_of(self)]:
        """Borrow the host pointer while this buffer lives. Do not write during DMA.

        Returns:
            A pointer to the start of the row-major storage.
        """
        return (
            self._storage.memory[]
            .ptr.unsafe_bitcast[Scalar[Self.dtype]]()
            .unsafe_mut_cast[origin_of(self).mut]()
            .unsafe_origin_cast[origin_of(self)]()
        )


struct Event(Movable):
    """A stream position. A copy event also owns both allocations until completion.

    Dropping a copy event without waiting drains it. Keep the event alive
    to preserve overlap. A GPU-side wait does not grant host write access.
    """

    var _event: DeviceEvent
    var _device: Device
    var _host: Optional[_HostMemory]
    var _gpu: Optional[GpuMemory]

    def __init__(out self, var event: DeviceEvent, device: Device):
        """Wrap a MAX event. Internal, use Stream.record_event.

        Args:
            event: Recorded MAX event.
            device: GPU on which the event was recorded.
        """
        self._event = event^
        self._device = device
        self._host = None
        self._gpu = None

    def __deinit__(deinit self):
        """Drain an outstanding copy before dropping its owners."""
        if self._host:
            try:
                self._event.synchronize()
            except:
                # Best effort during destruction. Explicit synchronize reports errors.
                pass
            _ = self._host^
            _ = self._gpu^

    def synchronize(mut self) raises:
        """Block the host and release any copy owners after completion.

        Raises:
            If capture is active or the GPU reports an error.
        """
        _outside_capture()
        self._event.synchronize()
        self._host = None
        self._gpu = None


struct Stream(Movable):
    """An indexed stream on a GPU. Handles with the same index share a queue."""

    var _ctx: DeviceContext[]
    var _device: Device

    def __init__(out self, device: Device, index: Int = 0) raises:
        """Open an indexed stream. Index zero runs Ember's usual GPU operations.

        Args:
            device: GPU on which to open the queue.
            index: Queue number from 0 to 31.

        Raises:
            If the GPU or index is invalid, capture is active or setup fails.
        """
        _outside_capture()
        if index < 0 or index > 31:
            raise Error("stream index must be between 0 and 31")
        self._ctx = _transfer_context(device, index)
        self._device = device

    def synchronize(self) raises:
        """Block the host until previously queued operations complete.

        Raises:
            If capture is active or the GPU reports an error.
        """
        _outside_capture()
        self._ctx.stream().synchronize()

    def record_event(self) raises -> Event:
        """Record a fresh fence after all work submitted so far.

        Returns:
            The recorded event.

        Raises:
            If capture is active or the GPU rejects the event.
        """
        _outside_capture()
        var event = self._ctx.create_event()
        self._ctx.stream().record_event(event)
        return Event(event^, self._device)

    def wait_event(self, event: Event) raises:
        """Order later work after an event on this GPU without blocking the host.

        Args:
            event: The event that must complete before further work runs.

        Raises:
            If capture is active, devices differ or the GPU rejects the wait.
        """
        _outside_capture()
        if event._device != self._device:
            raise Error("stream and event must be on the same GPU")
        self._ctx.stream().enqueue_wait_for(event._event)

    def copy_from_async[
        dtype: DType
    ](self, mut dst: Tensor[dtype], src: PinnedBuffer[dtype]) raises -> Event:
        """Queue a pinned upload into an idle, contiguous GPU tensor.

        Wait on the stream for prior users of the destination before this call,
        including its allocation on stream zero. Keep the host source unchanged
        until the returned event completes. Wait for it before consuming the
        destination on another stream.

        Parameters:
            dtype: Element type shared by the source and destination.

        Args:
            dst: Existing contiguous GPU tensor on this stream's device.
            src: Pinned input with matching shape, dtype and device.

        Returns:
            The event that owns both allocations until the transfer completes.

        Raises:
            If capture is active, the buffers are incompatible or enqueue fails.
        """
        return self._upload(dst, src._storage)

    def _upload[
        dtype: DType
    ](self, mut dst: Tensor[dtype], src: _Pinned) raises -> Event:
        _outside_capture()
        if dst.device() != self._device or src.device != self._device:
            raise Error(
                "copy requires the same GPU for stream, tensor and pinned"
                " buffer"
            )
        if (
            dtype != src.dtype
            or dst.layout.shape != src.shape
            or not dst.is_contiguous()
        ):
            raise Error(
                "copy requires matching shape, dtype and contiguous destination"
            )
        if not dst.size:
            return self.record_event()
        ref storage = dst._buffer.value()[].gpu.value()
        if storage[].recording:
            raise Error("cannot upload into graph-owned storage")
        var event = self._ctx.create_event()
        var stream = self._ctx.stream()
        var result = Event(event, self._device)
        dst._mark_write()
        try:
            self._ctx.enqueue_copy(
                dst._gpu_buffer(self._ctx),
                src.memory[].ptr.unsafe_bitcast[Scalar[dtype]](),
            )
            stream.record_event(event)
        except e:
            stream.synchronize()
            raise e^
        result._gpu = storage
        result._host = src.memory
        return result^
