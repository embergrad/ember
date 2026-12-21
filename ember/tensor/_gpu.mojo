"""The GPU contexts that tensors share, one per GPU. Internal.

A `DeviceContext` holds a GPU's stream, and creating one costs about a
hundred milliseconds, so Ember creates one per GPU on first use and keeps it.
The contexts live in a `_Global` of the standard library, an internal API
that a Mojo update may change.

While `ember.tensor.capture` records a step, `gpu_context` returns the
recording context of that GPU instead: every launch, copy and allocation of
Ember's GPU code then goes into the graph, without a change to that code.

A graph holds the addresses of the tensors that its step reads and writes.
The driver keeps the memory that the recording itself allocated: it stays
with the graph and no later tensor gets it. Memory that existed before the
recording has no such protection. If its last tensor went away, a new
tensor got the memory and each replay wrote into it. Thus the recording
collects that memory (`keep_for_graph`) and the graph shares its
ownership (`take_kept`).
"""

from std.atomic import Atomic
from std.ffi import _Global
from std.memory import ArcPointer
from std.sys import has_accelerator

from max.gpu.host import DeviceBuffer, DeviceContext

from ember.tensor.device import Device, gpu_count
from ember.kernels.gpu.tuning import _register


struct _GpuMemory(Movable):
    """The GPU memory of one tensor allocation, as bytes.

    The tensors that use it share it, and so does each recorded step that
    uses it. The element type is not part of it, so one list can hold the
    memory of tensors of all types.
    """

    var buffer: DeviceBuffer[DType.uint8]
    var recording: Int
    """The number of the recording that allocated the memory, or 0 for
    memory allocated outside a recording."""

    def __init__(
        out self, var buffer: DeviceBuffer[DType.uint8], recording: Int
    ):
        self.buffer = buffer^
        self.recording = recording


comptime GpuMemory = ArcPointer[_GpuMemory]
"""Shared ownership of the GPU memory of one tensor allocation."""


@fieldwise_init
struct _OptimizerGuard(Movable):
    """Shared by the optimizer and every recording of its step. Like a
    tensor version, these counters outlive the original owner."""

    var _generation: Int64
    var _incomplete: Int64

    def generation(self) -> Int64:
        return Atomic[Int64].load(Pointer(to=self._generation))

    def check(self) raises:
        if Atomic[Int64].load(Pointer(to=self._incomplete)):
            raise Error(
                "incomplete optimizer update: recover or restore and recapture"
            )

    def mark(self, incomplete: Bool):
        var ptr = Pointer(to=self._incomplete).unsafe_mut_cast[True]()
        Atomic[Int64].store(ptr, Int64(incomplete))

    def replaced(self):
        var ptr = Pointer(to=self._generation).unsafe_mut_cast[True]()
        _ = Atomic[Int64].fetch_add(ptr, 1)
        self.mark(False)


comptime _RecordedOptimizer = Tuple[ArcPointer[_OptimizerGuard], Int64]


struct _Contexts(Movable):
    var contexts: List[Optional[DeviceContext[]]]
    var transfers: List[Optional[DeviceContext[]]]
    var recording: Optional[DeviceContext[]]
    """The context that records a captured step, if one is being recorded."""
    var recording_gpu: Int
    """The GPU of `recording`."""
    var recordings: Int
    """How many recordings have started. During a recording, its number."""
    var kept: List[GpuMemory]
    """The memory from before the current recording that its step uses."""
    var optimizers: List[_RecordedOptimizer]

    def __init__(out self):
        self.contexts = List[Optional[DeviceContext[]]]()
        self.transfers = List[Optional[DeviceContext[]]]()
        self.recording = None
        self.recording_gpu = -1
        self.recordings = 0
        self.kept = List[GpuMemory]()
        self.optimizers = List[_RecordedOptimizer]()


def _new_contexts() -> _Contexts:
    return _Contexts()


comptime _CONTEXTS = _Global["ember_gpu_contexts", _new_contexts]


def gpu_context(device: Device) raises -> DeviceContext[]:
    """The context of a GPU, created on first use.

    Not thread-safe on first use: create GPU tensors from one thread first.

    Args:
        device: A GPU.

    Returns:
        The context; copies share the GPU's stream.

    Raises:
        An error if `device` is not a GPU, Ember was compiled without GPU
        support, or the GPU does not exist.
    """
    if not device.is_gpu():
        raise Error("gpu_context: ", device, " is not a GPU")
    comptime if not has_accelerator():
        raise Error(
            "Ember was compiled without GPU support: Mojo found no GPU when"
            " it compiled Ember"
        )
    else:
        var count = gpu_count()
        if device.index < 0 or device.index >= count:
            raise Error(
                "no ", device, ": this machine has ", count, " GPU(s) for Ember"
            )
        var state = _CONTEXTS.get_or_create_ptr()
        if state[].recording and state[].recording_gpu == device.index:
            return state[].recording.value()
        while len(state[].contexts) <= device.index:
            state[].contexts.append(None)
        if not state[].contexts[device.index]:
            var ctx = DeviceContext(device_id=device.index)
            _register(ctx)
            state[].contexts[device.index] = ctx^
        return state[].contexts[device.index].value()


def _transfer_context(device: Device, index: Int) raises -> DeviceContext[]:
    # MAX 26.7 default contexts have one selectable stream. Each additional
    # context supplies an independent queue on the same physical GPU.
    var base = gpu_context(device)
    if index == 0:
        return base^
    var state = _CONTEXTS.get_or_create_ptr()
    var slot = device.index * 31 + index - 1
    while len(state[].transfers) <= slot:
        state[].transfers.append(None)
    if not state[].transfers[slot]:
        state[].transfers[slot] = DeviceContext(device_id=device.index)
    return state[].transfers[slot].value()


def allocate_gpu(device: Device, bytes: Int) raises -> GpuMemory:
    """Uninitialized memory on a GPU.

    During a recording on `device` the memory comes from the recording
    context and belongs to the graph.

    Args:
        device: A GPU.
        bytes: The size.

    Returns:
        The memory. The GPU frees it in stream order when its last owner is
        gone.

    Raises:
        An error if `device` is not a GPU that Ember can use, or if the
        driver cannot allocate the memory.
    """
    var ctx = gpu_context(device)
    var state = _CONTEXTS.get_or_create_ptr()
    var recording = 0
    if state[].recording and state[].recording_gpu == device.index:
        recording = state[].recordings
    return ArcPointer(
        _GpuMemory(ctx.enqueue_create_buffer[DType.uint8](bytes), recording)
    )


def keep_for_graph(memory: GpuMemory):
    """During a recording, let the graph share the ownership of `memory`.

    Ember calls this each time GPU code takes the address of a tensor. It
    does nothing outside a recording, and nothing for memory that the
    current recording allocated: the driver keeps that for the graph.

    Args:
        memory: The memory of a tensor that a GPU operation uses.
    """
    try:
        var state = _CONTEXTS.get_or_create_ptr()
        if not state[].recording:
            return
        if memory[].recording == state[].recordings:
            return
        var address = Int(memory.ptr())
        for i in range(len(state[].kept)):
            if Int(state[].kept[i].ptr()) == address:
                return
        state[].kept.append(memory)
    except:
        # The global state exists while a step is recorded.
        pass


def _record_optimizer(replay_guard: ArcPointer[_OptimizerGuard]) raises:
    replay_guard[].check()
    if is_recording():
        var state = _CONTEXTS.get_or_create_ptr()
        state[].optimizers.append((replay_guard, replay_guard[].generation()))


def _take_optimizers() raises -> List[_RecordedOptimizer]:
    var state = _CONTEXTS.get_or_create_ptr()
    var optimizers = List[_RecordedOptimizer]()
    swap(optimizers, state[].optimizers)
    return optimizers^


def take_kept() raises -> List[GpuMemory]:
    """The memory collected by `keep_for_graph` since the recording began.
    Internal: `capture` gives it to the graph.

    Returns:
        The memory. The collection is empty afterwards.

    Raises:
        An error if the global state cannot be created.
    """
    var state = _CONTEXTS.get_or_create_ptr()
    var kept = List[GpuMemory]()
    swap(kept, state[].kept)
    return kept^


def _set_recording(device: Device, var ctx: Optional[DeviceContext[]]) raises:
    """Make `gpu_context(device)` return `ctx` until the next call; None
    ends the recording. Internal: `capture` uses it."""
    var state = _CONTEXTS.get_or_create_ptr()
    state[].recording = ctx^
    state[].recording_gpu = device.index if state[].recording else -1
    if state[].recording:
        state[].recordings += 1
        state[].kept.clear()
        state[].optimizers.clear()


def is_recording() raises -> Bool:
    """Whether a captured step is being recorded.

    Returns:
        True inside the body passed to `capture`.

    Raises:
        An error if the global state cannot be created.
    """
    comptime if not has_accelerator():
        return False
    else:
        var state = _CONTEXTS.get_or_create_ptr()
        return Bool(state[].recording)
