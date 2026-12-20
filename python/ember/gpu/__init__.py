"""Pinned host inputs, explicit GPU transfer ordering and optional BF16 tuning."""

from __future__ import annotations

import math
import operator
import sys
from dataclasses import dataclass

import numpy as np

from .. import _ext
from .._api import Tensor, _device, _dtype

__all__ = [
    "PinnedBuffer",
    "Stream",
    "Event",
    "autotune",
    "clear_autotune",
    "TuningResult",
]


def _gpu(device):
    name = _device(device)
    if name == "cpu":
        raise ValueError("expected a GPU device")
    return "gpu:0" if name == "gpu" else f"gpu:{int(name[4:])}"


def _shape(shape, dtype):
    dims = (shape,) if isinstance(shape, (int, np.integer)) else tuple(shape)
    if any(isinstance(d, (bool, np.bool_)) for d in dims):
        raise TypeError("expected integer dimensions")
    dims = tuple(map(operator.index, dims))
    if (
        any(d <= 0 for d in dims)
        or math.prod(dims) > sys.maxsize // np.dtype(dtype).itemsize
    ):
        raise ValueError("expected positive dimensions that fit in memory")
    return dims


@dataclass(frozen=True, slots=True)
class TuningResult:
    """BF16 kernel decision. Source is measured, cached, fixed or disabled.

    Both times are zero for fixed or disabled choices.

    :param source: How Ember chose the kernel.
    :param specialized: Whether Ember selected the specialized kernel.
    :param generic_us: Median synchronized time per generic call in microseconds.
    :param specialized_us: Median synchronized time per specialized call in microseconds.
    """

    source: str
    specialized: bool
    generic_us: float
    specialized_us: float


def autotune(
    operation: str, shape, *, out_channels=0, bias=False, accumulate=False, device="gpu"
) -> TuningResult:
    """Compare eligible BF16 kernels on scratch data before graph capture.

    Call on one thread during setup. Clear the cached decision to measure again.

    :param operation: ``rgb3_forward``, ``rgb3_wgrad`` or ``pool2_relu_backward``.
    :param shape: NCHW input shape.
    :param out_channels: Number of output channels for either RGB operation.
    :param bias: Whether the forward operation adds a bias.
    :param accumulate: Whether the weight gradient adds to existing gradients.
    :param device: Target GPU.
    :return: The kernel choice and timings, cached for repeated requests.
    """
    if not isinstance(operation, str):
        raise TypeError("expected an operation name")
    if type(bias) is not bool or type(accumulate) is not bool:
        raise TypeError("bias and accumulate must be booleans")
    return TuningResult(
        *_ext.autotune(
            operation,
            list(_shape(shape, "float32")),
            operator.index(out_channels),
            bias,
            accumulate,
            _gpu(device),
        )
    )


def clear_autotune(device="gpu") -> None:
    """Clear measured choices without changing existing graphs.

    :param device: GPU whose cached decisions to discard.
    """
    _ext.clear_autotune(_gpu(device))


@dataclass(frozen=True, slots=True)
class _View:
    """NumPy retains this base object, including its native allocation."""

    _owner: object
    _shape: tuple
    _dtype: str

    @property
    def __array_interface__(self):
        return dict(
            version=3,
            shape=self._shape,
            typestr=np.dtype(self._dtype).str,
            data=(self._owner.address(), False),
        )


class PinnedBuffer:
    """Uninitialized page-locked host memory for uploads to one GPU.

    Fill the complete buffer through its NumPy view before use. Do not write
    through any alias while an upload is pending. A NumPy view keeps the
    allocation alive even after the original buffer is released.

    :param shape: Dimensions of the host buffer.
    :param dtype: Element type of the buffer and its NumPy view.
    :param device: GPU that receives the uploads.
    """

    __slots__ = ("_view", "_device")

    def __init__(self, shape, dtype="float32", *, device="gpu"):
        device = _gpu(device)
        dtype = _dtype(dtype)
        shape = _shape(shape, dtype)
        pinned = _ext.pinned(list(shape), dtype, device)
        self._view = _View(pinned, shape, dtype)
        self._device = device

    @property
    def device(self) -> str:
        """GPU associated with this host allocation."""
        return self._device

    @property
    def shape(self) -> tuple:
        """Dimensions of the host array."""
        return self._view._shape

    @property
    def dtype(self) -> str:
        """Element type of the host array."""
        return self._view._dtype

    def numpy(self) -> np.ndarray:
        """Return a writable zero-copy host view. This does not synchronize."""
        return np.asarray(self._view)


class Event:
    """A GPU completion point returned by a stream. Keep upload events alive
    until completion. Dropping the last owner can wait for an outstanding copy.
    """

    __slots__ = ("_event", "_device")

    def __init__(self, event, device):
        if not isinstance(event, _ext.Event):
            raise TypeError("obtain an event from a stream")
        self._event = event
        self._device = device

    def synchronize(self) -> None:
        """Wait on the host until the recorded work has completed."""
        self._event.synchronize()


class Stream:
    """An ordered GPU queue. Stream operations run outside capture.

    :param device: GPU that owns the queue.
    :param index: Use 0 for Ember's compute stream and a separate index for transfers.
    """

    __slots__ = ("_stream", "_device")

    def __init__(self, device="gpu", *, index=0):
        self._device = _gpu(device)
        index = operator.index(index)
        if not 0 <= index < 32:
            raise ValueError("expected a stream index in 0..31")
        self._stream = _ext.stream(self._device, index)

    @property
    def device(self) -> str:
        """GPU on which work is queued."""
        return self._device

    def record_event(self) -> Event:
        """Record a completion point after the work queued so far."""
        return Event(self._stream.record_event(), self.device)

    def wait_event(self, event: Event) -> None:
        """Order subsequent GPU work after an event on this device.

        This does not make the host buffer safe to overwrite. For that,
        call the event's `synchronize()` before writing to its source.

        :param event: Completion point to wait for.
        :raises ValueError: If the event and stream belong to different GPUs.
        """
        if not isinstance(event, Event):
            raise TypeError("expected a GPU event")
        if self.device != event._device:
            raise ValueError("stream and event must use the same GPU")
        self._stream.wait_event(event._event)

    def synchronize(self) -> None:
        """Wait on the host for work queued on this stream."""
        self._stream.synchronize()

    def copy_from_async(self, dst: Tensor, src: PinnedBuffer) -> Event:
        """Queue a pinned host upload and return its completion event.

        The source and contiguous destination must match in device, shape
        and dtype. First order this stream after any previous destination
        use, including initialization. Order readers after the returned
        event with `wait_event` or wait for completion on the host.

        :param dst: Contiguous tensor on this stream's GPU.
        :param src: Pinned buffer. Do not modify its contents until completion.
        :return: Event that marks the end of the upload.
        :raises ValueError: If the devices, shapes, dtypes or layout are incompatible.
        """
        if not isinstance(dst, Tensor) or not isinstance(src, PinnedBuffer):
            raise TypeError("expected a Tensor destination and PinnedBuffer source")
        if self.device != src.device or dst.device != self.device:
            raise ValueError("stream and inputs must use the same GPU")
        if dst.shape != src.shape or dst.dtype != src.dtype or not dst.is_contiguous():
            raise ValueError(
                "expected matching shape, dtype and contiguous destination"
            )
        return Event(
            self._stream.copy_from_async(dst._t, src._view._owner), self.device
        )
