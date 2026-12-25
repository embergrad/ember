"""Reusable training batches for CPU and GPU execution."""

from __future__ import annotations

import operator

import numpy as np

from .._api import Tensor, _device, _dtype
from ..gpu import PinnedBuffer, Stream, _shape
from ._grouped import GroupedStep, GroupedStepError

__all__ = ["BatchPipeline", "GroupedStep", "GroupedStepError"]


class _Slot:
    def __init__(self, owner, count):
        device = owner._device
        specs = [((count, *shape), dtype) for shape, dtype in owner._specs]
        self.inputs = tuple(
            Tensor.zeros(shape, dtype, device) for shape, dtype in specs
        )
        self.launch, self.read = owner._make_step(*self.inputs)
        self.uploads = []
        if owner.overlap:
            self.pinned = [PinnedBuffer(s, d, device=device) for s, d in specs]
            self.host = tuple(p.numpy() for p in self.pinned)
            self.done = owner._compute.record_event()
        else:
            self.host = tuple(np.empty(s, d) for s, d in specs)

    def stage(self, owner, fill, items):
        for event in self.uploads:
            event.synchronize()
        self.uploads.clear()
        fill(items, *self.host)
        if owner.overlap:
            owner._copy.wait_event(self.done)
            for dst, src in zip(self.inputs, self.pinned):
                self.uploads.append(owner._copy.copy_from_async(dst, src))
        else:
            for dst, src in zip(self.inputs, self.host):
                dst.copy_from(src)


class BatchPipeline:
    """Run fixed-shape training steps over a sliceable sequence of examples.

    Use as a context manager. Each input specification is a pair of sample
    shape (without the batch dimension) and dtype. For each slot,
    `make_step(*inputs)` receives preallocated tensors and returns two
    callables. `launch()` enqueues one step. `read()` returns its result.
    Return owned results if you need them after the next use of the slot.
    Create the model and optimizer outside the factory so all slots share
    the same state. The factory can capture a separate graph for each slot.

    GPU execution uses two slots by default and schedules the next upload
    while the previous step runs. CPU execution and `overlap=False` use a
    single synchronous full-batch slot. A partial batch gets its exact
    size and its own step. Only one iteration may be active at a time.

    `fill` writes into NumPy arrays of each slot's dtype, so NumPy can wrap
    wide labels before Ember sees them. Use an int64 slot for those.

    :param batch_size: Number of examples in a full batch.
    :param inputs: Sequence of (sample shape, dtype) pairs.
    :param make_step: Factory for the launch and read callbacks of each slot.
    :param device: Device on which the steps run.
    :param overlap: Allow GPU uploads to overlap the previous step.
    """

    def __init__(self, batch_size, inputs, make_step, *, device="cpu", overlap=True):
        self._size = operator.index(batch_size)
        self._device = _device(device)
        self._specs = [
            (_shape(shape, _dtype(dtype)), _dtype(dtype)) for shape, dtype in inputs
        ]
        if self._size < 1 or not self._specs:
            raise ValueError("expected positive batch size and at least one input")
        self._make_step = make_step
        self._overlap = bool(overlap and self._device != "cpu")
        self._slots = {}
        self._active = False
        self._open = False

    @property
    def overlap(self) -> bool:
        """Whether the pipeline uses independent upload and compute queues."""
        return self._overlap

    def __enter__(self):
        """Open the queues. Slot allocation can be deferred to the first run."""
        if self._open:
            raise RuntimeError("pipeline is already open")
        if self._device != "cpu":
            self._compute = Stream(self._device)
        if self.overlap:
            self._copy = Stream(self._device, index=1)
        self._open = True
        return self

    def _drain(self):
        try:
            if self.overlap:
                self._copy.synchronize()
        finally:
            if self._device != "cpu":
                self._compute.synchronize()

    def __exit__(self, exc_type, exc, tb):
        """Drain queued work on exit, including after a partial iteration."""
        self._open = False
        try:
            self._drain()
        finally:
            self._slots = {}
            self._active = False

    def prepare(self, count: int) -> None:
        """Allocate or reuse the slots for a sequence of this length.

        Call before measuring a training window to exclude allocation and
        graph capture. The cache keeps at most one partial-batch shape.

        :param count: Total number of examples, including any partial batch.
        """
        if not self._open or self._active:
            raise RuntimeError("expected an open, idle pipeline")
        full, tail = divmod(operator.index(count), self._size)
        if count < 0:
            raise ValueError("negative example count")
        keys = [(self._size, i) for i in range(min(full, 2 if self.overlap else 1))]
        if tail:
            keys.append((tail, 0))
        self._slots = {k: slot for k, slot in self._slots.items() if k in keys}
        for key in keys:
            if key not in self._slots:
                self._slots[key] = _Slot(self, key[0])

    def run(self, examples, fill):
        """Yield `(items, result)` in order for slices of `examples`.

        `fill(items, *arrays)` must write each complete NumPy array before
        returning. These arrays are borrowed only during the callback.
        Do not retain, resize or access them outside it. With overlap,
        the next slice may already have been staged when iteration stops.
        Only launched steps update the model. Close the iterator before
        starting another run if you stop early.

        :param examples: Sliceable sequence of training examples.
        :param fill: Callback that fills the borrowed arrays from each slice.
        :return: Iterator over slices and their step results.
        """
        n = len(examples)
        self.prepare(n)
        if not n:
            return
        slots = self._slots
        self._active = True

        def stage(offset):
            items = examples[offset : offset + self._size]
            index = (
                (offset // self._size) % 2
                if self.overlap and len(items) == self._size
                else 0
            )
            slot = slots[len(items), index]
            slot.stage(self, fill, items)
            return items, slot

        try:
            current = stage(0)
            for offset in range(self._size, n + self._size, self._size):
                items, slot = current
                if self.overlap:
                    self._compute.wait_event(slot.uploads[-1])
                slot.launch()
                try:
                    if self.overlap and offset < n:
                        current = stage(offset)
                finally:
                    result = slot.read()
                if self.overlap:
                    slot.done = self._compute.record_event()
                yield items, result
                if not self._open or self._slots is not slots:
                    raise RuntimeError("pipeline was closed during iteration")
                if not self.overlap and offset < n:
                    current = stage(offset)
        finally:
            if self._open and self._slots is slots:
                try:
                    self._drain()
                finally:
                    self._active = False
