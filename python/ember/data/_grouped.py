"""Group GPU transfers around a single captured mini-batch step."""

import threading
from contextlib import contextmanager

import numpy as np

from .._api import Tensor, _dtype, capture
from ..gpu import Stream, _gpu, _shape


class GroupedStepError(RuntimeError):
    """A group stopped after `submitted` successful replay submissions.

    `losses` owns the confirmed prefix. If it is `None`, discard this step
    and restore a known checkpoint before continuing. Never retry
    the whole group: earlier updates may already have changed the model.

    :param submitted: Number of successful replay submissions.
    :param losses: Owned float32 array, or `None` if completion is unknown.
    """

    def __init__(self, submitted, losses):
        self.submitted = submitted
        self.losses = losses
        status = (
            "drained" if losses is not None else "state unknown; restore checkpoint"
        )
        super().__init__(f"group failed after {submitted} submissions ({status})")


class GroupedStep:
    """Replay one GPU update per mini-batch, returning losses once per group.

    `make_step(*inputs, loss)` receives fixed mini-batch tensors and a scalar
    float32 output. Return a zero-argument function that computes one update
    and copies its loss into that output. Keep the model and optimizer outside
    the factory. Construct a new step after restoring optimizer state.

    Split groups at scheduler ticks and checkpoints. Use the default size 1
    for immediate feedback. Larger groups need extra GPU storage for each
    input and the losses. Handle partial mini-batches separately, without
    padding. Only one call may use this step at a time.

    :param batch_size: Number of examples per mini-batch.
    :param inputs: Pairs of sample shape and dtype, as for `BatchPipeline`.
    :param make_step: Factory for the update to capture once.
    :param group_size: Maximum number of mini-batches in a call.
    :param device: GPU on which to capture and replay.
    """

    def __init__(self, batch_size, inputs, make_step, *, group_size=1, device="gpu"):
        self._device = _gpu(device)
        self._capacity, batch = _shape((group_size, batch_size), "float32")
        self._specs = []
        for shape, dtype in inputs:
            dtype = _dtype(dtype)
            dims = _shape((self._capacity, batch, *_shape(shape, dtype)), dtype)
            self._specs.append((dims[1:], dtype))
        if not self._specs:
            raise ValueError("expected at least one input")
        self._make_step = make_step
        self._graph = None
        self._lock = threading.Lock()
        self._unknown = False

    @contextmanager
    def _exclusive(self):
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("grouped step is already active")
        try:
            if self._unknown:
                raise RuntimeError("state unknown; restore checkpoint and recapture")
            yield
        finally:
            self._lock.release()

    def prepare(self) -> None:
        """Allocate buffers and capture once, before a timed training window."""
        with self._exclusive():
            self._prepare()

    def _prepare(self):
        if self._graph is not None:
            return
        self._stream = Stream(self._device)
        self._inputs = [Tensor.zeros(s, d, self._device) for s, d in self._specs]
        self._loss = Tensor.zeros((), device=self._device)
        n = self._capacity
        if n > 1:
            self._buffers = [
                Tensor.zeros((n, *s), d, self._device) for s, d in self._specs
            ]
            self._losses = Tensor.zeros(n, device=self._device)
            self._slots = [
                ([b[i] for b in self._buffers], self._losses[i]) for i in range(n)
            ]
        self._graph = capture(self._make_step(*self._inputs, self._loss), self._device)

    def _validate(self, arrays):
        if len(arrays) != len(self._specs):
            raise ValueError(f"expected {len(self._specs)} input arrays")
        count = None
        for i, (a, (shape, dtype)) in enumerate(zip(arrays, self._specs)):
            if not isinstance(a, np.ndarray) or a.dtype != dtype:
                raise TypeError(f"input {i}: expected a NumPy array of dtype {dtype}")
            if a.shape[1:] != shape:
                raise ValueError(f"input {i}: expected batches of shape {shape}")
            if count is None:
                count = len(a)
            if len(a) != count or count > self._capacity:
                raise ValueError("expected equal batch counts within group capacity")
        return count

    def run(self, *arrays) -> np.ndarray:
        """Run one group, preparing lazily on the first nonempty call.

        :param arrays: NumPy inputs shaped `(count, batch_size, *sample_shape)`.
        :return: An owned float32 vector of `count` losses in submission order.
        :raises GroupedStepError: If transfer or replay fails after preparation.
        """
        with self._exclusive():
            count = self._validate(arrays)
            if not count:
                return np.empty(0, np.float32)
            self._prepare()
            submitted = saved = 0
            try:
                if self._capacity == 1:
                    for dst, src in zip(self._inputs, arrays):
                        dst.copy_from(src[0])
                    self._graph.replay()
                    submitted = 1
                    return np.array([self._loss.item()], np.float32)

                for dst, src in zip(self._buffers, arrays):
                    dst[:count].copy_from(src)
                for i in range(count):
                    inputs, output = self._slots[i]
                    for dst, src in zip(self._inputs, inputs):
                        dst.copy_from(src)
                    self._graph.replay()
                    submitted += 1
                    output.copy_from(self._loss)
                    saved += 1
                return self._losses[:count].numpy()
            except BaseException as cause:
                # An interrupt can land between a launch and its Python count.
                # Stay locked until both the drain and the prefix read succeed.
                self._unknown = True
                if not isinstance(cause, Exception):
                    self._stream.synchronize()
                    raise
                # A failed scalar save leaves the latest loss at its fixed
                # address. Never replay to recover it or read stale slots.
                try:
                    self._stream.synchronize()
                    losses = np.empty(0, np.float32)
                    if saved:
                        losses = self._losses[:saved].numpy()
                    if submitted > saved:
                        losses = np.append(losses, np.float32(self._loss.item()))
                except Exception:
                    losses = None
                else:
                    self._unknown = False
                raise GroupedStepError(submitted, losses) from cause
