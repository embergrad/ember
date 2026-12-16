"""Private double-buffered OI-20 upload experiment for graph training."""

import ctypes
import mmap
import time
from contextlib import contextmanager

import numpy as np


@contextmanager
def pinned_inputs(count, size):
    """Own two page-locked host slots for the lifetime of the training loop."""
    cuda = ctypes.CDLL("libcuda.so.1")
    register = cuda.cuMemHostRegister_v2
    register.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint]
    register.restype = ctypes.c_int
    unregister = cuda.cuMemHostUnregister
    unregister.argtypes = [ctypes.c_void_p]
    unregister.restype = ctypes.c_int
    n = count * 3 * size * size
    length = 2 * (n + count) * 4
    # A dedicated page-aligned mapping avoids registering unrelated allocations.
    # NumPy keeps it alive even if an exception retains a view after unregister.
    memory = mmap.mmap(-1, length)
    images = np.ndarray((2, count, 3, size, size), np.float32, memory)
    labels = np.ndarray((2, count), np.int32, memory, offset=2 * n * 4)
    status = register(images.ctypes.data, length, 0)
    if status:
        raise RuntimeError(
            f"cuMemHostRegister({length}) failed with CUDA error {status}"
        )
    try:
        yield images, labels
    finally:
        # Every bridge call drains its independent stream before returning.
        status = unregister(images.ctypes.data)
        if status:
            raise RuntimeError(f"cuMemHostUnregister failed with CUDA error {status}")


class Pipeline:
    """Alternate two captured inputs. Only one optimizer step may be in flight."""

    def __init__(self, buffers, alternate, upload):
        self.images, self.labels = buffers
        self.alternate = alternate
        self.upload = upload

    def steps(self, dataset, indices, batches, batch_size):
        def prepare(offset):
            slot = (offset // batch_size) % 2
            order = indices[offset : offset + batch_size]
            count = len(order)
            batch = self.alternate if slot and count == batch_size else batches[count]
            start = time.perf_counter()
            x = self.images[slot, :count]
            y = self.labels[slot, :count]
            # Match Dataset.batch's float32 normalization directly in pinned memory.
            np.multiply(dataset.images[order], np.float32(1 / 255), out=x)
            np.take(dataset.labels, order, out=y)
            staging = time.perf_counter() - start
            self.upload(batch.x._t, batch.y._t, x, y)
            return batch, y, staging

        current = prepare(0)
        for offset in range(0, len(indices), batch_size):
            batch, labels, staging = current
            batch.run()
            try:
                # This touches only the other graph's idle inputs or a fresh tail.
                if offset + batch_size < len(indices):
                    current = prepare(offset + batch_size)
            finally:
                # Drain the graph even if staging failed. Read this step's metrics
                # before the next update can change the shared parameters.
                loss, predicted = batch.read()
            yield labels, loss, predicted, staging
