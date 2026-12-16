"""Optional synchronous native OI-20 batch writer for caller-owned buffers."""

import ctypes
from concurrent.futures import ThreadPoolExecutor, wait
import os
from pathlib import Path

import numpy as np

from data import checksum
from quality_data import layout


def _check(array, shape, dtype):
    if not (
        isinstance(array, np.ndarray)
        and array.shape == shape
        and array.dtype == dtype
        and array.flags.c_contiguous
        and array.flags.aligned
    ):
        raise ValueError(f"Expected contiguous aligned {dtype} array of shape {shape}")


class Loader:
    def __init__(self, path, boxes):
        source = Path(__file__).with_name("loader.cpp")
        binary = Path(path).expanduser().resolve(strict=True)
        self.workers = int(os.environ.get("OI_LOADER_WORKERS", "4"))
        if not 1 <= self.workers <= 16:
            raise ValueError("Expected 1 to 16 OI_LOADER_WORKERS")
        lib = ctypes.CDLL(str(binary))
        if lib.oi20_loader_abi() != 1:
            raise ValueError("Unsupported OI-20 loader ABI")
        self._fill = lib.oi20_fill
        self._fill.argtypes = (
            [ctypes.c_int] * 8 + [ctypes.c_int64] + [ctypes.c_void_p] * 10
        )
        self._fill.restype = ctypes.c_int
        self.offsets = np.cumsum([0, *map(len, boxes)], dtype=np.int64)
        self.labels = np.array([b for image in boxes for b in image], dtype=np.float64)
        if self.labels.shape != (self.offsets[-1], 5):
            raise ValueError("Malformed native annotations")
        self._count = len(self.labels)
        self.labels.flags.writeable = self.offsets.flags.writeable = False
        self.info = dict(
            backend="native",
            workers=self.workers,
            source_sha256=checksum(source),
            binary_sha256=checksum(binary),
        )
        self._pool = None

    def close(self):
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None

    def fill(self, ds, indices, x, y, weights, flip, scales, windows=None):
        if (
            not isinstance(indices, np.ndarray)
            or indices.ndim != 1
            or not 1 <= len(indices) <= 50000
        ):
            raise ValueError("Expected a nonempty index vector")
        n = len(indices)
        _check(indices, (n,), np.int64)
        size = ds.size
        shape = layout(size, ds.multiscale)
        cells = (5 if ds.multiscale else 1) * (size // 16) ** 2
        images, labels, offsets = ds.images, self.labels, self.offsets
        _check(images, (len(ds), 3, size, size), np.uint8)
        _check(labels, (self._count, 5), np.float64)
        _check(offsets, (len(ds) + 1,), np.int64)
        _check(flip, (n,), np.bool_)
        _check(scales, (n,), np.float32)
        if windows is not None:
            _check(windows, (n, 3), np.int64)
        _check(x, (n, 3, size, size), np.float32)
        _check(y, (n, *shape), np.float32)
        _check(weights, (n, *shape), np.float32)
        buffers = (x, y, weights)
        inputs = (images, labels, offsets, indices, flip, scales, windows)
        for i, out in enumerate(buffers):
            if not out.flags.writeable or any(
                a is not None and np.shares_memory(out, a) for a in inputs + buffers[:i]
            ):
                raise ValueError("Native outputs must be writable and disjoint")
        args = (
            len(ds),
            n,
            size,
            cells,
            int(ds.multiscale),
            int(ds.assignment),
            self._count,
            images.ctypes.data,
            labels.ctypes.data,
            offsets.ctypes.data,
            indices.ctypes.data,
            windows.ctypes.data if windows is not None else None,
            flip.ctypes.data,
            scales.ctypes.data,
            x.ctypes.data,
            y.ctypes.data,
            weights.ctypes.data,
        )
        parts = min(n, self.workers)
        if parts == 1:
            status = self._fill(0, n, *args)
        else:
            if self._pool is None:
                self._pool = ThreadPoolExecutor(
                    max_workers=self.workers - 1, thread_name_prefix="oi20"
                )
            jobs = []
            try:
                for j in range(1, parts):
                    jobs.append(
                        self._pool.submit(
                            self._fill, j * n // parts, (j + 1) * n // parts, *args
                        )
                    )
                status = self._fill(0, n // parts, *args)
            finally:
                # Never let a worker retain a pointer after this call returns,
                # including on a failed submission or a main-thread exception.
                wait(jobs)
            status = max(status, *(job.result() for job in jobs))
        if status:
            raise RuntimeError(f"Native batch preparation failed ({status})")
