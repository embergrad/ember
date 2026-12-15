"""One explicitly requested Spark window in a single training epoch."""

import ctypes
import os
from contextlib import contextmanager


class TraceWindow:
    def __init__(self, library, destination, first, count):
        import ember

        self.first = first
        self.last = first + count - 1
        self.destination = destination
        self.lib = ctypes.CDLL(str(library.resolve(strict=True)))
        extension = ctypes.CDLL(ember._ext.__file__)
        push = getattr(extension, "spark_push", None)
        if (
            ctypes.cast(push, ctypes.c_void_p).value
            != ctypes.cast(self.lib.spark_push, ctypes.c_void_p).value
        ):
            raise RuntimeError(
                "Use the Spark-enabled Ember extension linked to --spark-lib"
            )
        for name in ("spark_start", "spark_stop", "spark_step_push", "spark_step_pop"):
            func = getattr(self.lib, name)
            func.argtypes = [ctypes.c_uint64] if name == "spark_step_push" else []
            func.restype = ctypes.c_int32
        self.active = False

    def call(self, name, *args):
        if getattr(self.lib, name)(*args) != 0:
            raise RuntimeError(f"{name} failed")

    @contextmanager
    def step(self, step):
        if not self.first <= step <= self.last:
            yield
            return
        if step == self.first:
            if self.destination.exists():
                raise FileExistsError(self.destination)
            # Spark reads these at start. Use its built-in Ember operation map.
            previous = {
                k: os.environ.pop(k, None) for k in ("SPARK_NAMES", "SPARK_TRACE")
            }
            try:
                os.environ["SPARK_TRACE"] = str(self.destination)
                self.call("spark_start")
            finally:
                os.environ.pop("SPARK_TRACE", None)
                os.environ.update({k: v for k, v in previous.items() if v is not None})
            self.active = True
        self.call("spark_step_push", step)
        try:
            yield
        finally:
            self.call("spark_step_pop")
        if step == self.last:
            self.close()

    def close(self):
        if self.active:
            self.active = False
            self.call("spark_stop")
