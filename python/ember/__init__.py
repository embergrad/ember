"""Ember: matrix products, automatic differentiation and neural network
training on NumPy arrays, written in Mojo.

The first import compiles the Mojo kernel for the CPU of this machine. This
takes a few seconds. Later imports use the compiled file from a cache.

    >>> import numpy as np, ember
    >>> a = np.random.rand(512, 256).astype(np.float32)
    >>> b = np.random.rand(256, 128).astype(np.float32)
    >>> c = ember.matmul(a, b)        # same as a @ b
    >>> w = np.random.rand(10, 256).astype(np.float32)
    >>> y = ember.matmul_nt(a, w)     # same as a @ w.T, w is not copied

Training runs on a tape (see `ember.autograd.Tape`):

    >>> model = ember.nn.Sequential(ember.nn.Linear(256, 64), ember.nn.ReLU(), ember.nn.Linear(64, 10))
    >>> opt = ember.optim.Adam(model.parameters(), lr=1e-3)
    >>> tape = ember.autograd.Tape()
    >>> loss = ember.nn.functional.cross_entropy(model(tape.input(a)), labels)
    >>> tape.backward(loss)
    >>> opt.step(); opt.zero_grad(); tape.reset()

With a GPU, layers take `device="gpu"`, `ember.Tensor` keeps batches there,
and `ember.capture` records a training step to replay (see `ember.capture`).
"""

from __future__ import annotations

import os as _os
import warnings
from importlib.machinery import PathFinder as _PathFinder
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path as _Path

import mojo.importer  # noqa: F401  (registers the import hook for .mojo files)
import numpy as np
import ember_backend as _backend

with warnings.catch_warnings():
    _selection = _backend.select()
    _library = _backend.instrumented_extension(_selection)
    if _selection.driver and _library is None:
        _library = _backend.extension(_selection)
    if _library is not None:
        # The Mojo importer scans sys.path independently of the Python package.
        # Put the selected native library first for CPython's normal PathFinder.
        if str(_library.parent) not in __path__:
            __path__.insert(0, str(_library.parent))
        _spec = _PathFinder.find_spec(__name__ + "._ext", __path__)
        if not _spec or not _spec.origin or _Path(_spec.origin) != _library:
            raise ImportError("Cannot resolve the selected Ember extension")
    # Python 3.12+ warns that the Mojo types (Tape, Parameter, ...) have no
    # __module__; the bindings cannot set one.
    warnings.filterwarnings("ignore", "builtin type", DeprecationWarning)
    # Loading a Mojo extension changes these variables unseen by os.environ, for
    # the first python3 on PATH, and child processes would then miss this
    # environment's packages. It also aborts if it finds no Python. An empty
    # library name skips that search, since this process already has CPython.
    _names = ("MOJO_PYTHON_LIBRARY", "PYTHONEXECUTABLE", "PYTHONPATH")
    try:
        if "MOJO_PYTHON_LIBRARY" not in _os.environ:
            _os.putenv("MOJO_PYTHON_LIBRARY", "")
        if _library is None:
            _failure = _backend.repair_cpu_build()
        from . import _ext  # compiled from _ext.mojo on the first import
    finally:
        for _name in _names:
            if _name in _os.environ:
                _os.putenv(_name, _os.environ[_name])
            else:
                _os.unsetenv(_name)

    if _library is not None and _Path(_ext.__file__) != _library:
        raise ImportError("Ember loaded an extension built for another SDK")
if _library is None and not _ext._gpu_build():
    _backend.check_cpu_build(_Path(_ext.__file__), _failure)
from . import autograd, checkpoint, data, gpu, nn, onnx, optim
from ._api import (
    zeros,
    ones,
    full,
    zeros_like,
    arange,
    rand,
    randn,
    where,
    cat,
    stack,
    exp,
    log,
    sqrt,
    abs,
    tril,
    triu,
    gather,
    index_select,
    clamp,
    split,
    topk,
    sort,
    masked_fill,
    StepGraph,
    Tensor,
    capture,
    get_float32_matmul_precision,
    gpu_count,
    no_grad,
    relu,
    relu_,
    run,
    seed,
    get_rng_state,
    set_rng_state,
    set_float32_matmul_precision,
    sigmoid,
    tanh,
)
from ._compile import compile

try:
    __version__ = version("ember-mojo")
except PackageNotFoundError:  # running from a source tree
    __version__ = "0.0.0"

__all__ = [
    "zeros",
    "ones",
    "full",
    "zeros_like",
    "arange",
    "rand",
    "randn",
    "where",
    "cat",
    "stack",
    "exp",
    "log",
    "sqrt",
    "abs",
    "tril",
    "triu",
    "gather",
    "index_select",
    "clamp",
    "split",
    "topk",
    "sort",
    "masked_fill",
    "StepGraph",
    "Tensor",
    "__version__",
    "autograd",
    "capture",
    "compile",
    "data",
    "get_float32_matmul_precision",
    "gpu",
    "gpu_count",
    "no_grad",
    "matmul",
    "matmul_nt",
    "matmul_tn",
    "nn",
    "onnx",
    "optim",
    "relu",
    "relu_",
    "run",
    "seed",
    "get_rng_state",
    "set_rng_state",
    "checkpoint",
    "set_float32_matmul_precision",
    "sigmoid",
    "tanh",
]

_FLOAT_TYPES = (np.dtype(np.float32), np.dtype(np.float64))


def _result_dtype(a: np.ndarray, b: np.ndarray) -> np.dtype:
    dtype = np.result_type(a, b)
    if dtype not in _FLOAT_TYPES:
        raise TypeError(
            f"ember supports float32 and float64 arrays, not {a.dtype} and {b.dtype}"
        )
    return dtype


def _check_out(name: str, out, shape: tuple, dtype: np.dtype, a, b) -> None:
    """Raise unless the kernel can write a result of `shape` and `dtype` into
    `out` while it reads `a` and `b`."""
    if not isinstance(out, np.ndarray):
        raise TypeError(f"{name}: out= must be a NumPy array, not {type(out).__name__}")
    if out.dtype != dtype:
        raise TypeError(f"{name}: out= has dtype {out.dtype}, the result has {dtype}")
    if out.shape != shape:
        raise ValueError(f"{name}: out= has shape {out.shape}, the result has {shape}")
    if not out.flags.c_contiguous or not out.flags.writeable:
        raise ValueError(f"{name}: out= must be a writeable C-contiguous array")
    if np.may_share_memory(out, a) or np.may_share_memory(out, b):
        raise ValueError(f"{name}: out= overlaps an operand")


def _gemm(
    a: np.ndarray, b: np.ndarray, transpose_b: bool, out: np.ndarray | None = None,
    *, transpose_a: bool = False,
) -> np.ndarray:
    """One 2D product, into `out` if given. `a`, `b` and `out` must be
    C-contiguous and of one float dtype."""
    m, k = a.shape[::-1] if transpose_a else a.shape
    n = b.shape[0] if transpose_b else b.shape[1]
    if out is None:
        out = np.empty((m, n), dtype=a.dtype)
    if k == 0:
        out[...] = 0
    elif out.size:
        _ext.gemm(out, a, b, 2 if transpose_a else int(transpose_b))
    return out


def _gemm_into(out: np.ndarray, a: np.ndarray, b: np.ndarray) -> None:
    """One 2D product into a C-contiguous slice of an output array."""
    if a.shape[1] == 0:
        out[...] = 0
    elif out.size:
        _ext.gemm(out, np.ascontiguousarray(a), np.ascontiguousarray(b), 0)


def matmul(a, b, out: np.ndarray | None = None) -> np.ndarray:
    """Matrix product with the semantics of `numpy.matmul` and `torch.matmul`.

    - 1D @ 1D: dot product, returns a 0-dimensional array.
    - 2D @ 2D: matrix product.
    - 1D @ 2D and 2D @ 1D: the 1D operand becomes a row or a column, and the
      result loses that dimension.
    - N-D: a batch of matrix products. The batch dimensions broadcast.

    :param a: Left operand with at least one dimension.
    :param b: Right operand with at least one dimension.
    :param out: Optional writable, C-contiguous NumPy array of the result
        shape and dtype. It must not overlap either input. Reuse avoids
        page faults on the first write to a large result.
    :return: For arrays, ``out`` or a new array. The result is float64 if
        either operand is float64, otherwise float32. For a Tensor or Value
        on the left, the result of ``a @ b``.
    :raises TypeError: If an array dtype is unsupported or ``out`` has the wrong dtype.
    :raises ValueError: If the shapes do not fit, an operand is scalar,
        or ``out`` cannot be used for these operands.
    """
    if isinstance(a, (Tensor, autograd.Value)):
        if out is not None:
            raise ValueError("out is only supported for array operands")
        return a @ b
    a = np.asarray(a)
    b = np.asarray(b)
    if a.ndim == 0 or b.ndim == 0:
        raise ValueError("matmul: both arguments need at least 1 dimension")
    dtype = _result_dtype(a, b)
    a = np.ascontiguousarray(a, dtype=dtype)
    b = np.ascontiguousarray(b, dtype=dtype)

    # A 1D operand becomes a matrix, and the result loses that dimension.
    squeeze = []
    if a.ndim == 1:
        a = a[None, :]
        squeeze.append(-2)
    if b.ndim == 1:
        b = b[:, None]
        squeeze.append(-1)
    if a.shape[-1] != b.shape[-2]:
        raise ValueError(
            f"matmul: inner dimensions do not match: {a.shape[-1]} and {b.shape[-2]}"
        )

    # The shape that the caller sees, and the one that the kernels write.
    batch = ()
    if a.ndim > 2 or b.ndim > 2:
        try:
            batch = np.broadcast_shapes(a.shape[:-2], b.shape[:-2])
        except ValueError:
            raise ValueError(
                f"matmul: cannot broadcast batch dimensions {a.shape[:-2]} and {b.shape[:-2]}"
            ) from None
    full = batch + (a.shape[-2], b.shape[-1])
    shape = full
    if len(squeeze) == 2:  # 1D @ 1D, or batches of it
        shape = full[:-2]
    elif squeeze:
        shape = full[:-2] + (full[-1] if squeeze[0] == -2 else full[-2],)
    result = out
    if out is not None:
        _check_out("matmul", out, shape, dtype, a, b)
        out = out.reshape(full)

    if not batch:
        out = _gemm(a, b, transpose_b=False, out=out)
    else:
        a_full = np.broadcast_to(a, batch + a.shape[-2:])
        b_full = np.broadcast_to(b, batch + b.shape[-2:])
        if out is None:
            out = np.empty(full, dtype=dtype)
        for index in np.ndindex(*batch):
            _gemm_into(out[index], a_full[index], b_full[index])

    return out.reshape(shape) if result is None else result


def matmul_nt(a, b, out: np.ndarray | None = None) -> np.ndarray:
    """Calculate `a @ b.T` for 2D arrays, without a copy of `b.T`.

    Use this function when `b` is stored as [out, in], as a layer weight is.
    The kernel reads `b` in its stored order. `numpy` would need `b.T`, which
    is a strided view that a BLAS library often copies.

    :param a: Left matrix of shape (m, k).
    :param b: Right matrix of shape (n, k) before the transpose.
    :param out: Optional writable, C-contiguous array of shape (m, n) and
        the result dtype. It must not overlap either input.
    :return: ``out`` if supplied, otherwise a new array of shape (m, n).
    :raises TypeError: If the inputs are not float32 or float64, or ``out``
        is not an array of the result dtype.
    :raises ValueError: If the dimensions do not match or the output buffer
        has the wrong shape, layout or permissions, or overlaps an input.
    """
    a = np.asarray(a)
    b = np.asarray(b)
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("matmul_nt: both arguments must be 2D")
    if a.shape[1] != b.shape[1]:
        raise ValueError(f"matmul_nt: shapes {a.shape} and {b.shape}.T are not aligned")
    dtype = _result_dtype(a, b)
    a = np.ascontiguousarray(a, dtype=dtype)
    b = np.ascontiguousarray(b, dtype=dtype)
    if out is not None:
        _check_out("matmul_nt", out, (a.shape[0], b.shape[0]), dtype, a, b)
    return _gemm(a, b, transpose_b=True, out=out)


def matmul_tn(a, b, out: np.ndarray | None = None) -> np.ndarray:
    """Calculate `a.T @ b` for two matrices without materializing the transpose.

    :param a: Left matrix of shape (k, m) before the transpose.
    :param b: Right matrix of shape (k, n).
    :param out: Optional writable, C-contiguous array of shape (m, n) and
        the result dtype. It must not overlap either input.
    :return: ``out`` if supplied, otherwise a new array of shape (m, n).
    :raises TypeError: If the inputs are not float32 or float64, or ``out``
        is not an array of the result dtype.
    :raises ValueError: If the dimensions do not match or the output buffer
        has the wrong shape, layout or permissions, or overlaps an input.
    """
    a = np.asarray(a)
    b = np.asarray(b)
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("matmul_tn: both arguments must be 2D")
    if a.shape[0] != b.shape[0]:
        raise ValueError(f"matmul_tn: shapes {a.shape}.T and {b.shape} are not aligned")
    dtype = _result_dtype(a, b)
    if out is not None:
        _check_out("matmul_tn", out, (a.shape[1], b.shape[1]), dtype, a, b)
    a = np.ascontiguousarray(a, dtype=dtype)
    b = np.ascontiguousarray(b, dtype=dtype)
    return _gemm(a, b, transpose_b=False, out=out, transpose_a=True)
