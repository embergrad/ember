"""Numeric scheduler state v1. Optimizer and training formats stay unchanged."""

from enum import IntEnum

import numpy as np

from ..._api import _F32_MAX


class _Kind(IntEnum):
    STEP = 1
    MULTI_STEP = 2
    EXPONENTIAL = 3
    LINEAR = 4
    COSINE = 5
    LAMBDA = 6
    PLATEAU = 7
    SEQUENTIAL = 8
    WARM_RESTARTS = 9
    ONE_CYCLE = 10


_SEQUENTIAL_KINDS = frozenset(
    (
        _Kind.STEP,
        _Kind.MULTI_STEP,
        _Kind.EXPONENTIAL,
        _Kind.LINEAR,
        _Kind.COSINE,
        _Kind.LAMBDA,
        _Kind.WARM_RESTARTS,
    )
)


def _snapshot(scheduler, step, current):
    if type(step) is not int or not 0 <= step < 2**63:
        raise ValueError("step must be a nonnegative signed 64-bit integer")
    opt = scheduler.optimizer
    progress = scheduler._progress
    state = {
        "version": np.array(1, np.int64),
        "kind": np.array(scheduler._kind, np.int64),
        "step": np.array(step, np.int64),
        "optimizer_kind": np.array(opt._kind, np.int64),
        "group_sizes": np.array(opt._sizes, np.int64),
        "bases": np.array(
            opt._bases if opt._bases is not None else current, np.float64
        ),
        "current": np.array(current, np.float64),
        "last": np.array(progress.rates, np.float64),
        "last_epoch": np.array(progress.epoch, np.int64),
        "calls": np.array(progress.calls, np.int64),
        "initialized": np.array(1, np.uint8),
    }
    state.update(scheduler._configuration())
    return state


def _checked(state, expected, *, history_keys=()):
    """Families validate history values after the common schema check."""
    if set(state.keys()) != expected.keys():
        raise ValueError("unexpected scheduler state members")
    # Materialize NPZ entries once, before touching either live object.
    data = {key: state[key] for key in expected}
    for key, template in expected.items():
        value = data[key]
        if (
            not isinstance(value, np.ndarray)
            or value.shape != template.shape
            or value.dtype != template.dtype
        ):
            raise ValueError(f"invalid scheduler array: {key}")
        if key in ("bases", "last"):
            if not ((value >= 0) & (value <= _F32_MAX)).all():
                raise ValueError(f"invalid scheduler rates: {key}")
        elif (
            key not in ("last_epoch", "calls")
            and key not in history_keys
            and value.tobytes() != template.tobytes()
        ):
            raise ValueError(f"scheduler snapshot mismatch: {key}")
    return data
