"""Numeric training checkpoints for an existing Python model and optimizer."""

import json
import os
import tempfile
import zipfile
from pathlib import Path

import numpy as np

from .._api import Adam, Module, SGD, _validate_rng_state, get_rng_state, set_rng_state

__all__ = ["save", "load"]


def _schema(model, optimizer):
    if not isinstance(model, Module) or type(optimizer) not in (Adam, SGD):
        raise TypeError("expected an Ember Module and an Adam or SGD optimizer")
    names = {id(p): name for name, p in model.named_parameters()}
    try:
        order = [names[id(p)] for p in optimizer._params]
    except KeyError:
        raise ValueError("optimizer contains a parameter outside this model") from None
    description = {
        "format": "ember.training.v1",
        "rng": "mojo-1.2.0-philox4x32-10-v1",
        "optimizer": type(optimizer).__name__,
        "slots": order,
        "modules": [
            (path, type(m).__module__, type(m).__qualname__)
            for path, m in model.named_modules()
        ],
        "parameters": list(names.values()),
    }
    return np.frombuffer(json.dumps(description).encode("utf-8"), dtype=np.uint8)


def _snapshot(model, optimizer, step):
    result = {
        "schema": _schema(model, optimizer),
        "step": np.array(step, dtype=np.int64),
        "rng": get_rng_state(),
        "training": np.array(
            [m.training for _, m in model.named_modules()], dtype=np.uint8
        ),
        "trainable": np.array(
            [p.requires_grad for p in model.parameters()], dtype=np.uint8
        ),
    }
    result.update(("model." + k, x) for k, x in model.state_dict(named=True).items())
    result.update(("optimizer." + k, x) for k, x in optimizer.state_dict().items())
    return result


def _part(state, prefix):
    return {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}


def _validate(state, model, optimizer):
    if not np.array_equal(state["schema"], _schema(model, optimizer)):
        raise ValueError("checkpoint schema, RNG, model or optimizer order mismatch")
    if state["step"] < 0 or any(
        (state[k] > 1).any() for k in ("training", "trainable")
    ):
        raise ValueError("invalid step or training flags")
    _validate_rng_state(state["rng"])
    weights = _part(state, "model.")
    if any(not np.isfinite(x).all() for x in weights.values()):
        raise ValueError("nonfinite model state")
    model._validate_state_dict(weights, named=True)
    optimizer._validate_state_dict(_part(state, "optimizer."))


def save(path, model, optimizer, *, step: int) -> None:
    """Atomically save a completed training step in a pickle-free NPZ file.

    Finish outstanding device work and save between steps. Gradients, tapes,
    captured graphs and random generators outside Ember are excluded.
    """
    if type(step) is not int or not 0 <= step < 2**63:
        raise ValueError("step must be a nonnegative signed 64-bit integer")
    state = _snapshot(model, optimizer, step)
    _validate(state, model, optimizer)
    with tempfile.NamedTemporaryFile(dir=Path(path).parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        with tmp.open("wb") as stream:
            np.savez(stream, **state)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _read(path, expected):
    # Check sizes and array headers against the receiving objects before
    # allocating. Only the numeric, uncompressed NPY v1 members we write.
    with zipfile.ZipFile(path) as archive:
        if sorted(archive.namelist()) != sorted(k + ".npy" for k in expected):
            raise ValueError("checkpoint has missing, duplicate or unexpected entries")
        for key, target in expected.items():
            entry = archive.getinfo(key + ".npy")
            if (
                entry.compress_type != zipfile.ZIP_STORED
                or entry.file_size > target.nbytes + 1024
            ):
                raise ValueError(f"invalid checkpoint size or compression for {key}")
            with archive.open(entry) as stream:
                if np.lib.format.read_magic(stream) != (1, 0):
                    raise ValueError(f"unsupported array format for {key}")
                shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
                if (
                    shape != target.shape
                    or dtype != target.dtype
                    or dtype.hasobject
                    or stream.tell() + target.nbytes != entry.file_size
                ):
                    raise ValueError(f"invalid checkpoint array for {key}")
            with archive.open(entry) as stream:
                expected[key] = np.load(stream, allow_pickle=False)
    return expected


def _expected(path, model, optimizer):
    # A 0.5.2 checkpoint has the version 1 or 2 optimizer layout. Read only
    # the small version entry; _read checks everything else.
    expected = _snapshot(model, optimizer, 0)
    with zipfile.ZipFile(path) as archive:
        try:
            entry = archive.getinfo("optimizer.version.npy")
        except KeyError:
            return expected
        if entry.file_size > 1024 or entry.compress_type != zipfile.ZIP_STORED:
            return expected
        with archive.open(entry) as stream:
            try:
                version = np.load(stream, allow_pickle=False)
            except Exception:
                return expected
    if (
        isinstance(version, np.ndarray)
        and version.dtype == np.int64
        and version.shape == ()
        and int(version) in (1, 2)
    ):
        expected = {k: v for k, v in expected.items() if not k.startswith("optimizer.")}
        template = optimizer._state_template(int(version))
        expected.update(("optimizer." + k, x) for k, x in template.items())
    return expected


def load(path, model, optimizer) -> int:
    """Restore a checkpoint into matching objects and return the completed step.

    Create the optimizer after moving the model to its target device. The
    optimizer must reference the same named parameters in the original order.
    Checkpoints from Ember 0.5.2 load too.
    Recreate tapes and recapture graphs before continuing.
    """
    try:
        state = _read(path, _expected(path, model, optimizer))
    except (zipfile.BadZipFile, EOFError) as e:
        raise ValueError("invalid checkpoint archive") from e
    _validate(state, model, optimizer)
    model.load_state_dict(_part(state, "model."), named=True)
    optimizer.load_state_dict(_part(state, "optimizer."))
    for (_, m), flag in zip(model.named_modules(), state["training"]):
        m.training = bool(flag)
    for p, flag in zip(model.parameters(), state["trainable"]):
        p.requires_grad_(bool(flag))
    optimizer.zero_grad()
    set_rng_state(state["rng"])
    return int(state["step"])
