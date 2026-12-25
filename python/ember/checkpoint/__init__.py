"""Numeric training checkpoints for an existing Python model, optimizer and
learning-rate scheduler."""

import copy
import json
import os
import tempfile
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .._api import (
    _KIND_NAMES,
    Module,
    _Optimizer,
    _validate_rng_state,
    get_rng_state,
    set_rng_state,
)
from ..optim.lr_scheduler import SequentialLR
from ..optim.lr_scheduler.base import _Schedule

__all__ = ["save", "load"]


def _model_schema(model):
    return {
        "modules": [
            [path, type(m).__module__, type(m).__qualname__]
            for path, m in model.named_modules()
        ],
        "parameters": [name for name, _ in model.named_parameters()],
    }


def _schema(model, optimizer):
    if not isinstance(model, Module) or not isinstance(optimizer, _Optimizer):
        raise TypeError("expected an Ember Module and an Ember optimizer")
    names = {id(p): name for name, p in model.named_parameters()}
    try:
        order = [names[id(p)] for p in optimizer._params]
    except KeyError:
        raise ValueError("optimizer contains a parameter outside this model") from None
    description = {
        "format": "ember.training.v1",
        "rng": "mojo-1.2.0-philox4x32-10-v1",
        # The name of the kind, so that Adam with decoupled weight decay
        # and AdamW read each other's files. 0.5.2 wrote the class name,
        # which is the same for SGD and Adam.
        "optimizer": _KIND_NAMES[optimizer._kind],
        "slots": order,
        **_model_schema(model),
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


def _check_scheduler(scheduler, optimizer):
    if not isinstance(scheduler, _Schedule):
        raise TypeError("expected an Ember learning-rate scheduler")
    if scheduler.optimizer is not optimizer:
        raise ValueError("scheduler belongs to another optimizer")
    if scheduler._in_sequence:
        raise ValueError("scheduler is a child of a SequentialLR: pass the sequence")


def _detached(scheduler, optimizer, settings):
    """A copy of the scheduler that sees `settings` as its optimizer's group
    settings. It loads a state without changing either live object."""
    rates = [group["lr"] for group in settings]
    optimizer = copy.copy(optimizer)
    optimizer._settings = settings
    optimizer._bases = tuple(rates)
    optimizer._opt = SimpleNamespace(rates=lambda: list(rates))

    def attach(schedule):
        schedule = copy.copy(schedule)
        schedule.optimizer = optimizer
        return schedule

    result = attach(scheduler)
    if isinstance(result, SequentialLR):
        result._schedulers = tuple(map(attach, result._schedulers))
    return result


def _validate(state, model, optimizer, scheduler):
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
    settings, *_ = optimizer._validate_state_dict(_part(state, "optimizer."))
    if scheduler is not None:
        # Against the saved group settings, which the optimizer has not
        # loaded yet.
        _detached(scheduler, optimizer, settings).load_state_dict(
            _part(state, "scheduler."), step=int(state["step"])
        )


def save(path, model, optimizer, *, step: int, scheduler=None) -> None:
    """Atomically save a completed training step in a pickle-free NPZ file.

    Finish outstanding device work and save between steps. Gradients, tapes,
    captured graphs and random generators outside Ember are excluded.

    With a scheduler, save after any scheduler call due at this step. Ember
    0.5.7 and earlier cannot read a file that contains a scheduler. Without
    one the file has the same layout as before. ``LambdaLR`` functions are
    not saved.

    :param path: Destination file. A successful save replaces it atomically.
    :param model: Model whose weights and training flags to save.
    :param optimizer: Optimizer for this model's parameters.
    :param step: Number of completed steps.
    :param scheduler: Learning-rate scheduler of this optimizer to save in the
        same file. For ``SequentialLR`` pass the sequence, not a child.
    :raises ValueError: If the step does not fit a nonnegative signed 64-bit
        integer, or the scheduler belongs to another optimizer or is a child
        of a ``SequentialLR``.
    """
    if type(step) is not int or not 0 <= step < 2**63:
        raise ValueError("step must be a nonnegative signed 64-bit integer")
    state = _snapshot(model, optimizer, step)
    if scheduler is not None:
        _check_scheduler(scheduler, optimizer)
        schedule = scheduler.state_dict(step=step)
        state.update(("scheduler." + k, x) for k, x in schedule.items())
    _validate(state, model, optimizer, scheduler)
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
        names = archive.namelist()
        saved, wanted = (
            any(k.startswith("scheduler.") for k in keys) for keys in (names, expected)
        )
        if saved and not wanted:
            raise ValueError(
                "checkpoint contains a scheduler: pass scheduler= to continue "
                "training, or omit the optimizer to load only the weights"
            )
        if wanted and not saved:
            raise ValueError(
                "checkpoint contains no scheduler: load without scheduler=, then "
                "load the separate scheduler state if there is one"
            )
        if sorted(names) != sorted(k + ".npy" for k in expected):
            raise ValueError("checkpoint has missing, duplicate or unexpected entries")
        return {k: _array(archive, k, target) for k, target in expected.items()}


def _array(archive, key, target):
    """The array of an entry, which must have the layout of `target`."""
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
        return np.load(stream, allow_pickle=False)


def _small(archive, key, nbytes):
    """The array of an uncompressed entry of about `nbytes`, or None."""
    try:
        entry = archive.getinfo(key + ".npy")
    except KeyError:
        return None
    if entry.file_size > nbytes + 1024 or entry.compress_type != zipfile.ZIP_STORED:
        return None
    with archive.open(entry) as stream:
        try:
            return np.load(stream, allow_pickle=False)
        except Exception:
            return None


def _expected(path, model, optimizer):
    # The optimizer entries depend on the format version: a 0.5.2
    # checkpoint has the version 1 or 2 layout. In version 3 the group
    # settings decide which buffers each parameter has. Read only these
    # small entries; _read checks everything else.
    expected = _snapshot(model, optimizer, 0)
    with zipfile.ZipFile(path) as archive:
        version = _small(archive, "optimizer.version", 0)
        if not (
            isinstance(version, np.ndarray)
            and version.dtype == np.int64
            and version.shape == ()
            and int(version) in (1, 2, 3)
        ):
            return expected
        settings = None
        if int(version) == 3:
            groups = {}
            for key, x in optimizer._group_template().items():
                groups[key] = _small(archive, "optimizer." + key, x.nbytes)
                if groups[key] is None:
                    return expected
            try:
                settings = optimizer._group_settings(groups)
            except ValueError:
                return expected
    expected = {k: v for k, v in expected.items() if not k.startswith("optimizer.")}
    template = optimizer._state_template(int(version), settings)
    expected.update(("optimizer." + k, x) for k, x in template.items())
    return expected


def _load_model(path, model):
    """Restore only the weights and buffers, whatever else the file holds."""
    if not isinstance(model, Module):
        raise TypeError("expected an Ember Module")
    ours = _model_schema(model)
    # The saved schema also lists the optimizer's parameters, which are some
    # of the model's, and a few short fields that fit in the slack of _small.
    bound = 2 * len(json.dumps(ours))
    expected = {"step": np.array(0, dtype=np.int64)}
    expected.update(("model." + k, x) for k, x in model.state_dict(named=True).items())
    with zipfile.ZipFile(path) as archive:
        schema = _small(archive, "schema", bound)
        try:
            saved = json.loads(schema.tobytes())
            matches = saved["format"] == "ember.training.v1" and all(
                saved[k] == ours[k] for k in ours
            )
        except (AttributeError, KeyError, RecursionError, TypeError, ValueError):
            matches = False
        if not matches:
            raise ValueError("checkpoint schema or model mismatch")
        names = [
            n for n in archive.namelist() if n == "step.npy" or n.startswith("model.")
        ]
        if sorted(names) != sorted(k + ".npy" for k in expected):
            raise ValueError("checkpoint has missing, duplicate or unexpected entries")
        state = {k: _array(archive, k, target) for k, target in expected.items()}
    step = int(state.pop("step"))
    if step < 0:
        raise ValueError("invalid step")
    if any(not np.isfinite(x).all() for x in state.values()):
        raise ValueError("nonfinite model state")
    model.load_state_dict(_part(state, "model."), named=True)
    return step


def load(path, model, optimizer=None, *, scheduler=None) -> int:
    """Restore a checkpoint into matching objects and return the completed step.

    To evaluate, pass only the model. This restores its weights and persistent
    buffers from any checkpoint of that model, with or without a scheduler,
    and leaves training modes, frozen parameters and the random state alone.

    To continue training, pass the optimizer too. Create it after moving the
    model to its target device. It must reference the same named parameters
    in the original order. Checkpoints from Ember 0.5.2 load too. Recreate
    tapes and recapture graphs before continuing.

    If the file also contains a scheduler, build one with the same
    configuration on this optimizer and pass it. Continue without an extra
    scheduler call. Ember cannot detect a changed ``LambdaLR`` function.

    An invalid file changes none of the objects or the random state.

    :param path: NPZ file written by ``save``.
    :param model: Model to receive the weights, and with an optimizer also the
        training flags.
    :param optimizer: Optimizer to receive the saved settings and buffers, or
        ``None`` to restore only the weights.
    :param scheduler: Scheduler of this optimizer to receive the saved
        progress. Omit it for a file without one. Load a separately saved
        state afterwards with the scheduler's ``load_state_dict``.
    :return: Number of completed steps.
    :raises ValueError: If the checkpoint is invalid or incompatible, only one
        of the file and the call with an optimizer has a scheduler, a
        scheduler is passed without an optimizer, or the scheduler is a child
        of a ``SequentialLR``.
    """
    if optimizer is None and scheduler is not None:
        raise ValueError("scheduler= needs the optimizer")
    try:
        if optimizer is None:
            return _load_model(path, model)
        expected = _expected(path, model, optimizer)
        if scheduler is not None:
            _check_scheduler(scheduler, optimizer)
            # The live scheduler may be unusable, waiting for its state.
            schedule = _detached(scheduler, optimizer, optimizer._settings)
            template = schedule.state_dict(step=0)
            expected.update(("scheduler." + k, x) for k, x in template.items())
        state = _read(path, expected)
    except (zipfile.BadZipFile, EOFError) as e:
        raise ValueError("invalid checkpoint archive") from e
    _validate(state, model, optimizer, scheduler)
    step = int(state["step"])
    model.load_state_dict(_part(state, "model."), named=True)
    optimizer.load_state_dict(_part(state, "optimizer."))
    if scheduler is not None:
        scheduler.load_state_dict(_part(state, "scheduler."), step=step)
    for (_, m), flag in zip(model.named_modules(), state["training"]):
        m.training = bool(flag)
    for p, flag in zip(model.parameters(), state["trainable"]):
        p.requires_grad_(bool(flag))
    optimizer.zero_grad()
    set_rng_state(state["rng"])
    return step
