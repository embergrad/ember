"""Common host transitions. A failed enqueue retains the actual proposal."""

from dataclasses import dataclass

import numpy as np

from ..._api import _Optimizer, _rate
from .state import _checked, _snapshot


@dataclass(frozen=True)
class _Progress:
    epoch: int
    calls: int
    rates: tuple[float, ...]
    integers: tuple[int, ...] = ()
    floats: tuple[float, ...] = ()


class _Schedule:
    _history_keys = ()
    _in_sequence = False
    """Whether a SequentialLR advances this schedule. Its own state is then
    only part of the schedule."""

    def __init__(
        self, optimizer, rates=None, momentum=(), bases=None, *, integers=(), floats=()
    ):
        """Pass the evaluated tick-zero proposal for schedules that change rows.
        Only OneCycle replaces existing bases. An interrupted constructor has
        no surviving scheduler, so the optimizer owns the proposed rows.
        Pack history into named arrays in `_configuration`, list their keys in
        `_history_keys` and validate their values in `_unpack` before restoring.
        """
        if not isinstance(optimizer, _Optimizer):
            raise TypeError("expected an Ember optimizer")
        self.optimizer = optimizer
        current = tuple(optimizer._opt.rates())
        if bases is None:
            bases = optimizer._bases if optimizer._bases is not None else current
        else:
            bases = tuple(map(_rate, bases))
            if len(bases) != len(current):
                raise ValueError("expected one scheduler base per group")
        initial = current if rates is None else tuple(rates)
        progress = _Progress(0, 1, initial, tuple(integers), tuple(floats))
        if rates is None and not len(momentum):
            self._progress = progress
        else:
            self._apply(progress, momentum, initializing=True)
        optimizer._bases = bases

    @property
    def last_epoch(self) -> int:
        """Most recent completed tick, starting at zero."""
        return self._progress.epoch

    def get_last_lr(self) -> list[float]:
        """Read the most recently emitted rates without advancing.

        :return: A fresh list in optimizer group order.
        """
        return list(self._progress.rates)

    def _current(self):
        if self.optimizer._bases is None:
            raise RuntimeError("restore the paired scheduler state before stepping")
        return self.optimizer._opt.rates()

    def _apply(self, progress, momentum=(), *, initializing=False):
        opt = self.optimizer
        n = len(opt._settings)
        if len(progress.rates) != n or len(momentum) not in (0, n):
            raise ValueError("expected one setting per optimizer group")
        settings = []
        for i, group in enumerate(opt._settings):
            row = {**group, "lr": progress.rates[i]}
            if len(momentum):
                if "betas" in row:
                    row["betas"] = (momentum[i], row["betas"][1])
                elif "momentum" in row:
                    row["momentum"] = momentum[i]
                else:
                    raise ValueError("optimizer does not support momentum")
            settings.append(opt._check(row))
        opt._transition(
            settings,
            opt._opt.schedule,
            progress.rates,
            momentum,
            scheduler=self,
            progress=progress,
            initializing=initializing,
        )

    def recover(self) -> None:
        """Finish a failed enqueue without computing another tick.
        If construction failed, ``optimizer.recover()`` applies tick zero
        without creating a scheduler. Reset the original rates or restore
        the optimizer before constructing again. If a later wait or readback
        reports a device error, restore all optimizers on that GPU and recapture.

        :raises RuntimeError: If no tick is pending, during capture or on failure.
        """
        self.optimizer._recover(self)

    def state_dict(self, *, step: int) -> dict[str, np.ndarray]:
        """Snapshot after scheduling, alongside the optimizer checkpoint.
        ``checkpoint.save(..., scheduler=)`` stores it in the same file. To save
        separately, use ``np.savez`` and read with ``allow_pickle=False``.

        :param step: Completed training step, independent of the scheduler tick.
        :return: Independent numeric arrays in scheduler format v1.
        """
        return _snapshot(self, step, self._current())

    def load_state_dict(self, state, *, step: int) -> None:
        """Restore after loading the paired optimizer without taking a step.
        Recapture training graphs after restoring the optimizer.

        :param state: Numeric arrays returned by ``state_dict``.
        :param step: Completed training step returned by ``checkpoint.load``.
        :raises ValueError: For an invalid or mismatched snapshot.
        """
        expected = _snapshot(self, step, self.optimizer._opt.rates())
        data = _checked(state, expected, history_keys=self._history_keys)
        progress = self._unpack(data)
        self.optimizer._bases = tuple(data["bases"].tolist())
        self._progress = progress
