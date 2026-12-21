"""Host functions of the scheduler epoch, applied to initial rates."""

from numbers import Real

import numpy as np

from ..._api import _Optimizer
from .base import _Progress, _Schedule
from .state import _Kind


class LambdaLR(_Schedule):
    """Multiply each base rate by a host function of the epoch.

    Construction evaluates epoch zero. Recreate callbacks and their external
    state when resuming. Snapshots contain no code, and neither inspecting nor
    restoring rates calls the functions. Callbacks must not edit the optimizer.

    :param optimizer: Ember optimizer with fixed parameter groups.
    :param lr_lambda: A callable shared across groups or one per group, each
        taking an integer epoch and returning a host multiplier.
    :raises ValueError: For the wrong number of callbacks or invalid rates.
    :raises TypeError: For non-callables or non-numeric host results.
    """

    _kind = _Kind.LAMBDA

    def __init__(self, optimizer, lr_lambda):
        if not isinstance(optimizer, _Optimizer):
            raise TypeError("expected an Ember optimizer")
        n = len(optimizer._sizes)
        self._shared = not isinstance(lr_lambda, (tuple, list))
        self.lr_lambdas = (lr_lambda,) * n if self._shared else tuple(lr_lambda)
        if len(self.lr_lambdas) != n:
            raise ValueError("expected one callback per optimizer group")
        if not all(map(callable, self.lr_lambdas)):
            raise TypeError("lr_lambda must supply host callables")
        current = optimizer._opt.rates()
        bases = optimizer._bases if optimizer._bases is not None else current
        super().__init__(optimizer, self._evaluate(0, bases))

    def step(self) -> None:
        """Evaluate the next epoch after an update or replay, outside capture.

        :raises ValueError: If any proposed rate is invalid.
        """
        self._advance(self.last_epoch + 1, explicit=False)

    def _advance(self, epoch, *, explicit):
        self._current()  # Reject capture and incomplete updates before user code.
        calls = self._progress.calls + int(not explicit)
        if calls >= 2**63:
            raise ValueError("scheduler call count exceeds signed 64-bit range")
        rates = self._evaluate(epoch, self.optimizer._bases)
        self._apply(_Progress(epoch, calls, rates))

    def _evaluate(self, epoch, bases):
        rates = []
        for base, callback in zip(bases, self.lr_lambdas):
            factor = callback(epoch)
            if not isinstance(factor, Real) or isinstance(factor, bool):
                raise TypeError("lr_lambda must return a real host number")
            rates.append(base * float(factor))
        return tuple(rates)

    def _configuration(self):
        return {"shared": np.array(self._shared, np.uint8)}

    def _unpack(self, data):
        epoch, calls = int(data["last_epoch"]), int(data["calls"])
        if epoch < 0 or calls != epoch + 1:
            raise ValueError("invalid LambdaLR progress")
        return _Progress(epoch, calls, tuple(data["last"].tolist()))
