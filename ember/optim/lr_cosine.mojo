"""Cosine annealing with torch's chainable and closed-form rules."""

from std.ffi import external_call
from std.math import isinf

from ember.kernels.cpu.optim import _mul_rn
from ember.optim.lr_decay import _Chain
from ember.optim.lr_scheduler import _Schedule
from ember.optim.lr_state import SchedulerState
from ember.optim.state import _Schedulable


def _cosine(position: Float64, length: Int) -> Float64:
    var angle = _mul_rn(Float64(3.141592653589793), position) / Float64(length)
    return external_call["cos", Float64](angle)


def _base_cosine(
    position: Float64, length: Int, eta_min: Float64, bases: List[Float64]
) -> List[Float64]:
    var factor = 1 + _cosine(position, length)
    var result = List[Float64]()
    for base in bases:
        result.append(eta_min + _mul_rn(base - eta_min, factor) / 2)
    return result^


struct CosineAnnealingLR(_Chain):
    """Anneal the live rates to `eta_min` and rise again after the trough.
    Manual edits affect the next tick. The schedule never restarts.
    """

    comptime _kind = SchedulerState.COSINE
    var _schedule: _Schedule
    var _T_max: Int
    var _eta_min: Float64
    var last_epoch: Int
    """Most recent completed tick, starting at zero."""

    def __init__(
        out self,
        mut opt: Some[_Schedulable],
        T_max: Int,
        eta_min: Float64 = 0.0,
    ) raises:
        """Start at the current rates before capture.

        Args:
            opt: Optimizer with fixed groups.
            T_max: Positive number of ticks to the first trough.
            eta_min: Finite nonnegative rate at each trough.

        Raises:
            For invalid settings, capture or device failure.
        """
        if T_max <= 0 or not (eta_min >= 0) or isinf(eta_min):
            raise Error("invalid cosine duration or minimum")
        self._T_max = T_max
        self._eta_min = eta_min
        self.last_epoch = 0
        self._schedule = _Schedule(opt)

    def _core(ref self) -> ref[self] _Schedule:
        return self._schedule

    def _epoch(ref self) -> ref[self] Int:
        return self.last_epoch

    def _integers(self) -> List[Int]:
        return [self._T_max]

    def _floats(self) -> List[Float64]:
        return [self._eta_min]

    def _rates(
        self,
        epoch: Int,
        bases: List[Float64],
        current: List[Float64],
        *,
        explicit: Bool,
    ) raises -> List[Float64]:
        var n = self._T_max
        var low = self._eta_min
        if explicit:
            return _base_cosine(Float64(epoch), n, low, bases)
        if epoch == 0:
            return current.copy()
        var result = List[Float64]()
        # Test for an odd multiple without overflowing 2 * T_max.
        if (epoch - 1) % n == 0 and ((epoch - 1) // n) % 2 == 1:
            var rise = 1 - _cosine(1, n)
            for i in range(len(current)):
                result.append(current[i] + _mul_rn(bases[i] - low, rise) / 2)
        else:
            var ratio = (1 + _cosine(Float64(epoch), n)) / (
                1 + _cosine(Float64(epoch - 1), n)
            )
            for rate in current:
                result.append(_mul_rn(ratio, rate - low) + low)
        return result^
