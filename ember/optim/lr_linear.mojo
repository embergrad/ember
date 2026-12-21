"""Linear warm-up or decay over a fixed number of ticks."""

from ember.kernels.cpu.optim import _mul_rn
from ember.optim.lr_decay import _Chain, _bases, _scale
from ember.optim.lr_scheduler import _Schedule
from ember.optim.lr_state import SchedulerState
from ember.optim.state import _Schedulable


struct LinearLR(_Chain):
    """Scale the current rates at construction and interpolate the factor
    through `total_iters`. Subsequent ticks keep the live group rates.
    """

    comptime _kind = SchedulerState.LINEAR
    var _schedule: _Schedule
    var _start_factor: Float64
    var _end_factor: Float64
    var _total_iters: Int
    var last_epoch: Int
    """Most recent completed tick, starting at zero."""

    def __init__(
        out self,
        mut opt: Some[_Schedulable],
        start_factor: Float64 = 0.3333333333333333,
        end_factor: Float64 = 1.0,
        total_iters: Int = 5,
    ) raises:
        """Apply the starting factor before the first update.

        Args:
            opt: Optimizer with fixed groups.
            start_factor: Initial multiplier in (0, 1].
            end_factor: Final multiplier in [0, 1].
            total_iters: Positive number of interpolation ticks.

        Raises:
            For invalid settings, capture or device failure.
        """
        if (
            not (start_factor > 0 and start_factor <= 1)
            or not (end_factor >= 0 and end_factor <= 1)
            or total_iters <= 0
        ):
            raise Error("invalid LinearLR factors or duration")
        self._start_factor = start_factor
        self._end_factor = end_factor
        self._total_iters = total_iters
        self.last_epoch = 0
        var current = opt._rates()
        var bases = _bases(opt, current)
        var rates = _scale(current, start_factor)
        self._schedule = _Schedule(opt, rates, [], bases)

    def _core(ref self) -> ref[self] _Schedule:
        return self._schedule

    def _epoch(ref self) -> ref[self] Int:
        return self.last_epoch

    def _integers(self) -> List[Int]:
        return [self._total_iters]

    def _floats(self) -> List[Float64]:
        return [self._start_factor, self._end_factor]

    def _rates(
        self,
        epoch: Int,
        bases: List[Float64],
        current: List[Float64],
        *,
        explicit: Bool,
    ) raises -> List[Float64]:
        var delta = self._end_factor - self._start_factor
        var n = Float64(self._total_iters)
        if explicit:
            var elapsed = Float64(min(epoch, self._total_iters))
            return _scale(
                bases, self._start_factor + _mul_rn(delta, elapsed) / n
            )
        if epoch == 0:
            return _scale(current, self._start_factor)
        if epoch > self._total_iters:
            return current.copy()
        var denominator = _mul_rn(n, self._start_factor) + _mul_rn(
            Float64(epoch - 1), delta
        )
        return _scale(current, 1 + delta / denominator)
