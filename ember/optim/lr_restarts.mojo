"""Cosine annealing with fractional jumps and growing restart cycles."""

from std.ffi import external_call
from std.math import isinf

from ember.kernels.cpu.optim import _mul_rn
from ember.optim.lr_cosine import _base_cosine
from ember.optim.lr_decay import _bases
from ember.optim.lr_scheduler import _Progress, _Schedule
from ember.optim.lr_state import SchedulerState
from ember.optim.state import _Schedulable


def _grow(length: Int, multiplier: Int) raises -> Int:
    if length > Int.MAX // multiplier:
        raise Error("restart cycle length exceeds Int range")
    return length * multiplier


def _jump(
    epoch: Float64, first: Int, multiplier: Int
) raises -> Tuple[Int, Float64]:
    if not (epoch >= 0 and epoch < Float64(Int.MAX)):
        raise Error("expected a nonnegative finite epoch in Int range")
    if epoch < Float64(first):
        return (first, epoch)
    if multiplier == 1:
        return (first, external_call["fmod", Float64](epoch, Float64(first)))
    # CPython truncates log(x)/log(base), even just below an integer.
    var x = _mul_rn(epoch / Float64(first), Float64(multiplier - 1)) + 1
    var n = Int(
        external_call["log", Float64](x)
        / external_call["log", Float64](Float64(multiplier))
    )
    var length = first
    for _ in range(n):
        length = _grow(length, multiplier)
    # torch uses integer exponentiation, then one true division. The
    # numerator is divisible, so round only the exact quotient to Float64.
    var start = (length - first) // (multiplier - 1)
    return (length, epoch - Float64(start))


struct CosineAnnealingWarmRestarts(Movable):
    """Restart cosine annealing from the shared initial rates. Call `step(opt)`
    after each update or jump with `step(opt, epoch)`, outside capture.
    """

    var _schedule: _Schedule
    var _T_0: Int
    var _T_mult: Int
    var _eta_min: Float64

    def __init__(
        out self,
        mut opt: Some[_Schedulable],
        T_0: Int,
        T_mult: Int = 1,
        eta_min: Float64 = 0.0,
    ) raises:
        """Apply the initial cosine before the first update.

        Args:
            opt: Optimizer with fixed groups.
            T_0: Positive length of the first cycle.
            T_mult: Positive multiplier for successive lengths.
            eta_min: Finite nonnegative cosine minimum.

        Raises:
            For invalid settings, capture or device failure.
        """
        if T_0 <= 0 or T_mult <= 0 or not (eta_min >= 0) or isinf(eta_min):
            raise Error("invalid restart settings")
        self._T_0 = T_0
        self._T_mult = T_mult
        self._eta_min = eta_min
        var bases = _bases(opt, opt._rates())
        var rates = _base_cosine(0, T_0, eta_min, bases)
        self._schedule = _Schedule(opt, rates, [], bases)
        self._schedule.progress.integers = [T_0]
        self._schedule.progress.floats = [0.0]

    def __getattr__(self, name: StaticString) raises -> Int:
        """Read `last_epoch` or `T_i` from the committed tick.

        Args:
            name: The attribute name.

        Returns:
            The floored epoch or current cycle length.

        Raises:
            For any other attribute.
        """
        if name == "last_epoch":
            return self._schedule.progress.epoch
        if name == "T_i":
            return self._schedule.progress.integers[0]
        raise Error("unknown restart attribute: ", name)

    def get_last_lr(self) -> List[Float64]:
        """Read the last emitted rates without advancing.

        Returns:
            A fresh list in optimizer group order.
        """
        return self._schedule.progress.rates.copy()

    def step(
        mut self, mut opt: Some[_Schedulable], epoch: Optional[Float64] = None
    ) raises:
        """Advance the fractional position by one or jump to a host epoch.

        Args:
            opt: The original optimizer.
            epoch: Optional nonnegative absolute epoch, possibly fractional.

        Raises:
            For invalid progress, a different optimizer, capture or failed writes.
        """
        self._advance(opt, epoch, False)

    def _proposal(
        self,
        progress: _Progress,
        bases: List[Float64],
        epoch: Optional[Float64],
        explicit: Bool,
    ) raises -> _Progress:
        if progress.calls == Int.MAX and not explicit:
            raise Error("restart call count exceeds Int range")
        var tick: Int
        var length: Int
        var position: Float64
        if epoch:
            var phase = _jump(epoch.value(), self._T_0, self._T_mult)
            length = phase[0]
            position = phase[1]
            tick = Int(epoch.value())
        else:
            if progress.epoch == Int.MAX:
                raise Error("restart epoch exceeds Int range")
            tick = progress.epoch + 1
            length = progress.integers[0]
            position = progress.floats[0] + 1
            if position >= Float64(length):
                position = external_call["fmod", Float64](
                    position, Float64(length)
                )
                length = _grow(length, self._T_mult)
        var rates = _base_cosine(position, length, self._eta_min, bases)
        return _Progress(
            tick,
            progress.calls + Int(not explicit),
            rates^,
            [length],
            [position],
        )

    def _advance(
        mut self,
        mut opt: Some[_Schedulable],
        epoch: Optional[Float64],
        explicit: Bool,
    ) raises:
        self._schedule.check(opt)
        _ = opt._rates()
        if not len(opt._table().bases):
            raise Error("restore the paired scheduler state before stepping")
        var proposal = self._proposal(
            self._schedule.progress, opt._table().bases, epoch, explicit
        )
        self._schedule.apply(opt, proposal^)

    def recover(mut self, mut opt: Some[_Schedulable]) raises:
        """Finish the interrupted tick with its original restart position.

        Args:
            opt: The original optimizer.

        Raises:
            Without a matching failed tick, during capture or on device failure.
        """
        self._schedule.recover(opt)

    def state_dict(
        self, opt: Some[_Schedulable], *, step: Int
    ) raises -> SchedulerState:
        """Save the committed restart phase between updates.

        Args:
            opt: The original optimizer.
            step: Completed training step paired with the optimizer save.

        Returns:
            A v1 snapshot with integers `[T_0, T_mult, T_i]` and floats
            `[eta_min, T_cur]`.

        Raises:
            For invalid pairing, capture or an incomplete update.
        """
        return self._schedule.snapshot(
            opt,
            step,
            SchedulerState.WARM_RESTARTS,
            [self._T_0, self._T_mult, self._schedule.progress.integers[0]],
            [self._eta_min, self._schedule.progress.floats[0]],
        )

    def load_state_dict(
        mut self,
        mut opt: Some[_Schedulable],
        state: SchedulerState,
        *,
        step: Int,
    ) raises:
        """Restore without recomputing the phase from the floored epoch.

        Args:
            opt: The original optimizer after its paired restore.
            state: A matching v1 snapshot.
            step: Completed training step from the optimizer checkpoint.

        Raises:
            For an invalid snapshot, capture or an incomplete update.
        """
        self._schedule.check(opt)
        state._check(opt, step, SchedulerState.WARM_RESTARTS)
        if (
            not state.initialized
            or len(state.children)
            or state.last_epoch < 0
            or state.calls <= 0
            or len(state.integers) != 3
            or len(state.floats) != 2
            or state.integers[0] != self._T_0
            or state.integers[1] != self._T_mult
            or state.floats[0] != self._eta_min
        ):
            raise Error("invalid restart configuration or progress")
        var length = state.integers[2]
        var position = state.floats[1]
        var expected = self._T_0
        if self._T_mult > 1:
            while expected < length:
                expected = _grow(expected, self._T_mult)
        if length != expected:
            raise Error("invalid restart phase")
        if not (position >= 0 and position < Float64(length)):
            # A rounded log can select either cycle near the boundary.
            # Require an exact jump to reproduce an outlying position.
            if self._T_mult == 1:
                raise Error("invalid restart phase")
            var start = (length - self._T_0) // (self._T_mult - 1)
            var jump = Float64(start) + position
            var phase = _jump(jump, self._T_0, self._T_mult)
            if (
                Int(jump) != state.last_epoch
                or phase[0] != length
                or phase[1] != position
            ):
                raise Error("invalid restart phase")
        var progress = _Progress(
            state.last_epoch,
            state.calls,
            state.last.copy(),
            [length],
            [position],
        )
        self._schedule.restore(opt, state, progress^)
