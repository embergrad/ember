"""One cycle of batch rates and optional inverse momentum."""

from std.ffi import external_call
from std.math import ceil, floor, isinf
from std.utils import Variant

from ember.kernels.cpu.optim import _mul_rn
from ember.optim.lr_scheduler import _Progress, _Schedule
from ember.optim.lr_state import SchedulerState
from ember.optim.state import (
    _BETA1,
    _Kinds,
    _MOMENTUM,
    _RMS_MOMENTUM,
    _Schedulable,
)


def _expand(
    bound: Variant[Float64, List[Float64]], n: Int
) raises -> List[Float64]:
    if bound.isa[Float64]():
        return List[Float64](length=n, fill=bound[Float64])
    if len(bound[List[Float64]]) != n:
        raise Error("expected one bound per optimizer group")
    return bound[List[Float64]].copy()


def _total(
    total_steps: Optional[Int], epochs: Optional[Int], steps: Optional[Int]
) raises -> Int:
    if total_steps:
        if total_steps.value() <= 0 or total_steps.value() == Int.max:
            raise Error("invalid OneCycleLR update count")
        return total_steps.value()
    if (
        not epochs
        or not steps
        or epochs.value() <= 0
        or steps.value() <= 0
        or epochs.value() > (Int.max - 1) // steps.value()
    ):
        raise Error("expected total_steps or positive epochs and steps_per_epoch")
    return epochs.value() * steps.value()


def _interpolate(
    start: List[Float64], end: List[Float64], pct: Float64, cosine: Bool
) -> List[Float64]:
    var result = List[Float64]()
    for i in range(len(start)):
        if cosine:
            result.append(end[i] + _mul_rn((start[i] - end[i]) / 2, pct))
        else:
            result.append(_mul_rn(end[i] - start[i], pct) + start[i])
    return result^


@fieldwise_init
struct _Cycle(Movable):
    var ends: List[Float64]
    var rates: List[List[Float64]]
    var factors: List[List[Float64]]
    var cosine: Bool

    def proposal(self, epoch: Int) -> Tuple[List[Float64], List[Float64]]:
        var start = Float64(0)
        var i = 0
        while i + 1 < len(self.ends) and Float64(epoch) > self.ends[i]:
            start = self.ends[i]
            i += 1
        var pct = (Float64(epoch) - start) / (self.ends[i] - start)
        if self.cosine:
            var angle = _mul_rn(Float64(3.141592653589793), pct)
            pct = external_call["cos", Float64](angle) + 1
        return (
            _interpolate(self.rates[i], self.rates[i + 1], pct, self.cosine),
            _interpolate(self.factors[i], self.factors[i + 1], pct, self.cosine),
        )


struct OneCycleLR(Movable):
    """Schedule one cycle starting at update zero. Construct before capture
    so SGD and RMSprop can allocate momentum buffers. Adam and AdamW cycle
    beta1 without changing beta2. This schedule cannot be a SequentialLR child.

    To resume, construct the scheduler first: it sets rates and momentum.
    Load the model and optimizer checkpoint, then call `load_state_dict` with
    the paired scheduler state and the same step before recapturing.
    """

    var _schedule: _Schedule
    var _cycle: _Cycle
    var _settings: List[Float64]
    var _total_steps: Int

    def __getattr__(self, name: StaticString) raises -> Int:
        """Read `last_epoch` or `total_steps` without changing progress.

        Args:
            name: The attribute name.

        Returns:
            The completed tick starting at zero, or the update count.

        Raises:
            For any other attribute.
        """
        if name == "last_epoch":
            return self._schedule.progress.epoch
        if name == "total_steps":
            return self._total_steps
        raise Error("unknown OneCycleLR attribute: ", name)

    def __init__(
        out self,
        mut opt: Some[_Schedulable],
        max_lr: Variant[Float64, List[Float64]],
        total_steps: Optional[Int] = None,
        epochs: Optional[Int] = None,
        steps_per_epoch: Optional[Int] = None,
        pct_start: Float64 = 0.3,
        anneal_strategy: String = "cos",
        cycle_momentum: Bool = True,
        base_momentum: Variant[Float64, List[Float64]] = Float64(0.85),
        max_momentum: Variant[Float64, List[Float64]] = Float64(0.95),
        div_factor: Float64 = 25,
        final_div_factor: Float64 = 1e4,
        three_phase: Bool = False,
    ) raises:
        """Set the first rates and optional momentum together.

        Args:
            opt: Ember optimizer with fixed groups.
            max_lr: Peak rate, Float64 or List[Float64] in group order.
            total_steps: Update count. Takes precedence over epoch counts.
            epochs: Epoch count if total_steps is omitted.
            steps_per_epoch: Updates per epoch if total_steps is omitted.
            pct_start: Fraction spent raising rates, in `[0, 1)`. Unlike
                torch, Ember rejects 1.0 even in three-phase mode.
            anneal_strategy: `cos` for cosine or `linear`.
            cycle_momentum: Cycle momentum inversely. Disable for Adagrad.
            base_momentum: Momentum at the peak, scalar or one per group.
            max_momentum: Initial momentum, scalar or one per group.
            div_factor: Divide the peak by this for the initial rate.
            final_div_factor: Divide the initial rate by this for the minimum.
            three_phase: Return to initial rates before the last decay.

        Raises:
            For invalid settings, zero-width phases, capture or failed writes.
        """
        var total = _total(total_steps, epochs, steps_per_epoch)
        if (
            not (pct_start >= 0 and pct_start < 1)
            or not (div_factor > 0 and final_div_factor > 0)
            or isinf(div_factor)
            or isinf(final_div_factor)
            or (anneal_strategy != "cos" and anneal_strategy != "linear")
        ):
            raise Error("invalid OneCycleLR fraction, divisor or strategy")
        var ends: List[Float64] = [_mul_rn(pct_start, Float64(total)) - 1]
        if three_phase:
            ends.append(_mul_rn(2 * pct_start, Float64(total)) - 2)
        ends.append(Float64(total - 1))
        var start = Float64(0)
        for end in ends:
            if start == end:
                raise Error("zero-width OneCycleLR phase")
            start = end

        var n = opt._table().groups()
        var peak = _expand(max_lr, n)
        var initial = List[Float64]()
        var minimum = List[Float64]()
        for x in peak:
            initial.append(x / div_factor)
            minimum.append((x / div_factor) / final_div_factor)
        var low = List[Float64]()
        var high = List[Float64]()
        if cycle_momentum:
            if opt._table().kind == _Kinds.ADAGRAD:
                raise Error("Adagrad requires cycle_momentum=False")
            low = _expand(base_momentum, n)
            high = _expand(max_momentum, n)
        comptime S = type_of(opt._mirror())
        for i in range(n):
            for x in [peak[i], initial[i], minimum[i]]:
                if not (x >= 0) or isinf(S(x)):
                    raise Error("invalid OneCycleLR rate bound")
            if cycle_momentum:
                for m in [low[i], high[i]]:
                    if not (m >= 0) or isinf(S(m)):
                        raise Error("invalid OneCycleLR momentum bound")
                    if opt._table().kind == _Kinds.ADAM and m >= 1:
                        raise Error("beta1 must be in [0, 1)")

        var rates: List[List[Float64]] = [initial.copy(), peak^]
        var factors: List[List[Float64]] = [high.copy(), low^]
        if three_phase:
            rates.append(initial.copy())
            factors.append(high.copy())
        rates.append(minimum^)
        factors.append(high^)
        var cycle = _Cycle(ends^, rates^, factors^, anneal_strategy == "cos")
        var proposal = cycle.proposal(0)
        if cycle_momentum and opt._table().kind != _Kinds.ADAM:
            # Tick one catches a rise from zero even with a fractional peak.
            var ticks: List[Int] = [1] if total > 1 else []
            # Cosine can round to the endpoint on either neighboring tick.
            for end in cycle.ends:
                for tick in [floor(end), ceil(end)]:
                    if (
                        tick > 1
                        and tick < Float64(total)
                        and Int(tick) not in ticks
                    ):
                        ticks.append(Int(tick))
            for tick in ticks:
                var row = cycle.proposal(tick)
                for i in range(n):
                    if (S(row[1][i]) == 0) != (S(proposal[1][i]) == 0):
                        raise Error(
                            "SGD and RMSprop momentum cannot switch between zero"
                            " and nonzero during a cycle"
                        )
        _ = opt._rates()
        var schedule = _Schedule(opt, proposal[0], proposal[1], initial)
        swap(schedule.progress.floats, proposal[1])
        self._schedule = schedule^
        self._cycle = cycle^
        self._settings = [pct_start, div_factor, final_div_factor]
        self._total_steps = total

    def get_last_lr(self) -> List[Float64]:
        """Read the most recently emitted rates without advancing.

        Returns:
            A fresh list in optimizer group order.
        """
        return self._schedule.progress.rates.copy()

    def step(mut self, mut opt: Some[_Schedulable]) raises:
        """Advance outside capture after an update or replay. Count the last
        tick even if extrapolation is invalid, keeping all settings in that case.

        Args:
            opt: The original optimizer.

        Raises:
            After total_steps calls, for invalid updates or during capture.
        """
        self._schedule.check(opt)
        var current = opt._rates()
        if not len(opt._table().bases):
            raise Error("restore the paired scheduler state before stepping")
        var epoch = self._schedule.progress.epoch + 1
        if epoch > self._total_steps:
            raise Error("OneCycleLR exceeded total_steps")
        var proposal = self._cycle.proposal(epoch)
        var rates = List[Float64]()
        swap(rates, proposal[0])
        var next = _Progress(epoch, epoch + 1, rates^, [], proposal[1].copy())
        try:
            self._schedule.apply(opt, next^, proposal[1])
        except e:
            # Validation happens before any write. Enqueue failures instead
            # retain the proposal and must always be recovered explicitly.
            if epoch != self._total_steps or opt._table().pending:
                raise e^
            var held = self._schedule.progress.floats.copy()
            self._schedule.apply(
                opt, _Progress(epoch, epoch + 1, current^, [], held^)
            )

    def recover(mut self, mut opt: Some[_Schedulable]) raises:
        """Finish a failed joint enqueue without evaluating another tick.

        Args:
            opt: The original optimizer.

        Raises:
            Without a matching failed tick, during capture or on device failure.
        """
        self._schedule.recover(opt)

    def _integers(self) -> List[Int]:
        return [
            self._total_steps,
            Int(self._cycle.cosine),
            len(self._cycle.ends),
            len(self._cycle.factors[0]),
        ]

    def _floats(self, opt: Some[_Schedulable]) -> List[Float64]:
        var values = self._settings.copy()
        values.extend(self._cycle.ends.copy())
        for row in self._cycle.rates:
            values.extend(row.copy())
        for row in self._cycle.factors:
            values.extend(row.copy())
        ref table = opt._table()
        for i in range(table.groups()):
            if table.kind == _Kinds.ADAM:
                values.append(table.exact_value(i, _BETA1))
            elif table.kind == _Kinds.SGD:
                values.append(Float64(table.value(i, _MOMENTUM)))
            elif table.kind == _Kinds.RMSPROP:
                values.append(Float64(table.value(i, _RMS_MOMENTUM)))
        return values^

    def state_dict(
        self, opt: Some[_Schedulable], *, step: Int
    ) raises -> SchedulerState:
        """Save the cycle between updates after scheduling.

        Args:
            opt: The original optimizer.
            step: Completed training step paired with the optimizer save.

        Returns:
            A separate version 1 snapshot including live momentum or beta1.

        Raises:
            For mismatched objects, invalid steps, incomplete writes or capture.
        """
        var values = self._floats(opt)
        # Keep emitted doubles separate from the live, possibly edited row.
        values.extend(self._schedule.progress.floats.copy())
        return self._schedule.snapshot(
            opt, step, SchedulerState.ONE_CYCLE, self._integers(), values^
        )

    def load_state_dict(
        mut self, mut opt: Some[_Schedulable], state: SchedulerState, *, step: Int
    ) raises:
        """Resume without advancing after loading the paired optimizer.

        Args:
            opt: The original optimizer.
            state: A OneCycleLR version 1 snapshot.
            step: Completed training step from the optimizer checkpoint.

        Raises:
            For invalid state, mismatched settings, incomplete writes or capture.
        """
        self._schedule.check(opt)
        state._check(opt, step, SchedulerState.ONE_CYCLE)
        var expected = self._floats(opt)
        var count = len(self._cycle.factors[0])
        if (
            not state.initialized
            or len(state.children)
            or state.last_epoch < 0
            or state.last_epoch > self._total_steps
            or state.calls != state.last_epoch + 1
            or state.integers != self._integers()
            or len(state.floats) != len(expected) + count
            or state.bases != self._cycle.rates[0]
        ):
            raise Error("invalid OneCycleLR configuration, momentum or progress")
        var history = List[Float64]()
        for i in range(count):
            var m = state.floats[len(expected) + i]
            if (
                not (m >= 0)
                or isinf(type_of(opt._mirror())(m))
                or (opt._table().kind == _Kinds.ADAM and m >= 1)
            ):
                raise Error("invalid OneCycleLR momentum history")
            history.append(m)
        expected.extend(history.copy())
        if state.floats != expected:
            raise Error("mismatched OneCycleLR settings or momentum")
        self._schedule.restore(
            opt,
            state,
            _Progress(state.last_epoch, state.calls, state.last.copy(), [], history^),
        )
