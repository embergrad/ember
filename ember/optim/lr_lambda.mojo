"""Host functions of the epoch applied to shared initial rates."""

from ember.kernels.cpu.optim import _mul_rn
from ember.optim.lr_scheduler import _Progress, _Schedule
from ember.optim.lr_state import SchedulerState
from ember.optim.state import _Schedulable


comptime _Callback = def(Int) raises thin -> Float64


def _evaluate(
    callbacks: List[_Callback], bases: List[Float64], epoch: Int
) raises -> List[Float64]:
    var rates = List[Float64]()
    for i in range(len(bases)):
        rates.append(_mul_rn(bases[i], callbacks[i](epoch)))
    return rates^


struct LambdaLR(Movable):
    """Multiply each base rate by a host function of the epoch.

    Recreate callbacks and their external state on resume. Inspection,
    recovery and snapshot loading never evaluate a callback.
    """

    var _schedule: _Schedule
    var _callbacks: List[_Callback]
    var _shared: Bool

    def __getattr__(self, name: StaticString) raises -> Int:
        """Read the committed `last_epoch`.

        Args:
            name: The attribute name.

        Returns:
            Last completed epoch, starting at zero.

        Raises:
            For any other attribute.
        """
        if name != "last_epoch":
            raise Error("unknown LambdaLR attribute: ", name)
        return self._schedule.progress.epoch

    def __init__(
        out self, mut opt: Some[_Schedulable], lr_lambda: _Callback
    ) raises:
        """Apply one shared host callback at epoch zero.

        Args:
            opt: Optimizer with fixed groups.
            lr_lambda: Function from epoch to a Float64 multiplier.

        Raises:
            During capture, on callback or device failure or for invalid rates.
        """
        var callbacks = List[_Callback]()
        for _ in range(opt._table().groups()):
            callbacks.append(lr_lambda)
        self = Self(opt, callbacks^)
        self._shared = True

    def __init__(
        out self, mut opt: Some[_Schedulable], var lr_lambda: List[_Callback]
    ) raises:
        """Apply separate host callbacks at epoch zero.

        Args:
            opt: Optimizer with fixed groups.
            lr_lambda: One function from epoch to multiplier per group.

        Raises:
            For invalid callbacks or rates, during capture or on device failure.
        """
        var bases = opt._rates()
        if len(lr_lambda) != len(bases):
            raise Error("expected one callback per optimizer group")
        if len(opt._table().bases):
            bases = opt._table().bases.copy()
        var rates = _evaluate(lr_lambda, bases, 0)
        self._callbacks = lr_lambda^
        self._shared = False
        self._schedule = _Schedule(opt, rates, [], bases)

    def get_last_lr(self) -> List[Float64]:
        """Read the last emitted rates without invoking user code.

        Returns:
            A copy in group order.
        """
        return self._schedule.progress.rates.copy()

    def step(mut self, mut opt: Some[_Schedulable]) raises:
        """Advance one epoch after an update or replay, outside capture.

        Args:
            opt: The original optimizer.

        Raises:
            On optimizer mismatch, callback failure, invalid rates or write error.
        """
        self._advance(opt, self.last_epoch + 1, False)

    def _advance(
        mut self, mut opt: Some[_Schedulable], epoch: Int, explicit: Bool
    ) raises:
        self._schedule.check(opt)
        _ = opt._rates()
        if not len(opt._table().bases) or epoch < 0:
            raise Error("restore the paired scheduler state before stepping")
        var rates = _evaluate(self._callbacks, opt._table().bases, epoch)
        var calls = self._schedule.progress.calls + Int(not explicit)
        self._schedule.apply(opt, _Progress(epoch, calls, rates^))

    def recover(mut self, mut opt: Some[_Schedulable]) raises:
        """Finish a failed tick without reevaluating callbacks.

        Args:
            opt: The original optimizer.

        Raises:
            Without a matching failed tick, during capture or on device failure.
        """
        self._schedule.recover(opt)

    def state_dict(
        self, opt: Some[_Schedulable], *, step: Int
    ) raises -> SchedulerState:
        """Snapshot the schedule without storing callback code or state.

        Args:
            opt: The original optimizer.
            step: Completed training step.

        Returns:
            An independent version 1 snapshot.

        Raises:
            On optimizer mismatch, invalid step, capture or incomplete update.
        """
        self._schedule.check(opt)
        if step < 0 or not len(opt._table().bases):
            raise Error("invalid training step or missing scheduler bases")
        return SchedulerState(
            1,
            SchedulerState.LAMBDA,
            step,
            opt._table().kind,
            opt._table().sizes.copy(),
            opt._table().bases.copy(),
            opt._rates(),
            self.get_last_lr(),
            self.last_epoch,
            self._schedule.progress.calls,
            True,
            [Int(self._shared)],
            [],
            [],
        )

    def load_state_dict(
        mut self,
        mut opt: Some[_Schedulable],
        state: SchedulerState,
        *,
        step: Int,
    ) raises:
        """Restore after recreating callbacks and loading the paired optimizer.

        Args:
            opt: The original optimizer.
            state: A LambdaLR version 1 snapshot.
            step: Training step from the paired checkpoint.

        Raises:
            For incompatible snapshots, capture or an incomplete update.
        """
        self._schedule.check(opt)
        state._check(opt, step, SchedulerState.LAMBDA)
        if (
            not state.initialized
            or len(state.children)
            or len(state.floats)
            or state.last_epoch < 0
            or state.calls <= 0
            or state.calls != state.last_epoch + 1
            or state.integers != [Int(self._shared)]
        ):
            raise Error("invalid LambdaLR configuration or progress")
        self._schedule.restore(
            opt,
            state,
            _Progress(state.last_epoch, state.calls, state.last.copy()),
        )
