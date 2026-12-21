"""Host-only scheduler snapshots, separate from optimizer state."""

from std.math import isinf
from std.memory import ArcPointer, bitcast

from ember.optim.state import _Schedulable


@fieldwise_init
struct SchedulerState(Movable):
    """A numeric v1 snapshot. Pair it with an optimizer snapshot at the
    same completed training step; this need not be the scheduler epoch.
    `integers` and `floats` hold kind-specific configuration and history.
    Child snapshots are ordered, with no optimizer or callback references.
    """

    comptime STEP = 1
    comptime MULTI_STEP = 2
    comptime EXPONENTIAL = 3
    comptime LINEAR = 4
    comptime COSINE = 5
    comptime LAMBDA = 6
    comptime PLATEAU = 7
    comptime SEQUENTIAL = 8
    comptime WARM_RESTARTS = 9
    comptime ONE_CYCLE = 10

    var version: Int
    var kind: Int
    var step: Int
    var optimizer_kind: Int
    var group_sizes: List[Int]
    var bases: List[Float64]
    var current: List[Float64]
    var last: List[Float64]
    var last_epoch: Int
    var calls: Int
    var initialized: Bool
    var integers: List[Int]
    var floats: List[Float64]
    var children: List[ArcPointer[Self]]

    def _check(self, opt: Some[_Schedulable], step: Int, kind: Int) raises:
        var live = opt._rates()
        if (
            self.version != 1
            or self.kind != kind
            or step < 0
            or step != self.step
            or self.optimizer_kind != opt._table().kind
            or self.group_sizes != opt._table().sizes
            or len(self.current) != len(live)
            or len(self.last) != len(live)
            or len(self.bases) != len(live)
        ):
            raise Error("incompatible scheduler snapshot or training step")
        for i in range(len(live)):
            for x in [self.current[i], self.last[i], self.bases[i]]:
                if not (x >= 0) or isinf(x) or isinf(type_of(opt._mirror())(x)):
                    raise Error("invalid scheduler rate")
            var expected = self.current[i]
            # Legacy native SGD and RMSprop snapshots store a narrow row.
            # Only that precision can be compared before reseeding.
            if not opt._table().exact_columns:
                expected = Float64(type_of(opt._mirror())(expected))
            if bitcast[DType.uint64](live[i]) != bitcast[DType.uint64](
                expected
            ) and bitcast[DType.uint64](live[i]) != bitcast[DType.uint64](
                self.current[i]
            ):
                raise Error("scheduler rate does not match optimizer")
