"""Host snapshots of optimizer state, independent of parameters and graphs."""

from std.collections import Set
from std.math import isinf, isnan

from ember.nn.param import ParamRef
from ember.tensor import Device, Tensor
from ember.tensor._gpu import is_recording

comptime _SGD = 0
"""The kind of `SGD` state."""
comptime _ADAM = 1
"""The kind of `Adam` state. Kinds 2 (AdamW), 3 (RMSprop) and 4 (Adagrad)
are reserved."""

comptime _LR = 0
"""The column of the learning rate, first in every settings row."""
comptime _BETA1 = 1
"""Adam columns: the decay rates, epsilon and the weight decay. The GPU
kernels in `ember.kernels.gpu.train` read a row in this order."""
comptime _BETA2 = 2
comptime _EPS = 3
comptime _WEIGHT_DECAY = 4


def _layout(kind: Int) raises -> Tuple[Int, Int]:
    """The numbers of settings and of flags per group of an optimizer kind."""
    if kind == _SGD:
        return (1, 0)
    if kind == _ADAM:
        return (5, 1)
    raise Error("unsupported optimizer kind ", kind)


def _check_settings[
    S: DType
](kind: Int, values: List[Scalar[S]], first: Int) raises:
    """Raise unless the settings row of one group, at `first`, is valid."""
    var lr = values[first + _LR]
    if not (lr >= 0) or isinf(lr):
        raise Error("invalid learning rate")
    if kind == _ADAM:
        var beta1 = values[first + _BETA1]
        var beta2 = values[first + _BETA2]
        var eps = values[first + _EPS]
        var decay = values[first + _WEIGHT_DECAY]
        if not (beta1 >= 0 and beta1 < 1 and beta2 >= 0 and beta2 < 1):
            raise Error("Adam: expected betas in [0, 1)")
        if not (eps > 0) or isinf(eps):
            raise Error("Adam: expected a finite positive epsilon")
        if not (decay >= 0) or isinf(decay):
            raise Error("Adam: expected a finite nonnegative weight decay")


struct OptimizerState[dtype: DType](Movable):
    """Optimizer settings and independent CPU buffers in parameter order.

    The settings form a table with one row per group. Column 0 is the
    learning rate; Adam adds beta1, beta2, eps and weight_decay, and one
    flag per group, decoupled_weight_decay.

    Parameters:
        dtype: The parameter type. Half precision uses float32 state.
    """

    comptime S = DType.float64 if Self.dtype == DType.float64 else DType.float32
    """Storage type of the settings and accumulators."""

    var kind: Int
    """0 for SGD, 1 for Adam. 2 (AdamW), 3 (RMSprop) and 4 (Adagrad) are
    reserved."""
    var group_sizes: List[Int]
    """Ordered group sizes, one entry for an optimizer without groups."""
    var settings: List[Scalar[Self.S]]
    """Row-major settings, one row per group, the learning rate first."""
    var flags: List[Bool]
    """Row-major flags per group: Adam's decoupled_weight_decay."""
    var shapes: List[List[Int]]
    """Expected parameter shapes in order."""
    var steps: List[Int]
    """Adam's completed updates of each parameter."""
    var exp_avg: List[Tensor[Self.S]]
    """Adam first moments."""
    var exp_avg_sq: List[Tensor[Self.S]]
    """Adam second moments."""
    var master: List[Tensor[Self.S]]
    """Full precision master weights for low precision parameters."""

    def __init__(
        out self,
        params: List[ParamRef[Self.dtype]],
        *,
        kind: Int,
    ) raises:
        """Create a snapshot header with one group, without settings or
        buffers.

        Args:
            params: The ordered parameter references.
            kind: 0 for SGD, 1 for Adam.

        Raises:
            If called during capture.
        """
        if is_recording():
            raise Error("optimizer state requires a step boundary")
        self.kind = kind
        self.group_sizes = [len(params)]
        self.settings = List[Scalar[Self.S]]()
        self.flags = List[Bool]()
        self.shapes = List[List[Int]]()
        for p in params:
            self.shapes.append(p.shape())
        self.steps = List[Int]()
        self.exp_avg = List[Tensor[Self.S]]()
        self.exp_avg_sq = List[Tensor[Self.S]]()
        self.master = List[Tensor[Self.S]]()

    def _check(self, params: List[ParamRef[Self.dtype]], *, kind: Int) raises:
        var n = len(params)
        if is_recording():
            raise Error("optimizer state requires a step boundary")
        if self.kind != kind or len(self.shapes) != n:
            raise Error("optimizer state: wrong kind or parameter count")
        var layout = _layout(kind)
        var groups = len(self.group_sizes)
        if (
            groups == 0
            or len(self.settings) != groups * layout[0]
            or len(self.flags) != groups * layout[1]
        ):
            raise Error("optimizer state: invalid group layout")
        var total = 0
        for size in self.group_sizes:
            if size <= 0:
                raise Error("optimizer state: invalid group layout")
            total += size
        if total != n:
            raise Error("optimizer state: invalid group layout")
        for g in range(groups):
            try:
                _check_settings(kind, self.settings, g * layout[0])
            except e:
                raise Error("optimizer state: ", e)
        for i in range(n):
            if self.shapes[i] != params[i].shape():
                raise Error("optimizer state: parameter shape mismatch")
        var adam = kind == _ADAM
        if len(self.steps) != (n if adam else 0):
            raise Error("optimizer state: wrong step count")
        for s in self.steps:
            if s < 0 or s >= 1 << 53:
                raise Error("optimizer state: invalid step count")
        self._validate(self.exp_avg, n if adam else 0)
        self._validate(self.exp_avg_sq, n if adam else 0, variance=True)
        self._validate(self.master, n if Self.dtype != Self.S else 0)

    def _validate(
        self,
        buffers: List[Tensor[Self.S]],
        count: Int,
        *,
        variance: Bool = False,
    ) raises:
        if len(buffers) != count:
            raise Error("optimizer state: wrong buffer count")
        for i in range(count):
            ref buf = buffers[i]
            if (
                buf.shape() != self.shapes[i]
                or not buf.device().is_cpu()
                or not buf.is_contiguous()
            ):
                raise Error(
                    "optimizer state: invalid buffer shape, device or layout"
                )
            for j in range(buf.size):
                var x = buf.unsafe_ptr().unsafe_load(j)
                if isnan(x) or isinf(x) or (variance and x < 0):
                    raise Error("optimizer state: invalid buffer value")


def _independent[
    dtype: DType
](t: Tensor[dtype], device: Device) raises -> Tensor[dtype]:
    if t.device() == device:
        return t.clone()
    return t.to(device)


struct _Groups[dtype: DType](Movable):
    """A fixed partition of the parameters into groups and their settings.

    Each group has a row of `columns` values, the learning rate first, and
    host flags. Each participating GPU holds the values as a [groups,
    columns] tensor that the kernels read when they run, so a change
    applies on the next eager step and the next replay of a captured graph.
    With `device_slots`, each GPU also holds the group index of every
    parameter as int32.
    """

    comptime S = OptimizerState[Self.dtype].S
    var kind: Int
    var columns: Int
    var sizes: List[Int]
    var values: List[Scalar[Self.S]]
    var flags: List[Bool]
    var slots: List[Int]
    var buffers: List[Tensor[Self.S]]
    var slot_buffers: List[Tensor[DType.int32]]
    var device_slots: Bool
    var started: Bool

    def __init__(
        out self,
        params: List[ParamRef[Self.dtype]],
        kind: Int,
        sizes: List[Int],
        values: List[Scalar[Self.S]],
        flags: List[Bool],
        *,
        device_slots: Bool = False,
    ) raises:
        if is_recording():
            raise Error("configure optimizer outside graph capture")
        var layout = _layout(kind)
        var groups = len(sizes)
        if (
            groups == 0
            or len(values) != groups * layout[0]
            or len(flags) != groups * layout[1]
        ):
            raise Error("expected one row of settings per group")
        self.kind = kind
        self.columns = layout[0]
        self.sizes = sizes.copy()
        self.values = values.copy()
        self.flags = flags.copy()
        self.slots = List[Int]()
        self.buffers = List[Tensor[Self.S]]()
        self.slot_buffers = List[Tensor[DType.int32]]()
        self.device_slots = device_slots
        self.started = False
        var remaining = len(params)
        for i in range(groups):
            if sizes[i] <= 0 or sizes[i] > remaining:
                raise Error("invalid group size")
            remaining -= sizes[i]
            _check_settings(kind, values, i * self.columns)
            for _ in range(sizes[i]):
                self.slots.append(i)
        if remaining:
            raise Error("groups must cover all parameters")
        var seen = Set[Int]()
        for ref p in params:
            var addr = Int(p._value._data) if p.size() else Int(p._flag[].ptr)
            if addr in seen:
                raise Error("duplicate parameter in optimizer")
            seen.add(addr)
        for ref p in params:
            if p.device().is_cpu():
                continue
            var found = False
            for ref buf in self.buffers:
                if buf.device() == p.device():
                    found = True
                    break
            if found:
                continue
            var table = Tensor[Self.S]([groups, self.columns])
            for j in range(len(values)):
                table.store(j, values[j])
            self.buffers.append(table.to(p.device()))
            if device_slots:
                var host = Tensor[DType.int32]([len(params)])
                for j in range(len(params)):
                    host.store(j, Int32(self.slots[j]))
                self.slot_buffers.append(host.to(p.device()))

    @always_inline
    def slot(self, i: Int) -> Int:
        return self.slots[i]

    def groups(self) -> Int:
        return len(self.sizes)

    @always_inline
    def value(self, group: Int, column: Int) -> Scalar[Self.S]:
        return self.values[group * self.columns + column]

    def device_index(self, device: Device) raises -> Int:
        for i in range(len(self.buffers)):
            if self.buffers[i].device() == device:
                return i
        raise Error("unexpected parameter device")

    def row(self, index: Int) raises -> List[Scalar[Self.S]]:
        if index < 0 or index >= self.groups():
            raise Error("invalid optimizer group index")
        var row = List[Scalar[Self.S]]()
        for c in range(self.columns):
            row.append(self.value(index, c))
        return row^

    def flags_of(self, index: Int) -> List[Bool]:
        var count = len(self.flags) // self.groups()
        var out = List[Bool]()
        for c in range(count):
            out.append(self.flags[index * count + c])
        return out^

    def update(
        mut self, index: Int, row: List[Scalar[Self.S]], flags: List[Bool]
    ) raises:
        """Validate a group's settings and flags, then write the changes.

        Flags reach the kernels by value, so they are fixed after the
        first step.
        """
        if is_recording():
            raise Error("change optimizer settings outside graph capture")
        if index < 0 or index >= self.groups():
            raise Error("invalid optimizer group index")
        var count = len(self.flags) // self.groups()
        if len(row) != self.columns or len(flags) != count:
            raise Error("invalid optimizer group settings")
        _check_settings(self.kind, row, 0)
        for c in range(count):
            if self.started and self.flags[index * count + c] != flags[c]:
                raise Error("optimizer flags are fixed after the first step")
        for c in range(self.columns):
            var k = index * self.columns + c
            if self.values[k] == row[c]:
                continue
            for ref buf in self.buffers:
                var cell = buf.slice(index, c, 1, 1)
                cell.fill(row[c])
            self.values[k] = row[c]
        for c in range(count):
            self.flags[index * count + c] = flags[c]

    def change(mut self, index: Int, lr: Scalar[Self.S]) raises:
        if not (lr >= 0) or isinf(lr):
            raise Error("invalid learning rate")
        var row = self.row(index)
        row[_LR] = lr
        self.update(index, row, self.flags_of(index))

    def save(self, mut state: OptimizerState[Self.dtype]):
        state.group_sizes = self.sizes.copy()
        state.settings = self.values.copy()
        state.flags = self.flags.copy()

    def restored(
        self,
        params: List[ParamRef[Self.dtype]],
        state: OptimizerState[Self.dtype],
    ) raises -> Self:
        if self.sizes != state.group_sizes:
            raise Error("optimizer state: group layout mismatch")
        var groups = Self(
            params,
            self.kind,
            state.group_sizes,
            state.settings,
            state.flags,
            device_slots=self.device_slots,
        )
        groups.started = True
        return groups^
