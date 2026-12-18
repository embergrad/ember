"""Host snapshots of optimizer state, independent of parameters and graphs."""

from std.collections import Set
from std.math import isinf, isnan

from ember.nn.param import ParamRef
from ember.tensor import Device, Tensor
from ember.tensor._gpu import is_recording


struct OptimizerState[dtype: DType](Movable):
    """Optimizer settings and independent CPU buffers in parameter order.

    Parameters:
        dtype: The parameter type. Half precision uses float32 state.
    """

    comptime S = DType.float64 if Self.dtype == DType.float64 else DType.float32
    """Storage type of the settings and accumulators."""

    var adam: Bool
    """Whether this state belongs to Adam."""
    var lr: Scalar[Self.S]
    """Learning rate."""
    var group_sizes: List[Int]
    """Ordered group sizes, empty for flat optimizers."""
    var group_lrs: List[Scalar[Self.S]]
    """Rates for the groups, empty for flat optimizers."""
    var shapes: List[List[Int]]
    """Expected parameter shapes in order."""
    var steps: Int
    """Completed updates, read from device memory for captured Adam."""
    var beta1: Scalar[Self.S]
    """Adam first moment decay."""
    var beta2: Scalar[Self.S]
    """Adam second moment decay."""
    var eps: Scalar[Self.S]
    """Adam denominator offset."""
    var m: List[Tensor[Self.S]]
    """Adam first moments."""
    var v: List[Tensor[Self.S]]
    """Adam second moments."""
    var master: List[Tensor[Self.S]]
    """Full precision master weights for low precision parameters."""

    def __init__(
        out self,
        params: List[ParamRef[Self.dtype]],
        *,
        adam: Bool,
        lr: Scalar[Self.S],
    ) raises:
        """Create a snapshot header, without the state tensors.

        Args:
            params: The ordered parameter references.
            adam: True for Adam, false for SGD.
            lr: Learning rate.

        Raises:
            If called during capture.
        """
        if is_recording():
            raise Error("optimizer state requires a step boundary")
        self.adam = adam
        self.lr = lr
        self.group_sizes = List[Int]()
        self.group_lrs = List[Scalar[Self.S]]()
        self.shapes = List[List[Int]]()
        for p in params:
            self.shapes.append(p.shape())
        self.steps = 0
        self.beta1 = 0
        self.beta2 = 0
        self.eps = 0
        self.m = List[Tensor[Self.S]]()
        self.v = List[Tensor[Self.S]]()
        self.master = List[Tensor[Self.S]]()

    def _check(self, params: List[ParamRef[Self.dtype]], *, adam: Bool) raises:
        var n = len(params)
        if is_recording():
            raise Error("optimizer state requires a step boundary")
        if self.adam != adam or len(self.shapes) != n:
            raise Error("optimizer state: wrong kind or parameter count")
        if not (self.lr >= 0) or isinf(self.lr):
            raise Error("optimizer state: invalid rate")
        if self.steps < 0 or self.steps >= 1 << 53:
            raise Error("optimizer state: invalid step count")
        if adam:
            if not (
                self.beta1 >= 0
                and self.beta1 < 1
                and self.beta2 >= 0
                and self.beta2 < 1
                and self.eps > 0
            ) or isinf(self.eps):
                raise Error("optimizer state: invalid Adam settings")
        elif (
            self.steps != 0
            or self.beta1 != 0
            or self.beta2 != 0
            or self.eps != 0
        ):
            raise Error("optimizer state: unexpected Adam settings")
        for i in range(n):
            if self.shapes[i] != params[i].shape():
                raise Error("optimizer state: parameter shape mismatch")
        self._validate(self.m, n if adam else 0)
        self._validate(self.v, n if adam else 0, variance=True)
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


struct _Rates[dtype: DType](Movable):
    """Fixed parameter partition with one rate vector per participating GPU."""

    comptime S = OptimizerState[Self.dtype].S
    var sizes: List[Int]
    var values: List[Scalar[Self.S]]
    var slots: List[Int]
    var buffers: List[Tensor[Self.S]]
    var started: Bool

    def __init__(
        out self,
        params: List[ParamRef[Self.dtype]],
        lr: Scalar[Self.S],
        sizes: List[Int],
        rates: List[Scalar[Self.S]],
    ) raises:
        if is_recording():
            raise Error("configure optimizer outside graph capture")
        if len(sizes) != len(rates):
            raise Error("expected one learning rate per group")
        self.sizes = List[Int]()
        self.values = [lr]
        self.slots = List[Int]()
        self.buffers = List[Tensor[Self.S]]()
        self.started = False
        if len(sizes):
            self.values = rates.copy()
            var remaining = len(params)
            for i in range(len(sizes)):
                if sizes[i] <= 0 or sizes[i] > remaining:
                    raise Error("invalid group size")
                remaining -= sizes[i]
                if not (rates[i] >= 0) or isinf(rates[i]):
                    raise Error("invalid group learning rate")
                if len(sizes) > 1:
                    self.sizes.append(sizes[i])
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
            if p.device().is_cpu():
                continue
            var found = False
            for ref buf in self.buffers:
                if buf.device() == p.device():
                    found = True
                    break
            if not found:
                var buf = Tensor[Self.S].zeros(
                    [len(self.values), 1], p.device()
                )
                for j in range(len(self.values)):
                    var cell = buf.slice(j, 0, 1, 1)
                    cell.fill(self.values[j])
                self.buffers.append(buf^)

    @always_inline
    def slot(self, i: Int) -> Int:
        return self.slots[i] if len(self.slots) else 0

    def device_index(self, device: Device) raises -> Int:
        for i in range(len(self.buffers)):
            if self.buffers[i].device() == device:
                return i
        raise Error("unexpected parameter device")

    def change(mut self, index: Int, lr: Scalar[Self.S]) raises:
        if is_recording():
            raise Error("change rates outside graph capture")
        if index < 0 or index >= len(self.values):
            raise Error("invalid optimizer group index")
        if not (lr >= 0) or isinf(lr):
            raise Error("invalid learning rate")
        if self.values[index] != lr:
            for ref buf in self.buffers:
                var cell = buf.slice(index, 0, 1, 1)
                cell.fill(lr)
            self.values[index] = lr

    def save(self, mut state: OptimizerState[Self.dtype]):
        if len(self.sizes):
            state.group_sizes = self.sizes.copy()
            state.group_lrs = self.values.copy()
            state.group_lrs[0] = state.lr

    def restored(
        self,
        params: List[ParamRef[Self.dtype]],
        state: OptimizerState[Self.dtype],
    ) raises -> Self:
        if self.sizes != state.group_sizes or len(self.sizes) != len(
            state.group_lrs
        ):
            raise Error("optimizer state: group layout mismatch")
        if len(self.sizes) and state.lr != state.group_lrs[0]:
            raise Error("optimizer state: inconsistent first group rate")
        var rates = Self(params, state.lr, state.group_sizes, state.group_lrs)
        rates.started = True
        return rates^
