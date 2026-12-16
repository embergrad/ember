"""Host snapshots of optimizer state, independent of parameters and graphs."""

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
