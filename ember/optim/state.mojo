"""Host snapshots of optimizer state, independent of parameters and graphs,
and the group settings they hold."""

from std.collections import Set
from std.math import isinf, isnan
from std.memory import ArcPointer, bitcast
from std.sys.defines import get_defined_int

import ember._spark as spark
from ember.kernels.cpu.optim import _mul_rn
from ember.nn.param import ParamRef
from ember.optim.optimizer import Optimizer
from ember.tensor import Device, Tensor
from ember.tensor._gpu import _OptimizerGuard, _record_optimizer, is_recording

comptime _LR = 0
"""The column of the learning rate, first in every settings row."""
comptime _BETA1 = 1
"""Adam columns: the decay rates, epsilon and the weight decay. The GPU
kernels in `ember.kernels.gpu.train` read a row in this order."""
comptime _BETA2 = 2
comptime _EPS = 3
comptime _WEIGHT_DECAY = 4
comptime _ADAM_KEEP1 = 5
"""The Adam columns of 1 - beta1 and 1 - beta2, the weights of the
gradient in the averages. They are computed on the host from the Float64
betas and rounded once, as torch rounds `1 - beta` from a Python float."""
comptime _ADAM_KEEP2 = 6
comptime _ADAM_EXACT = 5
"""Adam's Float64 settings per group: lr, beta1, beta2, eps and
weight_decay, in the order of the first device columns. Its bias
corrections, step size and decoupled decay factor come from these, in
Float64, as torch computes them in Python."""
comptime _MOMENTUM = 1
"""SGD columns: momentum, dampening and the weight decay, after the
learning rate. SGD has one flag per group, nesterov."""
comptime _DAMPENING = 2
comptime _SGD_WEIGHT_DECAY = 3
comptime _SGD_KEEP = 4
"""The SGD column of 1 - dampening, the coefficient of the gradient in the
momentum buffer. It is computed on the host from the most precise
dampening available and rounded once, as torch rounds `1 - dampening`
from a Python float, so the kernels need no subtraction."""
comptime _ALPHA = 1
"""RMSprop columns: the decay rate of the mean square, epsilon, the weight
decay, the momentum and 1 - alpha, after the learning rate. RMSprop has
one flag per group, centered."""
comptime _RMS_EPS = 2
comptime _RMS_WEIGHT_DECAY = 3
comptime _RMS_MOMENTUM = 4
comptime _RMS_KEEP = 5
"""The RMSprop column of 1 - alpha, the coefficient of the squared
gradient in the mean square and of the gradient in its mean, computed on
the host and rounded once, as `_SGD_KEEP`."""
comptime _LR_DECAY = 1
"""Adagrad columns: the learning rate decay, the weight decay and epsilon,
after the learning rate, in torch's order. Adagrad has no flags and one
host setting per group, initial_accumulator_value."""
comptime _ADAGRAD_WEIGHT_DECAY = 2
comptime _ADAGRAD_EPS = 3
comptime _ADAGRAD_EXACT = 2
"""Adagrad's Float64 settings per group: lr and lr_decay, from which each
step computes `lr / (1 + (step - 1) * lr_decay)` in Float64, as torch does
in Python."""

comptime _Kinds = OptimizerState[DType.float32]
"""The kind codes, for functions without a parameter type."""


struct AdamGroup[dtype: DType](Copyable, Movable):
    """The settings of one group of `Adam` parameters.

    The defaults are those of `torch.optim.Adam`.

    Parameters:
        dtype: The element type of the settings: `Adam.state_dtype`.
    """

    var lr: Scalar[Self.dtype]
    """The learning rate."""
    var beta1: Scalar[Self.dtype]
    """The decay rate of the mean of the gradient."""
    var beta2: Scalar[Self.dtype]
    """The decay rate of the mean of the squared gradient."""
    var eps: Scalar[Self.dtype]
    """The term added to the denominator."""
    var weight_decay: Scalar[Self.dtype]
    """The weight decay factor, 0 for none."""
    var decoupled_weight_decay: Bool
    """Whether the decay scales the parameter, as AdamW does, instead of
    adding `weight_decay * param` to the gradient. It can change until the
    first step and is fixed after it."""

    def __init__(
        out self,
        *,
        lr: Scalar[Self.dtype] = 1e-3,
        beta1: Scalar[Self.dtype] = 0.9,
        beta2: Scalar[Self.dtype] = 0.999,
        eps: Scalar[Self.dtype] = 1e-8,
        weight_decay: Scalar[Self.dtype] = 0,
        decoupled_weight_decay: Bool = False,
    ):
        """Create group settings.

        Args:
            lr: The learning rate.
            beta1: The decay rate of the mean of the gradient.
            beta2: The decay rate of the mean of the squared gradient.
            eps: The term added to the denominator.
            weight_decay: The weight decay factor.
            decoupled_weight_decay: Whether to decay the parameter instead
                of the gradient.
        """
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.weight_decay = weight_decay
        self.decoupled_weight_decay = decoupled_weight_decay

    def _exact(self) -> List[Float64]:
        return [
            Float64(self.lr),
            Float64(self.beta1),
            Float64(self.beta2),
            Float64(self.eps),
            Float64(self.weight_decay),
        ]

    def _row(self) -> List[Scalar[Self.dtype]]:
        return _adam_row[Self.dtype](self._exact(), 0)


def _adam_row[S: DType](exact: List[Float64], first: Int) -> List[Scalar[S]]:
    """The device settings of an Adam group from its Float64 settings at
    `first`: each rounded once, then 1 - beta1 and 1 - beta2 computed in
    Float64 and rounded once."""
    var row = List[Scalar[S]]()
    for c in range(_ADAM_EXACT):
        row.append(Scalar[S](exact[first + c]))
    row.append(Scalar[S](1 - exact[first + _BETA1]))
    row.append(Scalar[S](1 - exact[first + _BETA2]))
    return row^


struct SGDGroup[dtype: DType](Copyable, Movable):
    """The settings of one group of `SGD` parameters.

    The defaults are those of `torch.optim.SGD`.

    Parameters:
        dtype: The element type of the settings: `SGD.state_dtype`.
    """

    var lr: Scalar[Self.dtype]
    """The learning rate."""
    var momentum: Scalar[Self.dtype]
    """The momentum factor, 0 for none. Whether it is 0 can change until
    the first step and is fixed after it."""
    var dampening: Scalar[Self.dtype]
    """The dampening of the gradient in the momentum buffer."""
    var weight_decay: Scalar[Self.dtype]
    """The weight decay factor, 0 for none."""
    var nesterov: Bool
    """Whether to use Nesterov momentum, which needs a momentum and zero
    dampening. It can change until the first step and is fixed after it."""

    def __init__(
        out self,
        *,
        lr: Scalar[Self.dtype],
        momentum: Scalar[Self.dtype] = 0,
        dampening: Scalar[Self.dtype] = 0,
        weight_decay: Scalar[Self.dtype] = 0,
        nesterov: Bool = False,
    ):
        """Create group settings.

        Args:
            lr: The learning rate.
            momentum: The momentum factor.
            dampening: The dampening of the gradient in the momentum buffer.
            weight_decay: The weight decay factor.
            nesterov: Whether to use Nesterov momentum.
        """
        self.lr = lr
        self.momentum = momentum
        self.dampening = dampening
        self.weight_decay = weight_decay
        self.nesterov = nesterov

    def _row(self) -> List[Scalar[Self.dtype]]:
        return [
            self.lr,
            self.momentum,
            self.dampening,
            self.weight_decay,
            Scalar[Self.dtype](1 - Float64(self.dampening)),
        ]


struct RMSpropGroup[dtype: DType](Copyable, Movable):
    """The settings of one group of `RMSprop` parameters.

    The defaults are those of `torch.optim.RMSprop`.

    Parameters:
        dtype: The element type of the settings: `RMSprop.state_dtype`.
    """

    var lr: Scalar[Self.dtype]
    """The learning rate."""
    var alpha: Scalar[Self.dtype]
    """The decay rate of the mean of the squared gradient."""
    var eps: Scalar[Self.dtype]
    """The term added to the denominator."""
    var weight_decay: Scalar[Self.dtype]
    """The weight decay factor, 0 for none."""
    var momentum: Scalar[Self.dtype]
    """The momentum factor, 0 for none. Whether it is 0 can change until
    the first step and is fixed after it."""
    var centered: Bool
    """Whether to divide by the variance of the gradient, estimated with
    its running mean, instead of its mean square. It can change until the
    first step and is fixed after it."""

    def __init__(
        out self,
        *,
        lr: Scalar[Self.dtype] = 1e-2,
        alpha: Scalar[Self.dtype] = 0.99,
        eps: Scalar[Self.dtype] = 1e-8,
        weight_decay: Scalar[Self.dtype] = 0,
        momentum: Scalar[Self.dtype] = 0,
        centered: Bool = False,
    ):
        """Create group settings.

        Args:
            lr: The learning rate.
            alpha: The decay rate of the mean of the squared gradient.
            eps: The term added to the denominator.
            weight_decay: The weight decay factor.
            momentum: The momentum factor.
            centered: Whether to use the centered variance.
        """
        self.lr = lr
        self.alpha = alpha
        self.eps = eps
        self.weight_decay = weight_decay
        self.momentum = momentum
        self.centered = centered

    def _row(self) -> List[Scalar[Self.dtype]]:
        return [
            self.lr,
            self.alpha,
            self.eps,
            self.weight_decay,
            self.momentum,
            Scalar[Self.dtype](1 - Float64(self.alpha)),
        ]


struct AdagradGroup[dtype: DType](Copyable, Movable):
    """The settings of one group of `Adagrad` parameters.

    The defaults are those of `torch.optim.Adagrad`.

    Parameters:
        dtype: The element type of the settings: `Adagrad.state_dtype`.
    """

    var lr: Scalar[Self.dtype]
    """The learning rate."""
    var lr_decay: Scalar[Self.dtype]
    """The learning rate decay: step t uses `lr / (1 + (t - 1) * lr_decay)`."""
    var weight_decay: Scalar[Self.dtype]
    """The weight decay factor, 0 for none."""
    var eps: Scalar[Self.dtype]
    """The term added to the denominator."""
    var initial_accumulator_value: Scalar[Self.dtype]
    """The starting value of each element of `sum`. It can change until the
    first step and is fixed after it."""

    def __init__(
        out self,
        *,
        lr: Scalar[Self.dtype] = 1e-2,
        lr_decay: Scalar[Self.dtype] = 0,
        weight_decay: Scalar[Self.dtype] = 0,
        eps: Scalar[Self.dtype] = 1e-10,
        initial_accumulator_value: Scalar[Self.dtype] = 0,
    ):
        """Create group settings.

        Args:
            lr: The learning rate.
            lr_decay: The learning rate decay.
            weight_decay: The weight decay factor.
            eps: The term added to the denominator.
            initial_accumulator_value: The starting value of `sum`.
        """
        self.lr = lr
        self.lr_decay = lr_decay
        self.weight_decay = weight_decay
        self.eps = eps
        self.initial_accumulator_value = initial_accumulator_value

    def _row(self) -> List[Scalar[Self.dtype]]:
        return [self.lr, self.lr_decay, self.weight_decay, self.eps]

    def _host(self) -> List[Scalar[Self.dtype]]:
        return [self.initial_accumulator_value]

    def _exact(self) -> List[Float64]:
        return [Float64(self.lr), Float64(self.lr_decay)]


def _layout(kind: Int) raises -> Tuple[Int, Int, Int]:
    """The numbers of device settings, flags and host settings per group of
    an optimizer kind.

    Device settings form the table that the GPU kernels read when they run.
    Flags select a kernel variant and host settings are only used when
    buffers are allocated, as Adagrad's `initial_accumulator_value`. Both
    are structural: they can change until the first step.
    """
    if kind == _Kinds.SGD:
        return (5, 1, 0)
    if kind == _Kinds.ADAM:
        return (7, 1, 0)
    if kind == _Kinds.RMSPROP:
        return (6, 1, 0)
    if kind == _Kinds.ADAGRAD:
        return (4, 0, 1)
    raise Error("unsupported optimizer kind ", kind)


def _exact_columns(kind: Int) -> Int:
    """The Float64 settings per group of a kind: `_ADAM_EXACT` for Adam,
    `_ADAGRAD_EXACT` for Adagrad, none for the others."""
    if kind == _Kinds.ADAM:
        return _ADAM_EXACT
    if kind == _Kinds.ADAGRAD:
        return _ADAGRAD_EXACT
    return 0


def _zero_columns(kind: Int) -> List[Int]:
    """The device settings of a kind for which zero or nonzero is
    structural, as SGD's and RMSprop's momentum. Adam has none."""
    if kind == _Kinds.SGD:
        return [_MOMENTUM]
    if kind == _Kinds.RMSPROP:
        return [_RMS_MOMENTUM]
    return []


def _buffer_names(kind: Int) -> List[String]:
    """The names of the per-parameter buffers of a kind, in state order.

    SGD adds `momentum_buffer` with momentum. RMSprop has `square_avg`,
    `momentum_buffer` with momentum and `grad_avg` when centered. Adagrad
    has `sum`.
    """
    if kind == _Kinds.ADAM:
        return ["exp_avg", "exp_avg_sq"]
    if kind == _Kinds.SGD:
        return ["momentum_buffer"]
    if kind == _Kinds.RMSPROP:
        return ["square_avg", "momentum_buffer", "grad_avg"]
    if kind == _Kinds.ADAGRAD:
        return ["sum"]
    return []


def _has_buffer[
    S: DType
](kind: Int, buffer: Int, row: List[Scalar[S]], flags: List[Bool]) -> Bool:
    """Whether the parameters of a group with these settings hold buffer
    `buffer` of `_buffer_names(kind)`.

    Every Adam parameter holds both. Optional buffers, as SGD's
    `momentum_buffer` only in groups with momentum, are decided here.
    """
    if kind == _Kinds.SGD:
        return row[_MOMENTUM] != 0
    if kind == _Kinds.RMSPROP:
        if buffer == 1:
            return row[_RMS_MOMENTUM] != 0
        if buffer == 2:
            return flags[0]
    return True


def _counts_steps[
    S: DType
](kind: Int, row: List[Scalar[S]], flags: List[Bool]) -> Bool:
    """Whether the parameters of a group with these settings count steps.

    Adam counts each parameter's steps with a gradient. SGD counts only in
    groups with momentum, where step 0 means that the momentum buffer has
    not started; elsewhere its steps stay 0.
    """
    if kind == _Kinds.SGD:
        return row[_MOMENTUM] != 0
    return True


def _nonnegative(kind: Int, buffer: Int) -> Bool:
    """Whether buffer `buffer` of a kind holds squares, which cannot be
    negative: Adam's `exp_avg_sq`, RMSprop's `square_avg` and Adagrad's
    `sum`."""
    return (
        (kind == _Kinds.ADAM and buffer == 1)
        or (kind == _Kinds.RMSPROP and buffer == 0)
        or kind == _Kinds.ADAGRAD
    )


def _part[T: Copyable](values: List[T], first: Int, count: Int) -> List[T]:
    var out = List[T]()
    for i in range(first, first + count):
        out.append(values[i].copy())
    return out^


def _check_settings[
    S: DType
](kind: Int, values: List[Scalar[S]], first: Int) raises:
    """Raise unless the settings row of one group, at `first`, is valid."""
    var lr = values[first + _LR]
    if not (lr >= 0) or isinf(lr):
        raise Error("invalid learning rate")
    if kind == _Kinds.ADAM:
        var beta1 = values[first + _BETA1]
        var beta2 = values[first + _BETA2]
        var eps = values[first + _EPS]
        var decay = values[first + _WEIGHT_DECAY]
        # A beta just below 1 rounds to 1 in float32; `_check_exact`
        # requires the Float64 beta below 1.
        if not (beta1 >= 0 and beta1 <= 1 and beta2 >= 0 and beta2 <= 1):
            raise Error("Adam: expected betas in [0, 1)")
        if not (eps > 0) or isinf(eps):
            raise Error("Adam: expected a finite positive epsilon")
        if not (decay >= 0) or isinf(decay):
            raise Error("Adam: expected a finite nonnegative weight decay")
    if kind == _Kinds.SGD:
        var momentum = values[first + _MOMENTUM]
        var dampening = values[first + _DAMPENING]
        var decay = values[first + _SGD_WEIGHT_DECAY]
        if not (momentum >= 0) or isinf(momentum):
            raise Error("SGD: expected a finite nonnegative momentum")
        if isnan(dampening) or isinf(dampening):
            raise Error("SGD: expected a finite dampening")
        if not (decay >= 0) or isinf(decay):
            raise Error("SGD: expected a finite nonnegative weight decay")
        if not _keep_matches(dampening, values[first + _SGD_KEEP]):
            raise Error("SGD: expected the coefficient 1 - dampening")
    if kind == _Kinds.RMSPROP:
        for c in [_ALPHA, _RMS_EPS, _RMS_WEIGHT_DECAY, _RMS_MOMENTUM]:
            var x = values[first + c]
            if not (x >= 0) or isinf(x):
                raise Error(
                    "RMSprop: expected a finite nonnegative alpha, epsilon,"
                    " weight decay and momentum"
                )
        if not _keep_matches(values[first + _ALPHA], values[first + _RMS_KEEP]):
            raise Error("RMSprop: expected the coefficient 1 - alpha")
    if kind == _Kinds.ADAGRAD:
        for c in [_LR_DECAY, _ADAGRAD_WEIGHT_DECAY, _ADAGRAD_EPS]:
            var x = values[first + c]
            if not (x >= 0) or isinf(x):
                raise Error(
                    "Adagrad: expected a finite nonnegative lr_decay, weight"
                    " decay and epsilon"
                )


def _check_host[S: DType](kind: Int, host: List[Scalar[S]], at: Int) raises:
    """Raise unless the host settings of one group, at `at`, are valid:
    Adagrad's initial_accumulator_value is finite and nonnegative."""
    if kind == _Kinds.ADAGRAD:
        var x = host[at]
        if not (x >= 0) or isinf(x):
            raise Error(
                "Adagrad: expected a finite nonnegative"
                " initial_accumulator_value"
            )


def _check_exact[
    S: DType
](
    kind: Int,
    values: List[Scalar[S]],
    first: Int,
    exact: List[Float64],
    at: Int,
    flags: List[Bool],
    flag_at: Int,
) raises:
    """Raise unless the Float64 settings of one group, at `at`, are valid
    and give its settings row at `first`: each rounds to its column, and
    Adam's 1 - beta columns are 1 - beta in Float64, rounded once.

    The scalars that Adam derives from them must also be finite in `S`.
    The step size `lr / (1 - beta1**t)` is largest at t = 1: `beta1**t`
    is at most beta1 for t >= 1, also after rounding, so the rounded
    `1 - beta1**t` is at least `1 - beta1`. With decoupled decay (flag
    `flag_at`), so must `1 - lr * weight_decay` be. The checks above
    bound the others: 1 - beta lies in [2**-53, 1] and the square root of
    `1 - beta2**t` in [2**-27, 1].

    Adagrad's lr and lr_decay must be finite and nonnegative and round to
    their columns. Its step rate `lr / (1 + (t - 1) * lr_decay)` is at
    most lr, so it needs no further bound.
    """
    if kind == _Kinds.ADAGRAD:
        var lr = exact[at + _LR]
        var lr_decay = exact[at + _LR_DECAY]
        if not (lr >= 0) or isinf(lr):
            raise Error("invalid learning rate")
        if not (lr_decay >= 0) or isinf(lr_decay):
            raise Error("Adagrad: expected a finite nonnegative lr_decay")
        for c in range(_ADAGRAD_EXACT):
            if values[first + c] != Scalar[S](exact[at + c]):
                raise Error(
                    "Adagrad: settings that differ from their Float64 values"
                )
        return
    if kind != _Kinds.ADAM:
        return
    var lr = exact[at + _LR]
    var beta1 = exact[at + _BETA1]
    var beta2 = exact[at + _BETA2]
    var eps = exact[at + _EPS]
    var decay = exact[at + _WEIGHT_DECAY]
    if not (lr >= 0) or isinf(lr):
        raise Error("invalid learning rate")
    if not (beta1 >= 0 and beta1 < 1 and beta2 >= 0 and beta2 < 1):
        raise Error("Adam: expected betas in [0, 1)")
    if not (eps > 0) or isinf(eps):
        raise Error("Adam: expected a finite positive epsilon")
    # The kernels skip the decay where the stored decay is 0, as torch
    # skips it where the Python float is 0.
    if (
        not (decay >= 0)
        or isinf(decay)
        or (decay == 0) != (Scalar[S](decay) == 0)
    ):
        raise Error("Adam: expected a finite nonnegative weight decay")
    var row = _adam_row[S](exact, at)
    for c in range(len(row)):
        if values[first + c] != row[c]:
            raise Error("Adam: settings that differ from their Float64 values")
    # As the step computes them, in Float64 and rounded once to `S`.
    var step_size = Scalar[S](lr / (1 - beta1))
    if isinf(step_size) or isnan(step_size):
        raise Error("Adam: lr / (1 - beta1) overflows the state type")
    if flags[flag_at]:
        var factor = Scalar[S](1 - _mul_rn(lr, decay))
        if isinf(factor) or isnan(factor):
            raise Error("Adam: 1 - lr * weight_decay overflows the state type")


def _next_up32(x: Float32) -> Float32:
    """The next float32 above a finite `x`; infinity above the largest."""
    if x == 0:
        return bitcast[DType.float32](UInt32(1))
    var bits = bitcast[DType.uint32](x)
    return bitcast[DType.float32](bits + 1 if x > 0 else bits - 1)


def _next_up64(x: Float64) -> Float64:
    """The next float64 above a finite nonzero `x`."""
    var bits = bitcast[DType.uint64](x)
    return bitcast[DType.float64](bits + 1 if x > 0 else bits - 1)


def _dampening_range(d: Float32) -> Tuple[Float64, Float64]:
    """The smallest and the largest float64 that round to the finite
    float32 `d`.

    The bounds start at the midpoints between `d` and its neighbours,
    which are exact in float64. A midpoint that rounds to the neighbour
    (ties to even) moves one float64 step towards `d`. Beyond the largest
    float32 the neighbour is 2^128, where rounding gives infinity.
    """
    comptime top = Float64(2.0) ** 128
    var x = Float64(d)
    var up = top if isinf(_next_up32(d)) else Float64(_next_up32(d))
    var down = -top if isinf(-_next_up32(-d)) else Float64(-_next_up32(-d))
    var hi = (x + up) / 2
    var lo = (x + down) / 2
    if Float32(hi) != d:
        hi = -_next_up64(-hi)
    if Float32(lo) != d:
        lo = _next_up64(lo)
    return (lo, hi)


def _rounding_range(k: Float32) -> Tuple[Float64, Float64]:
    """The smallest and the largest float64 that round to the finite
    float32 `k`, keeping the sign of a zero: +0 comes from [+0, 2^-150]
    and -0 from [-2^-150, -0]."""
    if k != 0:
        return _dampening_range(k)
    var half = bitcast[DType.float64](UInt64(1023 - 150) << 52)
    if bitcast[DType.uint32](k) >> 31:
        return (-half, bitcast[DType.float64](UInt64(1) << 63))
    return (Float64(0), half)


@always_inline
def _key(x: Float64) -> Int:
    """An integer that orders finite float64 values as numbers, with
    -0 just below +0, and consecutive values as consecutive integers."""
    var bits = bitcast[DType.uint64](x)
    if bits >> 63 == 0:
        return Int(bits)
    return -Int(bits & 0x7FFFFFFFFFFFFFFF) - 1


@always_inline
def _from_key(key: Int) -> Float64:
    """The float64 of a `_key`."""
    if key >= 0:
        return bitcast[DType.float64](UInt64(key))
    return bitcast[DType.float64](UInt64(-(key + 1)) | (UInt64(1) << 63))


def _keep_matches[S: DType](dampening: Scalar[S], keep: Scalar[S]) -> Bool:
    """Whether `keep` is 1 - dampening as the optimizers compute it, or
    1 - x for another setting x stored the same way, as RMSprop's alpha.

    The settings hold dampening and 1 - dampening in `S`. 1 - dampening is
    computed in float64 from the most precise dampening available and
    rounded once, as torch does: from a Python float, a float32 dampening
    may round to the stored one but give another coefficient. So for
    float32 settings, `keep` must be Float32(1 - D), with 1 - D in float64,
    for some float64 D that rounds to the stored dampening. Float64
    settings hold the dampening itself.

    1 - D takes only some float64 values, so the check is exact: it
    intersects the float64 values that round to `keep` with the range of
    1 - D, then finds by bisection the largest D whose 1 - D is at least
    the low end, which gives the smallest attainable 1 - D there.
    """
    comptime if S == DType.float64:
        return Float64(keep) == 1 - Float64(dampening)
    else:
        comptime assert S == DType.float32, "settings are float32 or float64"
        var k = Float32(keep)
        if isnan(k) or isinf(k):
            return False
        var d = _dampening_range(Float32(dampening))
        var c = _rounding_range(k)
        # 1 - D falls as D grows, and is never -0.
        var low = max(_key(c[0]), _key(1 - d[1]))
        var high = min(_key(c[1]), _key(1 - d[0]))
        if low > high:
            return False
        # The keys of D stay within one float32 of rounding, so their
        # differences fit. 1 - d[0] >= low, so the search starts valid.
        var lo = _key(d[0])
        var hi = _key(d[1])
        while lo < hi:
            var mid = hi - (hi - lo) // 2
            if _key(1 - _from_key(mid)) >= low:
                lo = mid
            else:
                hi = mid - 1
        return _key(1 - _from_key(lo)) <= high


def _check_flags[
    S: DType
](
    kind: Int, values: List[Scalar[S]], first: Int, flags: List[Bool], at: Int
) raises:
    """Raise unless the flags of one group, at `at`, suit its settings row
    at `first`: SGD's nesterov needs a momentum and zero dampening."""
    if kind == _Kinds.SGD and flags[at]:
        if not (
            values[first + _MOMENTUM] > 0 and values[first + _DAMPENING] == 0
        ):
            raise Error(
                "SGD: Nesterov momentum requires a momentum and zero dampening"
            )


struct OptimizerState[dtype: DType](Movable):
    """Optimizer settings and independent CPU buffers in parameter order.

    The settings form a table with one row per group. Column 0 is the
    learning rate. Adam adds beta1, beta2, eps, weight_decay, 1 - beta1 and
    1 - beta2, which the kernels use, and one flag per group,
    decoupled_weight_decay; `exact` holds its first five settings in
    Float64. SGD adds momentum, dampening,
    weight_decay and 1 - dampening, which the kernels use, and one flag per
    group, nesterov. RMSprop adds alpha, eps, weight_decay, momentum and
    1 - alpha, and one flag per group, centered. Adagrad adds lr_decay,
    weight_decay and eps, one host setting per group,
    initial_accumulator_value, and holds lr and lr_decay in Float64 in
    `exact`. Each parameter has a step count and the buffers of its kind
    that its group needs, by name.

    Parameters:
        dtype: The parameter type. Half precision uses float32 state.
    """

    comptime SGD = 0
    """The kind of `SGD` state."""
    comptime ADAM = 1
    """The kind of `Adam` state, with or without decoupled weight decay."""
    comptime RMSPROP = 2
    """The kind of `RMSprop` state."""
    comptime ADAGRAD = 3
    """The kind of `Adagrad` state."""

    comptime S = DType.float64 if Self.dtype == DType.float64 else DType.float32
    """Storage type of the settings and buffers."""

    var kind: Int
    """One of `SGD`, `ADAM`, `RMSPROP` and `ADAGRAD`."""
    var group_sizes: List[Int]
    """Ordered group sizes, one entry for an optimizer without groups."""
    var settings: List[Scalar[Self.S]]
    """Row-major settings, one row per group, the learning rate first."""
    var flags: List[Bool]
    """Row-major flags per group: Adam's decoupled_weight_decay, SGD's
    nesterov or RMSprop's centered. Adagrad has none."""
    var host: List[Scalar[Self.S]]
    """Row-major settings per group that only allocation uses: Adagrad's
    initial_accumulator_value. The other kinds have none."""
    var exact: List[Float64]
    """Row-major Float64 settings per group, as the caller gave them, from
    which Adam computes its scalars as torch does in Python: lr, beta1,
    beta2, eps and weight_decay. Adagrad computes its step's learning rate
    from lr and lr_decay the same way. Each must round to its column of
    `settings`. Empty for the other kinds."""
    var shapes: List[List[Int]]
    """Expected parameter shapes in order."""
    var steps: List[Int]
    """The completed steps of each parameter. SGD counts only in groups
    with momentum, where 0 means that the momentum buffer has not
    started; its other steps are 0."""
    var names: List[String]
    """The names of the buffers of the kind, as torch names them."""
    var buffers: List[List[Optional[Tensor[Self.S]]]]
    """`buffers[k][i]` is buffer `names[k]` of parameter `i`, or None if
    the parameter's group does not need it."""
    var master: List[Tensor[Self.S]]
    """Full precision master weights for low precision parameters."""

    def __init__(
        out self,
        params: List[ParamRef[Self.dtype]],
        *,
        kind: Int,
    ) raises:
        """Create a snapshot header with one group, without settings or
        buffers, and with every step 0.

        Args:
            params: The ordered parameter references.
            kind: `SGD`, `ADAM`, `RMSPROP` or `ADAGRAD`.

        Raises:
            If called during capture or for an unsupported kind.
        """
        if is_recording():
            raise Error("optimizer state requires a step boundary")
        _ = _layout(kind)
        self.kind = kind
        self.group_sizes = [len(params)]
        self.settings = List[Scalar[Self.S]]()
        self.flags = List[Bool]()
        self.host = List[Scalar[Self.S]]()
        self.exact = List[Float64]()
        self.shapes = List[List[Int]]()
        for p in params:
            self.shapes.append(p.shape())
        self.steps = List[Int](length=len(params), fill=0)
        self.names = _buffer_names(kind)
        self.buffers = List[List[Optional[Tensor[Self.S]]]]()
        for _ in range(len(self.names)):
            var column = List[Optional[Tensor[Self.S]]]()
            for _ in range(len(params)):
                column.append(None)
            self.buffers.append(column^)
        self.master = List[Tensor[Self.S]]()

    def groups(self) -> Int:
        """The number of groups.

        Returns:
            The length of `group_sizes`.
        """
        return len(self.group_sizes)

    def adam_group(self, index: Int) raises -> AdamGroup[Self.S]:
        """The settings of one group of Adam state.

        Args:
            index: Zero-based group index.

        Returns:
            A copy of the group's settings.

        Raises:
            For other kinds, an invalid index or a short settings table.
        """
        comptime columns = 7
        if (
            self.kind != Self.ADAM
            or index < 0
            or index >= self.groups()
            or len(self.settings) < (index + 1) * columns
            or len(self.flags) <= index
        ):
            raise Error("optimizer state: not an Adam group")
        var first = index * columns
        return AdamGroup[Self.S](
            lr=self.settings[first + _LR],
            beta1=self.settings[first + _BETA1],
            beta2=self.settings[first + _BETA2],
            eps=self.settings[first + _EPS],
            weight_decay=self.settings[first + _WEIGHT_DECAY],
            decoupled_weight_decay=self.flags[index],
        )

    def sgd_group(self, index: Int) raises -> SGDGroup[Self.S]:
        """The settings of one group of SGD state.

        Args:
            index: Zero-based group index.

        Returns:
            A copy of the group's settings.

        Raises:
            For other kinds, an invalid index or a short settings table.
        """
        comptime columns = 5
        if (
            self.kind != Self.SGD
            or index < 0
            or index >= self.groups()
            or len(self.settings) < (index + 1) * columns
            or len(self.flags) <= index
        ):
            raise Error("optimizer state: not an SGD group")
        var first = index * columns
        return SGDGroup[Self.S](
            lr=self.settings[first + _LR],
            momentum=self.settings[first + _MOMENTUM],
            dampening=self.settings[first + _DAMPENING],
            weight_decay=self.settings[first + _SGD_WEIGHT_DECAY],
            nesterov=self.flags[index],
        )

    def rmsprop_group(self, index: Int) raises -> RMSpropGroup[Self.S]:
        """The settings of one group of RMSprop state.

        Args:
            index: Zero-based group index.

        Returns:
            A copy of the group's settings.

        Raises:
            For other kinds, an invalid index or a short settings table.
        """
        comptime columns = 6
        if (
            self.kind != Self.RMSPROP
            or index < 0
            or index >= self.groups()
            or len(self.settings) < (index + 1) * columns
            or len(self.flags) <= index
        ):
            raise Error("optimizer state: not an RMSprop group")
        var first = index * columns
        return RMSpropGroup[Self.S](
            lr=self.settings[first + _LR],
            alpha=self.settings[first + _ALPHA],
            eps=self.settings[first + _RMS_EPS],
            weight_decay=self.settings[first + _RMS_WEIGHT_DECAY],
            momentum=self.settings[first + _RMS_MOMENTUM],
            centered=self.flags[index],
        )

    def adagrad_group(self, index: Int) raises -> AdagradGroup[Self.S]:
        """The settings of one group of Adagrad state.

        Args:
            index: Zero-based group index.

        Returns:
            A copy of the group's settings, rounded to `S`. `exact` holds
            lr and lr_decay in Float64.

        Raises:
            For other kinds, an invalid index or a short settings table.
        """
        comptime columns = 4
        if (
            self.kind != Self.ADAGRAD
            or index < 0
            or index >= self.groups()
            or len(self.settings) < (index + 1) * columns
            or len(self.host) <= index
        ):
            raise Error("optimizer state: not an Adagrad group")
        var first = index * columns
        return AdagradGroup[Self.S](
            lr=self.settings[first + _LR],
            lr_decay=self.settings[first + _LR_DECAY],
            weight_decay=self.settings[first + _ADAGRAD_WEIGHT_DECAY],
            eps=self.settings[first + _ADAGRAD_EPS],
            initial_accumulator_value=self.host[index],
        )

    def _buffer_index(self, name: String) raises -> Int:
        for k in range(len(self.names)):
            if self.names[k] == name:
                return k
        raise Error("optimizer state: no buffer ", name)

    def has_buffer(self, name: String, index: Int) raises -> Bool:
        """Whether a parameter holds a buffer.

        Args:
            name: The buffer, for example "exp_avg".
            index: The parameter.

        Returns:
            True if the buffer is present.

        Raises:
            For a name that the kind does not have or an invalid index.
        """
        var k = self._buffer_index(name)
        if index < 0 or index >= len(self.buffers[k]):
            raise Error("optimizer state: invalid parameter index")
        return Bool(self.buffers[k][index])

    def buffer(self, name: String, index: Int) raises -> Tensor[Self.S]:
        """A buffer of a parameter.

        Args:
            name: The buffer, for example "exp_avg".
            index: The parameter.

        Returns:
            A view that shares the memory of the buffer in the state.

        Raises:
            For an unknown name, an invalid index or an absent buffer.
        """
        if not self.has_buffer(name, index):
            raise Error("optimizer state: ", name, " is absent")
        return self.buffers[self._buffer_index(name)][index].value().view()

    def set_buffer(
        mut self, name: String, index: Int, var tensor: Tensor[Self.S]
    ) raises:
        """Store a buffer of a parameter.

        Args:
            name: The buffer, for example "exp_avg".
            index: The parameter.
            tensor: The values, owned by the state from now on.

        Raises:
            For an unknown name or an invalid index.
        """
        var k = self._buffer_index(name)
        if index < 0 or index >= len(self.buffers[k]):
            raise Error("optimizer state: invalid parameter index")
        self.buffers[k][index] = tensor^

    def _check(self, params: List[ParamRef[Self.dtype]], *, kind: Int) raises:
        """Raise unless the state is complete and valid for `params` of
        `kind`. Nothing is changed."""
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
            or len(self.host) != groups * layout[2]
            or len(self.exact) != groups * _exact_columns(kind)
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
                _check_flags(
                    kind,
                    self.settings,
                    g * layout[0],
                    self.flags,
                    g * layout[1],
                )
                _check_exact(
                    kind,
                    self.settings,
                    g * layout[0],
                    self.exact,
                    g * _exact_columns(kind),
                    self.flags,
                    g * layout[1],
                )
                _check_host(kind, self.host, g * layout[2])
            except e:
                raise Error("optimizer state: ", e)
        for i in range(n):
            if self.shapes[i] != params[i].shape():
                raise Error("optimizer state: parameter shape mismatch")
        if len(self.steps) != n:
            raise Error("optimizer state: wrong step count")
        if self.names != _buffer_names(kind) or len(self.buffers) != len(
            self.names
        ):
            raise Error("optimizer state: wrong buffers")
        for column in self.buffers:
            if len(column) != n:
                raise Error("optimizer state: wrong buffer count")
        var i = 0
        for g in range(groups):
            var row = _part(self.settings, g * layout[0], layout[0])
            var flags = _part(self.flags, g * layout[1], layout[1])
            var counts = _counts_steps(kind, row, flags)
            for _ in range(self.group_sizes[g]):
                var s = self.steps[i]
                if s < 0 or s >= 1 << 53 or (s != 0 and not counts):
                    raise Error("optimizer state: invalid step count")
                for k in range(len(self.names)):
                    ref buf = self.buffers[k][i]
                    if Bool(buf) != _has_buffer(kind, k, row, flags):
                        raise Error("optimizer state: wrong buffers")
                    if buf:
                        self._validate(
                            buf.value(), i, nonnegative=_nonnegative(kind, k)
                        )
                        # An SGD momentum buffer starts at the first step,
                        # so it is zero before.
                        if kind == _Kinds.SGD and s == 0:
                            ref t = buf.value()
                            for j in range(t.size):
                                if t.unsafe_ptr().unsafe_load(j) != 0:
                                    raise Error(
                                        "optimizer state: momentum buffer"
                                        " before the first step"
                                    )
                i += 1
        if len(self.master) != (n if Self.dtype != Self.S else 0):
            raise Error("optimizer state: wrong buffer count")
        for j in range(len(self.master)):
            self._validate(self.master[j], j)

    def _validate(
        self, buf: Tensor[Self.S], index: Int, *, nonnegative: Bool = False
    ) raises:
        if (
            buf.shape() != self.shapes[index]
            or not buf.device().is_cpu()
            or not buf.is_contiguous()
        ):
            raise Error(
                "optimizer state: invalid buffer shape, device or layout"
            )
        for j in range(buf.size):
            var x = buf.unsafe_ptr().unsafe_load(j)
            if isnan(x) or isinf(x) or (nonnegative and x < 0):
                raise Error("optimizer state: invalid buffer value")


def _independent[
    dtype: DType
](t: Tensor[dtype], device: Device) raises -> Tensor[dtype]:
    if t.device() == device:
        return t.clone()
    return t.to(device)


@fieldwise_init
struct _Rows[S: DType](Movable):
    """Complete proposed host mirrors. The live mirrors never hold a prefix
    of an update, even when a device write fails."""

    var values: List[Scalar[Self.S]]
    var flags: List[Bool]
    var host: List[Scalar[Self.S]]
    var exact: List[Float64]
    var rates: List[Float64]
    """Only for SGD and RMSprop. The other kinds use `exact`."""
    var mirror: Bool
    """Only a write to group zero supersedes a pending direct `lr` edit."""


comptime _OPTIM_TEST = get_defined_int["EMBER_OPTIM_TEST", 0]() == 1


struct _FillFailure(Movable):
    # Mojo cannot conditionally declare fields. Use zero bytes in stock
    # builds while retaining the tests' `_fail_after = n` syntax.
    var count: Array[Int, Int(_OPTIM_TEST)]

    @implicit
    def __init__(out self, n: Int):
        self.count = Array[Int, Int(_OPTIM_TEST)](fill=n)


struct _Groups[dtype: DType](Movable):
    """A fixed partition of the parameters into groups and their settings.

    Each group has a row of `columns` device values, the learning rate
    first, host flags and host values. Each participating GPU holds the
    device values as a [groups, columns] tensor that the kernels read when
    they run, so a change applies on the next eager step and the next
    replay of a captured graph. With `device_slots`, each GPU also holds
    the group index of every parameter as int32. Kinds with Float64
    settings (`_exact_columns`, Adam's and Adagrad's) keep them on the
    host and, as a [groups, exact_columns] tensor, on each GPU.

    The flags, the host values and whether the `_zero_columns` of the kind
    are zero are structural: they decide the kernel variant and which
    buffers exist. They can change until the first step (a step, a capture
    or a loaded state) and are fixed after it. `update` reports a
    structural change so that the optimizer can reallocate its buffers.
    """

    comptime S = OptimizerState[Self.dtype].S
    var kind: Int
    var columns: Int
    var sizes: List[Int]
    var values: List[Scalar[Self.S]]
    var flags: List[Bool]
    var host: List[Scalar[Self.S]]
    var exact: List[Float64]
    var exact_columns: Int
    var slots: List[Int]
    var buffers: List[Tensor[Self.S]]
    var exact_buffers: List[Tensor[DType.float64]]
    var slot_buffers: List[Tensor[DType.int32]]
    var device_slots: Bool
    var started: Bool
    var replay_guard: ArcPointer[_OptimizerGuard]
    var bases: List[Float64]
    var rates: List[Float64]
    var pending: Optional[_Rows[Self.S]]
    var pending_owner: Optional[ArcPointer[Int]]
    var _fail_after: _FillFailure
    """Test hook: fail after this many device fills, once."""

    def __init__(
        out self,
        params: List[ParamRef[Self.dtype]],
        kind: Int,
        sizes: List[Int],
        values: List[Scalar[Self.S]],
        flags: List[Bool],
        host: List[Scalar[Self.S]],
        *,
        device_slots: Bool = False,
        exact: List[Float64] = List[Float64](),
    ) raises:
        if is_recording():
            raise Error("configure optimizer outside graph capture")
        var layout = _layout(kind)
        var groups = len(sizes)
        var exact_columns = _exact_columns(kind)
        if (
            groups == 0
            or len(values) != groups * layout[0]
            or len(flags) != groups * layout[1]
            or len(host) != groups * layout[2]
            or len(exact) != groups * exact_columns
        ):
            raise Error("expected one row of settings per group")
        self.kind = kind
        self.columns = layout[0]
        self.sizes = sizes.copy()
        self.values = values.copy()
        self.flags = flags.copy()
        self.host = host.copy()
        self.exact = exact.copy()
        self.exact_columns = exact_columns
        self.slots = List[Int]()
        self.buffers = List[Tensor[Self.S]]()
        self.exact_buffers = List[Tensor[DType.float64]]()
        self.slot_buffers = List[Tensor[DType.int32]]()
        self.device_slots = device_slots
        self.started = False
        self.replay_guard = ArcPointer(_OptimizerGuard(0, 0))
        self.bases = List[Float64]()
        self.rates = List[Float64]()
        self.pending = None
        self.pending_owner = None
        self._fail_after = -1
        var remaining = len(params)
        for i in range(groups):
            if not exact_columns:
                self.rates.append(Float64(self.value(i, _LR)))
            if sizes[i] <= 0 or sizes[i] > remaining:
                raise Error("invalid group size")
            remaining -= sizes[i]
            _check_settings(kind, values, i * self.columns)
            _check_flags(kind, values, i * self.columns, flags, i * layout[1])
            _check_exact(
                kind,
                values,
                i * self.columns,
                exact,
                i * exact_columns,
                flags,
                i * layout[1],
            )
            _check_host(kind, host, i * layout[2])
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
            if exact_columns:
                var wide = Tensor[DType.float64]([groups, exact_columns])
                for j in range(len(exact)):
                    wide.store(j, exact[j])
                self.exact_buffers.append(wide.to(p.device()))
            if device_slots:
                var slots = Tensor[DType.int32]([len(params)])
                for j in range(len(params)):
                    slots.store(j, Int32(self.slots[j]))
                self.slot_buffers.append(slots.to(p.device()))

    def replace(mut self, var table: Self, *, restore: Bool = False):
        if not restore:
            table.bases = self.bases.copy()
        table.replay_guard = self.replay_guard
        self = table^
        self.replay_guard[].replaced()

    def begin_step(mut self) raises:
        _record_optimizer(self.replay_guard)
        self.started = True

    def writable(self) raises:
        self.replay_guard[].check()
        if is_recording():
            raise Error("change optimizer settings outside graph capture")

    def configurable(self, sizes: List[Int]) raises:
        self.writable()
        if (
            self.started
            or not len(sizes)
            or (len(self.bases) and self.sizes != sizes)
        ):
            raise Error(
                "configure nonempty groups before scheduling or stepping"
            )

    @always_inline
    def slot(self, i: Int) -> Int:
        return self.slots[i]

    def groups(self) -> Int:
        return len(self.sizes)

    @always_inline
    def value(self, group: Int, column: Int) -> Scalar[Self.S]:
        return self.values[group * self.columns + column]

    @always_inline
    def exact_value(self, group: Int, column: Int) -> Float64:
        return self.exact[group * self.exact_columns + column]

    def rate(self, index: Int) raises -> Float64:
        if index < 0 or index >= self.groups():
            raise Error("invalid optimizer group index")
        if self.exact_columns:
            return self.exact_value(index, _LR)
        return self.rates[index]

    def exact_of(self, index: Int) -> List[Float64]:
        return _part(self.exact, index * self.exact_columns, self.exact_columns)

    def device_index(self, device: Device) raises -> Int:
        for i in range(len(self.buffers)):
            if self.buffers[i].device() == device:
                return i
        raise Error("unexpected parameter device")

    def row(self, index: Int) raises -> List[Scalar[Self.S]]:
        if index < 0 or index >= self.groups():
            raise Error("invalid optimizer group index")
        return _part(self.values, index * self.columns, self.columns)

    def flags_of(self, index: Int) -> List[Bool]:
        var count = len(self.flags) // self.groups()
        return _part(self.flags, index * count, count)

    def host_of(self, index: Int) -> List[Scalar[Self.S]]:
        var count = len(self.host) // self.groups()
        return _part(self.host, index * count, count)

    def counts_steps(self, group: Int) -> Bool:
        """Whether the parameters of a group count their steps."""
        return _counts_steps(
            self.kind,
            _part(self.values, group * self.columns, self.columns),
            self.flags_of(group),
        )

    def structural(
        self,
        index: Int,
        row: List[Scalar[Self.S]],
        flags: List[Bool],
        host: List[Scalar[Self.S]],
        exact: List[Float64] = List[Float64](),
    ) raises -> Bool:
        """Validate a group's new settings without changing anything.

        Returns:
            Whether a structural setting would change. Only possible before
            the first step.

        Raises:
            For invalid settings, during capture, or for a structural
            change after the first step.
        """
        self.writable()
        if index < 0 or index >= self.groups():
            raise Error("invalid optimizer group index")
        var count = len(self.flags) // self.groups()
        var host_count = len(self.host) // self.groups()
        if (
            len(row) != self.columns
            or len(flags) != count
            or len(host) != host_count
            or len(exact) != self.exact_columns
        ):
            raise Error("invalid optimizer group settings")
        _check_settings(self.kind, row, 0)
        _check_flags(self.kind, row, 0, flags, 0)
        _check_exact(self.kind, row, 0, exact, 0, flags, 0)
        _check_host(self.kind, host, 0)
        var structural = False
        for c in range(count):
            structural |= self.flags[index * count + c] != flags[c]
        for c in range(host_count):
            structural |= self.host[index * host_count + c] != host[c]
        for c in _zero_columns(self.kind):
            structural |= (self.value(index, c) == 0) != (row[c] == 0)
        if structural and self.started:
            raise Error(
                "structural optimizer settings are fixed after the first step"
            )
        return structural

    def stage(self) raises -> _Rows[Self.S]:
        self.writable()
        return _Rows[Self.S](
            self.values.copy(),
            self.flags.copy(),
            self.host.copy(),
            self.exact.copy(),
            self.rates.copy(),
            False,
        )

    def change_exact(self, mut rows: _Rows[Self.S], i: Int, lr: Float64) raises:
        if i < 0 or i >= self.groups() or not (lr >= 0) or isinf(lr):
            raise Error("invalid group or learning rate")
        rows.mirror |= i == 0
        rows.values[i * self.columns] = Scalar[Self.S](lr)
        if self.exact_columns:
            rows.exact[i * self.exact_columns] = lr
        else:
            rows.rates[i] = lr

    def validate(self, rows: _Rows[Self.S]) raises -> Bool:
        var rebuild = False
        var flags = len(self.flags) // self.groups()
        var host = len(self.host) // self.groups()
        for i in range(self.groups()):
            var row = _part(rows.values, i * self.columns, self.columns)
            var changed = self.structural(
                i,
                row,
                _part(rows.flags, i * flags, flags),
                _part(rows.host, i * host, host),
                _part(rows.exact, i * self.exact_columns, self.exact_columns),
            )
            # Changing Nesterov or Adam's decay mode needs no new storage.
            if changed and self.kind != _Kinds.ADAM:
                rebuild |= self.kind != _Kinds.SGD or (
                    (row[_MOMENTUM] == 0) != (self.value(i, _MOMENTUM) == 0)
                )
        return rebuild

    def _write[
        D: DType
    ](
        self,
        tables: List[Tensor[D]],
        before: List[Scalar[D]],
        after: List[Scalar[D]],
        i: Int,
        width: Int,
        force: Bool,
        mut remaining: _FillFailure,
        scheduled: Bool,
        mut tracing: Bool,
    ) raises:
        comptime Bits = DType.uint64 if D == DType.float64 else DType.uint32
        for c in range(width):
            var k = i * width + c
            if not force and bitcast[Bits](before[k]) == bitcast[Bits](
                after[k]
            ):
                continue
            for ref buf in tables:
                var cell = buf.slice(i, c, 1, 1)
                comptime if spark.ENABLED:
                    if scheduled and not tracing:
                        spark.push[17]()
                        tracing = True
                cell.fill(after[k])
                comptime if _OPTIM_TEST:
                    if remaining.count[0] > 0:
                        remaining.count[0] -= 1
                        if not remaining.count[0]:
                            raise Error("injected optimizer write failure")

    def update(
        mut self,
        var rows: _Rows[Self.S],
        owner: Optional[ArcPointer[Int]],
        *,
        force: Bool = False,
    ) raises:
        """Publish validated mirrors only after all devices accept the writes.
        """
        var remaining = _FillFailure(-1)
        comptime if _OPTIM_TEST:
            swap(remaining, self._fail_after)
        var tracing = False
        try:
            try:
                for i in range(self.groups()):
                    self._write(
                        self.buffers,
                        self.values,
                        rows.values,
                        i,
                        self.columns,
                        force,
                        remaining,
                        Bool(owner),
                        tracing,
                    )
                    self._write(
                        self.exact_buffers,
                        self.exact,
                        rows.exact,
                        i,
                        self.exact_columns,
                        force,
                        remaining,
                        Bool(owner),
                        tracing,
                    )
            finally:
                if tracing:
                    spark.pop()
        except e:
            self.replay_guard[].mark(True)
            self.pending = rows^
            self.pending_owner = owner
            raise e^
        swap(self.values, rows.values)
        swap(self.exact, rows.exact)
        swap(self.flags, rows.flags)
        swap(self.host, rows.host)
        swap(self.rates, rows.rates)
        if force:
            self.pending_owner = None
            self.replay_guard[].mark(False)

    def recover(mut self, owner: Optional[ArcPointer[Int]]) raises -> Bool:
        if (
            is_recording()
            or not self.pending
            or Bool(owner) != Bool(self.pending_owner)
        ):
            raise Error("no matching incomplete update outside capture")
        if owner and Int(owner.value().ptr()) != Int(
            self.pending_owner.value().ptr()
        ):
            raise Error("recover with the scheduler that initiated the update")
        var rows = self.pending.take()
        var mirror = rows.mirror
        self.update(rows^, owner, force=True)
        return mirror

    def check_group_lr(self, index: Int, lr: Float64) raises:
        """Raise unless group `index` accepts the learning rate `lr`, as
        `change_exact` would, without changing anything."""
        if not (lr >= 0) or isinf(lr):
            raise Error("invalid learning rate")
        var row = self.row(index)
        var exact = self.exact_of(index)
        row[_LR] = Scalar[Self.S](lr)
        if self.exact_columns:
            exact[_LR] = lr
        _ = self.structural(
            index, row, self.flags_of(index), self.host_of(index), exact
        )

    def save(self, mut state: OptimizerState[Self.dtype]) raises:
        self.replay_guard[].check()
        state.group_sizes = self.sizes.copy()
        state.settings = self.values.copy()
        state.flags = self.flags.copy()
        state.host = self.host.copy()
        state.exact = self.exact.copy()

    def restored(
        self,
        params: List[ParamRef[Self.dtype]],
        state: OptimizerState[Self.dtype],
    ) raises -> Self:
        """The groups of a loaded state, which counts as the first step."""
        if self.sizes != state.group_sizes:
            raise Error("optimizer state: group layout mismatch")
        var groups = Self(
            params,
            self.kind,
            state.group_sizes,
            state.settings,
            state.flags,
            state.host,
            device_slots=self.device_slots,
            exact=state.exact,
        )
        groups.started = True
        return groups^


trait _Schedulable(Optimizer):
    """Internal access to Ember's fixed tables. Third-party optimizers need
    only implement the original `Optimizer` trait."""

    def _table(ref self) -> ref[self] _Groups[Self.dtype]:
        ...

    def _mirror(ref self) -> ref[self] Scalar[_Groups[Self.dtype].S]:
        ...

    def _rebuild(mut self, var rows: _Rows[_Groups[Self.dtype].S]) raises:
        ...

    def group_lr_exact(self, index: Int) raises -> Float64:
        """Return a group's host rate, including a pending direct write to `lr`.

        Args:
            index: Zero-based group index.

        Returns:
            The Float64 learning rate used for scheduling.

        Raises:
            For an invalid group index.
        """
        if index == 0 and self._mirror() != self._table().value(0, _LR):
            return Float64(self._mirror())
        return self._table().rate(index)

    def _rates(self) raises -> List[Float64]:
        self._table().writable()
        if self._mirror() != self._table().value(0, _LR):
            # Validate a pending direct edit before a decay can mask it.
            self._table().check_group_lr(0, Float64(self._mirror()))
        var rates = List[Float64]()
        for i in range(self._table().groups()):
            rates.append(self.group_lr_exact(i))
        return rates^

    def _edited_lr(
        self, index: Int, lr: Scalar[_Groups[Self.dtype].S]
    ) raises -> Float64:
        # Editing another setting through group() must not round a scheduled
        # rate. Use set_group_lr_exact for edits hidden by the narrow type.
        var current = self.group_lr_exact(index)
        return current if lr == type_of(lr)(current) else Float64(lr)

    def _apply(
        mut self,
        var rows: _Rows[_Groups[Self.dtype].S],
        owner: Optional[ArcPointer[Int]] = None,
    ) raises:
        var mirror = rows.mirror
        if self._table().validate(rows):
            var previous = self._mirror()
            self._rebuild(rows^)
            if not mirror:
                self._mirror() = previous
        else:
            self._table().update(rows^, owner)
            if mirror:
                self._mirror() = self._table().value(0, _LR)

    def _set_row_exact(
        mut self,
        i: Int,
        row: List[Scalar[_Groups[Self.dtype].S]],
        flags: List[Bool],
        host: List[Scalar[_Groups[Self.dtype].S]],
        exact: List[Float64],
        lr: Float64,
    ) raises:
        ref table = self._table()
        var rows = table.stage()
        _ = table.structural(i, row, flags, host, exact)
        for c in range(len(row)):
            rows.values[i * len(row) + c] = row[c]
        for c in range(len(flags)):
            rows.flags[i * len(flags) + c] = flags[c]
        for c in range(len(host)):
            rows.host[i * len(host) + c] = host[c]
        for c in range(len(exact)):
            rows.exact[i * len(exact) + c] = exact[c]
        table.change_exact(rows, i, lr)
        self._apply(rows^)

    def _set_rates(
        mut self,
        rates: List[Float64],
        momentum: List[Float64],
        owner: Optional[ArcPointer[Int]] = None,
    ) raises:
        ref table = self._table()
        var rows = table.stage()
        if len(rates) != table.groups() or (
            len(momentum) and len(momentum) != table.groups()
        ):
            raise Error("expected one setting per group")
        comptime S = _Groups[Self.dtype].S
        for i in range(len(rates)):
            table.change_exact(rows, i, rates[i])
            if not len(momentum):
                continue
            var m = momentum[i]
            var start = i * table.columns
            if table.kind == _Kinds.ADAM:
                rows.exact[i * table.exact_columns + _BETA1] = m
                rows.values[start + _BETA1] = Scalar[S](m)
                rows.values[start + _ADAM_KEEP1] = Scalar[S](1 - m)
            elif table.kind == _Kinds.ADAGRAD:
                raise Error("Adagrad does not support momentum")
            else:
                if (m == 0) != (Scalar[S](m) == 0):
                    raise Error("momentum underflows the state type")
                var col = (
                    _MOMENTUM if table.kind == _Kinds.SGD else _RMS_MOMENTUM
                )
                rows.values[start + col] = Scalar[S](m)
        self._apply(rows^, owner)

    def set_group_lr_exact(mut self, index: Int, lr: Float64) raises:
        """Seed a group without first rounding the rate to the state dtype.

        Args:
            index: Zero-based group index.
            lr: Finite nonnegative rate.

        Raises:
            For invalid settings, during capture or on device failure.
        """
        var rows = self._table().stage()
        self._table().change_exact(rows, index, lr)
        self._apply(rows^)

    def _broadcast(mut self, lr: Float64) raises:
        self._set_rates(
            List[Float64](length=self._table().groups(), fill=lr), []
        )

    def scale_lr(mut self, factor: Float64) raises:
        """Multiply the current rate of every group by one factor.

        The groups keep their ratios, up to rounding. An invalid rate in any
        group raises before the first write. After a failed device write,
        `recover` finishes the update, so do not scale again. Changes apply
        on the next eager step and the next replay of a captured graph.

        Scheduler bases do not change. At its next tick, `StepLR` decays the
        scaled rates, but a schedule that computes its rates from the bases,
        such as `LambdaLR`, replaces them.

        Args:
            factor: Finite positive multiplier.

        Raises:
            For an invalid factor or resulting rate, during capture or on
            device failure.
        """
        if not (factor > 0) or isinf(factor):
            raise Error("scale_lr: expected a finite positive factor")
        var rates = self._rates()
        for i in range(len(rates)):
            rates[i] = _mul_rn(rates[i], factor)
        self._set_rates(rates, [])

    def _recover(mut self, owner: Optional[ArcPointer[Int]]) raises:
        if self._table().recover(owner):
            self._mirror() = self._table().value(0, _LR)

    def recover(mut self) raises:
        """Finish a settings write interrupted during a manual edit, scheduler
        construction or scheduler restore. For a failed tick use the
        scheduler's `recover`.

        After failed construction, recovery applies the tick-zero rates
        without creating a scheduler. Reset the original rates or restore
        the optimizer before constructing again to avoid applying tick zero
        twice. After a failed scheduler restore, retry the scheduler load.
        After a delayed device error, restore every optimizer on that GPU
        and recapture instead.

        Raises:
            During capture, without an optimizer-owned write, or on a failed retry.
        """
        self._recover(None)
