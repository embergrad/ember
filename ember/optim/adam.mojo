"""The Adam optimizer."""

from std.math import sqrt
from std.math import isinf
from std.sys import has_accelerator

import ember._spark as spark
from ember.kernels.cpu.optim import adam_update
import ember.kernels.gpu.train as gpu_train
from ember.nn.param import ParamRef
from ember.optim.optimizer import Optimizer
from ember.optim.state import OptimizerState, _independent, _Rates
from ember.tensor import Device, Tensor
from ember.tensor._gpu import gpu_context


struct Adam[dtype_: DType](Optimizer):
    """Adam (Kingma and Ba, 2015), with the update of `torch.optim.Adam`.

    It keeps two running averages per parameter: the mean of the gradient
    (`m`) and the mean of its square (`v`). Each parameter moves by
    `lr * m / (sqrt(v) + eps)`, with both averages corrected for their
    zero start.

    ```mojo
    var opt = Adam[DType.float32](model.parameters(), lr=1e-3)
    ...
    opt.zero_grad()
    tape.backward(loss)
    opt.step()
    ```

    The averages and the update are computed in float32 for 16-bit
    parameters (bfloat16), which also keep a float32 master copy here, made
    when the optimizer is created: each step updates the copy and
    overwrites the parameter with it rounded. In bfloat16 itself, 0.999
    rounds to 1, so `1 - beta2` would be 0. Load saved weights before
    creating the optimizer, or the next step overwrites them.

    Parameters:
        dtype_: The element type of the parameters.
    """

    comptime dtype = Self.dtype_
    """The element type of the parameters."""
    comptime state_dtype = (
        DType.float64 if Self.dtype == DType.float64 else DType.float32
    )
    """The element type of the settings, the averages and the master
    copies: float64 for float64 parameters, otherwise float32."""

    var _rates: _Rates[Self.dtype]
    var params: List[ParamRef[Self.dtype]]
    """The parameters to update."""
    var lr: Scalar[Self.state_dtype]
    """First group rate. Direct writes apply on the next eager step.
    Use set_lr or set_group_lr to update existing captured graphs."""
    var beta1: Scalar[Self.state_dtype]
    """The decay rate of the mean of the gradient."""
    var beta2: Scalar[Self.state_dtype]
    """The decay rate of the mean of the squared gradient."""
    var eps: Scalar[Self.state_dtype]
    """The term added to the denominator for numerical stability."""
    var steps: Int
    """The number of steps taken so far."""
    var _m: List[Tensor[Self.state_dtype]]
    var _v: List[Tensor[Self.state_dtype]]
    var _master: List[Tensor[Self.state_dtype]]
    var _counts: List[Tensor[DType.float64]]
    """Per GPU used, the step count and bias corrections on that GPU: a
    captured step must not take them from the host."""

    def __init__(
        out self,
        var params: List[ParamRef[Self.dtype]],
        *,
        lr: Scalar[Self.state_dtype] = 1e-3,
        beta1: Scalar[Self.state_dtype] = 0.9,
        beta2: Scalar[Self.state_dtype] = 0.999,
        eps: Scalar[Self.state_dtype] = 1e-8,
    ) raises:
        """Create the optimizer and its zeroed state.

        The defaults are those of `torch.optim.Adam`.

        Args:
            params: The parameters to update, from the layers' `parameters()`.
            lr: The learning rate.
            beta1: The decay rate of the mean of the gradient.
            beta2: The decay rate of the mean of the squared gradient.
            eps: The term added to the denominator.

        Raises:
            An error for invalid settings or failed state allocation.
        """
        if len(params) == 0 or not (lr >= 0) or isinf(lr):
            raise Error(
                "adam: expected parameters and a finite non-negative learning"
                " rate"
            )
        if not (
            beta1 >= 0 and beta1 < 1 and beta2 >= 0 and beta2 < 1 and eps > 0
        ) or isinf(eps):
            raise Error(
                "Adam: expected betas in [0, 1) and finite positive epsilon"
            )
        var gpu = Device.cpu()
        for p in params:
            if p.device().is_gpu():
                if gpu.is_gpu() and gpu != p.device():
                    raise Error("Adam: parameters on two GPUs")
                gpu = p.device()
        comptime S = Self.state_dtype
        self._m = List[Tensor[S]]()
        self._v = List[Tensor[S]]()
        self._master = List[Tensor[S]]()
        self._counts = List[Tensor[DType.float64]]()
        for p in params:
            self._m.append(Tensor[S].zeros(p.shape(), p.device()))
            self._v.append(Tensor[S].zeros(p.shape(), p.device()))
            comptime if Self.dtype != S:
                self._master.append(p.tensor().cast[S]())
            if p.device().is_gpu() and len(self._counts) == 0:
                self._counts.append(
                    Tensor[DType.float64].zeros([3], p.device())
                )
        self._rates = _Rates[Self.dtype](params, lr, [], [])
        self.params = params^
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.steps = 0

    def set_groups(
        mut self, sizes: List[Int], rates: List[Scalar[Self.state_dtype]]
    ) raises:
        """Partition parameters into consecutive groups before the first step.

        Args:
            sizes: Positive counts summing to the number of parameters.
            rates: One finite nonnegative learning rate per group.

        Raises:
            For invalid groups, after stepping, during capture or on allocation failure.
        """
        if self._rates.started or not len(sizes):
            raise Error("configure nonempty groups before the first step")
        var groups = _Rates[Self.dtype](self.params, self.lr, sizes, rates)
        if len(self._counts):
            self._counts[0] = Tensor[DType.float64].zeros(
                [1 + 2 * len(rates)], self._counts[0].device()
            )
        self._rates = groups^
        self.lr = rates[0]

    def group_lr(self, index: Int) raises -> Scalar[Self.state_dtype]:
        """Get a group learning rate.

        Args:
            index: Zero-based group index.

        Returns:
            The current group rate.

        Raises:
            For an invalid group index.
        """
        if index < 0 or index >= len(self._rates.values):
            raise Error("invalid optimizer group index")
        return self.lr if index == 0 else self._rates.values[index]

    def set_group_lr(mut self, index: Int, lr: Scalar[Self.state_dtype]) raises:
        """Update a group rate between steps or graph replays.

        Args:
            index: Zero-based group index.
            lr: Finite nonnegative learning rate.

        Raises:
            On invalid input, during capture or if a device update fails.
        """
        self._rates.change(index, lr)
        if index == 0:
            self.lr = lr

    def set_lr(mut self, lr: Scalar[Self.state_dtype]) raises:
        """Update all group rates between steps or graph replays.

        Args:
            lr: Finite nonnegative learning rate.

        Raises:
            On invalid input, during capture or if a device update fails.
        """
        for i in range(len(self._rates.values)):
            self.set_group_lr(i, lr)

    def state_dict(self) raises -> OptimizerState[Self.dtype]:
        """Snapshot settings and buffers at a step boundary.

        Returns:
            Independent CPU state in parameter order.

        Raises:
            During capture or if a transfer fails.
        """
        var state = OptimizerState[Self.dtype](
            self.params, adam=True, lr=self.lr
        )
        state.beta1 = self.beta1
        state.beta2 = self.beta2
        state.eps = self.eps
        state.steps = self.steps
        if len(self._counts):
            state.steps = Int(self._counts[0].cpu().load(0))
            for p in self.params:
                if p.device().is_cpu() and self.steps != state.steps:
                    raise Error("Adam: inconsistent CPU and GPU step counts")
        for i in range(len(self.params)):
            state.m.append(_independent(self._m[i], Device.cpu()))
            state.v.append(_independent(self._v[i], Device.cpu()))
        for ref master in self._master:
            state.master.append(_independent(master, Device.cpu()))
        self._rates.save(state)
        return state^

    def load_state_dict(mut self, state: OptimizerState[Self.dtype]) raises:
        """Restore after loading model weights. Recapture all training graphs.

        Args:
            state: CPU snapshot in the same parameter order.

        Raises:
            For invalid state, capture or failed transfer before replacement.
        """
        state._check(self.params, adam=True)
        var restored = self._rates.restored(self.params, state)
        var masters = List[Tensor[Self.state_dtype]]()
        for i in range(len(state.master)):
            masters.append(
                _independent(state.master[i], self.params[i].device())
            )
        var moments = List[Tensor[Self.state_dtype]]()
        var variances = List[Tensor[Self.state_dtype]]()
        for i in range(len(self.params)):
            var device = self.params[i].device()
            moments.append(_independent(state.m[i], device))
            variances.append(_independent(state.v[i], device))
        var counts = List[Tensor[DType.float64]]()
        if len(self._counts):
            var counter = Tensor[DType.float64].zeros(
                [self._counts[0].size], Device.cpu()
            )
            counter.store(0, Float64(state.steps))
            counts.append(counter.to(self._counts[0].device()))
        self._counts = counts^
        self._m = moments^
        self._v = variances^
        self.steps = state.steps
        self.beta1 = state.beta1
        self.beta2 = state.beta2
        self.eps = state.eps
        self._master = masters^
        self._rates = restored^
        self.lr = state.lr

    def step(mut self) raises:
        """Update every parameter that has a gradient with one Adam step.

        The step count, and with it the bias correction, is shared by all
        parameters, as in `torch.optim.Adam` when every parameter has a
        gradient in every step.

        Raises:
            If a kernel cannot be launched for a parameter on the GPU.
        """
        spark.push[spark.ADAM_STEP]()
        try:
            self._step()
        finally:
            spark.pop()

    @always_inline
    def _step(mut self) raises:
        if self.lr != self._rates.values[0]:
            self._rates.change(0, self.lr)
        self._rates.started = True
        self.steps += 1
        if len(self._counts) > 0:
            self._step_gpu()
        # The bias corrections in Float64, as torch computes them in Python.
        var t = Float64(self.steps)
        var correction1 = 1 - Float64(self.beta1) ** t
        var correction2 = 1 - Float64(self.beta2) ** t
        var correction2_sqrt = Scalar[Self.state_dtype](sqrt(correction2))

        for i in range(len(self.params)):
            ref p = self.params[i]
            if not p.has_grad() or p.device().is_gpu():
                continue
            p._value._mark_write()
            var master: MutPointer[Scalar[Self.state_dtype], MutAnyOrigin]
            comptime if Self.dtype != Self.state_dtype:
                master = self._master[i]._gpu_ptr()
            else:
                master = rebind[
                    MutPointer[Scalar[Self.state_dtype], MutAnyOrigin]
                ](p._value._gpu_ptr())
            adam_update(
                p.unsafe_ptr(),
                master,
                p.grad_ptr(),
                self._m[i].unsafe_ptr(),
                self._v[i].unsafe_ptr(),
                p.size(),
                self.beta1,
                self.beta2,
                self.eps,
                Scalar[Self.state_dtype](
                    Float64(self._rates.values[self._rates.slot(i)])
                    / correction1
                ),
                correction2_sqrt,
            )

    def _step_gpu(mut self) raises:
        """The update of the parameters on the GPU, with the step count
        kept there."""
        comptime if has_accelerator():
            var device = self._counts[0].device()
            var ctx = gpu_context(device)
            var counts = self._counts[0]._gpu_ptr()
            gpu_train.adam_count(
                ctx,
                counts,
                self._rates.buffers[0]._gpu_ptr(),
                len(self._rates.values),
                Float64(self.beta1),
                Float64(self.beta2),
            )
            for i in range(len(self.params)):
                ref p = self.params[i]
                if not p.has_grad() or p.device().is_cpu():
                    continue
                p._value._mark_write()
                if p.device() != device:
                    raise Error("Adam: parameters on two GPUs")
                var master: MutPointer[Scalar[Self.state_dtype], MutAnyOrigin]
                comptime if Self.dtype != Self.state_dtype:
                    master = self._master[i]._gpu_ptr()
                else:
                    master = rebind[
                        MutPointer[Scalar[Self.state_dtype], MutAnyOrigin]
                    ](p._value._gpu_ptr())
                gpu_train.adam_update(
                    ctx,
                    p._value._gpu_ptr(),
                    master,
                    p._grad._gpu_ptr(),
                    self._m[i]._gpu_ptr(),
                    self._v[i]._gpu_ptr(),
                    p.size(),
                    self.beta1,
                    self.beta2,
                    self.eps,
                    counts.unsafe_offset(2 * self._rates.slot(i)),
                )

    def zero_grad(mut self):
        """Forget the gradients of all parameters."""
        for p in self.params:
            p.set_has_grad(False)
