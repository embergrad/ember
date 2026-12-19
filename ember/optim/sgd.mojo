"""Plain stochastic gradient descent."""

from std.math import isinf
from std.sys import has_accelerator

import ember._spark as spark
from ember.kernels.cpu.elementwise import axpy
from ember.kernels.cpu.optim import sgd_master
import ember.kernels.gpu.train as gpu_train
from ember.nn.param import ParamRef
from ember.optim.optimizer import Optimizer
from ember.optim.state import OptimizerState, _Groups, _independent
from ember.tensor import Device, Tensor
from ember.tensor._gpu import gpu_context


struct SGD[dtype_: DType](Optimizer):
    """Stochastic gradient descent: param -= lr * grad.

    ```mojo
    var opt = SGD[DType.float32](model.parameters(), lr=0.1)
    ...
    opt.zero_grad()
    tape.backward(loss)
    opt.step()
    ```

    Parameters of 16-bit types (bfloat16) keep a float32 master copy here,
    made when the optimizer is created: each step updates the copy and
    overwrites the parameter with it rounded, so updates smaller than a
    bfloat16 step are not lost. Load saved weights before creating the
    optimizer, or the next step overwrites them.

    Parameters:
        dtype_: The element type of the parameters.
    """

    comptime dtype = Self.dtype_
    """The element type of the parameters."""
    comptime state_dtype = (
        DType.float64 if Self.dtype == DType.float64 else DType.float32
    )
    """The element type of the learning rate and of the master copies:
    float64 for float64 parameters, otherwise float32."""

    var _groups: _Groups[Self.dtype]
    var params: List[ParamRef[Self.dtype]]
    """The parameters to update."""
    var lr: Scalar[Self.state_dtype]
    """First group rate. Direct writes apply on the next eager step.
    Use set_lr or set_group_lr to update existing captured graphs."""
    var _master: List[Tensor[Self.state_dtype]]

    def __init__(
        out self,
        var params: List[ParamRef[Self.dtype]],
        *,
        lr: Scalar[Self.state_dtype],
    ) raises:
        """Create the optimizer.

        Args:
            params: The parameters to update, from the layers' `parameters()`.
            lr: The learning rate.

        Raises:
            An error for invalid settings or failed state allocation.
        """
        if len(params) == 0 or not (lr >= 0) or isinf(lr):
            raise Error(
                "sgd: expected parameters and a finite non-negative learning"
                " rate"
            )
        self._master = List[Tensor[Self.state_dtype]]()
        comptime if Self.dtype != Self.state_dtype:
            for p in params:
                self._master.append(p.tensor().cast[Self.state_dtype]())
        self._groups = _Groups[Self.dtype](
            params, OptimizerState[Self.dtype].SGD, [len(params)], [lr], [], []
        )
        self.params = params^
        self.lr = lr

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
        if self._groups.started or not len(sizes):
            raise Error("configure nonempty groups before the first step")
        if len(sizes) != len(rates):
            raise Error("expected one learning rate per group")
        var groups = _Groups[Self.dtype](
            self.params, OptimizerState[Self.dtype].SGD, sizes, rates, [], []
        )
        self._groups = groups^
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
        if index < 0 or index >= self._groups.groups():
            raise Error("invalid optimizer group index")
        return self.lr if index == 0 else self._groups.value(index, 0)

    def set_group_lr(mut self, index: Int, lr: Scalar[Self.state_dtype]) raises:
        """Update a group rate between steps or graph replays.

        Args:
            index: Zero-based group index.
            lr: Finite nonnegative learning rate.

        Raises:
            On invalid input, during capture or if a device update fails.
        """
        self._groups.change(index, lr)
        if index == 0:
            self.lr = lr

    def set_lr(mut self, lr: Scalar[Self.state_dtype]) raises:
        """Update all group rates between steps or graph replays.

        Args:
            lr: Finite nonnegative learning rate.

        Raises:
            On invalid input, during capture or if a device update fails.
        """
        for i in range(self._groups.groups()):
            self.set_group_lr(i, lr)

    def state_dict(self) raises -> OptimizerState[Self.dtype]:
        """Snapshot settings and buffers at a step boundary.

        Returns:
            Independent CPU state in parameter order.

        Raises:
            During capture or if a transfer fails.
        """
        # Every step is 0: SGD counts steps only in groups with momentum.
        var state = OptimizerState[Self.dtype](
            self.params, kind=OptimizerState[Self.dtype].SGD
        )
        for ref master in self._master:
            state.master.append(_independent(master, Device.cpu()))
        self._groups.save(state)
        state.settings[0] = self.lr
        return state^

    def load_state_dict(mut self, state: OptimizerState[Self.dtype]) raises:
        """Restore after loading model weights. Recapture all training graphs.

        Args:
            state: CPU snapshot in the same parameter order.

        Raises:
            For invalid state, capture or failed transfer before replacement.
        """
        state._check(self.params, kind=OptimizerState[Self.dtype].SGD)
        var restored = self._groups.restored(self.params, state)
        var masters = List[Tensor[Self.state_dtype]]()
        for i in range(len(state.master)):
            masters.append(
                _independent(state.master[i], self.params[i].device())
            )
        self._master = masters^
        self._groups = restored^
        self.lr = state.settings[0]

    def step(mut self) raises:
        """Update every parameter that has a gradient: param -= lr * grad.

        Raises:
            If a kernel cannot be launched for a parameter on the GPU.
        """
        if self.lr != self._groups.value(0, 0):
            self._groups.change(0, self.lr)
        self._groups.started = True
        spark.push[spark.SGD_STEP]()
        try:
            self._step()
        finally:
            spark.pop()

    @always_inline
    def _step(mut self) raises:
        # Groups with momentum will count their steps on the device, where
        # step 0 marks a momentum buffer that has not started. Plain SGD
        # has no counts and no count kernel.
        comptime if Self.dtype != Self.state_dtype:
            self._step_master()
        else:
            for i in range(len(self.params)):
                ref p = self.params[i]
                if not p.has_grad():
                    continue
                p._value._mark_write()
                if p.device().is_cpu():
                    axpy(
                        p.unsafe_ptr(),
                        p.grad_ptr(),
                        rebind[Scalar[Self.dtype]](
                            -self._groups.value(self._groups.slot(i), 0)
                        ),
                        p.size(),
                    )
                    continue
                comptime if has_accelerator():
                    gpu_train.axpy(
                        gpu_context(p.device()),
                        p._value._gpu_ptr(),
                        p._grad._gpu_ptr(),
                        rebind[MutPointer[Scalar[Self.dtype], MutAnyOrigin]](
                            self._groups.buffers[
                                self._groups.device_index(p.device())
                            ]
                            ._gpu_ptr()
                            .unsafe_offset(
                                self._groups.slot(i) * self._groups.columns
                            )
                        ),
                        p.size(),
                    )

    def _step_master(mut self) raises:
        """The update of 16-bit parameters through their master copies."""
        for i in range(len(self.params)):
            ref p = self.params[i]
            if not p.has_grad():
                continue
            p._value._mark_write()
            if p.device().is_cpu():
                sgd_master(
                    p.unsafe_ptr(),
                    self._master[i].unsafe_ptr(),
                    p.grad_ptr(),
                    -self._groups.value(self._groups.slot(i), 0),
                    p.size(),
                )
                continue
            comptime if has_accelerator():
                gpu_train.sgd_master(
                    gpu_context(p.device()),
                    p._value._gpu_ptr(),
                    self._master[i]._gpu_ptr(),
                    p._grad._gpu_ptr(),
                    self._groups.buffers[self._groups.device_index(p.device())]
                    ._gpu_ptr()
                    .unsafe_offset(self._groups.slot(i) * self._groups.columns),
                    p.size(),
                )

    def zero_grad(mut self):
        """Forget the gradients of all parameters."""
        for p in self.params:
            p.set_has_grad(False)
