"""The update loop of `ember.optim.Adagrad`."""

from std.math import sqrt
from std.sys import simd_width_of

from ember.kernels.cpu.optim import _mul_rn
from ember.kernels.cpu.parallel import parallel_vectorize


def adagrad_update[
    dtype: DType, sdtype: DType, //
](
    param: MutPointer[Scalar[dtype], _],
    master: MutPointer[Scalar[sdtype], _],
    grad: Pointer[Scalar[dtype], _],
    sum: MutPointer[Scalar[sdtype], _],
    size: Int,
    clr: Scalar[sdtype],
    weight_decay: Scalar[sdtype],
    eps: Scalar[sdtype],
):
    """One Adagrad step for `size` contiguous elements, in place.

    The order of the operations follows `torch.optim.Adagrad`, with the
    step's learning rate `clr` = lr / (1 + (step - 1) * lr_decay), which
    the caller computes in Float64 and rounds once, as torch does in
    Python:

    ```text
    g = fma(weight_decay, p, g)          (if weight_decay != 0)
    sum = fma(g, g, sum)
    p = p + (-clr * g) / (sqrt(sum) + eps)
    ```

    Each line rounds as torch's CPU kernels do: `fma` rounds once, and
    every other product and sum is rounded on its own (`_mul_rn`), never
    contracted. The square root is correctly rounded.

    The sum and the update are in `sdtype`. If it differs from `dtype`
    (a 16-bit parameter), the update goes to `master` and the parameter
    becomes it rounded; otherwise `master` is the parameter.

    Parameters:
        dtype: The element type of the parameter and the gradient.
        sdtype: The element type of the sum and the master copy.

    Args:
        param: The parameter.
        master: The master copy, updated in place; `param` if the types
            are the same.
        grad: The gradient.
        sum: The sum of the squared gradients, updated in place.
        size: The number of elements.
        clr: The learning rate of this step.
        weight_decay: The weight decay factor, 0 for none.
        eps: The term added to the denominator.
    """
    var neg_clr = -clr

    def body[
        w: Int
    ](i: Int) {
        imm param,
        imm master,
        imm grad,
        imm sum,
        imm weight_decay,
        imm eps,
        imm neg_clr,
    }:
        var g = grad.unsafe_load[width=w](i).cast[sdtype]()
        var p = master.unsafe_load[width=w](i)
        if weight_decay != 0:
            g = p.fma(weight_decay, g)
        var s = g.fma(g, sum.unsafe_load[width=w](i))
        sum.unsafe_store(i, s)
        p = p + _mul_rn(SIMD[sdtype, w](neg_clr), g) / (sqrt(s) + eps)
        master.unsafe_store(i, p)
        comptime if dtype != sdtype:
            param.unsafe_store(i, p.cast[dtype]())

    parallel_vectorize[simd_width_of[sdtype]()](size, body)
