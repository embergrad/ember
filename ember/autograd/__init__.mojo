"""Automatic differentiation: a tape of recorded operations, run in reverse.

`Tape` records the operations of a forward pass. The operations take the
tape as their first argument and return a `Value`:

```mojo
var tape = Tape[DType.float32]()
var x = tape.input(batch)
var w = tape.leaf(weight^, name="w")
var loss = mean(tape, relu(tape, linear(tape, x, w)))
tape.backward(loss)
```
"""

from .tape import BackwardFn, Node, Tape, Value
from .add import add
from .binary_cross_entropy_with_logits import (
    binary_cross_entropy_with_logits,
)
from .gradcheck import gradcheck
from .conv import conv2d, max_pool2d
from .cross_entropy import cross_entropy
from .elu import elu
from .gelu import gelu
from .huber_loss import huber_loss
from .kl_div import kl_div
from .l1_loss import l1_loss
from .leaky_relu import leaky_relu
from .linear import linear
from .map import map
from .mse import mse
from .mul import mul
from .nll_loss import nll_loss
from .relu import relu, relu_
from .reshape import (
    reshape,
    view,
    squeeze,
    unsqueeze,
    contiguous,
    clone,
    permute,
    transpose,
    slice,
    detach,
    T,
)
from .sigmoid import sigmoid
from .silu import silu
from .softplus import softplus
from .sum import mean, sum, max, min, variance, stddev
from .broadcast import expand, broadcast_to
from .tanh import tanh
from .math_ops import (
    neg,
    exp,
    log,
    abs,
    sqrt,
    clamp,
    sub,
    div,
    pow,
    scalar,
    where,
    masked_fill,
)
from .join import narrow, select, cat, stack, split, matmul
from .lookup import gather, index_select, sort, topk, tril, triu
