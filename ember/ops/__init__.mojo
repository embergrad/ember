"""Tensor operations: matrix products, convolution, pooling, activations,
reductions, batch gathering and `map`, a formula over the elements in one
pass.
"""

from .matmul import (
    matmul,
    matmul_nt,
    matmul_tn,
    matmul_into,
    matmul_nt_into,
    matmul_tn_into,
)
from .activation import relu, relu_, relu_backward, sigmoid, tanh
from .conv import conv2d, max_pool2d, max_pool2d_backward
from .gather import gather_rows
from .elu import elu
from .gelu import gelu
from .leaky_relu import leaky_relu
from .silu import silu
from .softplus import softplus
from .map import map, map_
from .precision import (
    allow_tf32,
    get_float32_matmul_precision,
    set_float32_matmul_precision,
)
from .reduce import (
    sum,
    sum_rows,
    sum_to_shape,
    mean,
    max,
    min,
    variance,
    stddev,
    argmax,
)
from .math_ops import (
    neg,
    exp,
    log,
    abs,
    sqrt,
    lt,
    le,
    gt,
    ge,
    equal,
    not_equal,
    clamp,
    where,
    masked_fill,
)
from .factory import ones, full, rand, randn, arange, zeros_like
from .join import narrow, select, cat, stack, split
from .lookup import gather, index_select, sort, topk, tril, triu, one_hot
