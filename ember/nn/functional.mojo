"""Differentiable layer operations and losses.

Import as `import ember.nn.functional as F`. Pass the tape first, for
example `F.cross_entropy(tape, logits, labels)`. These functions record
the same operations as their counterparts in `ember.autograd`.
"""

from ember.autograd import (
    binary_cross_entropy_with_logits,
    conv2d,
    cross_entropy,
    elu,
    gelu,
    huber_loss,
    kl_div,
    l1_loss,
    leaky_relu,
    linear,
    max_pool2d,
    mse as mse_loss,
    nll_loss,
    relu,
    relu_,
    sigmoid,
    silu,
    softplus,
    tanh,
)
