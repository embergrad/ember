"""Activation functions and their backward functions.

The formulas are in `ember.kernels.cpu.activation`; these functions make
the output tensor and run a formula over every element, on the device of
the input: the CPU, or a GPU.
"""

import ember._spark as spark
from ember.tensor import Tensor
from ember.kernels.cpu import activation


def relu[dtype: DType](x: Tensor[dtype]) raises -> Tensor[dtype]:
    """ReLU activation: max(0, x).

    Args:
        x: The input tensor.

    Parameters:
        dtype: The element type.

    Returns:
        A new tensor with the same shape.

    Raises:
        An error if packing or a device operation fails.
    """
    return x._map[activation.relu[dtype, ...]]()


def relu_[dtype: DType](mut x: Tensor[dtype]) raises:
    """ReLU in place: x = max(0, x), without a new tensor.

    Args:
        x: The tensor to change. It must be contiguous.

    Parameters:
        dtype: The element type.

    Raises:
        An error for a non-contiguous input or a failed device operation.
    """
    spark.push[spark.RELU_INPLACE]()
    try:
        x._map_inplace[activation.relu[dtype, ...]]()
    finally:
        spark.pop()


def relu_backward[
    dtype: DType
](output: Tensor[dtype], grad_output: Tensor[dtype]) raises -> Tensor[dtype]:
    """ReLU backward: pass the gradient through where the output is positive.

    Args:
        output: The output of `relu` in the forward pass.
        grad_output: The gradient with respect to that output.

    Parameters:
        dtype: The element type.

    Returns:
        The gradient with respect to the input of `relu`.

    Raises:
        An error for incompatible shapes, layouts, devices or a failed launch.
    """
    return output._zip[activation.relu_grad[dtype, ...]](grad_output)


def sigmoid[dtype: DType](x: Tensor[dtype]) raises -> Tensor[dtype]:
    """Sigmoid activation: 1 / (1 + exp(-x)).

    Args:
        x: The input tensor.

    Parameters:
        dtype: The element type.

    Returns:
        A new tensor with the same shape.

    Raises:
        An error if packing or a device operation fails.
    """
    return x._map[activation.sigmoid[dtype, ...]]()


def tanh[dtype: DType](x: Tensor[dtype]) raises -> Tensor[dtype]:
    """Hyperbolic tangent activation.

    Args:
        x: The input tensor.

    Parameters:
        dtype: The element type.

    Returns:
        A new tensor with the same shape.

    Raises:
        An error if packing or a device operation fails.
    """
    return x._map[activation.tanh[dtype, ...]]()
