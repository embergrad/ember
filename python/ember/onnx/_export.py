"""Write a Sequential's inference graph without running it or recording gradients."""

import math
import os
import tempfile
from numbers import Integral
from pathlib import Path

import numpy as np

from .. import nn
from .._api import _finite_option, _gelu_mode, _softplus_options
from ._common import IR_VERSION, OPSET, require_onnx


def _layers(module, path, parents):
    if not isinstance(module, nn.Module) or "forward" in vars(module):
        raise TypeError(f"{path}: expected a built-in layer without a forward override")
    if module.training:
        raise ValueError(f"{path}: call model.eval() before export")
    if type(module) is not nn.Sequential:
        yield path, module
        return
    if id(module) in parents:
        raise ValueError(f"{path}: cyclic Sequential")
    for i, child in enumerate(module.modules):
        yield from _layers(child, f"{path}.{i}", parents | {id(module)})


def _size(value, name, minimum=1):
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be a fixed integer")
    if not minimum <= value < 2**63:
        raise ValueError(f"{name} must be at least {minimum} and fit in int64")
    return int(value)


def _spatial(shape, kernel, stride, padding, path):
    if len(shape) != 4:
        raise ValueError(f"{path}: expected NCHW input, got {shape}")
    output = tuple((n + 2 * padding - kernel) // stride + 1 for n in shape[2:])
    if min(output) < 1:
        raise ValueError(f"{path}: kernel exceeds padded input {shape}")
    return output


def export(
    model: nn.Sequential,
    input_shape,
    path: str | os.PathLike,
    *,
    dtype: str = "float32",
) -> None:
    """Save a fixed-shape inference model (ONNX opset 20, IR 9 by default).

    Install ``ember-mojo[onnx]``. Call outside GPU capture: parameters are
    copied to the host. Export uses the float32 masters even after BF16 training.
    The graph has one ``input`` and one ``output``. It contains no training state.
    Weights and tensor constants must stay finite in the requested type.

    :param model: A nonempty ``nn.Sequential`` in eval mode. Nested sequences,
        Linear, Conv2d, MaxPool2d, Flatten and built-in activations are supported.
    :param input_shape: Positive integer dimensions including the batch dimension.
    :param path: Destination file. A successful export replaces it atomically.
    :param dtype: File input, output and weight type. ``"float16"``, ``"bfloat16"``
        (opset 22, IR 10) and ``"float64"`` explicitly convert the float32 model.
        Conversion may round values. Check your runtime's operator support.
    """
    onnx = require_onnx()
    types = {
        "float32": onnx.TensorProto.FLOAT,
        "float16": onnx.TensorProto.FLOAT16,
        "float64": onnx.TensorProto.DOUBLE,
        "bfloat16": onnx.TensorProto.BFLOAT16,
    }
    if not isinstance(dtype, str) or dtype not in types:
        raise ValueError(f"export dtype must be one of {', '.join(types)}")
    elem_type = types[dtype]
    storage = onnx.helper.tensor_dtype_to_np_dtype(elem_type)
    # Conv, MaxPool, Elu and Softplus first admit BF16 in opset 22.
    opset, ir_version = (22, 10) if dtype == "bfloat16" else (OPSET, IR_VERSION)
    if type(model) is not nn.Sequential:
        raise TypeError("export expects an nn.Sequential without a custom forward")
    shape = tuple(_size(n, "input_shape dimension") for n in input_shape)
    if not shape:
        raise ValueError("input_shape must include a batch dimension")
    layers = list(_layers(model, "model", set()))
    if not layers:
        raise ValueError("export requires a nonempty Sequential")

    helper = onnx.helper
    source = helper.make_tensor_value_info("input", elem_type, shape)
    nodes = []
    initializers = []
    names = {}

    def initializer(data, name, *, positive=False):
        with np.errstate(over="ignore"):
            array = data.astype(storage, copy=False)
        if not np.isfinite(array).all():
            raise ValueError(f"{name}: expected finite values in {dtype}")
        if positive and array.item() == 0:
            raise ValueError(f"{name}: rounds to zero in {dtype}")
        initializers.append(onnx.numpy_helper.from_array(array, name))
        return name

    def parameter(p, name, expected):
        if type(p) is not nn.Parameter:
            raise TypeError(f"{name}: expected an nn.Parameter")
        if p.shape != expected:
            raise ValueError(f"{name}: expected shape {expected}, got {p.shape}")
        if id(p) not in names:
            names[id(p)] = initializer(p.numpy(), name)
        return names[id(p)]

    def emit(op, inputs, output, **attrs):
        nodes.append(helper.make_node(op, inputs, [output], name=output, **attrs))
        return output

    x = "input"
    for i, (name, layer) in enumerate(layers):
        kind = type(layer)
        y = "output" if i == len(layers) - 1 else name
        if kind is nn.Linear:
            if len(shape) != 2 or shape[1] != layer.in_features:
                raise ValueError(
                    f"{name}: expected [batch, {layer.in_features}], got {shape}"
                )
            out = layer.out_features
            w = parameter(layer.weight, name + ".weight", (out, shape[1]))
            inputs = [x, w]
            if layer.bias is not None:
                inputs.append(parameter(layer.bias, name + ".bias", (1, out)))
            emit("Gemm", inputs, y, transB=1)
            shape = (shape[0], out)
        elif kind in (nn.Conv2d, nn.MaxPool2d):
            k = _size(layer.kernel_size, name + ".kernel_size")
            stride = (
                k
                if kind is nn.MaxPool2d and layer.stride is None
                else _size(layer.stride, name + ".stride")
            )
            pad = _size(layer.padding, name + ".padding", 0) if kind is nn.Conv2d else 0
            spatial = _spatial(shape, k, stride, pad, name)
            channels = shape[1]
            if kind is nn.Conv2d:
                if channels != layer.in_channels:
                    raise ValueError(
                        f"{name}: expected {layer.in_channels} channels, got {channels}"
                    )
                out = layer.out_channels
                w = parameter(layer.weight, name + ".weight", (out, channels, k, k))
                inputs = [x, w]
                if layer.bias is not None:
                    inputs.append(parameter(layer.bias, name + ".bias", (out,)))
                emit(
                    "Conv",
                    inputs,
                    y,
                    kernel_shape=[k, k],
                    strides=[stride, stride],
                    pads=[pad] * 4,
                )
                channels = out
            else:
                emit("MaxPool", [x], y, kernel_shape=[k, k], strides=[stride, stride])
            shape = (shape[0], channels, *spatial)
        elif kind is nn.Flatten:
            shape = (shape[0], math.prod(shape[1:]))
            emit("Flatten", [x], y, axis=1)
        elif kind is nn.ReLU:
            emit("Relu", [x], y)
        elif kind is nn.Sigmoid:
            emit("Sigmoid", [x], y)
        elif kind is nn.Tanh:
            emit("Tanh", [x], y)
        elif kind is nn.GELU:
            emit("Gelu", [x], y, approximate=_gelu_mode(layer.approximate))
        elif kind is nn.LeakyReLU:
            slope = _finite_option(name, "negative_slope", layer.negative_slope)
            emit("LeakyRelu", [x], y, alpha=slope)
        elif kind is nn.ELU:
            emit("Elu", [x], y, alpha=_finite_option(name, "alpha", layer.alpha))
        elif kind is nn.SiLU:
            sigmoid = emit("Sigmoid", [x], name + ".sigmoid")
            emit("Mul", [x, sigmoid], y)
        elif kind is nn.Softplus:
            beta, threshold = _softplus_options(layer.beta, layer.threshold)
            # An imported Softplus can use the largest float32 as its
            # no-cutoff sentinel. Neither narrow file type can store that value.
            cutoff = np.float32(threshold) != np.finfo(np.float32).max
            if not cutoff and np.float32(beta) == 1:
                emit("Softplus", [x], y)
            else:
                b = initializer(
                    np.array(beta, np.float32), name + ".beta", positive=True
                )
                z = emit("Mul", [x, b], name + ".scaled")
                p = emit("Softplus", [z], name + ".softplus")
                curve = emit("Div", [p, b], name + ".curve" if cutoff else y)
                if cutoff:
                    t = initializer(
                        np.array(threshold, np.float32), name + ".threshold"
                    )
                    linear = emit("Greater", [z, t], name + ".linear")
                    emit("Where", [linear, x, curve], y)
        else:
            raise TypeError(f"{name}: unsupported ONNX layer {kind.__name__}")
        x = y

    target = helper.make_tensor_value_info("output", elem_type, shape)
    graph = helper.make_graph(nodes, "Sequential", [source], [target], initializers)
    proto = helper.make_model(
        graph,
        producer_name="ember",
        ir_version=ir_version,
        opset_imports=[helper.make_opsetid("", opset)],
    )
    onnx.checker.check_model(proto, full_check=True)
    with tempfile.NamedTemporaryFile(dir=Path(path).parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        onnx.save_model(proto, tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
