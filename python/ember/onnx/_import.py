"""Read a fixed-shape ONNX chain without executing the graph or loading sidecars."""

import math
from pathlib import Path

import numpy as np

from .. import nn
from ._common import MIN_OPSET, require_onnx

_MAX_BYTES = 64 << 20
_MAX_ELEMENTS = 1 << 26
_UNARY = {"Relu": nn.ReLU, "Sigmoid": nn.Sigmoid, "Tanh": nn.Tanh}
_OPS = set(_UNARY) | {
    "Constant",
    "Identity",
    "Transpose",
    "Gemm",
    "MatMul",
    "Add",
    "Conv",
    "MaxPool",
    "Flatten",
    "Reshape",
    "Elu",
    "LeakyRelu",
    "Gelu",
    "Softplus",
    "Mul",
    "Div",
    "Greater",
    "Where",
    "Erf",
    "Pow",
}


def _label(node):
    return f"{node.op_type} {node.name or next(iter(node.output), '?')!r}"


def _check_shape(shape, where):
    if (
        len(shape) > 32
        or any(d <= 0 for d in shape)
        or math.prod(shape) > _MAX_ELEMENTS
    ):
        raise ValueError(f"{where}: expected a bounded, positive static shape")


def _tensor(onnx, tensor, source, where):
    # Do not pass a path to the ONNX loader, checker or NumPy converter. Even
    # a Constant can have an external data reference or a forged element count.
    if tensor.external_data or tensor.data_location or tensor.HasField("segment"):
        raise ValueError(f"{where}: external or segmented data is unsupported")
    shape = tuple(tensor.dims)
    _check_shape(shape, where)
    types = onnx.TensorProto
    if tensor.data_type == types.INT64 and shape == (2,):
        # PyTorch sometimes represents Flatten as Reshape(x, [batch, -1]).
        field, dtype = "int64_data", "<i8"
    elif tensor.data_type == source:
        field, dtype = {
            types.FLOAT: ("float_data", "<f4"),
            types.DOUBLE: ("double_data", "<f8"),
            types.FLOAT16: ("int32_data", "<u2"),
            types.BFLOAT16: ("int32_data", "<u2"),
        }[source]
    else:
        raise ValueError(
            f"{where}: mixed dtype, expected {types.DataType.Name(source)}"
        )
    count = math.prod(shape)
    if any(
        f.name.endswith("_data") and f.name not in {field, "raw_data"}
        for f, _ in tensor.ListFields()
    ) or (tensor.HasField("raw_data") and getattr(tensor, field)):
        raise ValueError(f"{where}: conflicting tensor data fields")
    if tensor.HasField("raw_data"):
        raw = tensor.raw_data
        if len(raw) != count * np.dtype(dtype).itemsize:
            raise ValueError(f"{where}: byte length does not match shape {shape}")
        data = np.frombuffer(raw, dtype=dtype)
    else:
        values = getattr(tensor, field)
        if len(values) != count:
            raise ValueError(f"{where}: element count does not match shape {shape}")
        if field == "int32_data" and any(not 0 <= v <= 65535 for v in values):
            raise ValueError(f"{where}: invalid 16-bit encoding")
        data = np.asarray(values, dtype=dtype)
    if tensor.data_type in (types.FLOAT16, types.BFLOAT16):
        data = data.view(onnx.helper.tensor_dtype_to_np_dtype(source))
    if tensor.data_type != types.INT64:
        try:
            with np.errstate(over="raise"):
                data = data.astype(np.float32, copy=False)
        except FloatingPointError as error:
            raise ValueError(f"{where}: float32 overflow") from error
        if not np.isfinite(data).all():
            raise ValueError(f"{where}: nonfinite model data")
    return data.reshape(shape)


def _read(onnx, path, dtype):
    from google.protobuf.message import DecodeError

    with Path(path).open("rb") as f:
        data = f.read(_MAX_BYTES + 1)
    if len(data) > _MAX_BYTES:
        raise ValueError("ONNX model exceeds 64 MiB")
    try:
        model = onnx.ModelProto.FromString(data)
    except DecodeError as error:
        raise ValueError("invalid ONNX protobuf") from error
    if not 8 <= model.ir_version <= 10:
        raise ValueError(
            f"unsupported ONNX IR version {model.ir_version}, expected 8–10"
        )
    if model.functions or model.training_info:
        raise ValueError("ONNX functions and training graphs are unsupported")
    graph = model.graph
    if len(graph.input) != 1 or len(graph.output) != 1:
        raise ValueError("expected one graph input and one output")
    if graph.sparse_initializer or graph.quantization_annotation:
        raise ValueError("sparse and quantized graphs are unsupported")
    if not 1 <= len(graph.node) <= 4096 or len(graph.initializer) > 8192:
        raise ValueError("expected 1–4096 nodes and at most 8192 initializers")
    types = onnx.TensorProto
    source = graph.input[0].type.tensor_type.elem_type
    if source not in (types.FLOAT, types.DOUBLE, types.FLOAT16, types.BFLOAT16):
        raise ValueError(f"input {graph.input[0].name!r}: unsupported dtype {source}")
    source_name = types.DataType.Name(source)
    if source != types.FLOAT and dtype is None:
        raise ValueError(
            f"input {graph.input[0].name!r}: use dtype='float32' to convert {source_name}"
        )
    for node in graph.node:
        if len(node.input) > 3 or len(node.output) > 2 or len(node.attribute) > 8:
            raise ValueError(f"{_label(node)}: too many inputs, outputs or attributes")
    constants = {}
    users = {name: node for node in graph.node for name in node.input}
    for t in graph.initializer:
        if t.name == graph.input[0].name:
            raise ValueError(f"overridable initializer {t.name!r} is unsupported")
        where = f"initializer {t.name!r}"
        if t.name in users:
            where = f"{_label(users[t.name])}: {where}"
        constants[t.name] = _tensor(onnx, t, source, where)
    for node in graph.node:
        if node.domain or node.overload or node.op_type not in _OPS:
            raise ValueError(
                f"{_label(node)}: unsupported operator or domain {node.domain!r}"
            )
        if not node.output or not node.output[0]:
            raise ValueError(f"{_label(node)}: missing output")
        for attr in node.attribute:
            if len(attr.ints) > 4:
                raise ValueError(f"{_label(node)}: unsupported attribute {attr.name!r}")
            # Exclude subgraphs, lists of tensors and hidden tensor fields
            # before even the schema checker gets to inspect the model.
            for field, value in attr.ListFields():
                if (
                    field.name == "t"
                    and node.op_type == "Constant"
                    and attr.name == "value"
                ):
                    constants[node.output[0]] = _tensor(
                        onnx, value, source, _label(node)
                    )
                elif field.name not in {
                    "name",
                    "type",
                    "doc_string",
                    "i",
                    "f",
                    "s",
                    "ints",
                }:
                    raise ValueError(
                        f"{_label(node)}: unsupported attribute {attr.name!r}"
                    )
    if len(model.opset_import) != 1 or model.opset_import[0].domain:
        raise ValueError("expected only the standard ONNX opset")
    version = model.opset_import[0].version
    if not MIN_OPSET <= version <= 22:
        raise ValueError(f"unsupported ONNX opset {version}, expected {MIN_OPSET}–22")
    if model.ir_version < onnx.helper.find_min_ir_version_for(model.opset_import):
        raise ValueError(f"ONNX IR {model.ir_version} is too old for opset {version}")
    # Check SSA, topological order, arities and attribute names/types. Do not
    # run shape inference or constant folding on an untrusted graph.
    try:
        onnx.checker.check_model(model)
    except onnx.checker.ValidationError as error:
        raise ValueError(f"invalid ONNX graph: {error}") from error
    # The checker validates the schema, but without inference it doesn't
    # enforce input types. Check the data operand (Where starts with a mask).
    for node in graph.node:
        if node.op_type != "Constant":
            schema = onnx.defs.get_schema(node.op_type, version)
            operand = schema.inputs[1 if node.op_type == "Where" else 0]
            if f"tensor({source_name.lower()})" not in operand.types:
                raise ValueError(
                    f"{_label(node)}: {source_name} unsupported in opset {version}"
                )
    return graph, constants


def _uniform(attrs, key, size, default=None):
    values = attrs.get(key, [default] * size)
    if len(values) != size or len(set(values)) != 1 or values[0] is None:
        raise ValueError(f"expected {size} equal values for {key}")
    return values[0]


class _Chain:
    def __init__(self, onnx, graph, constants):
        self.types = onnx.TensorProto
        self.constants = constants
        self.transposed = set()
        self.parameters = {}
        self.nodes = []
        self.info = {v.name: v.type for v in graph.value_info}
        self.info[graph.output[0].name] = graph.output[0].type
        self.output = graph.output[0].name
        self.index = 0
        self.x = graph.input[0].name
        tensor = graph.input[0].type.tensor_type
        self.source = tensor.elem_type
        self.storage = onnx.helper.tensor_dtype_to_np_dtype(self.source)
        self.shape = tuple(d.dim_value for d in tensor.shape.dim)
        if not self.shape:
            raise ValueError(f"input {self.x!r}: expected a batch dimension")
        _check_shape(self.shape, f"input {self.x!r}")

        for node in graph.node:
            attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
            out = node.output[0]
            if node.op_type == "Constant":
                if attrs.keys() == {"value_float"} and self.source == self.types.FLOAT:
                    if not math.isfinite(attrs["value_float"]):
                        raise ValueError(f"{_label(node)}: nonfinite model data")
                    constants[out] = np.array(attrs["value_float"], np.float32)
                elif attrs.keys() != {"value"}:
                    raise ValueError(f"{_label(node)}: expected one tensor constant")
            elif (
                node.op_type in ("Identity", "Transpose") and node.input[0] in constants
            ):
                source = node.input[0]
                if node.op_type == "Transpose" and (
                    constants[source].ndim != 2 or attrs.get("perm", [1, 0]) != [1, 0]
                ):
                    raise ValueError(f"{_label(node)}: expected matrix transpose")
                if (source in self.transposed) != (node.op_type == "Transpose"):
                    self.transposed.add(out)
                constants[out] = constants[source]
            else:
                self.nodes.append((node, attrs))
        for name, array in constants.items():
            dtype = self.source if array.dtype == np.float32 else self.types.INT64
            shape = array.T.shape if name in self.transposed else array.shape
            self.check(name, shape, dtype, f"constant {name!r}")

    def check(self, name, shape, dtype, where):
        _check_shape(shape, where)
        if name in self.info:
            t = self.info[name].tensor_type
            if t.elem_type != dtype:
                raise ValueError(f"{where}: wrong dtype for {name!r}")
            if t.HasField("shape") and tuple(d.dim_value for d in t.shape.dim) != shape:
                raise ValueError(f"{where}: expected shape {shape} for {name!r}")

    def parameter(self, name, role, shape, transpose=False, *, row=False):
        value = self.constants.get(name)
        if value is None or value.dtype != np.float32:
            raise ValueError(f"expected FP32 {role} initializer {name!r}")
        if role == "bias" and name in self.transposed:
            raise ValueError("unsupported transposed bias")
        data = value.T if transpose else value
        if row and data.ndim == 1:
            data = data.reshape(1, -1)
        if data.shape != shape:
            raise ValueError(f"{role} {name!r} does not match {shape}")
        # Identity aliases retain the same array. Equal data in two distinct
        # initializers, however, must not tie two independently trained layers.
        key = id(value)
        if key not in self.parameters:
            self.parameters[key] = (nn.Parameter(data, role), transpose)
        param, orientation = self.parameters[key]
        if orientation != transpose or param.shape != shape:
            raise ValueError(f"incompatible uses of shared parameter {name!r}")
        return param

    def peek(self):
        return self.nodes[self.index][0] if self.index < len(self.nodes) else None

    def take(self, op, *inputs, shape=None, boolean=False):
        node = self.peek()
        if node is None:
            raise ValueError(f"missing {op}")
        actual = tuple(node.input)
        if node.op_type != op or not (
            actual == inputs or op in ("Mul", "Add") and actual == inputs[::-1]
        ):
            raise ValueError(
                f"{_label(node)}: branch or unexpected inputs, expected {op}{inputs}"
            )
        self.index += 1
        if shape is not None:
            self.shape = shape
        dtype = self.types.BOOL if boolean else self.source
        self.check(node.output[0], self.shape, dtype, _label(node))
        self.x = node.output[0]
        return self.x

    def affine(self, node, attrs):
        op = node.op_type
        weight = node.input[1]
        value = self.constants.get(weight)
        if value is None or value.dtype != np.float32:
            raise ValueError(f"expected FP32 weight initializer {weight!r}")
        bias = node.input[2] if len(node.input) == 3 else ""
        # Initialize directly from validated arrays. The public constructors
        # draw random weights and would advance the caller's RNG on load.
        if op != "Conv":
            if len(self.shape) != 2 or value.ndim != 2:
                raise ValueError("Linear requires matrix input and weight")
            if attrs.get("transA", 0) or attrs.get("transB", 0) not in (0, 1):
                raise ValueError("unsupported transA or transB")
            if attrs.get("alpha", 1) != 1 or attrs.get("beta", 1) != 1:
                raise ValueError("Gemm requires unit alpha and beta")
            transpose = (weight in self.transposed) == bool(attrs.get("transB", 0))
            width = value.shape[int(transpose)]
            layer = nn.Linear.__new__(nn.Linear)
            layer.in_features, layer.out_features = self.shape[1], width
            layer.weight = self.parameter(
                weight, "weight", (width, self.shape[1]), transpose
            )
            self.take(op, self.x, *node.input[1:], shape=(self.shape[0], width))
            add = self.peek()
            if op == "MatMul" and add is not None and add.op_type == "Add":
                bias = add.input[1] if add.input[0] == self.x else add.input[0]
                self.take("Add", self.x, bias)
            bias_shape = (1, width)
        else:
            if value.ndim != 4 or value.shape[2] != value.shape[3]:
                raise ValueError("Conv requires square OIHW weights")
            width, channels, kernel, _ = value.shape
            if len(self.shape) != 4 or self.shape[1] != channels:
                raise ValueError("Conv expects matching NCHW input channels")
            layer = nn.Conv2d.__new__(nn.Conv2d)
            layer.in_channels, layer.out_channels = channels, width
            layer.weight = self.parameter(weight, "weight", value.shape)
            layer.kernel_size, layer.stride, layer.padding = self.spatial(
                node, attrs, kernel, width
            )
            bias_shape = (width,)
        layer.bias = (
            self.parameter(bias, "bias", bias_shape, row=op != "Conv") if bias else None
        )
        return layer

    def spatial(self, node, attrs, kernel=None, channels=None):
        if len(self.shape) != 4:
            raise ValueError("expected NCHW input")
        if attrs.get("auto_pad", b"NOTSET") != b"NOTSET":
            raise ValueError("unsupported auto_pad")
        if attrs.get("group", 1) != 1 or attrs.get("dilations", [1, 1]) != [1, 1]:
            raise ValueError("unsupported group or dilations")
        if attrs.get("ceil_mode", 0) or attrs.get("storage_order", 0):
            raise ValueError("unsupported ceil_mode or storage_order")
        k = _uniform(attrs, "kernel_shape", 2, kernel)
        s = _uniform(attrs, "strides", 2, 1)
        p = _uniform(attrs, "pads", 4, 0)
        if k <= 0 or (kernel is not None and k != kernel):
            raise ValueError("invalid kernel_shape")
        if not 0 < s <= _MAX_ELEMENTS or not 0 <= p <= _MAX_ELEMENTS:
            raise ValueError("invalid strides or pads")
        if kernel is None and p:
            raise ValueError("MaxPool pads must be zero")
        size = tuple((d + 2 * p - k) // s + 1 for d in self.shape[2:])
        shape = (self.shape[0], channels or self.shape[1], *size)
        self.take(node.op_type, self.x, *node.input[1:], shape=shape)
        if len(node.output) == 2 and node.output[1]:
            self.check(node.output[1], shape, self.types.INT64, _label(node))
        return k, s, p

    def scalar(self, op, expected=None):
        node = self.peek()
        if node is None or node.op_type != op:
            raise ValueError(f"expected {op} with a scalar")
        key = node.input[1] if node.input[0] == self.x else node.input[0]
        value = self.constants.get(key)
        if value is None or value.dtype != np.float32 or value.shape != ():
            raise ValueError(f"{_label(node)}: expected FP32 scalar {key!r}")
        # Match a formula's literal at the file's precision, not with an
        # epsilon that could turn a different function into an Ember layer.
        if expected is not None and value.item() != np.float32(
            self.storage.type(expected)
        ):
            raise ValueError(f"{_label(node)}: expected scalar {expected}")
        self.take(op, self.x, key, boolean=op == "Greater")
        return value.item()

    def follows(self, op):
        node = self.peek()
        return node is not None and node.op_type == op

    def softplus(self):
        x = self.x
        scaled = self.follows("Mul")
        beta = self.scalar("Mul") if scaled else 1.0
        z = self.x
        self.take("Softplus", z)
        if scaled:
            self.scalar("Div", beta)
        if self.follows("Greater"):
            result, self.x = self.x, z
            threshold = self.scalar("Greater")
            self.take("Where", self.x, x, result)
        else:
            # The direct ONNX op has no linear cutoff.
            threshold = np.finfo(np.float32).max.item()
        return nn.Softplus(beta=beta, threshold=threshold)

    def gelu(self):
        # Older opsets have no Gelu. Accept only PyTorch's two formulas,
        # checking every operand, including the residual uses of x.
        x = self.x
        exact = self.follows("Div")
        if exact:
            self.scalar("Div", math.sqrt(2))
            self.take("Erf", self.x)
        else:
            if self.follows("Pow"):
                self.scalar("Pow", 3)
            else:
                self.take("Mul", x, x)
                self.take("Mul", self.x, x)
            self.scalar("Mul", 0.044715)
            self.take("Add", self.x, x)
            self.scalar("Mul", math.sqrt(2 / math.pi))
            self.take("Tanh", self.x)
        self.scalar("Add", 1)
        if self.follows("Mul") and x in self.peek().input:
            self.take("Mul", self.x, x)
            self.scalar("Mul", 0.5)
        else:
            self.scalar("Mul", 0.5)
            self.take("Mul", self.x, x)
        return nn.GELU(approximate="none" if exact else "tanh")

    def layer(self, node, attrs):
        op, x = node.op_type, self.x
        if op in ("Gemm", "MatMul", "Conv"):
            return self.affine(node, attrs)
        if op == "MaxPool":
            kernel, stride, _ = self.spatial(node, attrs)
            return nn.MaxPool2d(kernel, stride)
        if op in ("Flatten", "Reshape"):
            if attrs.get("axis", 1) != 1:
                raise ValueError("expected Flatten axis=1")
            batch, width = self.shape[0], math.prod(self.shape[1:])
            if op == "Reshape":
                target = self.constants.get(node.input[1])
                if target is None or target.dtype != np.int64:
                    raise ValueError("expected constant int64 flatten shape")
                a, b = target.tolist()
                # Torch writes literal dimensions with allowzero=1. Only
                # allowzero=0 permits a zero to copy the batch dimension.
                allowzero = attrs.get("allowzero", 0)
                if allowzero not in (0, 1):
                    raise ValueError("invalid Reshape allowzero")
                if a == 0 and not allowzero:
                    a = batch
                if a not in (-1, batch) or b not in (-1, width) or a == b == -1:
                    raise ValueError("Reshape must flatten all axes after batch")
            self.take(op, x, *node.input[1:], shape=(batch, width))
            return nn.Flatten()
        if op == "Softplus" or (op == "Mul" and tuple(node.input) != (x, x)):
            return self.softplus()
        if op in ("Div", "Pow", "Mul"):
            return self.gelu()
        self.take(op, x)
        if op == "Sigmoid" and self.follows("Mul") and x in self.peek().input:
            self.take("Mul", x, self.x)
            return nn.SiLU()
        if op in _UNARY:
            return _UNARY[op]()
        if op == "LeakyRelu":
            return nn.LeakyReLU(negative_slope=attrs.get("alpha", 0.01))
        if op == "Elu":
            return nn.ELU(alpha=attrs.get("alpha", 1.0))
        if op == "Gelu":
            return nn.GELU(
                approximate=attrs.get("approximate", b"none").decode("ascii")
            )
        raise ValueError("unsupported operator outside a recognized layer")

    def build(self):
        layers = []
        while self.index < len(self.nodes):
            node, attrs = self.nodes[self.index]
            try:
                layers.append(self.layer(node, attrs))
            except ValueError as error:
                prefix = f"{_label(node)}: "
                if str(error).startswith(prefix):
                    raise
                raise ValueError(prefix + str(error)) from error
        if not layers or self.x != self.output:
            raise ValueError(
                f"graph output {self.output!r} does not end the layer chain at {self.x!r}"
            )
        return nn.Sequential(*layers).eval()


def load(path, *, dtype=None) -> nn.Sequential:
    """Load a fixed-shape ONNX chain as trainable FP32 Ember layers.

    Accept one input and one output, opsets 18–22, IR 8–10 and inline weights.
    The file limit is 64 MiB. No external data or model code is loaded.
    Move the result to its target device before creating an optimizer.

    :param path: Path to a binary ONNX model.
    :param dtype: By default accept only FP32. Pass ``"float32"`` to convert
        a uniform FP16, BF16 or FP64 model to FP32. This can change rounding
        and results. The original precision is not used for computation.
    :return: A CPU Sequential in evaluation mode with shared parameters preserved.
    :raises ImportError: If the optional ONNX dependency is missing.
    :raises ValueError: If the graph is invalid or outside the supported subset.
    """
    onnx = require_onnx()
    if dtype is not None and (not isinstance(dtype, str) or dtype != "float32"):
        raise ValueError("load supports only dtype='float32' for conversion")
    graph, constants = _read(onnx, path, dtype)
    return _Chain(onnx, graph, constants).build()
