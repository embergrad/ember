"""Exercise the serialized graph with an independent inference engine."""

import platform
import sys

import numpy as np
import pytest

import ember
from ember import nn


def test_export_requires_extra_only_at_call_time(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "onnx", None)
    with pytest.raises(ImportError, match=r"ember-mojo\[onnx\]"):
        ember.onnx.export(nn.Sequential(nn.ReLU()).eval(), (1, 2), tmp_path / "m.onnx")


@pytest.fixture
def onnx():
    return pytest.importorskip("onnx")


def _session(onnx, path, model, shape):
    ember.onnx.export(model, shape, path)
    proto = onnx.load(path)
    onnx.checker.check_model(proto, full_check=True)
    assert proto.ir_version == 9
    assert [(o.domain, o.version) for o in proto.opset_import] == [("", 20)]
    assert all(not node.domain for node in proto.graph.node)
    assert all(t.data_type == onnx.TensorProto.FLOAT for t in proto.graph.initializer)
    session = _runtime(path)
    (source,) = session.get_inputs()
    assert source.name == "input" and tuple(source.shape) == shape
    assert source.type == "tensor(float)"
    return proto.graph, session


def _runtime(path):
    ort = pytest.importorskip("onnxruntime")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def _compare(session, x, expected):
    (actual,) = session.run(["output"], {"input": x})
    assert (
        actual.shape == expected.shape and actual.dtype == expected.dtype == np.float32
    )
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("device", ["cpu", "gpu"])
@pytest.mark.parametrize("network", ["mlp", "cnn"])
def test_frozen_models(onnx, tmp_path, network, device):
    if device == "gpu" and not ember.gpu_count():
        pytest.skip("requires a GPU")
    rng = np.random.default_rng(31)
    if network == "mlp":
        shape = (3, 7)
        model = nn.Sequential(nn.Linear(7, 5), nn.ReLU(), nn.Linear(5, 2, bias=False))
    else:
        shape = (2, 2, 9, 13)
        model = nn.Sequential(
            nn.Conv2d(2, 3, 3, padding=1, stride=2),  # 5 x 7
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 2 x 3
            nn.Conv2d(3, 2, 1, bias=False),
            nn.MaxPool2d(2, stride=1),  # 1 x 2
            nn.Flatten(),
            nn.Linear(4, 5),
        )
    state = {
        k: rng.standard_normal(v.shape, dtype=np.float32)
        for k, v in model.state_dict(named=True).items()
    }
    model.load_state_dict(state, named=True)
    model.eval().requires_grad_(False).to(device)
    before = ember.get_rng_state()
    _, session = _session(onnx, tmp_path / "model.onnx", model, shape)
    np.testing.assert_array_equal(ember.get_rng_state(), before)
    assert all(not layer.training for _, layer in model.named_modules())
    for name, p in model.named_parameters():
        assert not p.requires_grad and p.grad is None and p.device.startswith(device)
        np.testing.assert_array_equal(p.numpy(), state[name])
    for _ in range(3):
        x = rng.standard_normal(shape, dtype=np.float32)
        tape = ember.autograd.Tape()
        expected = model(tape.input(ember.Tensor(x, device=device))).numpy()
        _compare(session, x, expected)


def test_reused_layers_and_tied_weights(onnx, tmp_path):
    a, b = nn.Linear(3, 3), nn.Linear(3, 3)
    b.weight = a.weight
    block = nn.Sequential(a, nn.Tanh())
    model = nn.Sequential(block, b, block).eval()
    x = np.arange(6, dtype=np.float32).reshape(2, 3)
    graph, session = _session(onnx, tmp_path / "shared.onnx", model, x.shape)
    assert len(graph.initializer) == 3
    first, middle, last = [n for n in graph.node if n.op_type == "Gemm"]
    assert first.input[1] == middle.input[1] == last.input[1]
    assert first.input[2] == last.input[2] != middle.input[2]
    _compare(session, x, model(x))


@pytest.mark.parametrize(
    "layer",
    [
        nn.ReLU(),
        nn.Sigmoid(),
        nn.Tanh(),
        nn.LeakyReLU(negative_slope=0.25),
        nn.ELU(alpha=1.75),
        nn.GELU(),
        nn.GELU(approximate="tanh"),
        nn.SiLU(),
        nn.Softplus(beta=1.5, threshold=2.25),
        nn.Softplus(threshold=100),
    ],
)
def test_activation_boundaries(onnx, tmp_path, layer):
    x = np.array(
        [[-100, -20, -2.5, -1, -1e-8, 0, 1e-8, 1.5, 1.501, 2, 100, 1000]], np.float32
    )
    model = nn.Sequential(layer).eval()
    _, session = _session(onnx, tmp_path / "activation.onnx", model, x.shape)
    _compare(session, x, model(x))


def test_refuse_unsupported_models_before_replacing_file(onnx, tmp_path):
    class Doubled(nn.ReLU):
        def forward(self, x):
            return 2 * super().forward(x)

    path = tmp_path / "existing.onnx"
    path.write_bytes(b"original")
    model = nn.Sequential(nn.ReLU(), nn.Sequential(Doubled()))
    with pytest.raises(ValueError, match="eval"):
        ember.onnx.export(model, (2, 4), path)
    model.eval()
    with pytest.raises(TypeError, match=r"model\.1\.0.*Doubled"):
        ember.onnx.export(model, (2, 4), path)
    model[0].train()
    with pytest.raises(ValueError, match=r"model\.0.*eval"):
        ember.onnx.export(model, (2, 4), path)
    assert model[0].training and not model.training
    with pytest.raises(TypeError, match="Sequential"):
        ember.onnx.export(nn.ReLU().eval(), (2, 4), path)
    model = nn.Sequential(nn.ReLU()).eval()
    model[0].forward = lambda x: x
    with pytest.raises(TypeError, match="override"):
        ember.onnx.export(model, (2, 4), path)
    assert path.read_bytes() == b"original"


@pytest.mark.parametrize(
    "shape", [(), (0, 3), (-1, 3), (None, 3), (1.0, 3), (True, 3), (2, 4), (2, 2, 3)]
)
def test_fixed_shape_required(onnx, tmp_path, shape):
    model = nn.Sequential(nn.Linear(3, 2)).eval()
    with pytest.raises((ValueError, TypeError), match="input_shape|expected"):
        ember.onnx.export(model, shape, tmp_path / "invalid.onnx")


def test_invalid_cnn_shapes(onnx, tmp_path):
    model = nn.Sequential(nn.Conv2d(2, 3, 3), nn.MaxPool2d(2)).eval()
    with pytest.raises(ValueError, match="channels"):
        ember.onnx.export(model, (2, 1, 8, 8), tmp_path / "invalid.onnx")
    with pytest.raises(ValueError, match=r"model\.1.*kernel"):
        ember.onnx.export(model, (2, 2, 3, 8), tmp_path / "invalid.onnx")


@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float64"])
@pytest.mark.parametrize(
    "case",
    [
        "cnn",
        "gelu",
        "tanh_gelu",
        "silu",
        "softplus",
        "scaled_softplus",
        "elu",
        "leaky",
        "sigmoid",
        "tanh",
    ],
)
def test_explicit_file_dtype(onnx, tmp_path, dtype, case):
    from ml_dtypes import bfloat16
    from onnx.reference import ReferenceEvaluator

    storage, code, rtol, atol = {
        "float16": (np.float16, onnx.TensorProto.FLOAT16, 0.002, 0.0005),
        "bfloat16": (bfloat16, onnx.TensorProto.BFLOAT16, 0.02, 0.005),
        "float64": (np.float64, onnx.TensorProto.DOUBLE, 1e-5, 1e-6),
    }[dtype]
    if case == "cnn":
        model = nn.Sequential(
            nn.Conv2d(1, 2, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(12, 3),
        )
        rng = np.random.default_rng(45)
        state = {
            k: rng.uniform(-0.3, 0.3, v.shape).astype(np.float32)
            for k, v in model.state_dict(named=True).items()
        }
        model.load_state_dict(state, named=True)
        x = rng.uniform(-1, 1, (2, 1, 4, 6)).astype(storage)
    else:
        layer = {
            "gelu": nn.GELU(),
            "tanh_gelu": nn.GELU(approximate="tanh"),
            "silu": nn.SiLU(),
            "softplus": nn.Softplus(beta=1.5, threshold=2.25),
            "scaled_softplus": nn.Softplus(beta=1.5, threshold=3.4028235e38),
            "elu": nn.ELU(alpha=0.75),
            "leaky": nn.LeakyReLU(negative_slope=0.2),
            "sigmoid": nn.Sigmoid(),
            "tanh": nn.Tanh(),
        }[case]
        model = nn.Sequential(layer)
        x = np.array([[-3, -1.25, -0.25, 0, 1, 1.5, 1.75, 4]], dtype=storage)
    model.eval()
    path = tmp_path / "converted.onnx"
    ember.onnx.export(model, x.shape, path, dtype=dtype)
    proto = onnx.load(path)
    onnx.checker.check_model(proto, full_check=True)
    assert (proto.opset_import[0].version, proto.ir_version) == (
        (22, 10) if dtype == "bfloat16" else (20, 9)
    )
    assert proto.graph.input[0].type.tensor_type.elem_type == code
    assert proto.graph.output[0].type.tensor_type.elem_type == code
    for tensor in proto.graph.initializer:
        assert tensor.data_type == code
        if case == "cnn":
            key = tensor.name.removeprefix("model.")
            np.testing.assert_array_equal(
                onnx.numpy_helper.to_array(tensor), state[key].astype(storage)
            )
    # ORT's CPU provider lacks several BF16 and double kernels. ORT 1.32 on Linux ARM
    # approximates GELU in half precision and tests that with rtol 0.02, atol 0.01,
    # so the reference evaluator also checks both GELU files with the strict limits.
    gelu = case in ("gelu", "tanh_gelu")
    engines = []
    if dtype == "float16":
        arm = (sys.platform, platform.machine()) == ("linux", "aarch64")
        limits = (0.02, 0.01) if gelu and arm else (rtol, atol)
        engines.append((_runtime(path), *limits))
    if dtype != "float16" or gelu:
        engines.append((ReferenceEvaluator(proto), rtol, atol))
    if dtype == "bfloat16":
        tape = ember.autograd.Tape(dtype)
        expected = model(tape.input(x.astype(np.float32))).numpy()
    else:
        expected = model(x.astype(np.float32))
    for engine, rtol, atol in engines:
        (result,) = engine.run(None, {"input": x})
        assert result.dtype == storage
        np.testing.assert_allclose(
            result.astype(np.float64), expected, rtol=rtol, atol=atol
        )


@pytest.mark.parametrize(
    "beta, threshold", [(1.5, 20.0), (1.0, np.finfo(np.float32).max.item())]
)
def test_float16_softplus_large_curve(onnx, tmp_path, beta, threshold):
    from onnx.reference import ReferenceEvaluator

    x = np.array([[0.0, 10.0, 15.0]], dtype=np.float16)
    model = nn.Sequential(nn.Softplus(beta=beta, threshold=threshold)).eval()
    path = tmp_path / "tail.onnx"
    ember.onnx.export(model, x.shape, path, dtype="float16")
    # exp(15) would overflow float16 before taking the log.
    for engine in (_runtime(path), ReferenceEvaluator(onnx.load(path))):
        (actual,) = engine.run(None, {"input": x})
        np.testing.assert_allclose(actual, model(x.astype(np.float32)), rtol=0.001)


def test_no_silent_fallback_or_overflow(onnx, tmp_path):
    path = tmp_path / "invalid.onnx"
    model = nn.Sequential(nn.Linear(2, 1)).eval()
    for dtype in ("int32", "int64", "bool", "fp8", None):
        with pytest.raises(ValueError, match="dtype"):
            ember.onnx.export(model, (1, 2), path, dtype=dtype)
    model[0].weight = nn.Parameter([[0.0, np.nan]])
    with pytest.raises(ValueError, match="weight.*finite"):
        ember.onnx.export(model, (1, 2), path)
    model[0].weight = nn.Parameter([[0.0, 65536.0]])
    with pytest.raises(ValueError, match="weight.*float16"):
        ember.onnx.export(model, (1, 2), path, dtype="float16")
    model = nn.Sequential(nn.Softplus(beta=1e-10)).eval()
    with pytest.raises(ValueError, match="beta.*zero"):
        ember.onnx.export(model, (1, 2), path, dtype="float16")
    assert not path.exists()
