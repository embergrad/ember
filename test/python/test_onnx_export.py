"""Exercise the serialized graph with an independent inference engine."""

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
    ort = pytest.importorskip("onnxruntime")
    ember.onnx.export(model, shape, path)
    proto = onnx.load(path)
    onnx.checker.check_model(proto, full_check=True)
    assert proto.ir_version == 9
    assert [(o.domain, o.version) for o in proto.opset_import] == [("", 20)]
    assert all(not node.domain for node in proto.graph.node)
    assert all(t.data_type == onnx.TensorProto.FLOAT for t in proto.graph.initializer)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(
        str(path), options, providers=["CPUExecutionProvider"]
    )
    (source,) = session.get_inputs()
    assert source.name == "input" and tuple(source.shape) == shape
    assert source.type == "tensor(float)"
    return proto.graph, session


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
