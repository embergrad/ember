"""Exercise ONNX interchange through the installed public Python API."""

import numpy as np
import pytest

import ember
from ember import nn

onnx = pytest.importorskip("onnx")
helper = onnx.helper
T = onnx.TensorProto
GPU = pytest.param(
    "gpu", marks=pytest.mark.skipif(not ember.gpu_count(), reason="no GPU")
)


@pytest.mark.parametrize("device", ["cpu", GPU])
@pytest.mark.parametrize("kind", ["mlp", "cnn"])
def test_torch_predictions_and_sgd(tmp_path, kind, device):
    torch = pytest.importorskip("torch")
    pytest.importorskip("onnxscript")
    ort = pytest.importorskip("onnxruntime")
    torch.manual_seed(73)
    t = torch.nn
    if kind == "mlp":
        shape = (5, 7)
        shared = t.Linear(4, 4)
        model = t.Sequential(t.Linear(7, 4, bias=False), shared, t.SiLU(), shared)
    else:
        shape = (3, 2, 8, 10)
        model = t.Sequential(
            t.Conv2d(2, 3, 3, padding=1),
            t.ReLU(),
            t.MaxPool2d(2),
            t.Flatten(),
            t.Linear(60, 5),
        )
    path = tmp_path / "torch.onnx"
    torch.onnx.export(model.eval(), torch.randn(shape), path, external_data=False)
    imported = ember.onnx.load(path)
    assert type(imported) is nn.Sequential and not imported.training
    assert all(not layer.training for layer in imported)
    assert all(p.device == "cpu" for p in imported.parameters())
    imported.to(device)
    if kind == "mlp":
        assert imported[1].weight is imported[3].weight
        assert imported[1].bias is imported[3].bias

    x = torch.randn(shape)
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    (runtime,) = session.run(None, {session.get_inputs()[0].name: x.numpy()})
    expected = model.train()(x)
    imported.train()
    opt = ember.optim.SGD(imported.parameters(), lr=0.03)
    tape = ember.autograd.Tape()
    actual = imported(tape.input(ember.Tensor(x.numpy(), device=device)))
    result = actual.numpy()
    assert result.shape == runtime.shape == tuple(expected.shape)
    assert result.dtype == runtime.dtype == np.float32
    np.testing.assert_allclose(result, runtime, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(result, expected.detach().numpy(), rtol=1e-4, atol=1e-5)

    torch_opt = torch.optim.SGD(model.parameters(), lr=0.03)
    expected.square().sum().backward()
    torch_opt.step()
    tape.backward((actual * actual).sum())
    opt.step()
    for p, ref in zip(imported.parameters(), model.parameters(), strict=True):
        np.testing.assert_allclose(
            p.grad.reshape(ref.shape), ref.grad.numpy(), rtol=2e-4, atol=2e-5
        )
        np.testing.assert_allclose(
            p.numpy().reshape(ref.shape), ref.detach().numpy(), rtol=1e-4, atol=1e-5
        )


@pytest.mark.parametrize("opset", [18, 20])
def test_torch_activations(tmp_path, opset):
    torch = pytest.importorskip("torch")
    pytest.importorskip("onnxscript")
    t = torch.nn
    model = t.Sequential(
        t.LeakyReLU(0.125),
        t.ELU(0.75),
        t.GELU(),
        t.GELU(approximate="tanh"),
        t.SiLU(),
        t.Softplus(),
        t.Softplus(2.0, 1.5),
        t.Sigmoid(),
        t.Tanh(),
    ).eval()
    path = tmp_path / "activations.onnx"
    torch.onnx.export(
        model, torch.zeros(2, 7), path, opset_version=opset, external_data=False
    )
    imported = ember.onnx.load(path)
    x = torch.linspace(-4, 4, 14).reshape(2, 7)
    for layer, ref in zip(imported, model, strict=True):
        assert type(layer).__name__ == type(ref).__name__
        np.testing.assert_allclose(
            layer(x.numpy()), ref(x).numpy(), rtol=1e-4, atol=1e-5
        )


def test_ember_round_trip(tmp_path):
    tied = nn.Linear(5, 5)
    model = nn.Sequential(
        nn.Conv2d(2, 3, 3, stride=2, padding=1),
        nn.LeakyReLU(negative_slope=0.125),
        nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(18, 5, bias=False),
        nn.ReLU(),
        nn.ELU(alpha=0.75),
        nn.GELU(approximate="tanh"),
        nn.Sigmoid(),
        nn.Tanh(),
        tied,
        nn.SiLU(),
        nn.Softplus(beta=2, threshold=0.25),
        tied,
    ).eval()
    x = np.random.default_rng(73).standard_normal((3, 2, 8, 12), dtype=np.float32)
    path = tmp_path / "ember.onnx"
    ember.onnx.export(model, x.shape, path)
    state = ember.get_rng_state()
    result = ember.onnx.load(str(path))
    np.testing.assert_array_equal(ember.get_rng_state(), state)
    assert [type(layer) for layer in model] == [type(layer) for layer in result]
    assert result[-1].weight is result[-4].weight
    assert result[-1].bias is result[-4].bias
    for before, after in zip(model.parameters(), result.parameters(), strict=True):
        assert before.shape == after.shape
        assert before.numpy().tobytes() == after.numpy().tobytes()
    np.testing.assert_array_equal(result(x), model(x))


def graph(nodes, weights=(), *, shape=(2, 3), output=(2, 3), dtype=T.FLOAT):
    return helper.make_model(
        helper.make_graph(
            nodes,
            "chain",
            [helper.make_tensor_value_info("x", dtype, shape)],
            [helper.make_tensor_value_info("y", dtype, output)],
            list(weights),
        ),
        opset_imports=[helper.make_opsetid("", 20)],
        ir_version=9,
    )


def load(tmp_path, model, **options):
    path = tmp_path / "external.onnx"
    path.write_bytes(model.SerializeToString())
    return ember.onnx.load(path, **options)


def test_transposed_matmul_and_identity_bias(tmp_path):
    weight = np.arange(12, dtype=np.float32).reshape(4, 3)
    bias = np.array([-5, 0, 2, 7], np.float32)
    nodes = [
        helper.make_node("Transpose", ["weight"], ["w"], perm=[1, 0]),
        helper.make_node("Identity", ["bias"], ["b"]),
        helper.make_node("MatMul", ["x", "w"], ["z"]),
        helper.make_node("Add", ["b", "z"], ["y"]),
    ]
    weights = [
        onnx.numpy_helper.from_array(weight, "weight"),
        helper.make_tensor("bias", T.FLOAT, [4], bias),
    ]
    model = load(tmp_path, graph(nodes, weights, output=(2, 4)))
    x = np.arange(6, dtype=np.float32).reshape(2, 3)
    np.testing.assert_array_equal(model(x), x @ weight.T + bias)


@pytest.mark.parametrize(
    "op, attrs, reason",
    [
        ("Sin", {}, "unsupported operator"),
        ("Relu", {"domain": "vendor"}, "domain"),
        ("Flatten", {"axis": 0}, "axis"),
        ("Gelu", {"approximate": "fast"}, "approximate"),
        ("MaxPool", {"kernel_shape": [2, 3]}, "kernel_shape"),
        ("MaxPool", {"kernel_shape": [2, 2], "ceil_mode": 1}, "ceil_mode"),
        ("MaxPool", {"kernel_shape": [2, 2], "pads": [1] * 4}, "pads"),
    ],
)
def test_bad_operator(tmp_path, op, attrs, reason):
    node = helper.make_node(op, ["x"], ["y"], name="bad_layer", **attrs)
    with pytest.raises(ValueError, match=f"bad_layer.*{reason}"):
        load(tmp_path, graph([node], shape=(2, 3, 5, 5)))


def test_unrecognized_attribute(tmp_path):
    node = helper.make_node("Relu", ["x"], ["y"], name="bad_attr", slope=0.3)
    with pytest.raises(ValueError) as exc:
        load(tmp_path, graph([node]))
    assert "bad_attr" in str(exc.value) and "slope" in str(exc.value)


def test_branch_and_forged_silu(tmp_path):
    nodes = [
        helper.make_node("Sigmoid", ["x"], ["s"]),
        helper.make_node("Relu", ["x"], ["y"], name="fork"),
    ]
    with pytest.raises(ValueError, match="fork.*branch"):
        load(tmp_path, graph(nodes))
    nodes[1] = helper.make_node("Mul", ["x", "x"], ["y"], name="square")
    with pytest.raises(ValueError, match="square.*inputs"):
        load(tmp_path, graph(nodes))


@pytest.mark.parametrize(
    "damage, reason",
    [
        ("external", "external"),
        ("short", "byte length"),
        ("huge", "shape"),
        ("typed", "element count"),
        ("dtype", "FP32"),
        ("shape", "weight"),
    ],
)
def test_bad_weight(tmp_path, damage, reason):
    w = onnx.numpy_helper.from_array(np.eye(3, dtype=np.float32), "w")
    if damage == "external":
        onnx.external_data_helper.set_external_data(w, "../secret.bin")
        w.ClearField("raw_data")
    elif damage == "short":
        w.raw_data = w.raw_data[:-1]
    elif damage == "huge":
        w.dims[:] = [2**61, 2**61]
    elif damage == "typed":
        w.ClearField("raw_data")
        w.float_data.append(1)
    elif damage == "dtype":
        w.data_type = T.INT32
    else:
        w.dims[:] = [1, 9]
    node = helper.make_node("Gemm", ["x", "w"], ["y"], name="projection")
    with pytest.raises(ValueError, match=f"projection.*{reason}"):
        load(tmp_path, graph([node], [w]))


def test_bad_file_and_metadata(tmp_path):
    path = tmp_path / "damaged.onnx"
    path.write_bytes(b"\x0a\xff")
    with pytest.raises(ValueError, match="protobuf"):
        ember.onnx.load(path)
    node = helper.make_node("Relu", ["x"], ["y"], name="act")
    with pytest.raises(ValueError, match="act.*shape"):
        load(tmp_path, graph([node], output=(2, 4)))
    with pytest.raises(ValueError, match="static"):
        load(tmp_path, graph([node], shape=("batch", 3)))
    model = graph([node])
    model.opset_import[0].version = 17
    with pytest.raises(ValueError, match="opset"):
        load(tmp_path, model)
