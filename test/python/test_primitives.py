"""Numerical coverage for the 0.4.5 primitives."""

import numpy as np
import pytest

import ember
from ember.autograd import Tape
from ember.nn.functional import cross_entropy, one_hot


@pytest.fixture(params=["cpu", "gpu"])
def device(request):
    if request.param == "gpu" and not ember.gpu_count():
        pytest.skip("requires a GPU")
    return request.param


def test_factory_cast_and_masks(device):
    x = ember.arange(-9, 9, device=device).reshape(2, 9)
    a = np.arange(-9, 9).reshape(2, 9)
    assert x.dtype == "int64"
    np.testing.assert_array_equal(x.numpy(), a)
    np.testing.assert_array_equal(x.cast("bool").numpy(), a != 0)
    f = x.cast("float32")
    mask = f >= 0
    assert mask.dtype == "bool"
    np.testing.assert_array_equal(
        ember.zeros_like(mask).numpy(), np.zeros_like(a, bool)
    )
    np.testing.assert_array_equal(mask.numpy(), a >= 0)
    np.testing.assert_array_equal(mask.cast("int64").numpy(), a >= 0)
    np.testing.assert_array_equal(ember.where(mask, f, -f).numpy(), np.abs(a))
    np.testing.assert_array_equal(
        f.masked_fill(mask, 5).numpy(), np.where(a >= 0, 5, a)
    )
    np.testing.assert_array_equal(ember.zeros_like(x).numpy(), np.zeros_like(a))
    np.testing.assert_array_equal(ember.ones(3, device=device).numpy(), np.ones(3))
    np.testing.assert_array_equal(ember.full(3, 5, device=device).numpy(), [5] * 3)
    for fn in (ember.rand, ember.randn):
        ember.seed(123)
        r = fn((3, 7), device=device).numpy()
        ember.seed(123)
        np.testing.assert_array_equal(r, fn((3, 7), device=device).numpy())
        assert np.isfinite(r).all() and r.std() > 0


def test_zeros(device):
    x = ember.zeros((2, 3), device=device)
    assert x.dtype == "float32" and x.device.startswith(device)
    np.testing.assert_array_equal(x.numpy(), np.zeros((2, 3), np.float32))
    y = ember.zeros(3, dtype="int64", device=device)
    assert y.dtype == "int64"
    np.testing.assert_array_equal(y.numpy(), [0, 0, 0])
    # Tensor.zeros takes the dtype before the device.
    with pytest.raises(TypeError):
        ember.zeros((2, 3), device)
    assert ember.Tensor.zeros((2,), "int32", device).dtype == "int32"


LOW, HIGH = -(2**31), 2**31 - 1


def test_integers_within_limits(device):
    for values in ([LOW, HIGH], np.array([LOW, HIGH])):
        x = ember.Tensor(values, device)
        assert x.dtype == "int32"
        np.testing.assert_array_equal(x.numpy(), [LOW, HIGH])
        x.copy_from([0, 0])
        x.copy_from(values)
        np.testing.assert_array_equal(x.numpy(), [LOW, HIGH])
    small = ember.Tensor(np.array([0, HIGH], np.uint64), device)
    assert small.dtype == "int32"
    np.testing.assert_array_equal(small.numpy(), [0, HIGH])
    wide = [-(2**63), 2**63 - 1]
    x = ember.Tensor(wide, device, dtype="int64")
    np.testing.assert_array_equal(x.numpy(), wide)
    assert ember.Tensor(np.empty((0, 2), np.int64), device).dtype == "int32"


@pytest.mark.parametrize(
    "dtype,values",
    [
        # Wrapping would turn the first value into the valid class 1.
        ("int32", [0, 2**32 + 1]),
        ("int32", np.array([0, HIGH + 1])),
        ("int32", np.array([LOW - 1, 0], ">i8")),
        ("int32", np.array([0, HIGH + 1], np.uint32)),
        ("int32", np.array([0, 2**64 - 1], np.uint64)),
        ("int32", [0, 2**64]),
        ("int64", np.array([0, 2**63], np.uint64)),
        ("int64", [2**63, -1]),
        ("int64", [0, 2**64]),
        ("int32", np.array([0, 2**32 + 1], object)),
        ("int32", np.array([0, np.int64(2**32 + 1)], object)),
        ("int64", np.array([0, 2**63], object)),
        ("int32", ["0", "4294967297"]),
        ("int32", np.array([b"0", b"4294967297"])),
        ("int64", ["0", str(2**63)]),
        # Floats: NumPy 1.26 wraps these lists, and casts arrays undefined.
        ("int32", [0, 4294967297.0]),
        ("int32", [0.5, 2**32 + 1]),
        ("int32", np.array([0, 2**31], np.float32)),
        ("int32", np.array([0, -(2.0**31) - 1])),
        ("int64", np.array([0, 2.0**63])),
        ("int64", [0.5, -(2**63) - 1]),
        ("int32", np.array([0, np.nan])),
        ("int32", [0, np.inf]),
        ("int64", np.array([0, -np.inf], np.float32)),
    ],
)
def test_numbers_that_do_not_fit(device, dtype, values):
    with pytest.raises(OverflowError):
        ember.Tensor(values, device, dtype=dtype)
    if dtype == "int32" and np.asarray(values).dtype.kind in "iuO":
        with pytest.raises(OverflowError):
            ember.Tensor(values, device)
    x = ember.Tensor([3, 4], device, dtype=dtype)
    with pytest.raises(OverflowError):
        x.copy_from(values)
    np.testing.assert_array_equal(x.numpy(), [3, 4])


def test_floats_truncate_and_mixed_lists_stay_exact(device):
    for values in ([-1.75, HIGH + 0.5], np.array([-1.75, HIGH + 0.5])):
        x = ember.Tensor(values, device, dtype="int32")
        np.testing.assert_array_equal(x.numpy(), [-1, HIGH])
    # float64 rounds both integers, the second one out of range.
    mixed = [[0.5, 2**53 + 1], [-1.5, 2**63 - 1]]
    x = ember.Tensor(mixed, device, dtype="int64")
    np.testing.assert_array_equal(x.numpy(), [[0, 2**53 + 1], [-1, 2**63 - 1]])
    x = ember.Tensor([["0"], ["-7"]], device, dtype="int32")
    np.testing.assert_array_equal(x.numpy(), [[0], [-7]])
    # Object arrays of integers are integers, too.
    x = ember.Tensor(np.array([[3], [HIGH]], object), device)
    assert x.dtype == "int32"
    np.testing.assert_array_equal(x.numpy(), [[3], [HIGH]])


def test_full_rejects_integers_that_do_not_fit(device):
    for dtype in ("int32", "int64", "bool"):
        x = ember.ones((2, 1), device=device, dtype=dtype)
        assert x.dtype == dtype
        np.testing.assert_array_equal(x.numpy(), [[1], [1]])
    for value in (2**32 + 1, np.int64(2**32 + 1)):
        with pytest.raises(OverflowError):
            ember.full(2, value, device=device, dtype="int32")
        x = ember.full((2, 1), value, device=device, dtype="int64")
        np.testing.assert_array_equal(x.numpy(), [[2**32 + 1]] * 2)


def test_arange_checks_the_values_it_contains(device):
    for args, expected in (
        ((HIGH - 1, HIGH + 1), [HIGH - 1, HIGH]),  # the stop is exclusive
        ((LOW + 1, LOW - 1, -1), [LOW + 1, LOW]),
        ((HIGH - 1, HIGH + 3, 4), [HIGH - 1]),
        ((2**32, 2**32), []),
        ((0, 2**32, -1), []),
    ):
        x = ember.arange(*args, device=device, dtype="int32")
        assert x.dtype == "int32"
        np.testing.assert_array_equal(x.numpy(), expected)
    for args in (
        (2**32 + 1, 2**32 + 2),  # wrapping would give the valid class 1
        (HIGH, HIGH + 2),
        (LOW, LOW - 2, -1),
        (HIGH + 1, HIGH - 1, -1),
    ):
        with pytest.raises(OverflowError, match="int32"):
            ember.arange(*args, device=device, dtype="int32")
        x = ember.arange(*args, device=device)
        np.testing.assert_array_equal(x.numpy(), np.arange(*args, dtype=np.int64))


def test_math(device):
    torch = pytest.importorskip("torch")
    a = np.linspace(0.1, 2, 18, dtype=np.float32).reshape(2, 9)
    b = np.array([[1.1], [1.3]], np.float32)
    tape = Tape()
    p, q = (ember.nn.Parameter(v, device=device) for v in (a, b))
    x, y = tape.param(p), tape.param(q)
    u, v = (torch.tensor(z, requires_grad=True) for z in (a, b))

    def run(lib, x, y):
        z = (x**y + 3 / x - y).log().exp().sqrt()
        return (
            lib.where(x < 1, (2 - z).abs(), -z / y).clamp(-3, 3).masked_fill(x > 1.8, 0)
        )

    actual, ref = run(ember, x, y), run(torch, u, v)
    np.testing.assert_allclose(actual.numpy(), ref.detach().numpy(), atol=2e-6)
    actual.sum().backward()
    ref.sum().backward()
    for param, var in [(p, u), (q, v)]:
        np.testing.assert_allclose(param.grad, var.grad.numpy(), rtol=2e-5, atol=3e-6)


@pytest.mark.parametrize(
    "left,right",
    [((2, 1, 3, 4), (1, 5, 4, 2)), ((4,), (4,)), ((4,), (2, 4, 3)), ((3, 4), (4,))],
)
def test_products(device, left, right):
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(42)
    a, b = (rng.normal(size=s).astype("float32") for s in (left, right))
    tape = Tape()
    p, q = (ember.nn.Parameter(z, device=device) for z in (a, b))
    x, y = tape.param(p), tape.param(q)
    u, v = (torch.tensor(z, requires_grad=True) for z in (a, b))
    out, ref = ember.matmul(x, y), u @ v
    np.testing.assert_allclose(out.numpy(), ref.detach().numpy(), atol=2e-5)
    out.sum().backward()
    ref.sum().backward()
    np.testing.assert_allclose(p.grad, u.grad.numpy(), atol=2e-5)
    np.testing.assert_allclose(q.grad, v.grad.numpy(), atol=2e-5)


def test_views_and_joins(device):
    a = np.arange(24, dtype=np.float32).reshape(3, 8)
    p = ember.nn.Parameter(a, device=device)
    t = Tape()
    x = t.param(p)
    row = x[-1, 1:6]
    y = ember.cat(row.split(2))
    z = ember.stack([y, y[::-1]], dim=1)
    np.testing.assert_array_equal(
        z.numpy(), np.stack([a[-1, 1:6], a[-1, 5:0:-1]], axis=1)
    )
    z.sum().backward()
    g = np.zeros_like(a)
    g[-1, 1:6] = 2
    np.testing.assert_array_equal(p.grad, g)


def test_lookup(device):
    a = np.array([[2, 1, 2], [5, 4, 3]], np.float32)
    p = ember.nn.Parameter(a, device=device)
    t = Tape()
    x = t.param(p)
    idx = ember.Tensor([[1, 1, 0]], device, dtype="int64")
    y = x.gather(1, idx)
    idx.copy_from([[0, 0, 0]])
    z, order = x.sort()
    v, top = x.topk(2)
    np.testing.assert_array_equal(order.numpy(), [[1, 0, 2], [2, 1, 0]])
    np.testing.assert_array_equal(top.numpy(), [[0, 2], [0, 1]])
    np.testing.assert_array_equal(z.numpy(), np.sort(a))
    np.testing.assert_array_equal(v.numpy(), [[2, 2], [5, 4]])
    np.testing.assert_array_equal(y.numpy(), [[1, 1, 2]])
    (y.sum() + z.sum() + v.sum() + x.triu().sum() + x.tril(-1).sum()).backward()
    np.testing.assert_array_equal(p.grad, [[4, 4, 3], [3, 3, 2]])


def test_labels(device):
    t = Tape()
    x = t.input(ember.ones((2, 3), device=device))
    labels = ember.arange(2, device=device)
    np.testing.assert_array_equal(one_hot(labels, 3).numpy(), np.eye(3)[:2])
    assert cross_entropy(x, labels).item() == pytest.approx(np.log(3))
    invalid = ember.Tensor([0, 2**32], device, dtype="int64")
    if device == "gpu":
        assert np.isinf(cross_entropy(x, invalid).item())
    else:
        with pytest.raises(Exception, match="label|range"):
            cross_entropy(x, invalid)
    with pytest.raises(Exception, match="range"):
        x.index_select(1, ember.Tensor([2**32], device, dtype="int64"))


@pytest.mark.parametrize("dtype", ["int32", "int64"])
def test_cross_entropy_options(device, dtype):
    # Zero logits make every log-probability -log(3), so the weighted, smoothed
    # targets of rows 0 and 2 can be summed by hand: 55/15 and 19/15.
    y, w = np.array([2, -100, 0, -100]), [1, 2, 4]
    options = dict(ignore_index=-100, label_smoothing=0.2)
    labels = ember.Tensor(y, device, dtype=dtype)
    weight = ember.Tensor(w, device, dtype="float32")
    rows = np.array([55, 0, 19, 0]) / 15 * np.log(3)
    local = np.array([[52, 49, -101], [0] * 3, [-20, 13, 7], [0] * 3]) / 45
    cases = {
        "none": (rows, [2, -3, -0.5, 7]),
        "sum": (rows.sum(), 1),
        "mean": (rows.sum() / 5, 1 / 5),
    }
    for reduction, (expected, seeds) in cases.items():
        tape = Tape()
        x = tape.param(ember.nn.Parameter(np.zeros((4, 3), np.float32), device=device))
        x.retain()
        loss = cross_entropy(x, labels, weight=weight, reduction=reduction, **options)
        assert loss.shape == np.shape(expected)
        np.testing.assert_allclose(loss.numpy(), expected, rtol=1e-6)
        if reduction == "none":
            seed = ember.Tensor(np.array(seeds, np.float32), device)
            loss = (loss * tape.input(seed)).sum()
        loss.backward()
        grad = local * np.reshape(seeds, (-1, 1))
        np.testing.assert_allclose(x.grad, grad, rtol=1e-5, atol=1e-7)
        assert not x.grad[[1, 3]].any()

        zeros = np.zeros((4, 3), np.float32)
        out = cross_entropy(zeros, y, weight=w, reduction=reduction, **options)
        np.testing.assert_allclose(out, expected, rtol=1e-6)
        if reduction == "none":
            assert out.dtype == np.float32
        else:
            assert isinstance(out, float)


def test_cross_entropy_rejects_options():
    x = np.zeros((2, 3), np.float32)
    # int64 conversion would turn this label into the ignored -1.
    for dtype in ("<u8", ">u8"):
        with pytest.raises(ValueError, match="range"):
            cross_entropy(x, np.array([0, 2**64 - 1], dtype), ignore_index=-1)
    with pytest.raises(ValueError, match="int64"):
        cross_entropy(x, [0, 1], ignore_index=2**63)
    with pytest.raises(TypeError, match="need logits on a tape"):
        cross_entropy(x, ember.Tensor([0, 1]))
    with pytest.raises(TypeError, match="array"):
        cross_entropy(x, [0, 1], weight=ember.Tensor([1.0, 1.0, 1.0]))
    with pytest.raises(TypeError, match="Tensor"):
        cross_entropy(Tape().input(x), [0, 1], weight=[1, 1, 1])
    for bad, match in (
        (dict(reduction="avg"), "cross_entropy: .*reduction"),
        (dict(label_smoothing=1.5), "cross_entropy: label_smoothing"),
        (dict(label_smoothing=float("nan")), "cross_entropy: label_smoothing"),
        (dict(weight=[1, 1]), "cross_entropy: .*class weights"),
    ):
        with pytest.raises(Exception, match=match):
            cross_entropy(x, [0, 1], **bad)


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_broadcast_condition(device, dtype):
    p = ember.nn.Parameter(np.array([[1], [2]], np.float32), device=device)
    tape = Tape(dtype)
    x = tape.param(p)
    mask = ember.Tensor([True, False, True], device)
    out = ember.where(mask, x, 3 * x)
    mask.copy_from([False, False, False])
    np.testing.assert_array_equal(out.numpy(), [[1, 3, 1], [2, 6, 2]])
    out.sum().backward()
    np.testing.assert_array_equal(p.grad, [[5], [5]])


def test_boundaries(device):
    x = ember.arange(6, device=device, dtype="float32").reshape(2, 3)
    np.testing.assert_array_equal((x == 2).numpy(), np.arange(6).reshape(2, 3) == 2)
    np.testing.assert_array_equal((x != x).numpy(), np.zeros((2, 3), bool))
    np.testing.assert_array_equal(x[:, 1:].numpy(), [[1, 2], [4, 5]])
    np.testing.assert_array_equal((x @ x.transpose(0, 1)).numpy(), [[5, 14], [14, 50]])
    assert x[:, :0].shape == (2, 0)
    assert x.topk(0)[0].shape == (2, 0)
    with pytest.raises(Exception, match="invalid k"):
        x.topk(4)
    with pytest.raises(TypeError, match="boolean"):
        x.masked_fill(x, 0)
    with pytest.raises(ValueError, match="positive"):
        x.split(0)
