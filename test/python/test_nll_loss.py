"""Negative log-likelihood takes log scores directly and differentiates only targets."""

import numpy as np
import pytest

import ember
from ember import nn
from ember.autograd import Tape
from ember.nn import functional as F


@pytest.fixture(params=["cpu", "gpu"])
def device(request):
    if request.param == "gpu" and not ember.gpu_count():
        pytest.skip("requires a GPU")
    return request.param


@pytest.mark.parametrize("reduction", ["none", "sum", "mean"])
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_nll_loss_gradient(device, dtype, reduction):
    # Positive as well as negative scores distinguish selection from softmax.
    scores = np.array([[1, 9, 5], [2, -3, 4], [-2, 0, 1], [7, -1, 3]], np.float32)
    labels = [2, -100, 0, -100]
    weights = np.array([1, 2, 4], np.float32)
    options = dict(ignore_index=-100, reduction=reduction)
    rows = np.array([-20, 0, 2, 0], np.float32)
    divisor = 5 if reduction == "mean" else 1
    expected = rows if reduction == "none" else rows.sum() / divisor
    seed = np.array([2, -3, -0.5, 7] if reduction == "none" else -1.5, np.float32)
    sparse = np.zeros_like(scores)
    sparse[0, 2], sparse[2, 0] = -4, -1
    local = sparse / divisor
    if dtype == "bfloat16":
        # Classification saves a tape-dtype derivative before applying the seed.
        torch = pytest.importorskip("torch")
        local = torch.tensor(local).bfloat16().float().numpy()
        expected = torch.as_tensor(expected).bfloat16().float().numpy()
    grad = local * seed.reshape(-1, 1)
    if dtype == "bfloat16":
        grad = torch.tensor(grad).bfloat16().float().numpy()

    for use_module in (False, True):
        tape = Tape(dtype)
        p = nn.Parameter(scores, device=device)
        x = tape.param(p)
        target = ember.Tensor(labels, device, dtype="int64" if use_module else "int32")
        weight = ember.Tensor(weights, device)
        if use_module:
            loss = nn.NLLLoss(weight=weight, **options)(input=x, target=target)
        else:
            loss = F.nll_loss(input=x, target=target, weight=weight, **options)
        assert loss.device == p.device and loss.shape == np.shape(expected)
        np.testing.assert_allclose(loss.numpy(), expected, rtol=1e-6)
        target.copy_from([0, 0, 0, 0])
        weight.copy_from([0, 0, 0])
        (loss * tape.input(ember.Tensor(seed, device))).sum().backward()
        np.testing.assert_array_equal(p.grad, grad)


@pytest.mark.parametrize("reduction", ["none", "sum", "mean"])
def test_nll_arrays(reduction):
    scores = np.array([[3, -2], [8, 7], [-5, 0]], np.float32)
    labels = [1, -100, 0]
    options = dict(reduction=reduction, ignore_index=-100)
    criterion = nn.NLLLoss(weight=ember.Tensor([1.0, 4.0]), **options)
    actual = F.nll_loss(scores, labels, weight=[1, 4], **options)
    if reduction == "none":
        assert isinstance(actual, np.ndarray) and actual.dtype == np.float32
        np.testing.assert_array_equal(actual, [8, 0, 5])
    else:
        assert isinstance(actual, float)
        assert actual == pytest.approx(13 if reduction == "sum" else 13 / 5)
    np.testing.assert_array_equal(criterion(scores, labels), actual)


def test_nll_defaults_and_in_range_ignore():
    scores = np.array([[3, -2], [8, 7], [-8, 0]], np.float32)
    labels = [1, 1, 0]
    assert nn.NLLLoss()(scores, labels) == F.nll_loss(scores, labels) == 1
    assert F.nll_loss(scores, labels, ignore_index=0) == -2.5
    with pytest.raises(Exception, match="out of range"):
        nn.NLLLoss()(scores, [1, -100, 0])


def test_nll_buffer_and_state():
    assert nn.NLLLoss().state_dict() == {}
    w = ember.Tensor([1, 2, 4], dtype="float32")
    criterion = nn.NLLLoss(weight=w, reduction="sum")
    assert isinstance(criterion, nn.Module)
    assert not criterion.parameters()
    assert criterion.named_buffers() == [("weight", criterion.weight)]
    state = criterion.state_dict()
    assert set(state) == {"buffer.weight"}
    assert set(criterion.state_dict(named=True)) == {"weight"}
    scores = np.array([[1, 2, -3]], np.float32)
    w.copy_from([3, 2, 1])
    assert criterion(scores, [2]) == 3
    criterion.load_state_dict(state)
    np.testing.assert_array_equal(w.numpy(), [1, 2, 4])
    assert criterion(scores, [2]) == 12
    restored = nn.NLLLoss(weight=ember.Tensor.zeros((3,)), reduction="sum")
    restored.load_state_dict(criterion.state_dict(named=True), named=True)
    assert restored(scores, [2]) == 12


@pytest.mark.skipif(not ember.gpu_count(), reason="requires a GPU")
def test_nll_move_detaches_callers_weight():
    w = ember.Tensor([1.0, 2.0, 4.0])
    criterion = nn.NLLLoss(weight=w, reduction="sum").to("gpu")
    assert criterion.weight.device == "gpu:0" and w.device == "cpu"
    criterion.load_state_dict({"buffer.weight": np.array([3, 1, 2], np.float32)})
    np.testing.assert_array_equal(w.numpy(), [1, 2, 4])
    x = Tape().input(ember.Tensor([[1.0, 2.0, -3.0]], "gpu"))
    assert criterion(x, ember.Tensor([2], "gpu")).item() == 6
    assert criterion.to("cpu")(x.numpy(), [2]) == 6


def test_nll_validation():
    scores = np.zeros((2, 3), np.float32)
    tape = Tape()
    x = tape.leaf(scores)
    for invalid in (-100, -1, 3, 2**32):
        with pytest.raises(Exception, match="out of range"):
            F.nll_loss(x, [0, invalid])
    with pytest.raises(ValueError, match="range"):
        F.nll_loss(scores, np.array([0, 2**64 - 1], np.uint64), ignore_index=-1)
    with pytest.raises(ValueError, match="int64"):
        F.nll_loss(x, [0, 1], ignore_index=2**63)
    with pytest.raises(ValueError, match="integer"):
        F.nll_loss(x, [0.1, 1.0])
    with pytest.raises(Exception, match="reduction"):
        F.nll_loss(x, [0, 1], reduction="batchmean")
    with pytest.raises(TypeError):
        F.nll_loss(x, [0, 1], [1, 2, 4])
    with pytest.raises(TypeError):
        nn.NLLLoss(ember.ones(3))
    for bad in ([1, 2, 4], ember.Tensor([1, 2, 4]), x, nn.Parameter([1, 2, 4])):
        with pytest.raises(TypeError):
            nn.NLLLoss(weight=bad)
        with pytest.raises(TypeError):
            F.nll_loss(x, [0, 1], weight=bad)
    for reduction in ("avg", "batchmean", None):
        with pytest.raises(ValueError, match="reduction"):
            nn.NLLLoss(reduction=reduction)
    for shape in ((1, 3), (), (0,)):
        with pytest.raises(ValueError, match="class weights"):
            nn.NLLLoss(weight=ember.Tensor.zeros(shape))
    with pytest.raises(TypeError):
        F.nll_loss(scores, [0, 1], weight=ember.ones(3))
    with pytest.raises(TypeError):
        F.nll_loss(scores, ember.Tensor([0, 1]))
    F.nll_loss(x, [2**32, 0], ignore_index=2**32).backward()
    np.testing.assert_array_equal(x.grad, [[0, 0, 0], [-1, 0, 0]])
    tape.reset()
    with pytest.raises(ValueError, match="reset"):
        F.nll_loss(x, [0, 1])


@pytest.mark.parametrize("offset", [0, 1000, -1000])
def test_nll_log_probabilities_match_cross_entropy(device, offset):
    scores = np.array([[1, 4, -1], [2, -3, 0], [1, 2, 3]], np.float32) + offset
    target = ember.Tensor([2, -100, 1], device)
    options = dict(weight=ember.Tensor([1.0, 2.0, 4.0], device), ignore_index=-100)

    def run(composed):
        tape = Tape()
        p = nn.Parameter(scores, device=device)
        x = tape.param(p)
        if composed:
            z = x - x.max(1, keepdim=True)
            log_p = z - z.exp().sum(1, keepdim=True).log()
            loss = F.nll_loss(log_p, target, **options)
        else:
            loss = F.cross_entropy(x, target, **options)
        loss.backward()
        return loss.item(), p.grad

    nll, dx = run(True)
    ce, expected = run(False)
    assert nll == pytest.approx(ce, rel=2e-6)
    np.testing.assert_allclose(dx, expected, rtol=2e-6, atol=2e-7)


@pytest.mark.skipif(not ember.gpu_count(), reason="requires a GPU")
@pytest.mark.parametrize("reduction", ["none", "sum", "mean"])
def test_nll_replay_invalid_then_valid(reduction):
    p = nn.Parameter([[1, 2], [3, 4], [5, 6]], device="gpu")
    target = ember.Tensor([0, 1, 0], "gpu", dtype="int64")
    w = ember.Tensor([1.0, 2.0], "gpu")
    criterion = nn.NLLLoss(weight=w, ignore_index=-100, reduction=reduction)
    out = ember.Tensor.zeros((3,) if reduction == "none" else (), device="gpu")
    opt = ember.optim.SGD([p], lr=0.1)

    def step():
        opt.zero_grad()
        tape = Tape()
        result = criterion(tape.param(p), target)
        out.copy_from(result)
        result.sum().backward()

    graph = ember.capture(step)
    for labels, rows, total, divisor, sparse in (
        ([2**32, -100, 1], [np.inf, 0, -12], np.inf, 2, [[0, 0], [0, 0], [0, -2]]),
        ([-1, -1, -1], [np.inf] * 3, np.inf, 1, [[0, 0]] * 3),
        ([0, 1, -100], [-1, -8, 0], -9, 3, [[-1, 0], [0, -2], [0, 0]]),
    ):
        target.copy_from(labels)
        graph.replay()
        scale = divisor if reduction == "mean" else 1
        expected = rows if reduction == "none" else total / scale
        np.testing.assert_array_equal(out.numpy(), expected)
        np.testing.assert_array_equal(p.grad, np.asarray(sparse, np.float32) / scale)
