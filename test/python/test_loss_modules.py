"""Loss modules keep their options between calls and match the functions."""

import numpy as np
import pytest

import ember
from ember import nn
from ember.autograd import Tape
from ember.nn import functional as F

SCORES = np.array([[2, -1, 0.5], [-1, 3, 0.25], [0, -2, 1]], np.float32)
LABELS = [2, -100, 0]
# Residuals on both sides of the Huber delta. Valid as logs and as probabilities.
INPUT = np.array([[-2, -1, -0.5], [-1, -2, -0.25]], np.float32)
TARGET = np.array([[0.25, 1, 0.5], [0.5, 0.375, 0.125]], np.float32)

# Each option changes the result, so a module that drops one fails.
ELEMENTWISE = [
    (nn.BCEWithLogitsLoss, F.binary_cross_entropy_with_logits, {}),
    (nn.MSELoss, F.mse_loss, {}),
    (nn.L1Loss, F.l1_loss, {}),
    (nn.HuberLoss, F.huber_loss, {}),
    (nn.HuberLoss, F.huber_loss, {"delta": 1.5}),
    (nn.KLDivLoss, F.kl_div, {}),
    (nn.KLDivLoss, F.kl_div, {"log_target": True}),
    (nn.KLDivLoss, F.kl_div, {"reduction": "batchmean"}),
]
CLASS_OPTIONS = {
    nn.NLLLoss: (F.nll_loss, {}),
    nn.CrossEntropyLoss: (F.cross_entropy, {"label_smoothing": 0.2}),
}


@pytest.fixture(params=["cpu", "gpu"])
def device(request):
    if request.param == "gpu" and not ember.gpu_count():
        pytest.skip("requires a GPU")
    return request.param


def gradients(loss_of, *operands, device):
    """The loss and the gradient of every operand, with uneven output weights."""
    tape = Tape()
    params = [nn.Parameter(v, device=device) for v in operands]
    loss = loss_of(*(tape.param(p) for p in params))
    uneven = np.arange(1, 1 + np.prod(loss.shape), dtype=np.float32)
    uneven = ember.Tensor(uneven.reshape(loss.shape), device)
    value = loss.numpy()  # backward frees an unreduced loss
    (loss * tape.input(uneven)).sum().backward()
    return [value, *(p.grad for p in params)]


@pytest.mark.parametrize("reduction", ["none", "sum", "mean"])
@pytest.mark.parametrize("module,function,options", ELEMENTWISE)
def test_elementwise_modules(device, module, function, options, reduction):
    options = {"reduction": reduction, **options}
    criterion = module(**options)
    assert isinstance(criterion, nn.Module)
    assert criterion.state_dict() == {} and not criterion.parameters()
    for x, t in ((INPUT, TARGET), (INPUT * 2, TARGET / 2)):
        actual = gradients(criterion, x, t, device=device)
        expected = gradients(
            lambda a, b: function(a, b, **options), x, t, device=device
        )
        for a, b in zip(actual, expected):
            np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(criterion(x, t), function(x, t, **options))
        np.testing.assert_array_equal(
            criterion(input=x, target=t), function(x, t, **options)
        )


@pytest.mark.parametrize("reduction", ["none", "sum", "mean"])
@pytest.mark.parametrize("module", CLASS_OPTIONS)
def test_class_modules(device, module, reduction):
    function, extra = CLASS_OPTIONS[module]
    options = {"ignore_index": -100, "reduction": reduction, **extra}
    weight = ember.Tensor([1.0, 2.0, 4.0], device)
    criterion = module(weight=weight, **options)
    target = ember.Tensor(LABELS, device)
    # The module reads the caller's weights again on each call.
    for values in ([1.0, 2.0, 4.0], [3.0, 1.0, 0.5]):
        weight.copy_from(values)
        actual = gradients(lambda x: criterion(x, target), SCORES, device=device)
        expected = gradients(
            lambda x: function(
                x, target, weight=ember.Tensor(values, device), **options
            ),
            SCORES,
            device=device,
        )
        for a, b in zip(actual, expected):
            np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(
            criterion(SCORES, LABELS),
            function(SCORES, LABELS, weight=values, **options),
        )


def test_cross_entropy_module_state():
    weight = ember.Tensor([1.0, 2.0, 4.0])
    criterion = nn.CrossEntropyLoss(weight=weight)
    assert not criterion.parameters()
    assert set(criterion.state_dict(named=True)) == {"weight"}
    assert nn.CrossEntropyLoss().state_dict() == {}
    # No label is ignored by default.
    with pytest.raises(Exception, match="out of range"):
        criterion(SCORES, LABELS)


@pytest.mark.skipif(not ember.gpu_count(), reason="requires a GPU")
def test_cross_entropy_module_moves_its_weights():
    weight = ember.Tensor([1.0, 2.0, 4.0])
    criterion = nn.CrossEntropyLoss(weight=weight, ignore_index=-100).to("gpu")
    assert criterion.weight.device == "gpu:0" and weight.device == "cpu"
    weight.copy_from([9.0, 9.0, 1.0])
    x = Tape().input(ember.Tensor(SCORES, "gpu"))
    loss = criterion(x, ember.Tensor(LABELS, "gpu")).item()
    expected = F.cross_entropy(SCORES, LABELS, weight=[1, 2, 4], ignore_index=-100)
    assert loss == pytest.approx(expected, rel=1e-6)


def test_invalid_options_fail_at_construction():
    for module in (
        nn.BCEWithLogitsLoss,
        nn.MSELoss,
        nn.L1Loss,
        nn.HuberLoss,
        nn.KLDivLoss,
        nn.NLLLoss,
        nn.CrossEntropyLoss,
    ):
        for reduction in ("avg", None):
            with pytest.raises(ValueError, match="reduction"):
                module(reduction=reduction)
        if module is not nn.KLDivLoss:
            with pytest.raises(ValueError, match="reduction"):
                module(reduction="batchmean")
        with pytest.raises(TypeError):
            module("sum")
    for delta in (0, -1, np.nan, np.inf, 1e-60, 1e60):
        with pytest.raises(ValueError, match="delta"):
            nn.HuberLoss(delta=delta)
    for smoothing in (-0.1, 1.5, np.nan):
        with pytest.raises(ValueError, match="label_smoothing"):
            nn.CrossEntropyLoss(label_smoothing=smoothing)
    with pytest.raises(TypeError, match="log_target"):
        nn.KLDivLoss(log_target="false")
    for module in CLASS_OPTIONS:
        with pytest.raises(ValueError, match="ignore_index"):
            module(ignore_index=2**63)
        with pytest.raises(TypeError, match="weight"):
            module(weight=[1.0, 2.0, 4.0])
        with pytest.raises(ValueError, match="class weights"):
            module(weight=ember.zeros((1, 3)))


@pytest.mark.skipif(not ember.gpu_count(), reason="requires a GPU")
def test_modules_replay_with_new_targets_and_weights():
    # Capture raises on any copy to the host, so it also shows that a call
    # with weights on the GPU reads nothing back.
    p = nn.Parameter(SCORES, device="gpu")
    labels = ember.Tensor(LABELS, "gpu")
    values = ember.Tensor(np.abs(SCORES) / 4, "gpu")
    classes = nn.CrossEntropyLoss(
        weight=ember.Tensor([1.0, 2.0, 4.0]), ignore_index=-100, label_smoothing=0.2
    ).to("gpu")
    huber = nn.HuberLoss(reduction="sum", delta=1.5)
    out = ember.zeros((), device="gpu")
    opt = ember.optim.SGD([p], lr=0.1)

    def step():
        opt.zero_grad()
        tape = Tape()
        x = tape.param(p)
        loss = classes(x, labels) + huber(x, values)
        loss.backward()
        out.copy_from(loss)

    graph = ember.capture(step)
    for y, w, t in (
        ([2, -100, 0], [1.0, 2.0, 4.0], np.abs(SCORES) / 4),
        ([1, 1, -100], [3.0, 1.0, 0.5], SCORES / 2),
    ):
        labels.copy_from(y)
        classes.weight.copy_from(w)
        values.copy_from(t)
        graph.replay()
        x = Tape().leaf(SCORES)
        expected = F.cross_entropy(
            x, y, weight=ember.Tensor(w), ignore_index=-100, label_smoothing=0.2
        ) + F.huber_loss(x, t, reduction="sum", delta=1.5)
        expected.backward()
        assert out.item() == pytest.approx(expected.item(), rel=1e-5)
        np.testing.assert_allclose(p.grad, x.grad, atol=1e-6)
