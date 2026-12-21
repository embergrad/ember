"""LambdaLR evaluates callbacks only as part of a requested transition."""

import numpy as np
import pytest

import ember
from ember.optim import SGD
from ember.optim.lr_scheduler.lr_lambda import LambdaLR
from test_lr_scheduler import FAULT_INJECTION, _build, _same


@pytest.mark.parametrize(
    "device,replay", [("cpu", False), ("gpu", False), ("gpu", True)]
)
@pytest.mark.parametrize("shared", [True, False])
def test_lambda_rates_and_resume(device, replay, shared, tmp_path):
    if device == "gpu" and not ember.gpu_count():
        pytest.skip("GPU")
    torch = pytest.importorskip("torch")
    model, opt, update = _build(SGD, device)
    ref = torch.optim.SGD([{"params": [torch.zeros(1)], "lr": r} for r in (0.1, 0.25)])

    def callbacks(log):
        def first(t):
            log.append(t)
            return 1 / (t + 2)

        return first if shared else [first, lambda t: (t + 1) / 3]

    calls = []
    s = LambdaLR(opt, callbacks(calls))
    reference = torch.optim.lr_scheduler.LambdaLR(ref, callbacks([]))
    run = ember.capture(update).replay if replay else update
    expected = [p.numpy().copy() for p in model.parameters()]
    for t in range(6):
        s.get_last_lr().clear()
        rates = reference.get_last_lr()
        assert np.array(s.get_last_lr()).tobytes() == np.array(rates).tobytes()
        assert opt._opt.rates() == rates
        assert calls == [i for i in range(t + 1) for _ in range(1 + shared)]
        run()
        for p, value, rate in zip(model.parameters(), expected, rates):
            value -= np.float32(rate)
            np.testing.assert_array_equal(p.numpy(), value)
        opt.param_groups[1]["lr"] = ref.param_groups[1]["lr"] = 0.8
        ref.step()
        reference.step()
        s.step()
    state = s.state_dict(step=19)
    assert len(calls) == 7 * (1 + shared)
    np.savez(tmp_path / "lambda.npz", **state)
    _, fresh, _ = _build(SGD, device)
    new_calls = []
    recreated = callbacks(new_calls)
    resumed = LambdaLR(fresh, [recreated, recreated] if shared else recreated)
    fresh.load_state_dict(opt.state_dict())
    with np.load(tmp_path / "lambda.npz", allow_pickle=False) as data:
        resumed.load_state_dict(data, step=19)
    _same(state, resumed.state_dict(step=19))
    assert new_calls == [0] * (1 + shared)
    resumed.step()
    s.step()
    assert new_calls == [0] * (1 + shared) + [7] * (1 + shared)
    assert fresh._opt.rates() == opt._opt.rates()


@pytest.mark.parametrize("invalid", [float("nan"), -1, float("inf"), "1", None])
def test_bad_second_result_is_atomic(invalid):
    _, opt, _ = _build(SGD)
    with pytest.raises(ValueError):
        LambdaLR(opt, [lambda t: 1])
    with pytest.raises((TypeError, ValueError)):
        LambdaLR(opt, [lambda t: 2, lambda t: invalid])
    assert opt._bases is None and opt._opt.rates() == [0.1, 0.25]
    s = LambdaLR(opt, [lambda t: 1 + t, lambda t: invalid if t else 1])
    before = s.state_dict(step=0)
    with pytest.raises((TypeError, ValueError)):
        s.step()
    assert "shared" not in before
    with pytest.raises(ValueError):
        s.load_state_dict({**before, "shared": np.array(1, np.uint8)}, step=0)
    _same(before, s.state_dict(step=0))


def test_counter_limit_precedes_callbacks():
    _, opt, _ = _build(SGD)
    calls = []
    s = LambdaLR(opt, lambda t: calls.append(t) or 1)
    state = s.state_dict(step=17)
    state["last_epoch"][...] = 2**63 - 2
    state["calls"][...] = 2**63 - 1
    s.load_state_dict(state, step=17)
    with pytest.raises(ValueError, match="call count"):
        s.step()
    assert calls == [0, 0]
    _same(state, s.state_dict(step=17))


@pytest.mark.skipif(not ember.gpu_count(), reason="GPU")
def test_capture_rejected_before_callback():
    _, opt, _ = _build(SGD, "gpu")
    calls = []
    s = LambdaLR(opt, lambda t: calls.append(t) or 1 / (1 + t))
    before = s.state_dict(step=0)
    with pytest.raises(Exception, match="capture"):
        ember.capture(s.step)
    assert calls == [0, 0]
    _same(before, s.state_dict(step=0))


@FAULT_INJECTION
@pytest.mark.skipif(not ember.gpu_count(), reason="GPU")
def test_no_callback_on_recovery():
    _, opt, _ = _build(SGD, "gpu")
    calls = []
    opt._opt._fail_after(1)
    with pytest.raises(Exception, match="injected"):
        LambdaLR(opt, lambda t: calls.append(t) or 0.5)
    opt.recover()
    assert calls == [0, 0] and opt._bases is None
    assert opt._opt.rates() == [0.05, 0.125]
    calls.clear()
    s = LambdaLR(opt, lambda t: calls.append(t) or 1 / (1 + t))
    opt._opt._fail_after(1)
    with pytest.raises(Exception, match="injected"):
        s.step()
    assert s.last_epoch == 0
    s.recover()
    assert calls == [0, 0, 1, 1]
    assert s.get_last_lr() == [0.025, 0.0625]
