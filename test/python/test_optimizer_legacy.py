"""Continue from optimizer states and checkpoints written by Ember 0.5.2.

fixtures/optim_052/generate.py wrote them with the 0.5.2 release on the
CPU: after three updates of SGD and Adam, with one group (state version
1) and two (version 2), and the parameters and moments after three more.
"""

from pathlib import Path

import numpy as np
import pytest

import ember

FIXTURES = Path(__file__).parent / "fixtures" / "optim_052"
CASES = pytest.mark.parametrize("grouped", [False, True], ids=["flat", "grouped"])
VIA = pytest.mark.parametrize("via", ["state_dict", "checkpoint"])


def build(kind, grouped, **options):
    """The model and optimizer of generate.py, with other settings."""
    model = ember.nn.Sequential(ember.nn.Linear(19, 1))
    weight, bias = model.parameters()
    if grouped:
        params = [{"params": [weight], "lr": 0.5}, {"params": [bias]}]
    else:
        params = [weight, bias]
    return model, getattr(ember.optim, kind)(params, lr=1.0, **options)


def load(kind, grouped, via, model, opt):
    """Load the 0.5.2 file of a case into the model and the optimizer."""
    path = FIXTURES / f"{kind.lower()}_{'grouped' if grouped else 'flat'}.npz"
    if via == "checkpoint":
        assert ember.checkpoint.load(path, model, opt) == 3
        return
    with np.load(path, allow_pickle=False) as archive:
        files = dict(archive)
    state = {k[10:]: v for k, v in files.items() if k.startswith("optimizer.")}
    assert int(state["version"]) == (2 if grouped else 1)
    model.load_state_dict(
        {k[6:]: v for k, v in files.items() if k.startswith("model.")}, named=True
    )
    opt.load_state_dict(state)


def step(model, opt, grad):
    tape = ember.autograd.Tape()
    opt.zero_grad()
    loss, first = None, 0
    for p in model.parameters():
        size = int(np.prod(p.shape))
        g = ember.Tensor(grad[first : first + size].reshape(p.shape))
        term = (tape.param(p) * tape.input(g)).sum()
        loss = term if loss is None else loss + term
        first += size
    tape.backward(loss)
    opt.step()
    tape.reset()


def flat(arrays):
    return np.concatenate([x.ravel() for x in arrays])


@VIA
@CASES
@pytest.mark.parametrize("kind", ["SGD", "Adam"])
def test_continues_bitwise(kind, grouped, via):
    model, opt = build(kind, grouped)
    load(kind, grouped, via, model, opt)
    key = f"{kind.lower()}_{'grouped' if grouped else 'flat'}"
    with np.load(FIXTURES / "expected.npz", allow_pickle=False) as archive:
        expected = {
            k[len(key) + 1 :]: v for k, v in archive.items() if k.startswith(key + ".")
        }
    for grad in expected["grads"]:
        step(model, opt, grad)
    np.testing.assert_array_equal(
        flat(p.numpy() for p in model.parameters()), expected["params"], strict=True
    )
    state = opt.state_dict()
    steps = [int(state[f"step.{i}"]) for i in range(2)]
    if kind == "SGD":
        assert steps == [0, 0]
        return
    assert steps == [int(expected["steps"])] * 2 == [6, 6]
    for name in ("exp_avg", "exp_avg_sq"):
        np.testing.assert_array_equal(
            flat(state[f"{name}.{i}"] for i in range(2)), expected[name], strict=True
        )


@VIA
@CASES
def test_keeps_weight_decay(grouped, via):
    # Versions 1 and 2 have no weight decay: the groups keep their own.
    model, opt = build("Adam", grouped, weight_decay=0.05, decoupled_weight_decay=True)
    load("Adam", grouped, via, model, opt)
    for group in opt.param_groups:
        assert group["betas"] == (0.85, 0.99) and group["eps"] == 1e-6
        assert group["weight_decay"] == 0.05
        assert group["decoupled_weight_decay"] is True
    assert [g["lr"] for g in opt.param_groups] == ([0.03, 0.01] if grouped else [0.01])
    state = opt.state_dict()
    assert state["weight_decay"].tolist() == [0.05] * len(opt.param_groups)
    assert state["decoupled_weight_decay"].all()
    with pytest.raises(ValueError):
        opt.param_groups[0]["decoupled_weight_decay"] = False
