"""Continue from optimizer states and checkpoints written by Ember 0.5.2.

fixtures/optim_052/generate.py wrote them with the 0.5.2 release on the
CPU: after three updates of SGD and Adam, with one group (state version
1) and two (version 2), and the parameters and moments after three more.
SGD continues bitwise as 0.5.2 did. Adam loads exactly and continues as
0.5.2 did to float32 rounding; with torch installed, also bitwise as torch.
"""

from contextlib import contextmanager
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


def expected(kind, grouped):
    """The gradients of the three updates after the checkpoint, and what
    0.5.2 had after them."""
    key = f"{kind.lower()}_{'grouped' if grouped else 'flat'}"
    with np.load(FIXTURES / "expected.npz", allow_pickle=False) as archive:
        return {
            k[len(key) + 1 :]: v for k, v in archive.items() if k.startswith(key + ".")
        }


@VIA
@CASES
def test_sgd_continues_bitwise(grouped, via):
    model, opt = build("SGD", grouped)
    load("SGD", grouped, via, model, opt)
    after = expected("SGD", grouped)
    for grad in after["grads"]:
        step(model, opt, grad)
    np.testing.assert_array_equal(
        flat(p.numpy() for p in model.parameters()), after["params"], strict=True
    )
    state = opt.state_dict()
    assert [int(state[f"step.{i}"]) for i in range(2)] == [0, 0]


def saved(grouped):
    """The arrays of the 0.5.2 Adam checkpoint of a case."""
    path = FIXTURES / f"adam_{'grouped' if grouped else 'flat'}.npz"
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)


@VIA
@CASES
def test_adam_loads_exactly(grouped, via):
    model, opt = build("Adam", grouped)
    load("Adam", grouped, via, model, opt)
    files = saved(grouped)
    for p, name in zip(model.parameters(), ("weight", "bias")):
        np.testing.assert_array_equal(p.numpy(), files[f"model.0.{name}"], strict=True)
    state = opt.state_dict()
    for i in range(2):
        assert int(state[f"step.{i}"]) == int(files["optimizer.steps"]) == 3
        for ours, theirs in (("exp_avg", "m"), ("exp_avg_sq", "v")):
            np.testing.assert_array_equal(
                state[f"{ours}.{i}"], files[f"optimizer.{theirs}.{i}"], strict=True
            )
    np.testing.assert_array_equal(state["lr"], np.atleast_1d(files["optimizer.lr"]))
    assert state["betas"].tolist() == [[0.85, 0.99]] * len(opt.param_groups)
    assert state["eps"].tolist() == [1e-6] * len(opt.param_groups)


@VIA
@CASES
def test_adam_continues_near_052(grouped, via):
    # 0.5.2 fused some of Adam's roundings that torch rounds separately, so
    # its continuation agrees with this one only to float32 rounding: a few
    # float32 steps, under 3% of the tolerance. A step count off by one, an
    # lr off by 1% or zeroed moments miss it by 60 times or more.
    model, opt = build("Adam", grouped)
    load("Adam", grouped, via, model, opt)
    after = expected("Adam", grouped)
    for grad in after["grads"]:
        step(model, opt, grad)
    np.testing.assert_allclose(
        flat(p.numpy() for p in model.parameters()),
        after["params"],
        rtol=1e-5,
        atol=2e-6,
    )
    state = opt.state_dict()
    assert [int(state[f"step.{i}"]) for i in range(2)] == [6, 6]
    for name in ("exp_avg", "exp_avg_sq"):
        np.testing.assert_allclose(
            flat(state[f"{name}.{i}"] for i in range(2)),
            after[name],
            rtol=1e-5,
            atol=2e-6,
        )


@VIA
@CASES
def test_adam_continues_as_torch(grouped, via):
    torch = pytest.importorskip("torch")
    model, opt = build("Adam", grouped)
    load("Adam", grouped, via, model, opt)
    files = saved(grouped)
    ref = [
        torch.nn.Parameter(torch.from_numpy(files[f"model.0.{name}"].copy()))
        for name in ("weight", "bias")
    ]
    lr = np.atleast_1d(files["optimizer.lr"]).tolist()
    groups = [{"params": [r], "lr": x} for r, x in zip(ref, lr)] if grouped else ref
    torch_opt = torch.optim.Adam(groups, lr=lr[-1], betas=(0.85, 0.99), eps=1e-6)
    for i, r in enumerate(ref):
        torch_opt.state[r] = {
            "step": torch.tensor(3.0),
            "exp_avg": torch.from_numpy(files[f"optimizer.m.{i}"].copy()),
            "exp_avg_sq": torch.from_numpy(files[f"optimizer.v.{i}"].copy()),
        }
    after = expected("Adam", grouped)
    for grad in after["grads"]:
        step(model, opt, grad)
        first = 0
        for r in ref:
            r.grad = torch.from_numpy(grad[first : first + r.numel()].reshape(r.shape))
            first += r.numel()
        with ieee_sqrt(torch):
            torch_opt.step()
        np.testing.assert_array_equal(
            flat(p.numpy() for p in model.parameters()),
            flat(r.detach().numpy() for r in ref),
            strict=True,
        )
    state = opt.state_dict()
    for name in ("exp_avg", "exp_avg_sq"):
        np.testing.assert_array_equal(
            flat(state[f"{name}.{i}"] for i in range(2)),
            flat(torch_opt.state[r][name].numpy() for r in ref),
            strict=True,
        )


@contextmanager
def ieee_sqrt(torch):
    """torch with a correctly rounded float32 Tensor.sqrt, as Ember's; see
    test_optimizer_parity.py."""
    original = torch.Tensor.sqrt
    torch.Tensor.sqrt = lambda self: torch.from_numpy(np.sqrt(self.numpy()))
    try:
        yield
    finally:
        torch.Tensor.sqrt = original


@pytest.mark.parametrize("kind", ["Adam", "AdamW"])
@VIA
@CASES
def test_keeps_weight_decay(grouped, via, kind):
    # Versions 1 and 2 have no weight decay: the groups keep their own.
    # AdamW turns decoupling on in every group as it loads, as in torch.
    flag = {"decoupled_weight_decay": True} if kind == "Adam" else {}
    model, opt = build(kind, grouped, weight_decay=0.05, **flag)
    if kind == "AdamW":
        for group in opt.param_groups:
            group["decoupled_weight_decay"] = False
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
