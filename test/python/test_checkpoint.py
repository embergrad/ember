"""Resume the next update, including new random inputs, on the same device.

The restart tests run this file as a script to load a checkpoint in a fresh
process, with the scheduler inside and as a pair with a scheduler sidecar.
"""

import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pytest
from fixtures.resume_056 import generate as old

import ember
from ember.optim import SGD, Adam, lr_scheduler


def test_rng_snapshot_and_mojo_120_stream():
    ember.seed(123)
    # Captured with the unmodified Ember extension on official Mojo 1.2.0.
    words = [1032395751, 1061138590, 1059307540, 1045649764, 1043361131]
    np.testing.assert_array_equal(ember.rand((5,)).numpy().view(np.uint32), words)
    state = ember.get_rng_state()
    assert state[-1] == 2  # two UInt32 cache lanes left
    normal = ember.randn((7,)).numpy()
    weight = ember.nn.Linear(3, 5).weight.numpy()
    ember.seed(999)
    ember.set_rng_state(state)
    np.testing.assert_array_equal(ember.randn((7,)).numpy(), normal)
    np.testing.assert_array_equal(ember.nn.Linear(3, 5).weight.numpy(), weight)
    before = ember.get_rng_state()
    state[-1] = 5
    for bad in (state, state[:-1], state.astype(np.uint64), state.tolist()):
        with pytest.raises(ValueError):
            ember.set_rng_state(bad)
        np.testing.assert_array_equal(ember.get_rng_state(), before)


def build(kind=ember.optim.Adam, device="cpu"):
    model = ember.nn.Sequential(ember.nn.Linear(3, 3), ember.nn.Linear(3, 3))
    model.register_buffer("marker", ember.Tensor.zeros((1,)))
    model.to(device)
    return model, kind(model.parameters(), lr=0.01)


def update(model, optimizer, device):
    tape = ember.autograd.Tape()
    x = ember.rand((3, 3), device=device)
    y = model(tape.input(x))
    loss = ember.nn.functional.mse_loss(y, np.zeros((3, 3), dtype=np.float32))
    tape.backward(loss)
    optimizer.step()
    optimizer.zero_grad()
    tape.reset()


def same(a, b):
    assert a.keys() == b.keys()
    for k in a:
        np.testing.assert_array_equal(a[k], b[k], err_msg=k)


@pytest.mark.parametrize("kind", [ember.optim.SGD, ember.optim.Adam])
@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_resume(tmp_path, kind, device):
    if device == "gpu" and not ember.gpu_count():
        pytest.skip("GPU unavailable")
    path = tmp_path / "run.npz"
    ember.seed(42)
    model, opt = build(kind, device)
    model[1].eval()
    model[0].bias.requires_grad_(False)
    model.marker.copy_from(np.array([2.0], np.float32))
    update(model, opt, device)
    opt.lr = 0.003
    ember.checkpoint.save(path, model, opt, step=1)
    for _ in range(2):
        update(model, opt, device)
    expected_next = ember.randn((3,)).numpy()
    new, resumed = build(kind, device)
    assert ember.checkpoint.load(path, new, resumed) == 1
    assert new.training and new[0].training and not new[1].training
    assert not new[0].bias.requires_grad
    if device == "cpu" and kind is ember.optim.Adam:
        subprocess.run(
            [
                sys.executable,
                "-c",
                """
import ember, sys, numpy as np
m = ember.nn.Sequential(ember.nn.Linear(3,3), ember.nn.Linear(3,3))
m.register_buffer("marker", ember.Tensor.zeros((1,)))
opt = ember.optim.Adam(m.parameters(), lr=1.)
assert ember.checkpoint.load(sys.argv[1], m, opt) == 1
assert not m[1].training and not m[0].bias.requires_grad
assert opt.lr == 0.003 and opt.state_dict()["step.0"] == 1
np.save(sys.argv[2], ember.rand((3,3)).numpy())
""",
                path,
                tmp_path / "fresh.npy",
            ],
            check=True,
        )
        snapshot = ember.get_rng_state()
        np.testing.assert_array_equal(
            np.load(tmp_path / "fresh.npy"), ember.rand((3, 3)).numpy()
        )
        ember.set_rng_state(snapshot)
    for _ in range(2):
        update(new, resumed, device)
    same(model.state_dict(named=True), new.state_dict(named=True))
    same(opt.state_dict(), resumed.state_dict())
    np.testing.assert_array_equal(ember.randn((3,)).numpy(), expected_next)


def test_schema_names_the_kind(tmp_path):
    # Checkpoints name the optimizer kind, not the class: AdamW and Adam
    # with decoupled weight decay read each other's files.
    path = tmp_path / "run.npz"
    model, _ = build()
    opt = ember.optim.AdamW(model.parameters(), lr=0.01)
    update(model, opt, "cpu")
    ember.checkpoint.save(path, model, opt, step=1)
    with np.load(path, allow_pickle=False) as archive:
        assert json.loads(archive["schema"].tobytes())["optimizer"] == "Adam"
    new, _ = build()
    resumed = ember.optim.Adam(
        new.parameters(), weight_decay=0.5, decoupled_weight_decay=True
    )
    assert ember.checkpoint.load(path, new, resumed) == 1
    same(opt.state_dict(), resumed.state_dict())
    # An Adam checkpoint without decoupling loads into AdamW with it, as in
    # torch.
    model, coupled = build()
    update(model, coupled, "cpu")
    ember.checkpoint.save(path, model, coupled, step=2)
    new, resumed = build(ember.optim.AdamW)
    assert ember.checkpoint.load(path, new, resumed) == 2
    assert resumed.param_groups[0]["decoupled_weight_decay"] is True
    assert resumed.param_groups[0]["weight_decay"] == 0
    with pytest.raises(ValueError):
        ember.checkpoint.load(path, *build(ember.optim.SGD))


def test_adamw_saves_only_what_it_loads(tmp_path):
    # AdamW decouples every group it loads, so a coupled group whose factor
    # 1 - lr * weight_decay overflows float32 once decoupled cannot be
    # saved: the save raises and leaves the earlier file unchanged.
    path = tmp_path / "run.npz"
    model, opt = build()
    ember.checkpoint.save(path, model, opt, step=1)
    before = path.read_bytes()
    a, b, c, d = model.parameters()
    groups = [
        {"params": [a, b], "decoupled_weight_decay": False, "weight_decay": 1e38},
        {"params": [c, d]},
    ]
    with pytest.raises(ValueError, match="invalid Adam settings"):
        ember.checkpoint.save(path, model, ember.optim.AdamW(groups, lr=10), step=2)
    assert path.read_bytes() == before
    # Adam keeps the group coupled, so the same settings save.
    ember.checkpoint.save(path, model, ember.optim.Adam(groups, lr=10), step=2)
    assert path.read_bytes() != before


def test_invalid_checkpoint_preserves_state(tmp_path):
    path = tmp_path / "run.npz"
    model, opt = build()
    update(model, opt, "cpu")
    ember.checkpoint.save(path, model, opt, step=1)
    with np.load(path, allow_pickle=False) as archive:
        values = dict(archive)
    dst, new = build()
    dst.eval()
    weights, settings, rng = dst.state_dict(), new.state_dict(), ember.get_rng_state()
    a, b, c, d = dst.parameters()
    wrong = ember.optim.Adam([c, b, a, d], lr=0.01)
    with pytest.raises(ValueError):
        ember.checkpoint.load(path, dst, wrong)
    for key, bad in [
        ("schema", values["schema"] ^ 1),
        ("rng", np.full(11, 5, np.uint32)),
        ("step", np.array(-1, np.int64)),
        ("step", np.array(1.0)),
        ("training", values["training"] + 2),
        ("optimizer.version", np.array(-1, np.int64)),
        ("optimizer.exp_avg_sq.0", -np.ones_like(values["optimizer.exp_avg_sq.0"])),
        ("model.0.weight", np.array([None], object)),
        ("model.0.weight", np.full_like(values["model.0.weight"], np.nan)),
        ("extra", np.array(1)),
        ("step", None),
    ]:
        broken = values.copy()
        if bad is None:
            del broken[key]
        else:
            broken[key] = bad
        np.savez(path, **broken)
        with pytest.raises(ValueError):
            ember.checkpoint.load(path, dst, new)
        same(dst.state_dict(), weights)
        same(new.state_dict(), settings)
        assert not dst.training
        np.testing.assert_array_equal(ember.get_rng_state(), rng)
    with zipfile.ZipFile(path, "a") as z, pytest.warns(UserWarning):
        z.writestr("rng.npy", b"")
    with pytest.raises(ValueError):
        ember.checkpoint.load(path, dst, new)
    path.write_bytes(b"bad magic")
    with pytest.raises(ValueError):
        ember.checkpoint.load(path, dst, new)
    for bad in (-1, True, 2**63):
        with pytest.raises(ValueError):
            ember.checkpoint.save(path, model, opt, step=bad)


class Restart(NamedTuple):
    """A schedule and the updates after which its run is saved."""

    kind: type
    options: dict
    schedule: object
    every: int
    """Updates per scheduler tick."""
    saves: tuple
    edit: float | None = None
    """A rate set by hand on the second group after update 3."""
    scale: float | None = None
    """A factor for the current rates of both groups after update 3."""


def step_lr(opt):
    return lr_scheduler.StepLR(opt, 2, 0.5)


def warmup_cosine(opt, period=4):
    warmup = lr_scheduler.LinearLR(opt, start_factor=0.25, total_iters=2)
    cosine = lr_scheduler.CosineAnnealingLR(opt, period, eta_min=0.001)
    return lr_scheduler.SequentialLR(opt, [warmup, cosine], [2])


def plateau(opt):
    return lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=1, cooldown=2)


def one_cycle(opt):
    # Peaks after three ticks.
    return lr_scheduler.OneCycleLR(opt, [0.1, 0.02], total_steps=8, pct_start=0.5)


def lambdas(opt):
    return lr_scheduler.LambdaLR(opt, [lambda e: 0.5**e, lambda e: 1 / (1 + e)])


MOMENTUM = {"momentum": 0.9}
# The second metric in a row without progress halves the plateau rates.
METRICS = (1.0, 1.1, 1.2, 0.9, 1.3, 1.4, 1.5)
RESTARTS = {
    "step-SGD": Restart(SGD, MOMENTUM, step_lr, 2, (3, 4)),
    "step-Adam": Restart(Adam, {}, step_lr, 2, (3, 4)),
    "edit-SGD": Restart(SGD, MOMENTUM, step_lr, 2, (3, 4), edit=0.0123456789),
    "scale-SGD": Restart(SGD, MOMENTUM, step_lr, 2, (3, 4), scale=0.3),
    "scale-Adam": Restart(Adam, {}, step_lr, 2, (3, 4), scale=0.3),
    "scale_lambda-SGD": Restart(SGD, MOMENTUM, lambdas, 2, (3, 4), scale=0.3),
    "warmup_cosine-Adam": Restart(Adam, {}, warmup_cosine, 1, (1, 2)),
    "plateau-SGD": Restart(SGD, MOMENTUM, plateau, 1, (2, 3)),
    "one_cycle-SGD": Restart(SGD, MOMENTUM, one_cycle, 1, (2, 3)),
    "one_cycle-Adam": Restart(Adam, {}, one_cycle, 1, (2, 3)),
    "lambda-SGD": Restart(SGD, MOMENTUM, lambdas, 1, (2, 3)),
}
RATES = (0.1, 0.02)
# The rates of updates 4 to 6. The tick after update 4 halves them, except that
# LambdaLR starts again from the base rates, which scaling must not change.
USED = {
    "step-SGD": [(0.1, 0.02), (0.05, 0.01), (0.05, 0.01)],
    "step-Adam": [(0.1, 0.02), (0.05, 0.01), (0.05, 0.01)],
    "edit-SGD": [(0.1, 0.0123456789), *[(0.05, 0.0123456789 * 0.5)] * 2],
    "scale-SGD": [(0.1 * 0.3, 0.02 * 0.3), *[(0.1 * 0.3 * 0.5, 0.02 * 0.3 * 0.5)] * 2],
    "scale-Adam": [(0.1 * 0.3, 0.02 * 0.3), *[(0.1 * 0.3 * 0.5, 0.02 * 0.3 * 0.5)] * 2],
    "scale_lambda-SGD": [
        (0.1 * 0.5 * 0.3, 0.02 * 0.5 * 0.3),
        *[(0.1 * 0.25, 0.02 * (1 / 3))] * 2,
    ],
}
DEVICES = pytest.mark.parametrize(
    "device",
    [
        "cpu",
        *(
            pytest.param(
                d, marks=pytest.mark.skipif(not ember.gpu_count(), reason="GPU")
            )
            for d in ("gpu", "replay")
        ),
    ],
)


class Run:
    """Two groups, a frozen bias, a layer in eval mode and a persistent
    buffer, trained on batches drawn from Ember's random stream."""

    def __init__(self, case, device, rates=RATES):
        self.case, self.device = RESTARTS[case], device
        place = "cpu" if device == "cpu" else "gpu"
        self.model = ember.nn.Sequential(
            ember.nn.Linear(4, 4), ember.nn.SiLU(), ember.nn.Linear(4, 3)
        )
        self.model.register_buffer("updates", ember.Tensor.zeros((1,)))
        self.model.to(place)
        first, _, last = self.model
        self.opt = self.case.kind(
            [
                {"params": [first.weight, last.weight], "lr": rates[0]},
                {"params": [first.bias, last.bias], "lr": rates[1]},
            ],
            lr=1.0,
            **self.case.options,
        )
        self.schedule = self.case.schedule(self.opt)
        self.x = ember.Tensor.zeros((3, 4), device=place)
        self.y = ember.Tensor.zeros((3, 3), device=place)
        self.loss = ember.Tensor.zeros((), device=place)
        self.tape = ember.autograd.Tape()

    @classmethod
    def start(cls, case, device):
        ember.seed(42)
        run = cls(case, device)
        run.model[2].eval()
        run.model[0].bias.requires_grad_(False)
        # A uniform draw takes half a random block and a batch an even number
        # of draws, so every save finds a partly used block.
        if ember.get_rng_state()[-1] in (0, 4):
            ember.rand((1,))
        return run.ready()

    def ready(self):
        """Capture once, after any restore."""
        replay = self.device == "replay"
        self.update = ember.capture(self._update).replay if replay else self._update
        return self

    def _update(self):
        self.opt.zero_grad()
        loss = ember.nn.functional.mse_loss(self.model(self.tape.input(self.x)), self.y)
        self.tape.backward(loss)
        self.loss.copy_from(loss)
        self.opt.step()
        self.tape.reset()

    def state(self, k):
        """Everything a restart must carry over, after update k."""
        parts = {
            "model": self.model.state_dict(named=True),
            "optimizer": self.opt.state_dict(),
            "schedule": self.schedule.state_dict(step=k),
        }
        state = {f"{k}.{n}.{key}": x for n, p in parts.items() for key, x in p.items()}
        state[f"{k}.rng"] = ember.get_rng_state()
        state[f"{k}.training"] = np.array(
            [m.training for _, m in self.model.named_modules()]
        )
        state[f"{k}.trainable"] = np.array(
            [p.requires_grad for p in self.model.parameters()]
        )
        return state

    def advance(self, k):
        """Run update k and any tick due after it. Return what they used and
        left behind."""
        x, y = ember.rand((3, 4)).numpy(), ember.randn((3, 3)).numpy()
        self.x.copy_from(x)
        self.y.copy_from(y)
        self.model.updates.copy_from(np.array([k], np.float32))
        trained = [self.model[2].weight, self.model[2].bias]
        before = [p.numpy().copy() for p in trained]
        used = self.opt._opt.rates()
        self.update()
        moved = [b - p.numpy() for b, p in zip(before, trained)]
        applied = self._applied(moved)
        if k % self.case.every == 0:
            history = self.case.schedule is plateau
            self.schedule.step(*([METRICS[k - 1]] if history else []))
        if k == 3 and self.case.edit is not None:
            self.opt.param_groups[1]["lr"] = self.case.edit
        if k == 3 and self.case.scale is not None:
            self.opt.scale_lr(self.case.scale)
        update = {
            "x": x,
            "y": y,
            "loss": self.loss.numpy().copy(),
            "used": np.array(used),
            "applied": np.array(applied),
        }
        return {f"{k}.update.{n}": v for n, v in update.items()} | self.state(k)

    def _applied(self, moved):
        """The rate the device applied to each group, from the change of its
        trained parameter and the documented update rule."""
        state, rates = self.opt.state_dict(), []
        for i, group, change in zip((1, 3), self.opt.param_groups, moved):
            if self.case.kind is SGD:
                direction = state[f"momentum_buffer.{i}"]
            else:
                (b1, b2), t = group["betas"], int(state[f"step.{i}"])
                mean = state[f"exp_avg.{i}"] / (1 - b1**t)
                square = state[f"exp_avg_sq.{i}"] / (1 - b2**t)
                direction = mean / (np.sqrt(square) + group["eps"])
            at = np.abs(direction).argmax()
            rates.append(change.flat[at] / direction.flat[at])
        return rates

    def save(self, stem, k):
        """One file with everything, and the pair that 0.5.7 needs."""
        model, opt = self.model, self.opt
        joint = f"{stem}-joint.npz"
        ember.checkpoint.save(joint, model, opt, step=k, scheduler=self.schedule)
        ember.checkpoint.save(f"{stem}.npz", model, opt, step=k)
        np.savez(f"{stem}-lr.npz", **self.schedule.state_dict(step=k))

    def load_joint(self, path):
        return ember.checkpoint.load(
            path, self.model, self.opt, scheduler=self.schedule
        )

    def load(self, stem):
        k = ember.checkpoint.load(f"{stem}.npz", self.model, self.opt)
        with np.load(f"{stem}-lr.npz", allow_pickle=False) as state:
            self.schedule.load_state_dict(state, step=k)
        return k


def same_bits(actual, expected):
    assert actual.keys() == expected.keys()
    for key, x in expected.items():
        assert (actual[key].dtype, actual[key].shape) == (x.dtype, x.shape), key
        assert actual[key].tobytes() == x.tobytes(), key


def resume(case, device, stem):
    """Continue from the joint file, then from the pair."""
    found = {}
    for form in ("joint", "pair"):
        records = continued(case, device, stem, form)
        found.update((f"{form}.{key}", x) for key, x in records.items())
    np.savez(f"{stem}-resumed.npz", package=ember.__file__, **found)


def continued(case, device, stem, form):
    """The records of two more updates. Start from other weights, rates and
    random numbers, so that nothing matches unless it was restored."""
    ember.seed(99)
    run = Run(case, device, rates=(0.7, 0.3))
    if device == "replay":
        stale = ember.capture(run._update)
    k = run.load_joint(f"{stem}-joint.npz") if form == "joint" else run.load(stem)
    if device == "replay":
        with pytest.raises(Exception, match="recapture"):
            stale.replay()
    run.ready()
    found = run.state(k)
    for t in (k + 1, k + 2):
        found.update(run.advance(t))
    return found


def resumed(case, device, stem):
    """The records of `resume` in a new process with this same package."""
    subprocess.run(
        [sys.executable, __file__, case, device, stem],
        env={**os.environ, "PYTHONPATH": str(Path(ember.__file__).parents[1])},
        check=True,
    )
    with np.load(f"{stem}-resumed.npz", allow_pickle=False) as archive:
        found = dict(archive)
    assert str(found.pop("package")) == ember.__file__
    return found


@DEVICES
@pytest.mark.parametrize("case", RESTARTS)
def test_restart_in_a_fresh_process(tmp_path, case, device):
    saves = RESTARTS[case].saves
    run, expected = Run.start(case, device), {}
    for k in range(1, saves[-1] + 3):
        expected.update(run.advance(k))
        # Rounding of the parameter bounds the error of the measured rate.
        used = expected[f"{k}.update.used"]
        np.testing.assert_allclose(expected[f"{k}.update.applied"], used, rtol=1e-3)
        if case in USED and k >= 4:
            assert tuple(used) == USED[case][k - 4]

    # The interrupted run also saves, which must not disturb it.
    run = Run.start(case, device)
    for k in range(1, saves[-1] + 1):
        found = run.advance(k)
        same_bits(found, {key: expected[key] for key in found})
        if k in saves:
            assert 0 < ember.get_rng_state()[-1] < 4
            run.save(tmp_path / f"run-{k}", k)

    for k in saves:
        want = {
            key: x
            for key, x in expected.items()
            if key.startswith((f"{k}.", f"{k + 1}.", f"{k + 2}."))
            and not key.startswith(f"{k}.update.")
        }
        want = {
            f"{form}.{key}": x for form in ("joint", "pair") for key, x in want.items()
        }
        same_bits(resumed(case, device, tmp_path / f"run-{k}"), want)


@pytest.mark.parametrize("save", [3, 4])
@pytest.mark.parametrize("case", ["step-SGD", "step-Adam"])
def test_uninterrupted_run_matches_a_torch_restart(case, save):
    """Torch gets Ember's initial weights and batches, and restarts from its
    own state dicts. The random streams of the frameworks differ."""
    torch = pytest.importorskip("torch")
    run = Run.start(case, "cpu")

    def build(weights, lrs):
        model = torch.nn.Sequential(
            torch.nn.Linear(4, 4), torch.nn.SiLU(), torch.nn.Linear(4, 3)
        )
        with torch.no_grad():
            for p, w in zip(model.parameters(), weights):
                p.copy_(torch.from_numpy(w).reshape(p.shape))
        a, frozen, b, c = model.parameters()
        frozen.requires_grad_(False)
        opt = getattr(torch.optim, run.case.kind.__name__)(
            [{"params": [a, b], "lr": lrs[0]}, {"params": [frozen, c], "lr": lrs[1]}],
            **run.case.options,
        )
        return model, opt, torch.optim.lr_scheduler.StepLR(opt, 2, 0.5)

    objects = build([p.numpy() for p in run.model.parameters()], RATES)
    for k in range(1, save + 3):
        ours = run.advance(k)
        model, opt, schedule = objects
        assert [g["lr"] for g in opt.param_groups] == ours[f"{k}.update.used"].tolist()
        x, y = (torch.from_numpy(ours[f"{k}.update.{n}"]) for n in ("x", "y"))
        opt.zero_grad()
        loss = torch.nn.functional.mse_loss(model(x), y)
        loss.backward()
        opt.step()
        if k % 2 == 0:
            schedule.step()
        # The tolerances of test_training.py.
        close = {"rtol": 1e-4, "atol": 1e-5}
        np.testing.assert_allclose(ours[f"{k}.update.loss"], loss.item(), **close)
        for p, q in zip(run.model.parameters(), model.parameters()):
            np.testing.assert_allclose(
                p.numpy().ravel(), q.detach().numpy().ravel(), **close
            )
        if k == save:
            fresh = build(
                [np.zeros(p.shape, np.float32) for p in model.parameters()], (0.7, 0.3)
            )
            for new, saved in zip(fresh, objects):
                new.load_state_dict(saved.state_dict())
            objects = fresh


def halved(x):
    return x * 0.5


# An entry, its replacement as a function of the saved array (None removes
# it) and the error.
DAMAGE = [
    ("step", lambda x: x - 1, "mismatch: step"),
    ("optimizer.lr", lambda x: np.nextafter(x, 1), "mismatch: current"),
    ("scheduler.step", lambda x: x - 1, "mismatch: step"),
    ("scheduler.kind", lambda x: x + 90, "mismatch: kind"),
    ("scheduler.current", lambda x: x[::-1], "mismatch: current"),
    ("scheduler.last", lambda x: x * np.nan, "rates: last"),
    ("scheduler.calls", lambda x: x + 1, "progress"),
    ("scheduler.bases", lambda x: x.astype(np.float32), "invalid checkpoint array"),
    ("scheduler.last_epoch", None, "missing"),
    ("scheduler.extra", lambda _: np.array(1), "unexpected"),
]
OWN_DAMAGE = {
    "step-SGD": [("scheduler.gamma", halved, "mismatch: gamma")],
    "one_cycle-SGD": [
        ("optimizer.momentum", halved, "mismatch: current_momentum"),
        ("scheduler.current_momentum", halved, "mismatch: current_momentum"),
        ("scheduler.last_momentum", np.negative, "momentum history"),
        ("scheduler.bases", halved, "OneCycleLR bases"),
    ],
    "one_cycle-Adam": [
        ("optimizer.betas", halved, "mismatch: current_momentum"),
        ("scheduler.last_momentum", np.ones_like, "momentum history"),
    ],
    "warmup_cosine-Adam": [
        ("scheduler.active", lambda x: x - 1, "SequentialLR progress"),
        ("scheduler.child.0.last_epoch", lambda x: x + 1, "child progress"),
        ("scheduler.child.1.last", halved, "child progress"),
        ("scheduler.child.1.T_max", lambda x: x + 1, "mismatch: T_max"),
        ("scheduler.child.1.T_max", None, "missing"),
    ],
    "plateau-SGD": [("scheduler.num_bad_epochs", lambda x: x + 5, "plateau progress")],
    "lambda-SGD": [],
}


@DEVICES
@pytest.mark.parametrize("case", OWN_DAMAGE)
def test_refused_scheduler_state_changes_nothing(tmp_path, case, device):
    source = Run.start(case, device)
    for k in (1, 2, 3):
        source.advance(k)
    want = source.state(3)
    source.save(tmp_path / "run", 3)
    path = tmp_path / "run-joint.npz"
    good = path.read_bytes()
    with np.load(path, allow_pickle=False) as archive:
        values = dict(archive)

    # Another run in progress, whose weights, rates and modes differ.
    ember.seed(5)
    run = Run(case, device, rates=(0.7, 0.3)).ready()
    run.advance(1)
    before = run.state(1)

    def refused(match):
        with pytest.raises(ValueError, match=match):
            run.load_joint(path)
        same_bits(run.state(1), before)

    for key, change, match in DAMAGE + OWN_DAMAGE[case]:
        broken = values.copy()
        x = broken.pop(key, None)
        if change is not None:
            broken[key] = change(x)
        np.savez(path, **broken)
        refused(match)
    np.savez(
        path, **{k: x for k, x in values.items() if not k.startswith("scheduler.")}
    )
    refused("contains no scheduler")
    path.write_bytes(good[: len(good) // 2])
    refused("invalid checkpoint archive")

    # A refused load restores nothing, so a captured graph still replays and
    # the schedule still ticks. The same objects then accept the good file.
    run.advance(2)
    path.write_bytes(good)
    assert run.load_joint(path) == 3
    same_bits(run.state(3), want)


def test_scheduler_argument_must_match_the_optimizer_and_file(tmp_path):
    run = Run.start("step-SGD", "cpu")
    for k in (1, 2, 3):
        run.advance(k)
    run.save(tmp_path / "run", 3)
    path = tmp_path / "run-joint.npz"
    good, before = path.read_bytes(), run.state(3)
    other = Run("step-SGD", "cpu")
    ember.set_rng_state(before["3.rng"])
    model, opt = run.model, run.opt
    for bad, error, match in [
        (other.schedule, ValueError, "another optimizer"),
        (opt, TypeError, "learning-rate scheduler"),
    ]:
        with pytest.raises(error, match=match):
            ember.checkpoint.save(path, model, opt, step=3, scheduler=bad)
        assert path.read_bytes() == good
        with pytest.raises(error, match=match):
            ember.checkpoint.load(path, model, opt, scheduler=bad)
        same_bits(run.state(3), before)
    # Ignoring the saved scheduler could resume with the wrong rates.
    with pytest.raises(ValueError, match="pass scheduler="):
        ember.checkpoint.load(path, model, opt)
    same_bits(run.state(3), before)

    # Restoring the optimizer alone detaches the schedule until its state is
    # loaded too, which the joint file does.
    opt.load_state_dict(opt.state_dict())
    with pytest.raises(RuntimeError, match="restore the paired"):
        ember.checkpoint.save(path, model, opt, step=3, scheduler=run.schedule)
    assert path.read_bytes() == good
    assert run.load_joint(path) == 3
    same_bits(run.state(3), before)


@DEVICES
def test_evaluation_restores_only_the_weights(tmp_path, device):
    run = Run.start("warmup_cosine-Adam", device)
    for k in (1, 2, 3):
        run.advance(k)
    run.save(tmp_path / "run", 3)
    want = run.model.state_dict(named=True)
    # The joint file holds the scheduler, the paired one doesn't.
    for path in (tmp_path / "run-joint.npz", tmp_path / "run.npz"):
        ember.seed(5)
        model = Run("warmup_cosine-Adam", device, rates=(0.7, 0.3)).model.eval()
        next(iter(model.parameters())).requires_grad_(False)
        flags = [p.requires_grad for p in model.parameters()]
        before, rng = model.state_dict(named=True), ember.get_rng_state()
        assert any((before[k] != want[k]).any() for k in want)
        assert ember.checkpoint.load(path, model) == 3
        same_bits(model.state_dict(named=True), want)
        assert not any(m.training for _, m in model.named_modules())
        assert [p.requires_grad for p in model.parameters()] == flags
        np.testing.assert_array_equal(ember.get_rng_state(), rng)


def test_refused_evaluation_load_changes_nothing(tmp_path):
    path = tmp_path / "run.npz"
    source, opt = build()
    ember.checkpoint.save(path, source, opt, step=3)
    with np.load(path, allow_pickle=False) as archive:
        values = dict(archive)
    last = [k for k in values if k.startswith("model.")][-1]
    model, other = build()
    before = model.state_dict(named=True)

    def refused(match, target=model, **options):
        with pytest.raises(ValueError, match=match):
            ember.checkpoint.load(path, target, **options)
        same(model.state_dict(named=True), before)

    schedule = lr_scheduler.StepLR(other, 2)
    refused("needs the optimizer", scheduler=schedule)
    refused("model mismatch", ember.nn.Sequential(ember.nn.Linear(3, 3)))
    for key, change, match in [
        (last, lambda x: x + np.nan, "nonfinite"),
        (last, lambda x: x.astype(np.float64), "invalid checkpoint"),
        (last, None, "missing"),
        ("model.extra", lambda _: np.array(1), "unexpected"),
        ("step", lambda x: -x, "invalid step"),
        ("schema", lambda x: x[:-1], "model mismatch"),
        ("schema", None, "model mismatch"),
    ]:
        broken = values.copy()
        x = broken.pop(key, None)
        if change is not None:
            broken[key] = change(x)
        np.savez(path, **broken)
        refused(match)
    path.write_bytes(b"not an archive")
    refused("invalid checkpoint archive")


def test_child_of_a_sequence_is_refused(tmp_path):
    # Without the sequence's own progress, its next tick would start again.
    run = Run.start("warmup_cosine-Adam", "cpu")
    run.advance(1)
    run.save(tmp_path / "run", 1)
    path = tmp_path / "run-joint.npz"
    good, before = path.read_bytes(), run.state(1)
    active, inactive = run.schedule._schedulers
    assert (active.last_epoch, inactive.last_epoch) == (1, -1)
    for child in (active, inactive):
        with pytest.raises(ValueError, match="pass the sequence"):
            ember.checkpoint.save(path, run.model, run.opt, step=1, scheduler=child)
        assert path.read_bytes() == good
        with pytest.raises(ValueError, match="pass the sequence"):
            ember.checkpoint.load(path, run.model, run.opt, scheduler=child)
        same_bits(run.state(1), before)
    assert run.load_joint(path) == 1
    same_bits(run.state(1), before)


@DEVICES
def test_start_a_new_schedule_from_a_joint_file(tmp_path, device):
    source = Run.start("step-SGD", device)
    for k in range(1, 5):
        source.advance(k)
    source.save(tmp_path / "run", 4)

    run = Run("step-SGD", device, rates=(0.7, 0.3))
    assert run.load_joint(tmp_path / "run-joint.npz") == 4
    # The old schedule brings its bases, 0.1 and 0.02. The rates are halved.
    assert run.opt._bases == RATES
    if device == "replay":
        stale = ember.capture(run._update)
    saved = run.opt.state_dict()
    run.opt.load_state_dict(saved)
    same_bits(run.opt.state_dict(), saved)
    if device == "replay":
        with pytest.raises(Exception, match="recapture"):
            stale.replay()

    # LambdaLR sets the rates from the bases, already when it is built.
    run.schedule = lambdas(run.opt)
    assert run.schedule.state_dict(step=4)["bases"].tolist() == [0.05, 0.01]
    run.ready()
    # This case ticks after update 6.
    used = [tuple(run.advance(k)[f"{k}.update.used"]) for k in (5, 6, 7)]
    assert used == [(0.05, 0.01), (0.05, 0.01), (0.025, 0.005)]


def test_mismatched_or_damaged_sidecar_never_resumes(tmp_path):
    def saved(case, *updates):
        run = Run.start(case, "cpu")
        for k in range(1, updates[-1] + 1):
            run.advance(k)
            if k in updates:
                run.save(tmp_path / f"{case}-{k}", k)
        return run

    saved("edit-SGD", 3)
    source = saved("step-SGD", 2, 3)  # last, since runs share the random stream
    good = (tmp_path / "step-SGD-3-lr.npz").read_bytes()
    expected = source.state(3) | source.advance(4)

    # Updates 2 and 3 end with equal rates and equal scheduler ticks.
    wrong = {
        "step": (tmp_path / "step-SGD-2-lr.npz").read_bytes(),
        "current": (tmp_path / "edit-SGD-3-lr.npz").read_bytes(),
    }
    flipped = bytearray(good)
    at = good.index(np.array(RATES, np.float64).tobytes())
    flipped[at] ^= 1
    damaged = {"truncated": good[: len(good) // 2], "flipped": bytes(flipped)}

    run = Run("step-SGD", "cpu", rates=(0.7, 0.3))
    sidecar = tmp_path / "step-SGD-3-lr.npz"
    before = run.schedule.get_last_lr()

    def refused(error, match=None):
        with pytest.raises(error, match=match):
            run.load(tmp_path / "step-SGD-3")
        # The optimizer is restored, the schedule is not and cannot go on.
        assert run.opt._opt.rates() == list(RATES)
        assert run.schedule.last_epoch == 0
        assert run.schedule.get_last_lr() == before
        with pytest.raises(RuntimeError, match="restore the paired"):
            run.schedule.step()

    for key, data in wrong.items():
        sidecar.write_bytes(data)
        refused(ValueError, f"mismatch: {key}")
    for data in damaged.values():
        sidecar.write_bytes(data)
        refused((ValueError, zipfile.BadZipFile))
    sidecar.unlink()
    refused(FileNotFoundError)

    # The same objects accept the right pair afterwards.
    sidecar.write_bytes(good)
    assert run.load(tmp_path / "step-SGD-3") == 3
    run.ready()
    same_bits(run.state(3) | run.advance(4), expected)


def test_sequence_with_another_child_never_resumes(tmp_path):
    run = Run.start("warmup_cosine-Adam", "cpu")
    for k in (1, 2):
        run.advance(k)
    run.save(tmp_path / "run", 2)
    other = Run("warmup_cosine-Adam", "cpu")
    other.schedule = warmup_cosine(other.opt, period=5)
    with pytest.raises(ValueError, match="mismatch: T_max"):
        other.load(tmp_path / "run")
    assert [child.last_epoch for child in other.schedule._schedulers] == [0, -1]
    with pytest.raises(RuntimeError, match="restore the paired"):
        other.schedule.step()


def load_056(case, save, device):
    """A 0.5.6 checkpoint in objects built with other settings, the path of
    its pair, and what 0.5.6 had after each of the next two updates."""
    if device == "gpu" and not ember.gpu_count():
        pytest.skip("GPU")
    ember.seed(99)
    run = old.build(case, rates=(0.7, 0.3), device=device)
    stem = Path(old.__file__).parent / f"{case}-{save}"
    with np.load(f"{stem}-expected.npz", allow_pickle=False) as archive:
        after = dict(archive)
    assert ember.checkpoint.load(f"{stem}.npz", *run[:2]) == save
    assert ember.rand((5,)).numpy().tobytes() == after["rand"].tobytes()
    return run, stem, after


def after_056(after, k):
    return {key[2:]: x for key, x in after.items() if key.startswith(f"{k}.")}


SAVES_056 = pytest.mark.parametrize(
    "case,save", [(case, k) for case, saves in old.SAVES.items() for k in saves]
)


@SAVES_056
@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_resume_a_056_pair(case, save, device):
    run, stem, after = load_056(case, save, device)
    with np.load(f"{stem}-lr.npz", allow_pickle=False) as state:
        run[2].load_state_dict(state, step=save)
    for k, grad in zip((save + 1, save + 2), after["grads"]):
        old.advance(case, *run, k, grad)
        same_bits(old.state(*run, k), after_056(after, k))


@SAVES_056
def test_move_a_056_pair_into_one_file(tmp_path, case, save):
    run, stem, after = load_056(case, save, "cpu")
    with np.load(f"{stem}.npz", allow_pickle=False) as archive:
        written = dict(archive)
    ember.set_rng_state(written["rng"])
    # Without a scheduler the file still has the layout of 0.5.6.
    path = tmp_path / "run.npz"
    ember.checkpoint.save(path, *run[:2], step=save)
    with np.load(path, allow_pickle=False) as archive:
        assert archive.files == list(written)
        same_bits(dict(archive), written)

    with np.load(f"{stem}-lr.npz", allow_pickle=False) as state:
        run[2].load_state_dict(state, step=save)
    ember.checkpoint.save(path, *run[:2], step=save, scheduler=run[2])
    ember.seed(99)
    run = old.build(case, rates=(0.7, 0.3))
    assert ember.checkpoint.load(path, *run[:2], scheduler=run[2]) == save
    assert ember.rand((5,)).numpy().tobytes() == after["rand"].tobytes()
    for k, grad in zip((save + 1, save + 2), after["grads"]):
        old.advance(case, *run, k, grad)
        same_bits(old.state(*run, k), after_056(after, k))


@SAVES_056
@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_resume_a_056_checkpoint_without_its_schedule(case, save, device):
    (model, opt, _), stem, after = load_056(case, save, device)
    with np.load(f"{stem}.npz", allow_pickle=False) as archive:
        rates = archive["optimizer.lr"].tolist()
    # A new schedule starts at the restored rates.
    fresh = lr_scheduler.StepLR(opt, 100)
    assert fresh.state_dict(step=save)["bases"].tolist() == rates
    old.advance(case, model, opt, fresh, save + 1, after["grads"][0])
    assert opt._opt.rates() == rates

    def trained(state):
        # 0.5.6 went on to change the rates, so leave those out.
        return {
            key: x
            for key, x in state.items()
            if not key.startswith("schedule.") and key != "optimizer.lr"
        }

    same_bits(
        trained(old.state(model, opt, fresh, save + 1)),
        trained(after_056(after, save + 1)),
    )


if __name__ == "__main__":
    resume(*sys.argv[1:])
