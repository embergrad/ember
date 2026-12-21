"""Compare the rates used by each update with torch 2.15 on this host.

Only StepLR's chained multiplication is stored. In particular, even integer
powers and cosine near a trough must come from the local torch reference.
"""

import json
from contextlib import nullcontext
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest

import ember

BASES = (0.1, 0.03)
FLOOR = 0.001
WARMUP = 3
PERIOD = 5
FIXTURE = Path(__file__).parent / "fixtures/lr_scheduler/step.jsonl"
PATHS = pytest.mark.parametrize(
    "device,replay",
    [
        ("cpu", False),
        pytest.param(
            "gpu", False, marks=pytest.mark.skipif(not ember.gpu_count(), reason="GPU")
        ),
        pytest.param(
            "gpu", True, marks=pytest.mark.skipif(not ember.gpu_count(), reason="GPU")
        ),
    ],
    ids=["cpu", "gpu", "replay"],
)


def live_torch():
    torch = pytest.importorskip("torch")
    assert torch.__version__.split("+")[0] == "2.15.0"
    return torch


def schedulers(*names):
    if find_spec("ember.optim.lr_scheduler") is None:
        pytest.skip("StepLR skeleton not installed")
    from ember.optim import lr_scheduler

    # Families land independently after the skeleton. A broken import or a
    # missing StepLR in an installed package must still fail.
    for name in names:
        if name != "StepLR" and not hasattr(lr_scheduler, name):
            pytest.skip(f"{name} not installed yet")
    return lr_scheduler


def rates(opt):
    return [g["lr"] for g in opt.param_groups]


def bits(actual, expected):
    np.testing.assert_array_equal(
        np.asarray(actual, np.float64).view(np.uint64),
        np.asarray(expected, np.float64).view(np.uint64),
    )


def check_reads(schedule, expected, epoch):
    for _ in range(2):
        observed = schedule.get_last_lr()
        bits(observed, expected)
        observed[1] = 42.0  # must not alias either the optimizer or the scheduler
    assert schedule.last_epoch == epoch


def stored_rates():
    return [
        [float.fromhex(x) for x in json.loads(line)]
        for line in FIXTURE.read_text().splitlines()
    ]


@pytest.mark.parametrize("manual", [True, False], ids=["manual", "step"])
def test_step_portable(manual):
    """Check both sides of the manual control without a torch dependency."""
    params = [ember.nn.Parameter(np.zeros(1, np.float32)) for _ in BASES]
    opt = ember.optim.SGD(
        [{"params": [p], "lr": rate} for p, rate in zip(params, BASES)], lr=1.0
    )
    if not manual:
        schedule = schedulers("StepLR").StepLR(opt, step_size=3, gamma=0.9)
    expected = stored_rates()
    assert len(expected) == 11
    tape = ember.autograd.Tape()
    want = np.zeros(2, np.float32)
    for epoch, used in enumerate(expected):
        if epoch == 4:
            opt.param_groups[1]["lr"] = 0.017
        if not manual:
            check_reads(schedule, expected[3] if epoch == 4 else used, epoch)
        bits(rates(opt), used)
        opt.zero_grad()
        tape.backward((tape.param(params[0]) + tape.param(params[1])).sum())
        opt.step()
        tape.reset()
        want -= np.asarray(used, np.float32)
        np.testing.assert_array_equal([p.numpy()[0] for p in params], want)
        if manual:
            if (epoch + 1) % 3 == 0:
                for group in opt.param_groups:
                    group["lr"] *= 0.9
        else:
            schedule.step()


def make_pair(kind, device, length, **options):
    from test_optimizer_adagrad import ExactPair
    from test_optimizer_parity import ADAM, ADAMW, RMSPROP, SGD, Pair

    groups = [(1, {"lr": value}) for value in BASES]
    shapes = [(length,), (length,)]
    values = [np.zeros(shape, np.float32) for shape in shapes]
    options.update(shapes=shapes, values=values, lr=1.0)
    if kind == "Adagrad":
        # Leave step bound so torch can wrap it. Apply ieee_sqrt only inside
        # the optimizer update, never while evaluating a scheduler.
        pair = ExactPair(device, groups, exact=False, **options)
        pair.exact = True
        return pair
    kinds = {"SGD": SGD, "Adam": ADAM, "AdamW": ADAMW, "RMSprop": RMSPROP}
    return Pair(kinds[kind], device, groups, **options)


def compare(pair, ours, reference, replay, length, *, edit=None, ticks=None):
    from test_optimizer_adagrad import ExactPair, ieee_sqrt

    graph = pair.capture() if replay else None
    history = []
    for t, grad in enumerate(np.eye(length, dtype=np.float32)):
        if edit and t == edit[0]:
            pair.set(1, "lr", edit[1])
        check_reads(ours, reference.get_last_lr(), reference.last_epoch)
        used = rates(pair.torch_opt)
        bits(rates(pair.opt), used)
        history.append(used)
        # Pair rewraps Adam betas in ExactBeta at every update, including
        # after OneCycle replaces beta1. The schedule itself is unmodified.
        with ieee_sqrt() if isinstance(pair, ExactPair) else nullcontext():
            pair.step(graph=graph, grads=[grad, grad])
        if pair.kind.exact:
            for group in pair.torch_opt.param_groups:
                group["betas"] = tuple(map(float, group["betas"]))
        if pair.kind.ember is ember.optim.SGD:
            # A fresh zero coordinate with unit gradient reveals the actual
            # device rate, even if the host mirror looks right after replay.
            observed = [-p.numpy()[t] for p in pair.params]
            np.testing.assert_array_equal(
                np.asarray(observed).view(np.uint32),
                np.asarray(used, np.float32).view(np.uint32),
            )
        args = ticks[t] if ticks else ()
        reference.step(*args)
        ours.step(*args)
        bits(rates(pair.opt), rates(pair.torch_opt))
        check_reads(ours, reference.get_last_lr(), reference.last_epoch)
    return history


@PATHS
@pytest.mark.parametrize("kind", ["SGD", "Adam", "AdamW", "RMSprop", "Adagrad"])
def test_step(kind, device, replay):
    torch = live_torch()
    lr = schedulers("StepLR")
    pair = make_pair(kind, device, 11)
    history = compare(
        pair,
        lr.StepLR(pair.opt, step_size=3, gamma=0.9),
        torch.optim.lr_scheduler.StepLR(pair.torch_opt, step_size=3, gamma=0.9),
        replay,
        11,
        edit=(4, 0.017),
    )
    bits(history, stored_rates())


@PATHS
@pytest.mark.parametrize("kind", ["SGD", "RMSprop"])
def test_step_after_optimizer_restore(kind, device, replay):
    torch = live_torch()
    lr = schedulers("StepLR")
    pair = make_pair(kind, device, 5)
    pair.step(grads=[np.zeros(5, np.float32)] * 2)
    # These distinct doubles collapse to the same float32 table entry.
    pair.set(1, "lr", BASES[0])
    pair.set(1, "lr", float(np.nextafter(BASES[0], 1.0)))
    pair.resume(lr=0.75)
    compare(
        pair,
        lr.StepLR(pair.opt, 2, gamma=0.9),
        torch.optim.lr_scheduler.StepLR(pair.torch_opt, 2, gamma=0.9),
        replay,
        5,
    )


def curves(api, opt, warmup):
    if not warmup:
        return api.CosineAnnealingLR(opt, T_max=PERIOD, eta_min=FLOOR)
    linear = api.LinearLR(opt, start_factor=0.2, total_iters=WARMUP)
    cosine = api.CosineAnnealingLR(opt, T_max=PERIOD, eta_min=FLOOR)
    return api.SequentialLR(opt, schedulers=[linear, cosine], milestones=[WARMUP])


@PATHS
@pytest.mark.parametrize("warmup", [False, True], ids=["cosine", "linear-cosine"])
def test_cosine_boundaries(device, replay, warmup):
    torch = live_torch()
    lr = schedulers(
        "CosineAnnealingLR", *(["LinearLR", "SequentialLR"] if warmup else [])
    )
    start = WARMUP if warmup else 0
    length = start + 4 * PERIOD + 1
    pair = make_pair("SGD", device, length)
    history = compare(
        pair,
        curves(lr, pair.opt, warmup),
        curves(torch.optim.lr_scheduler, pair.torch_opt, warmup),
        replay,
        length,
        edit=None if warmup else (2, 0.019),
    )
    if warmup:
        assert history[start - 1][0] < history[start][0]
        assert history[start + 1][0] < history[start][0]
    for trough in (start + PERIOD, start + 3 * PERIOD):
        assert history[trough] == [FLOOR, FLOOR]
        assert min(history[trough - 1] + history[trough + 1]) > FLOOR


@PATHS
@pytest.mark.parametrize(
    "name,kwargs",
    [
        ("MultiStepLR", dict(milestones=[0, 0, 3, 3, 3, 6], gamma=0.9)),
        ("ExponentialLR", dict(gamma=0.9)),
        ("LinearLR", dict(start_factor=0.3, end_factor=0.95, total_iters=4)),
        ("LambdaLR", dict(lr_lambda=[lambda t: 1 / (1 + t), lambda t: 0.9**t])),
        ("CosineAnnealingWarmRestarts", dict(T_0=1, T_mult=10, eta_min=FLOOR)),
        ("ReduceLROnPlateau", dict(patience=1, cooldown=1, min_lr=[0.002, 0.01])),
    ],
)
def test_live_schedules(name, kwargs, device, replay):
    torch = live_torch()
    lr = schedulers(name)
    pair = make_pair("SGD", device, 8)
    ticks = {
        "CosineAnnealingWarmRestarts": [
            (),
            (1.5,),
            (),
            (11,),
            (110.5,),
            (111,),
            (),
            (),
        ],
        "ReduceLROnPlateau": [
            (x,) for x in (1.0, 1.0, 1.1, 1.2, float("nan"), 1.3, 1.4, 1.5)
        ],
    }
    compare(
        pair,
        getattr(lr, name)(pair.opt, **kwargs),
        getattr(torch.optim.lr_scheduler, name)(pair.torch_opt, **kwargs),
        replay,
        8,
        ticks=ticks.get(name),
    )


@PATHS
@pytest.mark.parametrize("kind", ["SGD", "Adam", "AdamW"])
def test_one_cycle_momentum(kind, device, replay):
    torch = live_torch()
    lr = schedulers("OneCycleLR")
    pair = make_pair(kind, device, 10, **({"momentum": 0.9} if kind == "SGD" else {}))
    options = dict(max_lr=[0.1, 0.025], total_steps=10, pct_start=0.3)
    compare(
        pair,
        lr.OneCycleLR(pair.opt, **options),
        torch.optim.lr_scheduler.OneCycleLR(pair.torch_opt, **options),
        replay,
        10,
    )
