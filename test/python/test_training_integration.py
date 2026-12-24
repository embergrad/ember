"""Restart, grouped transfers and mixed precision together, against per-step training."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import branch_training
import ember
from ember.data import GroupedStep, GroupedStepError
from ember.optim.lr_scheduler import StepLR

UPDATES = 10
GROUP = 2
INPUTS = [((3,), "float32"), ((), "int32")]
RATES = [0.1] * 4 + [0.05] * 4 + [0.025] * 2


class Run:
    """The shared classifier, its schedule and a log of every update."""

    def __init__(self, kind, dtype):
        kind = getattr(ember.optim, kind)
        self.model, self.opt, self.make_step = branch_training.build(kind, "gpu", dtype)
        self.schedule = StepLR(self.opt, 2, 0.5)
        self.scores = ember.Tensor.zeros((2, 3), device="gpu")
        self.captures = self.updates = 0
        self.log = {}

    def factory(self, x, y, loss):
        step = self.make_step(x, y, loss, scores=self.scores)

        def counted():
            self.captures += 1
            step()

        return counted

    def record(self, losses):
        for loss in losses:
            self.updates += 1
            rates = [group["lr"] for group in self.opt.param_groups]
            self.log[f"loss.{self.updates}"] = np.float32(loss)
            self.log[f"rates.{self.updates}"] = np.array(rates)
        # Only the last update of a group leaves its predictions behind.
        self.log[f"scores.{self.updates}"] = self.scores.numpy()
        if self.updates % 2 == 0:
            self.schedule.step()

    def result(self):
        state = {f"model.{k}": v for k, v in self.model.state_dict(named=True).items()}
        state.update((f"optimizer.{k}", v) for k, v in self.opt.state_dict().items())
        schedule = self.schedule.state_dict(step=self.updates)
        state.update((f"schedule.{k}", v) for k, v in schedule.items())
        state["rand"] = ember.rand(5).numpy()
        state["randn"] = ember.randn(5).numpy()
        return {**self.log, **state}


def per_step(kind, dtype):
    run = Run(kind, dtype)
    ember.seed(11)
    ember.rand(3)
    x, y = (ember.Tensor.zeros((2, *s), d, "gpu") for s, d in INPUTS)
    loss = ember.Tensor.zeros((), device="gpu")
    graph = ember.capture(run.factory(x, y, loss))
    for xs, ys in zip(*branch_training.batches(UPDATES)):
        x.copy_from(xs)
        y.copy_from(ys)
        graph.replay()
        run.record([loss.item()])
    return run.result()


def grouped(run, stop):
    """Train up to `stop`, splitting groups at ticks and at the end."""
    step = GroupedStep(2, INPUTS, run.factory, group_size=GROUP)
    xs, ys = branch_training.batches(UPDATES)
    before = run.captures
    while run.updates < stop:
        start = run.updates
        end = min(start - start % 2 + 2, stop)
        run.record(step.run(xs[start:end], ys[start:end]))
    assert run.captures == before + 1


def resume(kind, dtype, folder):
    """Run in a fresh process: restore the pair, finish training, save the result."""
    folder = Path(folder)
    run = Run(kind, dtype)
    xs, ys = branch_training.batches(1)
    stale = GroupedStep(2, INPUTS, run.factory, group_size=GROUP)
    stale.prepare()
    run.updates = ember.checkpoint.load(folder / "run.npz", run.model, run.opt)
    with np.load(folder / "lr.npz", allow_pickle=False) as state:
        run.schedule.load_state_dict(state, step=run.updates)
    with pytest.raises(GroupedStepError) as error:
        stale.run(xs, ys)
    assert error.value.submitted == 0 and len(error.value.losses) == 0
    assert "recapture" in str(error.value.__cause__).lower()
    grouped(run, UPDATES)
    np.savez(folder / "result.npz", **run.result())


@pytest.mark.skipif(not ember.gpu_count(), reason="grouped steps need a GPU")
@pytest.mark.parametrize("stop", [3, 4], ids=["before-change", "after-change"])
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
@pytest.mark.parametrize("kind", ["SGD", "Adam"])
def test_grouped_restart_matches_per_step(tmp_path, kind, dtype, stop):
    expected = per_step(kind, dtype)
    used = [expected[f"rates.{i}"] for i in range(1, UPDATES + 1)]
    np.testing.assert_allclose(used, [[r, r / 5] for r in RATES], rtol=1e-12)

    run = Run(kind, dtype)
    ember.seed(11)
    ember.rand(3)
    grouped(run, stop)
    ember.checkpoint.save(tmp_path / "run.npz", run.model, run.opt, step=stop)
    np.savez(tmp_path / "lr.npz", **run.schedule.state_dict(step=stop))

    code = "import sys, test_training_integration as t; t.resume(*sys.argv[1:])"
    subprocess.run(
        [sys.executable, "-c", code, kind, dtype, str(tmp_path)],
        env=dict(os.environ, PYTHONPATH=str(Path(__file__).parent)),
        check=True,
        timeout=300,
    )
    with np.load(tmp_path / "result.npz", allow_pickle=False) as archive:
        actual = {**run.log, **archive}
    for i in range(1, UPDATES + 1):
        assert f"loss.{i}" in actual and f"rates.{i}" in actual
    assert actual.keys() <= expected.keys()
    missing = expected.keys() - actual.keys()
    assert all(key.startswith("scores.") for key in missing)
    for key, value in actual.items():
        np.testing.assert_array_equal(value, expected[key], err_msg=key)
        assert value.dtype == expected[key].dtype, key
