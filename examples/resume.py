"""Stop on either side of a learning-rate change and resume in a new process.

Checks every remaining loss, rate and state against a run that never stopped.
"""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

import ember
import ember.nn.functional as F
from ember.optim.lr_scheduler import StepLR

UPDATES = 8
data = np.random.default_rng(0)
IMAGES = data.random((UPDATES, 32, 8), dtype=np.float32)
LABELS = data.integers(0, 3, (UPDATES, 32), dtype=np.int32)


# --8<-- [start:build]
def build(device):
    model = ember.nn.Sequential(
        ember.nn.Linear(8, 16, device=device),
        ember.nn.SiLU(),
        ember.nn.Linear(16, 3, device=device),
    )
    opt = ember.optim.SGD(
        [
            {"params": model[0].parameters()},
            {"params": model[2].parameters(), "lr": 0.02},
        ],
        lr=0.1,
        momentum=0.9,
    )
    schedule = StepLR(opt, step_size=4, gamma=0.5)  # halve after update 4
    return model, opt, schedule


# --8<-- [end:build]


# --8<-- [start:save]
def save(run, model, opt, schedule, completed):
    stem = f"update-{completed}"
    ember.checkpoint.save(run / f"{stem}.npz", model, opt, step=completed)
    np.savez(run / f"{stem}-lr.npz", **schedule.state_dict(step=completed))
    # Both files exist now, so point to them.
    (run / "latest.tmp").write_text(stem)
    os.replace(run / "latest.tmp", run / "latest")


# --8<-- [end:save]


# --8<-- [start:load]
def load(run, device):
    stem = (run / "latest").read_text()
    model, opt, schedule = build(device)  # all three, before loading
    completed = ember.checkpoint.load(run / f"{stem}.npz", model, opt)
    with np.load(run / f"{stem}-lr.npz", allow_pickle=False) as state:
        schedule.load_state_dict(state, step=completed)
    return model, opt, schedule, completed


# --8<-- [end:load]


# --8<-- [start:train]
def train(model, opt, schedule, device, completed, stop, run=None):
    x = ember.Tensor.zeros((32, 8), device=device)
    y = ember.Tensor.zeros((32,), dtype="int32", device=device)
    loss_out = ember.Tensor.zeros((), device=device)
    tape = ember.autograd.Tape()

    def step():
        opt.zero_grad()
        loss = F.cross_entropy(model(tape.input(x)), y)
        loss_out.copy_from(loss)
        tape.backward(loss)
        opt.step()
        tape.reset()

    # Capture after loading. A graph from before the restore cannot replay.
    update = step if device == "cpu" else ember.capture(step).replay
    history = []
    while completed < stop:
        noise = 0.1 * ember.randn((32, 8)).numpy()  # from the restored stream
        x.copy_from(IMAGES[completed] + noise)
        y.copy_from(LABELS[completed])
        rates = [group["lr"] for group in opt.param_groups]
        update()
        schedule.step()
        completed += 1
        history.append([*rates, loss_out.item()])
        if run and completed in (3, 4):
            save(run, model, opt, schedule, completed)
    return np.array(history)


# --8<-- [end:train]


def result(model, opt, schedule, history):
    """Everything that must agree at the end, as named arrays."""
    arrays = {"history": history, "rng": ember.get_rng_state()}
    for prefix, state in [
        ("model.", model.state_dict(named=True)),
        ("optimizer.", opt.state_dict()),
        ("schedule.", schedule.state_dict(step=UPDATES)),
    ]:
        arrays.update((prefix + key, value) for key, value in state.items())
    return arrays


def resume(run, device):
    """The new process. It draws other initial weights, which load replaces."""
    ember.seed(99)
    model, opt, schedule, completed = load(run, device)
    history = train(model, opt, schedule, device, completed, UPDATES)
    np.savez(run / "resumed.npz", **result(model, opt, schedule, history))


def check(device):
    with tempfile.TemporaryDirectory() as folder:
        run = Path(folder)
        ember.seed(42)
        model, opt, schedule = build(device)
        history = train(model, opt, schedule, device, 0, UPDATES, run)
        expected = result(model, opt, schedule, history)
        np.testing.assert_array_equal(
            history[:, :2], [[0.1, 0.02]] * 4 + [[0.05, 0.01]] * 4
        )
        for completed in (3, 4):
            (run / "latest").write_text(f"update-{completed}")
            subprocess.run([sys.executable, __file__, folder, device], check=True)
            with np.load(run / "resumed.npz", allow_pickle=False) as resumed:
                assert sorted(resumed) == sorted(expected)
                for key, value in expected.items():
                    if key == "history":
                        value = value[completed:]
                    np.testing.assert_array_equal(resumed[key], value, err_msg=key)
            print(f"ok {device}: resumed after update {completed}")


if __name__ == "__main__":
    if len(sys.argv) == 3:
        resume(Path(sys.argv[1]), sys.argv[2])
    else:
        check("cpu")
        if ember.gpu_count():
            check("gpu")
        else:
            print("no GPU: skipped the captured step")
