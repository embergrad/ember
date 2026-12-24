"""Write Ember 0.5.6 checkpoint and scheduler pairs in this directory.

test_checkpoint.py resumes each pair with the current Ember and compares two
more updates, including the scheduler ticks between them, with what 0.5.6 did.
The gradients are given, so that no matrix product rounds differently on
another CPU. Run from the repository root with the 0.5.6 release on the CPU:

    CUDA_VISIBLE_DEVICES="" uv run --isolated --no-project \\
        --with ember-mojo==0.5.6 \\
        python test/python/fixtures/resume_056/generate.py [DIRECTORY]
"""

import sys
from pathlib import Path

import numpy as np

import ember
from ember.optim import SGD, Adam, lr_scheduler

# Each pair is saved before or after the tick that changes the rates.
SAVES = {"step": (3, 4), "warmup": (1, 2)}


def build(case, rates=(0.1, 0.02), device="cpu"):
    model = ember.nn.Sequential(ember.nn.Linear(19, 1))
    model.to(device)
    groups = [{"params": [p], "lr": rate} for p, rate in zip(model.parameters(), rates)]
    if case == "step":
        opt = SGD(groups, lr=1.0, momentum=0.9)
        return model, opt, lr_scheduler.StepLR(opt, 2, 0.5)
    opt = Adam(groups, betas=(0.85, 0.99), eps=1e-6)
    warmup = lr_scheduler.LinearLR(opt, start_factor=0.25, total_iters=2)
    decay = lr_scheduler.ExponentialLR(opt, 0.5)
    return model, opt, lr_scheduler.SequentialLR(opt, [warmup, decay], [2])


def advance(case, model, opt, schedule, k, grad):
    """Run update k with a given gradient and any tick due after it."""
    tape = ember.autograd.Tape()
    opt.zero_grad()
    loss, first = None, 0
    for p in model.parameters():
        size = int(np.prod(p.shape))
        g = ember.Tensor(grad[first : first + size].reshape(p.shape), device=p.device)
        term = (tape.param(p) * tape.input(g)).sum()
        loss = term if loss is None else loss + term
        first += size
    tape.backward(loss)
    opt.step()
    tape.reset()
    if case == "warmup" or k % 2 == 0:
        schedule.step()


def state(model, opt, schedule, k):
    parts = {
        "model": model.state_dict(named=True),
        "optimizer": opt.state_dict(),
        "schedule": schedule.state_dict(step=k),
    }
    return {f"{n}.{key}": x for n, part in parts.items() for key, x in part.items()}


def main(directory):
    assert ember.__version__ == "0.5.6" and ember.gpu_count() == 0
    grads = np.random.default_rng(56).standard_normal((6, 20)).astype(np.float32)
    for case, saves in SAVES.items():
        for save in saves:
            ember.seed(7)
            run = build(case)
            if ember.get_rng_state()[-1] in (0, 4):
                ember.rand((1,))  # save with a partly used random block
            for k in range(1, save + 1):
                advance(case, *run, k, grads[k - 1])
            stem = directory / f"{case}-{save}"
            assert 0 < ember.get_rng_state()[-1] < 4
            ember.checkpoint.save(f"{stem}.npz", *run[:2], step=save)
            np.savez(f"{stem}-lr.npz", **run[2].state_dict(step=save))
            after = {"rand": ember.rand((5,)).numpy(), "grads": grads[save : save + 2]}
            for k in (save + 1, save + 2):
                advance(case, *run, k, grads[k - 1])
                after |= {f"{k}.{n}": x for n, x in state(*run, k).items()}
            np.savez(f"{stem}-expected.npz", **after)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent)
