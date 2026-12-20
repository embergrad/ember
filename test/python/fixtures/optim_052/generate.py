"""Write the Ember 0.5.2 checkpoints and expected updates in this directory.

test_optimizer_legacy.py loads them with the current Ember and checks that
SGD continues bitwise as 0.5.2 continued and Adam as torch continues from
the same state. Each checkpoint holds the optimizer state dict that 0.5.2
wrote: version 1 for one group, version 2 for two. Run from the repository
root with the 0.5.2 release on the CPU:

    CUDA_VISIBLE_DEVICES="" uv run --isolated --no-project \\
        --with ember-mojo==0.5.2 --with numpy \\
        python test/python/fixtures/optim_052/generate.py

That needs PyPI. Offline, pass the path of the release wheel,
ember_mojo-0.5.2-py3-none-any.whl, instead of ember-mojo==0.5.2.
"""

from pathlib import Path

import numpy as np

import ember

HERE = Path(__file__).parent
CASES = [(kind, grouped) for kind in ("SGD", "Adam") for grouped in (False, True)]
SAVED = 3
"""Steps before the checkpoint; the same number follows it."""


def name(kind, grouped):
    return f"{kind.lower()}_{'grouped' if grouped else 'flat'}"


def build(kind, grouped, lr=0.01, **options):
    """A model with a 2-D weight of 19 elements, a vector tail, and a bias,
    and its optimizer. test_optimizer_legacy.py builds the same."""
    model = ember.nn.Sequential(ember.nn.Linear(19, 1))
    weight, bias = model.parameters()
    if grouped:
        params = [{"params": [weight], "lr": 0.03}, {"params": [bias]}]
    else:
        params = [weight, bias]
    return model, getattr(ember.optim, kind)(params, lr=lr, **options)


def step(model, opt, grad):
    """One update with the gradient `grad` of the flattened parameters."""
    tape = ember.autograd.Tape()
    opt.zero_grad()
    loss, first = None, 0
    for p in model.parameters():
        size = int(np.prod(p.shape))
        g = ember.Tensor.zeros(tuple(p.shape))
        g.copy_from(grad[first : first + size].reshape(p.shape))
        term = (tape.param(p) * tape.input(g)).sum()
        loss = term if loss is None else loss + term
        first += size
    tape.backward(loss)
    opt.step()
    tape.reset()


def flat(model):
    return np.concatenate([p.numpy().ravel() for p in model.parameters()])


def main():
    assert ember.__version__ == "0.5.2" and ember.gpu_count() == 0
    expected = {}
    rng = np.random.default_rng(52)
    for kind, grouped in CASES:
        ember.seed(7)
        options = {"betas": (0.85, 0.99), "eps": 1e-6} if kind == "Adam" else {}
        model, opt = build(kind, grouped, **options)
        grads = rng.standard_normal((2 * SAVED, 20)).astype(np.float32)
        for g in grads[:SAVED]:
            step(model, opt, g)
        key = name(kind, grouped)
        ember.checkpoint.save(HERE / f"{key}.npz", model, opt, step=SAVED)
        for g in grads[SAVED:]:
            step(model, opt, g)
        state = opt.state_dict()
        expected[f"{key}.grads"] = grads[SAVED:]
        expected[f"{key}.params"] = flat(model)
        if kind == "Adam":
            for ours, theirs in (("exp_avg", "m"), ("exp_avg_sq", "v")):
                expected[f"{key}.{ours}"] = np.concatenate(
                    [state[f"{theirs}.{i}"].ravel() for i in range(2)]
                )
            expected[f"{key}.steps"] = state["steps"]
    np.savez(HERE / "expected.npz", **expected)


if __name__ == "__main__":
    main()
