"""Fused formulas from Python: `ember.compile` against NumPy operators.

The Python counterpart of fused.mojo. Each formula is a Python function of
NumPy operations. It runs as written on arrays (one loop and one temporary
for each operation) and through `ember.compile`, which traces it once and
compiles it into one loop, or one GPU kernel, with its derivative. The
compiled form is timed with a new result array and with `out=`.

    uv run python benchmarks/fused/fused_compile.py            # three sizes
    uv run python benchmarks/fused/fused_compile.py 1048576

It needs the installed package (`pip install ember-mojo`): `ember.compile`
builds each formula with the Mojo compiler the package depends on, a few
seconds at the first call, and keeps the result in ~/.cache/ember-mojo.
"""

import sys
import time

import numpy as np

import ember

WARM_S = 0.5  # calls that do not count: the GPU clocks down while idle
ROUNDS = 8
ROUND_S = 0.02


def gelu(x):
    return 0.5 * x * (1 + np.tanh(0.7978845608 * (x + 0.044715 * x**3)))


def squareplus(x, b):
    return 0.5 * (x + np.sqrt(x * x + b))


def huber(p, t, delta):
    d = abs(p - t)
    return np.where(d < delta, 0.5 * d * d, delta * (d - 0.5 * delta))


def focal(z, t, alpha):
    p = 1 / (1 + np.exp(-z))
    ce = np.maximum(z, 0) - z * t + np.log(1 + np.exp(-abs(z)))
    q = 1 - (p * t + (1 - p) * (1 - t))
    return (alpha * t + (1 - alpha) * (1 - t)) * q * q * ce


def microseconds(call, sync=None):
    """The best of ROUNDS rounds of about ROUND_S, after WARM_S of calls."""
    end = time.perf_counter() + WARM_S
    while time.perf_counter() < end:
        call()
    if sync:
        sync()
    start = time.perf_counter()
    call()
    if sync:
        sync()
    reps = max(1, int(ROUND_S / max(time.perf_counter() - start, 1e-7)))
    best = float("inf")
    for _ in range(ROUNDS):
        start = time.perf_counter()
        for _ in range(reps):
            call()
        if sync:
            sync()
        best = min(best, (time.perf_counter() - start) / reps)
    return best * 1e6


def error(got, want):
    """The largest error relative to the larger of 1 and the value."""
    want = want[:4096].astype(np.float64)
    return float(np.max(np.abs(got[:4096] - want) / np.maximum(1, np.abs(want))))


def arrays(n):
    rng = np.random.default_rng(1)
    x = (rng.random(n, dtype=np.float32) - 0.5) * 8
    t = (rng.random(n, dtype=np.float32) > 0.5).astype(np.float32)
    y = (rng.random(n, dtype=np.float32) - 0.5) * 8
    cases = [
        ("GELU (tanh form)", gelu, (x,)),
        ("Squareplus", squareplus, (x, 4.0)),
        ("Huber loss terms", huber, (x, y, 1.0)),
        ("Focal loss terms", focal, (x, t, 0.25)),
    ]
    for name, formula, args in cases:
        fused = ember.compile(formula)
        wide = [a.astype(np.float64) if isinstance(a, np.ndarray) else a for a in args]
        err = error(fused(*args), formula(*wide))
        plain = microseconds(lambda formula=formula, args=args: formula(*args))
        one = microseconds(lambda fused=fused, args=args: fused(*args))
        out = np.empty(n, np.float32)
        into = microseconds(
            lambda fused=fused, args=args, out=out: fused(*args, out=out)
        )
        print(
            f"| {name} | cpu | {n} | {plain:.1f} | {one:.1f} | {into:.1f} |"
            f" {plain / one:.1f} | {err * 1e7:.1f} |"
        )


def gradient(n, device):
    """The forward and the backward pass of sum(gelu(x)) on the tape, with x
    a parameter: its gradient is copied into the parameter's buffer."""
    rng = np.random.default_rng(2)
    x = ember.nn.Parameter((rng.random(n, dtype=np.float32) - 0.5) * 8, device=device)
    fused = ember.compile(gelu)
    opt = ember.optim.SGD([x], lr=0.0)
    tape = ember.autograd.Tape()
    done = ember.Tensor.zeros((), device=device)

    def step():
        opt.zero_grad()
        loss = fused(tape.param(x)).sum()
        tape.backward(loss)
        done.copy_from(loss)
        tape.reset()

    sync = (lambda: done.item()) if device != "cpu" else None
    us = microseconds(step, sync)
    print(f"| GELU with gradient | {device} | {n} | | {us:.1f} | | | |")


def main():
    sizes = [int(sys.argv[1])] if len(sys.argv) > 1 else [65536, 1048576, 16777216]
    print(
        "| Formula | Device | Elements | NumPy operators, µs | ember.compile, µs |"
        " with out=, µs | Speedup | Largest error, 1e-7 |"
    )
    print("|---|---|---:|---:|---:|---:|---:|---:|")
    for n in sizes:
        arrays(n)
    for device in ["cpu"] + (["gpu"] if ember.gpu_count() else []):
        for n in sizes:
            gradient(n, device)


if __name__ == "__main__":
    main()
