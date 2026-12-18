"""Compare single-pass FP32 Adam with the built-in optimizer.

From the repo root, with an installed wheel and its matching Mojo compiler:

    mojo build -I . benchmarks/fused/adam.mojo -o adam
    python benchmarks/fused/adam_compile.py 1048576 --native ./adam
    ./adam 1048576

Repeat with 65536 for a smaller workload. The --native check compares all
257 deterministic parameter and moment lanes after three steps with changing
bias corrections. The larger timed inputs are generated separately. Python
also checks all timed lanes against built-in Adam before measuring.

For release controls run the same script in each environment in ABBA BAAB
order, each using its own EMBER_COMPILE_CACHE directory:

    python benchmarks/fused/adam_compile.py 1048576 --controls

Use the median across process medians for the controls. For Adam, both
formulas and built-ins run twice with eight warm samples apiece. Compare
the minimum across those 16 samples with the native table. JSON lines also
record the individual Python timings in microseconds per update. Times
include host dispatch and end each GPU sample with a synchronization.
Compilation and initial allocations are outside the timer.
"""

import argparse
import json
import math
import subprocess
import time

import numpy as np

import ember


@ember.compile
def adam(p, m, v, g, one_minus_b1, b2, one_minus_b2, eps, rate, correction):
    nm = (g - m) * one_minus_b1 + m
    nv = (g * g) * one_minus_b2 + v * b2
    return p - rate * (nm / (np.sqrt(nv) / correction + eps)), nm, nv


@ember.compile
def gelu(x):
    return 0.5 * x * (1 + np.tanh(0.7978845608 * (x + 0.044715 * x**3)))


def measure(name, n, device, step, sync):
    # Same adaptive warm-up, sample duration and best-of-eight as adam.mojo.
    step()
    sync()
    reps = 1
    warm = 0.0
    samples = []
    while len(samples) < 8:
        start = time.perf_counter()
        for _ in range(reps):
            step()
        sync()
        dt = time.perf_counter() - start
        if warm < 0.5:
            warm += dt
            reps = max(1, min(5000, int(0.02 * reps / max(dt, 1e-9))))
        else:
            samples.append(dt * 1e6 / reps)
    print(
        json.dumps(
            dict(
                kind="timing",
                device=device,
                operation=name,
                elements=n,
                best_us=min(samples),
                median_us=float(np.median(samples)),
                samples_us=samples,
                reps=reps,
            )
        ),
        flush=True,
    )


def parameter(x, g, device):
    p = ember.nn.Parameter(x, device=device)
    tape = ember.autograd.Tape()
    tape.backward((tape.param(p) * tape.input(ember.Tensor(g, device=device))).sum())
    tape.reset()
    return p


def check_and_time(n, device, controls, native=None):
    if native is None:
        rng = np.random.default_rng(42)
        x = rng.uniform(-1, 1, n).astype(np.float32)
        g = rng.uniform(-0.1, 0.1, n).astype(np.float32)
    else:
        i = np.arange(n, dtype=np.float32)
        x = (i - 128) / 128
        g = (i % 31 - 15) / 256
    sync = ember.gpu.Stream().synchronize if device == "gpu" else lambda: None
    ref = parameter(x, g, device)
    opt = ember.optim.Adam([ref])
    if controls:
        if device == "cpu":
            out = np.empty_like(x)
            measure("gelu_array", n, device, lambda: gelu(x, out=out), sync)
        else:
            tape = ember.autograd.Tape()
            q = ember.nn.Parameter(x, device=device)
            clear = ember.optim.SGD([q], lr=0.0)

            def backward():
                clear.zero_grad()
                tape.backward(gelu(tape.param(q)).sum())
                tape.reset()

            measure("gelu_grad", n, device, backward, sync)
            graph = ember.capture(backward)
            measure("gelu_grad_graph", n, device, graph.replay, sync)
        measure("builtin", n, device, opt.step, sync)
        return

    p = parameter(x, g, device)
    m, v = (ember.Tensor.zeros(x.shape, device=device) for _ in range(2))
    grad = p.grad_tensor()
    state = (p, m, v)
    b1, b2 = float(np.float32(0.9)), float(np.float32(0.999))
    t = 0

    def step():
        nonlocal t
        t += 1
        rate = 1e-3 / (1 - b1**t)
        correction = math.sqrt(1 - b2**t)
        adam(p, m, v, grad, 1 - b1, b2, 1 - b2, 1e-8, rate, correction, out=state)

    for _ in range(3):
        opt.step()
        step()
    snapshot = opt.state_dict()
    errors = {}
    for column, (key, actual, expected) in enumerate(
        zip(
            ("p", "m", "v"),
            state,
            (ref.numpy(), snapshot["exp_avg.0"], snapshot["exp_avg_sq.0"]),
            strict=True,
        )
    ):
        a = actual.numpy()
        np.testing.assert_allclose(a, expected, rtol=2e-5, atol=2e-6)
        errors[key + "_max_abs_error"] = float(np.max(np.abs(a - expected)))
        if native is not None:
            target = native[:, column]
            np.testing.assert_allclose(a, target, rtol=2e-5, atol=1e-10)
            errors[key + "_native_max_abs_error"] = float(np.max(np.abs(a - target)))
    print(
        json.dumps(dict(kind="parity", device=device, elements=n, **errors)), flush=True
    )
    if native is not None:
        return
    for _ in range(2):
        measure("builtin", n, device, opt.step, sync)
        measure("formula", n, device, step, sync)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("elements", type=int, nargs="?", default=1048576)
    parser.add_argument("--controls", action="store_true")
    parser.add_argument("--native", help="path to the native adam benchmark executable")
    parser.add_argument("--device", choices=["cpu", "gpu"])
    args = parser.parse_args()
    if args.elements < 1:
        parser.error("elements must be positive")
    devices = ["cpu"] + (["gpu"] if ember.gpu_count() else [])
    if args.native:
        if args.controls:
            parser.error("--native checks require tuple support, omit --controls")
        rows = [
            line.split()
            for line in subprocess.check_output(
                [args.native, "--check"], text=True
            ).splitlines()
        ]
    for target in [args.device] if args.device else devices:
        if args.native:
            native = np.asarray(
                [row[1:] for row in rows if row[0].split(":")[0] == target],
                dtype=np.float32,
            )
            if native.shape != (257, 3):
                raise ValueError(f"expected 257 native {target} rows of p, m, v")
            check_and_time(257, target, False, native)
        check_and_time(args.elements, target, args.controls)
