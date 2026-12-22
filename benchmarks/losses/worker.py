"""One isolated installed wheel, one pass over the fixed-buffer CE matrix."""

import hashlib
import json
import sys
from importlib.metadata import version
from itertools import product
from pathlib import Path
from time import perf_counter_ns

import ember
import ember_backend
import numpy as np
import nvtx
from ember.nn.functional import cross_entropy


def digest(a):
    assert a.dtype == np.float32 and np.isfinite(a).all()
    return hashlib.sha256(a.tobytes()).hexdigest()


def measure(shape, dtype, labels, seed, mode, kind, warmup, iterations):
    n, c = shape
    name = f"{n}x{c}-{dtype}-{labels}-{seed}-{mode}"
    device = "cpu" if mode == "cpu" else "gpu"
    rng = np.random.default_rng(55)
    data = rng.normal(size=shape).astype(np.float32)
    y = ember.Tensor(rng.integers(c, size=n), device, dtype=labels)
    scale = ember.Tensor(np.array(-1.5, np.float32), device)
    p = ember.nn.Parameter(data, device=device)
    opt = ember.optim.SGD([p], lr=0.125)
    tape = ember.autograd.Tape(dtype)
    loss = None

    def step():
        nonlocal loss
        tape.reset()
        opt.zero_grad()
        loss = cross_entropy(tape.param(p), y)
        if seed == "unit":
            loss.backward()
        else:
            (loss.retain() * tape.input(scale)).backward()

    run = ember.capture(step).replay if mode == "graph" else step
    point = dict(case=name, samples=n * iterations)
    if kind == "bits":
        run()
    else:
        sync = ember.gpu.Stream().synchronize
        for _ in range(warmup):
            run()
        sync()
        if kind == "trace":
            # Only the outer range includes the final host wait. The device
            # can finish after the last asynchronous submission returns.
            with nvtx.annotate("gpu:" + name):
                with nvtx.annotate("api:" + name):
                    for _ in range(iterations):
                        run()
                sync()
        else:
            start = perf_counter_ns()
            for _ in range(iterations):
                run()
            sync()
            point["elapsed_ns"] = perf_counter_ns() - start
    value, grad = loss.numpy(), p.grad
    assert value.shape == () and grad.shape == shape and np.any(grad)
    opt.step()
    updated = p.numpy()
    assert np.any(updated != data)
    point.update(loss=value.item(), bits=list(map(digest, (value, grad, updated))))
    print(json.dumps(point), flush=True)


if __name__ == "__main__":
    kind, warmup, iterations = sys.argv[1:]
    assert kind in ("bits", "trace", "wall")
    assert version("mojo") == "1.3.0" and version("max") == "26.8.0"
    assert not ember_backend.select().generic and ember.gpu_count() == 1
    assert Path(ember.__file__).is_relative_to(sys.prefix)
    print(json.dumps(dict(package=ember.__file__, extension=ember._ext.__file__,
                          gpu_count=ember.gpu_count(), version=version("ember-mojo"),
                          binary=hashlib.sha256(
                              Path(ember._ext.__file__).read_bytes()).hexdigest())))
    modes = ("cpu", "eager", "graph") if kind == "bits" else ("eager", "graph")
    for args in product(((64, 10), (128, 73)), ("float32", "bfloat16"),
                        ("int32", "int64"), ("unit", "scalar"), modes):
        measure(*args, kind, int(warmup), int(iterations))
