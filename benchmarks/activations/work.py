"""Measure the extra CUDA work of an activation over a matched identity step."""

import hashlib
import json
import os
import sys
from importlib.metadata import version
from itertools import product
from pathlib import Path
from time import perf_counter_ns

OPTIONS = {
    "identity": {},
    "gelu": {"approximate": "none"},
    "gelu_tanh": {"approximate": "tanh"},
    "silu": {},
    "leaky_relu": {"negative_slope": 0.2},
    "elu": {"alpha": 2.0},
    "softplus": {"beta": 2.0, "threshold": 2.0},
}


def matrix(names):
    return product(names, ("float32", "bfloat16"), ("dense", "rectangle"),
                   ("forward", "backward"), ("eager", "graph"))


def measure(op, dtype, layout, phase, mode, kind, warmup, iterations):
    name = "-".join((op, dtype, layout, phase, mode))
    rng = np.random.default_rng(56)
    # Exactly representable inputs and seeds. Avoid the GELU cancellation tail.
    base = rng.integers(-16, 17, (35, 66)).astype(np.float32) / 8
    view = base[1:34, 1:65].T
    data = base if layout == "rectangle" else view.copy()
    weights = np.resize(np.array([2, -3, 0.5, -0.25], np.float32), view.shape)
    p = ember.nn.Parameter(data, device="gpu")
    seed = ember.Tensor(weights, "gpu")
    output = ember.Tensor.zeros(view.shape, device="gpu")
    tape = ember.autograd.Tape(dtype)
    opt = ember.optim.SGD([p], lr=0.125)
    fn = "gelu" if op == "gelu_tanh" else op
    activate = getattr(F, fn) if op != "identity" else None

    def step():
        opt.zero_grad()
        x = tape.param(p)
        if layout == "rectangle":
            x = x.slice(1, 1, 33, 64).permute(1, 0)
        # Only the control packs explicitly. The measured activation gets x directly.
        y = activate(x, **OPTIONS[op]) if activate else x.contiguous()
        output.copy_from(y)
        objective = (y * tape.input(seed)).sum()
        if phase == "backward":
            objective.backward()
        tape.reset()

    run = ember.capture(step).replay if mode == "graph" else step
    sync = ember.gpu.Stream().synchronize
    for _ in range(warmup):
        run()
    sync()
    point = dict(case=name, samples=64 * iterations)
    if kind == "trace":
        with nvtx.annotate("gpu:" + name):
            with nvtx.annotate("api:" + name):
                for _ in range(iterations):
                    run()
            sync()
    elif kind == "wall":
        start = perf_counter_ns()
        for _ in range(iterations):
            run()
        sync()
        point["elapsed_ns"] = perf_counter_ns() - start
    else:
        run()
    actual = [output.numpy()]
    if phase == "backward":
        actual.append(p.grad)
    if kind == "bits":
        import torch
        assert torch.__version__.split("+")[0] == "2.15.0" and torch.cuda.is_available()
        leaf = torch.tensor(data, device="cuda", requires_grad=True)
        x = leaf[1:34, 1:65].T if layout == "rectangle" else leaf
        y = getattr(torch.nn.functional, fn)(x, **OPTIONS[op]) if activate else x
        expected = [y.detach()]
        if phase == "backward":
            y.backward(torch.tensor(weights, device="cuda"))
            expected.append(leaf.grad)
        for got, want in zip(actual, expected, strict=True):
            if dtype == "bfloat16":
                want = want.bfloat16().float()
            want = want.cpu().numpy()
            np.testing.assert_array_equal(got == 0, want == 0, err_msg=name)
            np.testing.assert_allclose(got, want, atol=2e-6,
                                       rtol=0.008 if dtype == "bfloat16" else 1e-5, err_msg=name)
    point["bits"] = [hashlib.sha256(a.tobytes()).hexdigest() for a in actual]
    print(json.dumps(point), flush=True)


def breakdown(counts, n):
    per_step = {}
    for name, (events, _, _) in counts.items():
        assert not set(events) - {"graphs", "KERNEL", "MEMCPY", "MEMSET", "copy_kind_8"}, (name, events)
        assert events.get("graphs", 0) == (n if name.endswith("-graph") else 0)
        per_step[name] = {key: v // n for key, v in events.items() if key != "graphs"}
    for name, events in per_step.items():
        op, dtype, layout, phase, mode = name.split("-")
        assert events == per_step[name.removesuffix(mode) + "eager"], name
        control = per_step[name.replace(op + "-", "identity-", 1)]
        dense = per_step[f"identity-{dtype}-dense-{phase}-{mode}"]
        forward = per_step[f"identity-{dtype}-dense-forward-{mode}"]
        pack = int(layout == "rectangle")
        if phase == "forward":
            assert control["KERNEL"] == dense["KERNEL"] + pack, (name, control, dense)
        maps = (1 if phase == "forward" else 2) if op != "identity" else 0
        casts = 0
        if dtype == "bfloat16" and op in ("leaky_relu", "elu", "softplus"):
            casts = 2 if phase == "forward" else 5
        assert events == dict(control, KERNEL=control["KERNEL"] + maps + casts), (name, events, control)
        yield name, dict(events=events, maps=maps, option_casts=casts, pack=pack,
                         view_backward=control["KERNEL"] - dense["KERNEL"] - pack,
                         harness_forward=forward["KERNEL"],
                         harness_backward=dense["KERNEL"] - forward["KERNEL"])


def profile(folder, names):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "losses"))
    import gate
    from sequential import verify

    spark = gate.spark
    gate.WORKER = Path(__file__).resolve()
    group = "ember-056-activations-" + os.environ["EMBER_QUEUE_JOB"]
    arm = gate.build(folder)
    arm["env"]["ACTIVATIONS"] = ",".join(names)
    assert arm["revision"] == spark.repo_state(Path.cwd())["commit"]
    hw = spark.hardware("/usr/local/cuda")
    assert "5060 Ti" in hw["gpus"][0]["name"]
    warmup, n = 32, 64
    config = dict(model="activations", options={k: OPTIONS[k] for k in names},
                  shape=[64, 33], base=[35, 66], seed_pattern=[2, -3, 0.5, -0.25],
                  warmup=warmup, iterations=n, wheel=arm["wheel"], worker=spark.sha256(gate.WORKER),
                  synchronization="stream before and after GPU window")
    header = dict(role="experiment", repos={"nico-byte/ember": spark.repo_state(Path.cwd()),
                                            "nico-byte/spark": spark.repo_state(gate.SPARK)},
                  framework=dict(name="ember", version=arm["version"], mode="eager+graph"),
                  compiler=arm["compiler"], hardware=hw, dataset=None, seed=56, config=config)
    path = gate.OUT / "work"
    expected = {}
    report = {}

    def rows(outcome):
        if outcome.status != "completed":
            raise RuntimeError(outcome.reason)
        info, *points = [json.loads(row) for _, row in outcome.lines if row.startswith("{")]
        print(info, flush=True)
        assert info["version"] == arm["version"] and info == arm.setdefault("loaded", info)
        for case, point in zip(matrix(names), points, strict=True):
            key = "-".join(case[:-1])
            assert "-".join(case) == point["case"]
            assert point["bits"] == expected.setdefault(key, point["bits"]), point["case"]
        return {p["case"]: p for p in points}

    with spark.Run(gate.RUNS, group, "parity", header) as check:
        outcome = gate.worker(arm, "bits", 0, 1, None, check.path("gpu.jsonl"))
        check.path("bits.log").write_bytes(outcome.stdout)
        for p in rows(outcome).values():
            check.log("point", phase="check", step=1, **p)
    verify(check)
    config["loaded"] = arm["loaded"]
    with spark.Run(gate.RUNS, group, "trace", dict(header, traced=True)) as trace:
        gpu = path.with_suffix(".jsonl")
        wall = gate.worker(arm, "wall", warmup, n, None, gpu)

        def record(run):
            for name, p in rows(wall).items():
                ns = p["elapsed_ns"]
                run.log("point", phase="steady", step=n+warmup, iterations=n,
                        samples_per_s=p["samples"]*1e9/ns, **p)
                report[name] = dict(wall_ns=ns/n, control=run.id, trace=trace.id)

        verify(spark.import_control(gate.RUNS, group, "wall", trace, header, wall,
                                    {"gpu.jsonl": gpu}, record))
        outcome = gate.worker(arm, "trace", warmup, n, path, trace.path("gpu.jsonl"))
        trace.path("trace.log").write_bytes(outcome.stdout)
        points = rows(outcome)
        counts = gate.trace_counts(path.with_suffix(".sqlite"), points.keys(), n)
        for name, work in breakdown(counts, n):
            _, device_ns, elapsed = counts[name]
            p = points[name]
            trace.log("point", phase="steady", step=n+warmup, iterations=n, counts=work,
                      elapsed_ns=elapsed, samples_per_s=p["samples"]*1e9/elapsed, **p)
            report[name].update(work=work, device_ns=device_ns/n, bits=p["bits"])
            print(name, work)
    verify(trace)
    (gate.OUT / "work.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    if sys.argv[1] in ("bits", "wall", "trace"):
        import ember
        import ember_backend
        import numpy as np
        import nvtx
        from ember.nn import functional as F

        assert version("mojo") == "1.3.0" and version("max") == "26.8.0"
        assert not ember_backend.select().generic and ember.gpu_count() == 1
        assert all(Path(m.__file__).is_relative_to(sys.prefix) for m in (ember, ember._ext))
        print(json.dumps(dict(package=ember.__file__, extension=ember._ext.__file__,
                              gpu_count=ember.gpu_count(), version=version("ember-mojo"),
                              binary=hashlib.sha256(Path(ember._ext.__file__).read_bytes()).hexdigest())))
        for args in matrix(os.environ["ACTIVATIONS"].split(",")):
            measure(*args, sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
    else:
        profile(Path(sys.argv[1]), ["identity", *(sys.argv[2:] or list(OPTIONS)[1:])])
