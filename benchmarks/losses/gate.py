"""Compare fixed-buffer default CE on two frozen, installed Ember wheels."""

import argparse
import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

from trace_counts import trace_counts

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "optim"))
import spark_run as spark

BASE = "2262be5c73b20e9e4c5e1235ce9b5c2426c6b4e6"
RUNS = Path.home() / "dev/data/openimages/runs"
SPARK = Path.home() / ".local/state/ember/trees/spark-85805305d627-stock-1.3.0"
OUT = Path(os.environ["EMBER_QUEUE_RESULTS"])
GROUP = "ember-055-ce-" + os.environ["EMBER_QUEUE_JOB"]
WORKER = Path(__file__).with_name("worker.py").resolve()


def build(folder):
    revision = (folder / "revision").read_text().strip()
    cache = (folder / "cache").read_text().strip()
    assert Path(cache).name == revision[:12]
    wheel, = folder.glob("*.whl")
    compiler, _ = spark.mojo_compiler(folder / "env/bin/mojo", stock=True, cache_dir=cache)
    assert compiler["version"] == "1.3.0"
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("MODULAR_", "MOJO_", "SPARK_", "EMBER_"))}
    env.update(MODULAR_CACHE_DIR=cache, EMBER_MAP_BACKEND="generated")
    return dict(revision=revision, python=str(folder / "env/bin/python"),
                compiler=compiler, env=env, wheel=spark.sha256(wheel),
                version=wheel.name.split("-")[1])


def header(arm, role, config, hw):
    return dict(role=role, repos={"nico-byte/ember": dict(commit=arm["revision"], dirty=False),
                                  "nico-byte/spark": spark.repo_state(SPARK)},
                framework=dict(name="ember", version=arm["version"], mode="eager+graph"),
                compiler=arm["compiler"], hardware=hw, dataset=None, seed=55,
                config=dict(config, model="cross_entropy", wheel_sha256=arm["wheel"],
                            synchronization="compute stream before and after window",
                            harness=spark.repo_state(Path.cwd())["commit"],
                            cache=arm["env"]["MODULAR_CACHE_DIR"]))


def check(run):
    assert run.path("gpu.jsonl").stat().st_size
    error = spark.check_dashboard(run.id, run.folder, dashboard)
    if error:
        raise RuntimeError(error)
    print("Spark verified", run.id, flush=True)


def worker(arm, kind, warmup, iterations, path, gpu):
    cmd = [arm["python"], "-I", str(WORKER), kind, str(warmup), str(iterations)]
    if kind == "trace":
        cmd = ["nsys", "profile", "--sample=none", "--cpuctxsw=none", "--trace=cuda,nvtx",
               "--cuda-graph-trace=node", "--cuda-trace-all-apis=true", "--export=sqlite",
               "-o", str(path), *cmd]
    with spark.telemetry(gpu, SPARK, 0.1):
        return spark.execute(cmd, arm["env"])


def points(outcome, arm, kind, bits):
    if outcome.status != "completed":
        raise RuntimeError(outcome.reason)
    rows = [json.loads(line) for _, line in outcome.lines if line.startswith("{")]
    info = rows.pop(0)
    print(info, flush=True)
    assert info["version"] == arm["version"] and info == arm.setdefault("loaded", info)
    cases = {p["case"]: p for p in rows}
    assert len(cases) == len(rows) == (48 if kind == "bits" else 32)
    for name, p in cases.items():
        if kind == "bits":
            bits.setdefault(name, p["bits"])
        if p["bits"] != bits[name]:
            raise ValueError(f"{name} {kind}: loss, gradient or SGD update changed bits")
    return cases


def preflight(arm, role, hw, bits):
    h = header(arm, role, dict(phase="bits", lr=0.125), hw)
    with spark.Run(RUNS, GROUP, role + "-bits", h) as run:
        print("Spark", run.id, flush=True)
        outcome = worker(arm, "bits", 0, 1, None, run.path("gpu.jsonl"))
        run.path("bits.log").write_bytes(outcome.stdout)
        for p in points(outcome, arm, "bits", bits).values():
            run.log("point", phase="check", step=1, **p)
    check(run)


def measure(arm, role, hw, bits, config):
    label = f"{role}-{config['pair']}"
    h = header(arm, role, config, hw)
    warmup, n = config["warmup"], config["iterations"]
    path = OUT / label
    result = {}
    window = dict(phase="steady", step=warmup+n, iterations=n, repetition=1,
                  pair=config["pair"], position=config["position"])

    def record(control):
        for name, p in points(wall, arm, "wall", bits).items():
            ns = p["elapsed_ns"]
            control.log("point", **window, samples_per_s=p["samples"] * 1e9 / ns, **p)
            result[name] = dict(wall_ns=ns / n, wall_run=control.id)

    with spark.Run(RUNS, GROUP, label, dict(h, traced=True)) as run:
        print("Spark", run.id, flush=True)
        gpu = path.with_suffix(".jsonl")
        wall = worker(arm, "wall", warmup, n, None, gpu)
        control = spark.import_control(RUNS, GROUP, label + "-wall", run, h, wall,
                                       {"gpu.jsonl": gpu}, record)
        check(control)
        outcome = worker(arm, "trace", warmup, n, path, run.path("gpu.jsonl"))
        run.path("trace.log").write_bytes(outcome.stdout)
        device = points(outcome, arm, "trace", bits)
        timings = trace_counts(path.with_suffix(".sqlite"), device.keys(), n)
        for name, p in device.items():
            counts, ns, elapsed = timings[name]
            run.log("point", **window, counts=counts, device_sum_ns=ns, elapsed_ns=elapsed,
                    samples_per_s=p["samples"] * 1e9 / elapsed, **p)
            result[name].update(counts=counts, device_ns=ns/n, trace_run=run.id,
                                bits=p["bits"], loss=p["loss"])
    check(run)
    return result


def session(arms, args, hw):
    bits = {}
    for role, arm in arms.items():
        preflight(arm, role, hw, bits)
    settings = dict(worker=spark.sha256(WORKER), hardware=hw, control=not args.candidate,
                    iterations=args.iterations, warmup=64)
    for role, arm in arms.items():
        settings[role] = {k: arm[k] for k in ("revision", "wheel", "loaded")}
    cases = defaultdict(list)
    for i in range(args.pairs):
        order = list(arms)
        if (i + args.session) % 2 == 0:
            order.reverse()
        trials = {}
        for position, role in enumerate(order):
            config = dict(settings, session=args.session, pair=i+1, position=position)
            trials[role] = measure(arms[role], role, hw, bits, config)
        for name, a in trials["baseline"].items():
            b = trials["candidate"][name]
            for key, count in b["counts"].items():
                if count > a["counts"].get(key, 0):
                    raise ValueError(f"{name}: added {key}: {a['counts']} -> {b['counts']}")
            cases[name].append(dict(first=order[0], baseline=a, candidate=b))
    return dict(job=GROUP, session=args.session, settings=settings, cases=cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("--candidate", type=Path, help="omit for identical-build controls")
    parser.add_argument("--session", type=int, choices=(1, 2), required=True)
    parser.add_argument("--pairs", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=256)
    args = parser.parse_args()
    baseline = build(args.baseline)
    candidate = build(args.candidate) if args.candidate else baseline
    assert baseline["revision"] == BASE
    assert not args.candidate or candidate["revision"] != BASE
    hardware = spark.hardware("/usr/local/cuda")
    print(hardware, flush=True)
    assert "5060 Ti" in hardware["gpus"][0]["name"]
    subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv"], check=True)
    # Use the frozen dashboard in this job even when the usual local
    # server isn't running. No detached services survive the queue lock.
    with subprocess.Popen([sys.executable, str(SPARK / "dashboard/serve.py"), "--port", "0"],
                          stdout=subprocess.PIPE, text=True) as server:
        try:
            dashboard = server.stdout.readline().split()[1]
            result = session(dict(baseline=baseline, candidate=candidate), args, hardware)
        finally:
            server.terminate()
    (OUT / "session.json").write_text(json.dumps(result, indent=2, allow_nan=False))
