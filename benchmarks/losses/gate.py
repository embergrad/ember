"""Compare fixed-buffer default CE on two frozen, installed Ember wheels."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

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
                            harness=spark.repo_state(Path.cwd())["commit"],
                            cache=arm["env"]["MODULAR_CACHE_DIR"]))


def check(run):
    assert run.path("gpu.jsonl").stat().st_size
    error = spark.check_dashboard(run.id, run.folder, "http://127.0.0.1:8765")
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


def pilot(arm, hw, bits):
    h = header(arm, "experiment", dict(warmup=8, iterations=16), hw)
    with spark.Run(RUNS, GROUP, "trace-pilot", dict(h, traced=True)) as run:
        print("Spark", run.id, flush=True)
        outcome = worker(arm, "trace", 8, 16, OUT / "pilot", run.path("gpu.jsonl"))
        run.path("trace.log").write_bytes(outcome.stdout)
        for p in points(outcome, arm, "trace", bits).values():
            run.log("point", phase="check", step=24, **p)
    check(run)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    args = parser.parse_args()
    baseline = build(args.baseline)
    assert baseline["revision"] == BASE
    hardware = spark.hardware("/usr/local/cuda")
    print(hardware, flush=True)
    assert "5060 Ti" in hardware["gpus"][0]["name"]
    subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv"], check=True)
    verified = {}
    preflight(baseline, "baseline", hardware, verified)
    pilot(baseline, hardware, verified)
