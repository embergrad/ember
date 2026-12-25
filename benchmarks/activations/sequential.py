"""Compare native Linear/ReLU/Linear on the release and the frozen candidate.

`--mixed` compares two calls of the candidate on a bfloat16 tape instead: the
operations written with `param_cast` (baseline) and the module (candidate).
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / d) for d in ("optim", "losses")]
import pairs
import spark_run as spark
from compare import distribution
from gate import OUT, RUNS, SPARK

BASE = "996ad781a201f7039aaab50cea9203dbf7ce925d"
GROUP = "ember-060-sequential-" + os.environ["EMBER_QUEUE_JOB"]
MODES = ("cpu", "eager", "graph")
SOURCE = HERE / "sequential.mojo"


def build(rev, source):
    tree = OUT / rev
    revision = pairs.checkout(rev, tree)
    compiler, env = spark.mojo_compiler(shutil.which("mojo"), stock=True,
                                        cache_dir=Path(os.environ["MODULAR_CACHE_DIR"]) / rev)
    assert compiler["version"] == "1.3.0" and compiler["max_version"] == "26.8.0"
    env["EMBER_MAP_BACKEND"] = "generated"
    binary = tree / "sequential"
    subprocess.run([compiler["path"], "build", "-I", tree, source, "-o", binary],
                   env=env, cwd=tree, check=True)
    print(revision, compiler, spark.sha256(binary), flush=True)
    return revision, compiler, env, binary


def read(outcome, expected):
    if outcome.status != "completed":
        raise RuntimeError(outcome.reason)
    lines = iter(outcome.stdout.decode().splitlines())
    hardware = next(lines).split()
    assert hardware[0] == "threads" and hardware[2:] == ["gpus", "1"], hardware
    assert expected.setdefault("threads", int(hardware[1])) == int(hardware[1])
    times = {}
    for mode in MODES:
        label, device, ns = next(lines).split()
        assert (label, device) == ("case", mode) and int(ns) > 0
        times[mode] = int(ns)
        # Output, input gradient, then each parameter and its gradient.
        bits = []
        for size in (128, 256, 512, 512, 32, 32, 256, 256, 8, 8):
            assert next(lines) == f"tensor {size}"
            data = b"".join(int(next(lines)).to_bytes(4, "little") for _ in range(size))
            bits.append(hashlib.sha256(data).hexdigest())
        assert expected.setdefault(mode, bits) == bits, (mode, bits, expected[mode])
    assert next(lines, None) is None and expected["eager"] == expected["graph"]
    return times


def verify(run):
    assert any(json.loads(line).get("gpu_util_pct") is not None
               for line in run.path("gpu.jsonl").read_text().splitlines())
    error = spark.check_dashboard(run.id, run.folder, "http://127.0.0.1:8765")
    if error:
        raise RuntimeError(error)
    print("Spark verified", run.id, flush=True)


def session(args):
    harness = spark.repo_state(Path.cwd())["commit"]
    source = SOURCE.with_name("sequential_mixed.mojo") if args.mixed else SOURCE
    baseline = build(harness if args.mixed else BASE, source)
    arms = dict(baseline=baseline,
                candidate=baseline if args.control or args.mixed else build(harness, source))
    # With --mixed both arms run one binary and differ in the model call.
    call = dict(baseline=["manual"], candidate=["manual" if args.control else "module"]
                ) if args.mixed else dict(baseline=[], candidate=[])
    hw = spark.hardware("/usr/local/cuda")
    assert "5060 Ti" in hw["gpus"][0]["name"]
    assert not subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid",
                                        "--format=csv,noheader"]).strip(), "GPU in use"
    settings = dict(model="Sequential(Linear(16,32),ReLU,Linear(32,8))", batch=16,
                    dtype="bfloat16" if args.mixed else "float32", calls=call,
                    warmup=64, iterations=args.iterations,
                    affinity=sorted(os.sched_getaffinity(0)), hardware=hw,
                    worker=spark.sha256(source), control=args.control,
                    candidate=arms["candidate"][0]["state"]["commit"],
                    baseline=harness if args.mixed else BASE)
    expected, targets, headers = {}, {}, {}
    for role, (revision, compiler, env, binary) in arms.items():
        config = dict(settings, session=args.session, harness=harness,
                      binary=spark.sha256(binary), sources=revision["ember_source_sha256"],
                      synchronization="stream before and after each GPU window")
        h = dict(role=role, repos={revision["name"]: revision["state"],
                                   "nico-byte/spark": spark.repo_state(SPARK)},
                 framework=dict(name="ember", version=revision["version"], mode="native"),
                 compiler=compiler, hardware=hw, dataset=None, seed=56, config=config)
        headers[role] = h
        with spark.Run(RUNS, GROUP, role + "-bits", h) as run:
            with spark.telemetry(run.path("gpu.jsonl"), SPARK, 0.1):
                outcome = spark.execute([binary, "1", "1", *call[role]], env)
            run.path("bits.log").write_bytes(outcome.stdout)
            read(outcome, expected)
            run.log("point", phase="check", step=1, bits=expected)
        verify(run)
        targets[role] = run

    trials = []
    for i in range(5):
        order = list(arms)
        if (args.session + i) % 2 == 0:
            order.reverse()
        trial = dict(first=order[0])
        for position, role in enumerate(order):
            _, _, env, binary = arms[role]
            label = f"{role}-{i+1}"
            gpu = OUT / (label + ".jsonl")
            with spark.telemetry(gpu, SPARK, 0.1):
                outcome = spark.execute([binary, "64", str(args.iterations), *call[role]], env)

            def record(run):
                elapsed = read(outcome, expected)
                trial[role] = dict(run=run.id)
                for mode, ns in elapsed.items():
                    n = args.iterations
                    run.log("point", phase="steady", step=64+n, case=mode, pair=i+1,
                            position=position, arm=role, iterations=n, elapsed_ns=ns,
                            samples=16*n, samples_per_s=16*n*1e9/ns, bits=expected[mode],
                            threads=expected["threads"])
                    trial[role][mode] = ns / n

            verify(spark.import_control(RUNS, GROUP, label, targets[role], headers[role],
                                        outcome, {"gpu.jsonl": gpu}, record))
        trials.append(trial)
    result = dict(job=GROUP, settings=settings, session=args.session, bits=expected, pairs=trials)
    (OUT / "session.json").write_text(json.dumps(result, indent=2, allow_nan=False))


def compare(paths):
    a, b = [json.loads(p.read_text()) for p in paths]
    assert a["job"] != b["job"] and [a["session"], b["session"]] == [1, 2]
    assert a["settings"] == b["settings"] and a["bits"] == b["bits"]
    trials = a["pairs"] + b["pairs"]
    assert len(a["pairs"]) == len(b["pairs"]) == 5
    assert [p["first"] for p in trials] == ["baseline", "candidate"] * 5
    report = dict(settings=a["settings"], bits=a["bits"], pairs=trials)
    for mode in MODES:
        for pair in trials:
            pair.setdefault("change_pct", {})[mode] = 100 * (
                pair["candidate"][mode] / pair["baseline"][mode] - 1)
        for label, group in (("first", trials[:5]), ("second", trials[5:]), ("pooled", trials)):
            stats = {key: distribution([p[key][mode] for p in group])
                     for key in ("baseline", "candidate", "change_pct")}
            report.setdefault(mode, {})[label] = stats
            print(mode, label, stats)
    (OUT / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--session", type=int, choices=(1, 2))
    action.add_argument("--compare", type=Path, nargs=2)
    parser.add_argument("--control", action="store_true")
    parser.add_argument("--mixed", action="store_true")
    parser.add_argument("--iterations", type=int, default=1024)
    args = parser.parse_args()
    if args.compare:
        compare(args.compare)
    else:
        session(args)
