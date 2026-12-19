"""Compare SGD and Adam steps between two Ember revisions on one GPU.

Builds `bench.mojo` against each revision, once untraced for wall time and
once with Spark's collector for device time. Each trial runs every build in
rotating order, eager then graph. For each build, trial and mode it writes a
traced Spark run and imports the untraced timing as its control run. See
docs/performance/optimizer-pairs.md.
"""

import argparse
import itertools
import json
import os
import statistics
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

import spark_run
from spark_run import Run, execute, import_control, read_events, sha256, telemetry

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

FP32 = [("sgd", 4099), ("adam", 4099), ("sgd", 1048576), ("adam", 1048576)]
# Settings of the stored optim-052-* groups: warm-up updates, timed updates
# per repetition, repetitions per case, and whether a third build repeats the
# baseline as a same-build control.
PRESETS = {
    "pairs": dict(warmup=64, updates=64, rounds=11, repeat=False, cases=FP32),
    "warm": dict(warmup=1024, updates=512, rounds=17, repeat=True, cases=FP32),
    "vector": dict(
        warmup=1024,
        updates=512,
        rounds=17,
        repeat=True,
        cases=FP32 + [("sgd", 65536), ("sgd_bf16", 1048576)],
    ),
    "bfmix": dict(
        warmup=1024,
        updates=512,
        rounds=17,
        repeat=True,
        cases=FP32 + [("sgd", 65536), ("sgd_bf16", 1048576), ("sgd_bf16", 65539)],
    ),
    "step1": dict(
        warmup=1024,
        updates=512,
        rounds=17,
        repeat=True,
        cases=[(o, n) for o in ("sgd", "sgd_bf16", "adam") for n in (65539, 1048576)],
    ),
    # Needs decoupled weight decay, so Ember 0.5.3 or later on both sides.
    "decay": dict(
        warmup=1024,
        updates=512,
        rounds=17,
        repeat=True,
        cases=[("adamw", 65539), ("adamw", 1048576)],
        source="bench_decay.mojo",
    ),
    "tail": dict(
        warmup=1024, updates=1024, rounds=33, repeat=True, cases=[("sgd_bf16", 65539)]
    ),
}
TRACE_PLAN = (64, 64, 1)  # warm-up, updates, repetitions of the traced build
MODES = ("eager", "graph")
LR = 2.0**-8
TELEMETRY_S = 0.1
PRECISION = {"sgd": "fp32", "adam": "fp32", "adamw": "fp32", "sgd_bf16": "bf16"}


def case_name(optimizer, n):
    return f"{optimizer.removesuffix('_bf16')}-{PRECISION[optimizer]}-{n}"


def git(*args, cwd=ROOT):
    return subprocess.check_output(["git", *args], cwd=cwd, text=True).strip()


def source_hash(tree):
    import hashlib

    digest = hashlib.sha256()
    for path in sorted((tree / "ember").rglob("*.mojo")):
        if "__mojocache__" not in path.parts:
            digest.update(path.relative_to(tree).as_posix().encode() + b"\0")
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def checkout(source, dest):
    """Copy Ember's Mojo package from a Git revision or a checkout directory."""
    import shutil

    dest.mkdir(parents=True)
    path = Path(source).expanduser()
    if (path / "ember" / "__init__.mojo").is_file():
        shutil.copytree(
            path / "ember",
            dest / "ember",
            ignore=shutil.ignore_patterns("__mojocache__"),
        )
        repo = path.resolve()
        state = spark_run.repo_state(repo)
        project = (repo / "pyproject.toml").read_text()
    else:
        repo = ROOT
        archive = subprocess.check_output(["git", "archive", source, "ember"], cwd=ROOT)
        subprocess.run(["tar", "-x", "-C", dest], input=archive, check=True)
        state = spark_run.repo_state(ROOT, source)
        project = git("show", f"{state['commit']}:pyproject.toml")
    return dict(
        name=spark_run.repo_name(repo),
        source=str(source),
        describe=git("describe", "--tags", "--always", state["commit"], cwd=repo),
        state=state,
        version=tomllib.loads(project)["project"]["version"],
        ember_source_sha256=source_hash(dest),
    )


def build(driver, env, tree, spark, source):
    bench = HERE / source
    timing, trace = tree / "bench", tree / "bench-trace"
    common = [driver, "build", "-I", str(tree)]
    subprocess.run([*common, str(bench), "-o", str(timing)], check=True, env=env)
    collector = [
        "-D",
        "EMBER_SPARK=1",
        "-Xlinker",
        str(spark / "native" / "libspark.so"),
    ]
    subprocess.run(
        [*common, *collector, str(bench), "-o", str(trace)], check=True, env=env
    )
    return timing, trace


def command(binary, plan, mode, cases):
    args = [str(binary), *map(str, plan), mode]
    for name, n in cases:
        args += [name, str(n)]
    return args


def checks(lines, cases, verified, key):
    """The verified lines, which every build and trial must reproduce."""
    states = [line for _, line in lines if line.startswith("verified")]
    expected = verified.setdefault(key, states)
    if len(states) != len(cases) or states != expected:
        raise RuntimeError(f"{key} values differ:\n{states}\n{expected}")
    return [line.split() for line in states]


def record_timing(run, outcome, cases, plan, ctx, verified):
    """Log every timed repetition, then the parameter check of each case."""
    if outcome.status != "completed":
        return
    states = checks(outcome.lines, cases, verified, ("timing", ctx["mode"]))
    warmup, updates, rounds = plan
    for index, (optimizer, n) in enumerate(cases):
        rows = [
            (at, line.split())
            for at, line in outcome.lines
            if line.startswith(f"run {index} ")
        ]
        if len(rows) != rounds:
            raise RuntimeError(f"case {index} has {len(rows)} of {rounds} repetitions")
        for at, words in rows:
            repetition = int(words[3]) + 1
            run.log(
                "point",
                at=at,
                case=case_name(optimizer, n),
                phase="steady",
                pair=ctx["trial"],
                position=ctx["position"],
                step=warmup + repetition * updates,
                repetition=repetition,
                iterations=updates,
                elapsed_ns=int(words[4]),
            )
        _check_point(run, outcome.lines, index, optimizer, n, states[index], ctx)
        run.progress = {"step": int(states[index][3]), "cases_completed": index + 1}


def _check_point(run, lines, index, optimizer, n, words, ctx):
    at = next(t for t, line in lines if line.split()[:2] == ["verified", str(index)])
    run.log(
        "point",
        at=at,
        case=case_name(optimizer, n),
        phase="check",
        pair=ctx["trial"],
        position=ctx["position"],
        step=int(words[3]),
        checked_values=n,
        max_abs_error=float(words[5]),
    )


def record_trace(run, outcome, cases, ctx, verified):
    """Log the summed kernel time per update of each case's traced window."""
    states = checks(outcome.lines, cases, verified, ("trace", ctx["mode"]))
    kernels = [
        json.loads(line) for line in run.path("trace.jsonl").read_text().splitlines()
    ]
    summary = kernels.pop()
    if summary["kernels"] != len(kernels) or summary["failed"] or summary["dropped"]:
        raise RuntimeError(f"incomplete Spark trace {summary}")
    warmup, updates, _ = TRACE_PLAN
    mode = MODES.index(ctx["mode"])
    for index, (optimizer, n) in enumerate(cases):
        blocks = [k for k in kernels if k["step_id"] == 2 * index + mode + 1]
        if not blocks or len(blocks) % updates:
            raise RuntimeError(
                f"case {index} has {len(blocks)} kernels for {updates} updates"
            )
        at = next(t for t, line in outcome.lines if line.startswith(f"run {index} "))
        run.log(
            "point",
            at=at,
            case=case_name(optimizer, n),
            phase="steady",
            pair=ctx["trial"],
            position=ctx["position"],
            step=warmup + updates,
            repetition=1,
            iterations=updates,
            device_sum_ns=sum(k["duration_ns"] for k in blocks),
            kernels=len(blocks),
        )
        _check_point(run, outcome.lines, index, optimizer, n, states[index], ctx)
        run.progress = {"step": int(states[index][3]), "cases_completed": index + 1}


def measure(root, group, arm, ctx, shared, verified, dashboard):
    """One build, trial and mode: a traced run and its imported control.

    The untraced timing runs first, while the traced run waits, so neither
    process shares the GPU with the other. Returns the two run IDs.
    """
    mode, label = ctx["mode"], f"{ctx['arm']}-{ctx['trial']}-{ctx['mode']}"
    plan = shared["plan"]
    base = dict(
        repos=arm["repos"],
        framework={
            "name": "ember",
            "version": arm["revision"]["version"],
            "mode": mode,
        },
        compiler=shared["compiler"],
        hardware=shared["hardware"],
        dataset=None,
        seed=None,
    )
    config = dict(
        shared["config"], arm=ctx["arm"], pair=ctx["trial"], position=ctx["position"]
    )
    target = Run(
        root,
        group,
        label,
        dict(
            base,
            role=arm["role"],
            traced=True,
            config=dict(
                config,
                warmup=TRACE_PLAN[0],
                updates_per_repetition=TRACE_PLAN[1],
                repetitions=TRACE_PLAN[2],
                binary_sha256=arm["trace_sha256"],
                build="traced: -D EMBER_SPARK=1 with Spark's collector",
            ),
        ),
    )
    cases = shared["cases"]
    with tempfile.TemporaryDirectory() as staging:
        gpu = Path(staging) / "gpu.jsonl"
        with telemetry(gpu, shared["spark"], TELEMETRY_S):
            timing = execute(command(arm["timing"], plan, mode, cases))
        traced = None
        try:
            with target:
                if timing.status != "completed":
                    target.end(
                        "failed",
                        reason="The untraced control failed, so the traced window did not run",
                    )
                else:
                    env = dict(os.environ, SPARK_TRACE=str(target.path("trace.jsonl")))
                    with telemetry(
                        target.path("gpu.jsonl"), shared["spark"], TELEMETRY_S
                    ):
                        traced = execute(
                            command(arm["trace"], TRACE_PLAN, mode, cases), env
                        )
                    target.path("trace.log").write_bytes(traced.stdout)
                    if traced.status == "completed":
                        record_trace(target, traced, cases, ctx, verified)
                    target.end(traced.status, **traced.end_fields())
        finally:
            control = import_control(
                root,
                group,
                label + "-wall",
                target,
                dict(
                    base,
                    config=dict(
                        config,
                        warmup=plan[0],
                        updates_per_repetition=plan[1],
                        repetitions=plan[2],
                        binary_sha256=arm["timing_sha256"],
                        build="untraced",
                    ),
                ),
                timing,
                {"gpu.jsonl": gpu},
                lambda run: record_timing(run, timing, cases, plan, ctx, verified),
            )
    for run in (target, control):
        problem = spark_run.check_dashboard(run.id, run.folder, dashboard)
        print(
            run.id,
            "written" + (f" ({problem})" if problem else ", visible in Spark"),
            flush=True,
        )
    for outcome in (timing, traced):
        if outcome and outcome.status == "interrupted":
            raise KeyboardInterrupt
        if outcome and outcome.status != "completed":
            raise RuntimeError(f"{label}: {outcome.reason}")
    return target.id, control.id


def load_group(group_dir):
    """Completed traced runs and their completed controls, keyed by link."""
    runs = {}
    for metrics in Path(group_dir).glob("*/metrics.jsonl"):
        events = read_events(metrics.parent)
        if not events or events[0].get("schema") != spark_run.SCHEMA:
            continue
        ends = [e for e in events if e["kind"] == "end"]
        if len(ends) == 1 and ends[0]["status"] == "completed":
            runs[events[0]["run_id"]] = events
    targets = {i: e for i, e in runs.items() if e[0]["role"] != "control"}
    controls = {
        e[0]["control_for"]: e for e in runs.values() if e[0]["role"] == "control"
    }
    return targets, controls


def summarize(group_dir):
    """Per case and mode: medians per build and paired ratios to the baseline."""
    targets, controls = load_group(group_dir)
    table = {}  # (case, mode) -> arm -> pair -> (wall µs per update, device µs per update)
    for run_id, events in targets.items():
        head = events[0]
        wall_events = controls.get(run_id)
        if wall_events is None:
            print(f"  {run_id}: no completed control, excluded")
            continue
        for case in {e["case"] for e in events if e["kind"] == "point"}:
            device = next(
                e
                for e in events
                if e["kind"] == "point" and e["case"] == case and e["phase"] == "steady"
            )
            reps = [
                e["elapsed_ns"] / e["iterations"] / 1000
                for e in wall_events
                if e["kind"] == "point" and e["case"] == case and e["phase"] == "steady"
            ]
            key = (case, head["framework"]["mode"])
            table.setdefault(key, {}).setdefault(head["config"]["arm"], {})[
                head["config"]["pair"]
            ] = (
                statistics.median(reps),
                device["device_sum_ns"] / device["iterations"] / 1000,
            )
    print(f"{group_dir}: times in µs per update, wall from untraced controls")
    print(
        f"{'case':<24}{'mode':<7}{'build':<11}{'wall':>8}{'device':>8}  wall ratio (min..max)    device ratio"
    )
    for (case, mode), arms in sorted(table.items()):
        base = arms.get("baseline", {})
        label = f"{case:<24}{mode:<7}"
        for arm in sorted(arms, key=lambda a: (a != "baseline", a == "repeat", a)):
            rows = arms[arm]
            wall = statistics.median(r[0] for r in rows.values())
            device = statistics.median(r[1] for r in rows.values())
            line = f"{label}{arm:<11}{wall:8.3f}{device:8.3f}"
            pairs = [p for p in rows if p in base]
            if arm != "baseline" and pairs:
                w = [rows[p][0] / base[p][0] for p in pairs]
                d = [rows[p][1] / base[p][1] for p in pairs]
                line += f"  {100 * (statistics.median(w) - 1):+6.1f}% ({100 * (min(w) - 1):+.1f}..{100 * (max(w) - 1):+.1f})"
                line += f"  {100 * (statistics.median(d) - 1):+6.1f}%"
            print(line)
            label = " " * 31


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "sources",
        nargs="*",
        help="Git revisions or Ember checkouts: the baseline, then one or more candidates",
    )
    parser.add_argument(
        "--group", required=True, help="Spark group, such as optim-053-pairs"
    )
    parser.add_argument("--preset", choices=PRESETS, default="bfmix")
    parser.add_argument(
        "--trials", type=int, default=6, help="Runs per build and mode, default 6"
    )
    parser.add_argument(
        "--runs", type=Path, default=Path.home() / "dev/data/openimages/runs"
    )
    parser.add_argument(
        "--spark",
        type=Path,
        default=Path(os.environ.get("SPARK_ROOT", Path.home() / "dev/spark")),
    )
    parser.add_argument(
        "--cuda-home",
        type=Path,
        default=Path(os.environ.get("CUDA_HOME", "/usr/local/cuda")),
    )
    parser.add_argument("--dashboard", default="http://127.0.0.1:8765")
    parser.add_argument(
        "--summary", action="store_true", help="Only summarize an existing group"
    )
    args = parser.parse_args()
    group_dir = args.runs / args.group
    if args.summary:
        return summarize(group_dir)
    if len(args.sources) < 2:
        parser.error("Give a baseline and at least one candidate")
    if group_dir.exists():
        parser.error(f"{group_dir} exists; use a fresh group")
    if args.trials < 1:
        parser.error("Use at least one trial")
    import shutil

    launcher = shutil.which("mojo")
    if not launcher:
        parser.error("mojo is not on PATH; run through uv run")
    compiler, mojo_env = spark_run.mojo_compiler(launcher)
    driver = compiler["path"]
    preset = PRESETS[args.preset]
    spark_repo = {spark_run.repo_name(args.spark): spark_run.repo_state(args.spark)}
    builds = ROOT / "build" / "optim" / args.group
    arms = {}
    candidates = args.sources[1:]
    labels = (
        ["candidate"]
        if len(candidates) == 1
        else [f"candidate{i + 1}" for i in range(len(candidates))]
    )
    for name, source in zip(["baseline", *labels], args.sources):
        tree = builds / name
        revision = checkout(source, tree)
        timing, trace = build(
            driver, mojo_env, tree, args.spark, preset.get("source", "bench.mojo")
        )
        arms[name] = dict(
            role="baseline" if name == "baseline" else "candidate",
            revision=revision,
            repos={revision["name"]: revision["state"], **spark_repo},
            timing=timing,
            trace=trace,
            timing_sha256=sha256(timing),
            trace_sha256=sha256(trace),
        )
    if sha256(driver) != compiler["binary_sha256"]:
        raise RuntimeError("The Mojo compiler changed during the builds")
    names = ["baseline", *labels]
    if preset["repeat"]:
        arms["repeat"] = arms["baseline"]
        names.append("repeat")
    hardware = spark_run.hardware(args.cuda_home)
    power = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=power.limit", "--format=csv,noheader,nounits"],
        text=True,
    ).split()
    harness = spark_run.repo_state(ROOT)
    shared = dict(
        spark=args.spark,
        cases=preset["cases"],
        plan=(preset["warmup"], preset["updates"], preset["rounds"]),
        compiler=compiler,
        hardware=hardware,
        config=dict(
            workload="optimizer-step",
            preset=args.preset,
            cases=[
                dict(
                    case=case_name(o, n),
                    optimizer=o.removesuffix("_bf16"),
                    precision=PRECISION[o],
                    n=n,
                )
                for o, n in preset["cases"]
            ],
            lr=LR,
            gradient=1.0,
            synchronization="device synchronize after each repetition",
            telemetry_interval_s=TELEMETRY_S,
            power_limit_w=[float(p) for p in power],
            cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
            workload_source=dict(
                repo=spark_run.repo_name(ROOT),
                path="benchmarks/optim",
                **harness,
                bench_sha256=sha256(HERE / "bench.mojo"),
            ),
            revisions={
                n: {
                    k: arms[n]["revision"][k]
                    for k in ("source", "describe", "ember_source_sha256")
                }
                for n in arms
            },
        ),
    )
    verified = {}
    # Rotations of the arms and of their reverse: with three arms these are all
    # six orders, and with more every arm takes every position equally often.
    orders = itertools.cycle(
        [names[i:] + names[:i] for i in range(len(names))]
        + [names[::-1][i:] + names[::-1][:i] for i in range(len(names))]
    )
    for trial in range(1, args.trials + 1):
        order = next(orders)
        for position, name in enumerate(order):
            for mode in MODES:
                ctx = dict(arm=name, trial=trial, position=position, mode=mode)
                measure(
                    args.runs,
                    args.group,
                    arms[name],
                    ctx,
                    shared,
                    verified,
                    args.dashboard,
                )
    summarize(group_dir)


if __name__ == "__main__":
    sys.exit(main())
