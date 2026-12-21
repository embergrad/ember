"""Compare GPU optimizer steps or tensor cores across Ember builds.

Give --mojo VENV/bin/mojo once per source for stock comparisons. First
compare b7e6fbd PORT with two 1.2 launchers, then PORT PORT with 1.2 and
1.3. Repeat each comparison with --preset kernels for GEMM and convolution.
Without --mojo all revisions use the active compiler on PATH.

For the stable comparison give ALPHA STABLE with the same stock 1.3 launcher
twice. Then give STABLE alone with one stock 1.3 launcher and --preset sparse
or --preset scheduler. These compare manual group writes with StepLR every
16 updates or every update, respectively, repeating the manual arm. Use six
trials or a multiple thereof for a balanced every-update budget decision.

Trial zero verifies outputs before rotating warmed builds, eager then graph.
Each traced Spark run records device time. Its untraced control provides wall
time. See docs/performance/optimizer-pairs.md.
"""

import argparse
import itertools
import json
import math
import os
import statistics
import struct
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
KERNELS = {
    "gemm": "bf16 256 4096 4096 1",
    "conv_wgrad": "conv 64 32 14 64 3 1 1 2",
}
# Settings of the stored optim-052-* groups: warm-up updates, timed updates
# per repetition, repetitions per case, and whether a third build repeats the
# baseline as a same-build control.
PRESETS = {
    **{
        name: dict(
            warmup=1024,
            updates=512,
            rounds=17,
            repeat=True,
            cases=FP32,
            source="bench_scheduler.mojo",
            interval=interval,
        )
        for name, interval in (("scheduler", 1), ("sparse", 16))
    },
    "kernels": dict(
        warmup=100,
        updates=100,
        rounds=9,
        repeat=True,
        cases=[("gemm", 256 * 4096), ("conv_wgrad", 64 * 32 * 3 * 3)],
        source="bench_kernels.mojo",
    ),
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
GAMMA = 1 - 2.0**-12
TELEMETRY_S = 0.1
PRECISION = {
    "sgd": "fp32",
    "adam": "fp32",
    "adamw": "fp32",
    "sgd_bf16": "bf16",
    "gemm": "bf16",
    "conv_wgrad": "bf16",
}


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
        state = spark_run.repo_state(ROOT, source)
        archive = subprocess.check_output(
            ["git", "archive", state["commit"], "ember"], cwd=ROOT
        )
        subprocess.run(["tar", "-x", "-C", dest], input=archive, check=True)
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
    subprocess.run(
        [*common, str(bench), "-o", str(timing)], check=True, env=env, cwd=tree
    )
    collector = [
        "-D",
        "EMBER_SPARK=1",
        "-Xlinker",
        str(spark / "native" / "libspark.so"),
    ]
    subprocess.run(
        [*common, *collector, str(bench), "-o", str(trace)],
        check=True,
        env=env,
        cwd=tree,
    )
    return timing, trace


def command(binary, plan, mode, cases, schedule=None):
    args = [str(binary), *map(str, plan), mode]
    for name, n in cases:
        args += [name, str(n)]
    if schedule:
        args += [schedule["strategy"], str(schedule["interval"])]
    return args


def check_rates(lines, cases, steps, interval):
    # timing.log and trace.log preserve the pre-update Float64 bits for
    # every step, including warm-up. Reconstruct independently of both arms.
    rate = LR
    expected = []
    for step in range(1, steps + 1):
        expected.append(struct.unpack("=Q", struct.pack("=d", rate))[0])
        if step % interval == 0:
            rate *= GAMMA
    rows = [line.split() for _, line in lines if line.startswith("rates ")]
    if len(rows) != len(cases):
        raise RuntimeError("missing used rates")
    for i, row in enumerate(rows):
        if int(row[1]) != i or list(map(int, row[2:])) != expected:
            raise RuntimeError(f"case {i} used incorrect rates")


def checks(lines, cases, verified, plan, mode, schedule=None):
    """Compare bits at equal step counts, independent of float formatting."""
    states = [line.split() for _, line in lines if line.startswith("verified ")]
    steps = plan[0] + plan[1] * max(1, plan[2])
    if schedule:
        check_rates(lines, cases, steps, schedule["interval"])
    if len(states) != len(cases):
        raise RuntimeError(f"expected {len(cases)} checks, got {len(states)}")
    for i, (_, n) in enumerate(cases):
        words = states[i]
        if (
            len(words) != 7
            or list(map(int, words[1:5])) != [i, MODES.index(mode), steps, n]
            or not math.isfinite(float(words[5]))
        ):
            raise RuntimeError(f"invalid check: {words}")
    bits = [int(words[6]) for words in states]
    expected = verified.setdefault(steps, bits)
    if bits != expected:
        raise RuntimeError(f"values differ at {steps} steps: {bits} vs {expected}")
    return states


def record_timing(run, outcome, cases, plan, ctx, verified):
    """Log every timed repetition, then the parameter check of each case."""
    if outcome.status != "completed":
        return
    states = checks(
        outcome.lines, cases, verified, plan, ctx["mode"], ctx.get("schedule")
    )
    warmup, updates, rounds = plan
    for index, (optimizer, n) in enumerate(cases):
        rows = [
            (at, line.split())
            for at, line in outcome.lines
            if line.startswith(f"run {index} ")
        ]
        if len(rows) != rounds:
            raise RuntimeError(f"case {index} has {len(rows)} of {rounds} repetitions")
        for r, (at, words) in enumerate(rows):
            if (
                list(map(int, words[2:4])) != [MODES.index(ctx["mode"]), r]
                or int(words[4]) <= 0
            ):
                raise RuntimeError(f"invalid timing: {words}")
            repetition = r + 1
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
        first_bits=int(words[6]),
    )


def split_writes(blocks, optimizer, schedule, warmup, updates):
    interval = schedule["interval"]
    changes = (warmup + updates) // interval - warmup // interval
    expected = changes * (2 if optimizer == "adam" else 1)
    # Manual setters may share the native scheduler range or be unlabelled.
    ids = (17,) if schedule["strategy"] == "step" else (0, 17)
    writes = [k for k in blocks if k["external_id"] in ids]
    # Stock 1.3 on CUDA lowers scalar fills to async memsets, not kernels.
    # Spark's kernel stream cannot count or time memsets. Audit their counts
    # separately with Nsight Systems, never infer them from the step count.
    if len(writes) not in (0, expected) or any(
        k["graph_id"] or k["graph_node_id"] for k in writes
    ):
        raise RuntimeError(
            f"expected zero or {expected} kernel writes outside replay, got {len(writes)}"
        )
    return [k for k in blocks if k["external_id"] not in ids], writes


def record_trace(run, outcome, cases, ctx, verified):
    """Log the summed kernel time per update of each case's traced window."""
    schedule = ctx.get("schedule")
    states = checks(outcome.lines, cases, verified, TRACE_PLAN, ctx["mode"], schedule)
    kernels = [
        json.loads(line) for line in run.path("trace.jsonl").read_text().splitlines()
    ]
    summary = kernels.pop()
    if summary["kernels"] != len(kernels) or summary["failed"] or summary["dropped"]:
        raise RuntimeError(f"incomplete Spark trace {summary}")
    if schedule:
        copies = [
            json.loads(line)
            for line in run.path("memcpy.jsonl").read_text().splitlines()
        ]
        totals = copies.pop()
        if (
            totals["copies"] != len(copies)
            or totals["failed"]
            or totals["dropped"]
            or totals["step_copies"]
        ):
            raise RuntimeError(f"unexpected scheduler copy trace {totals}")
    warmup, updates, _ = TRACE_PLAN
    mode = MODES.index(ctx["mode"])
    for index, (optimizer, n) in enumerate(cases):
        blocks = [k for k in kernels if k["step_id"] == 2 * index + mode + 1]
        writes = []
        if schedule:
            blocks, writes = split_writes(blocks, optimizer, schedule, warmup, updates)
        if not blocks or len(blocks) % updates:
            raise RuntimeError(
                f"case {index} has {len(blocks)} kernels for {updates} updates"
            )
        if any(
            bool(k["graph_id"]) != bool(mode) or bool(k["graph_node_id"]) != bool(mode)
            for k in blocks
        ):
            raise RuntimeError(f"case {index} has unexpected graph attribution")
        if not ctx["trial"]:
            _check_point(run, outcome.lines, index, optimizer, n, states[index], ctx)
            continue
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
            device_sum_ns=sum(k["duration_ns"] for k in blocks + writes),
            kernels=len(blocks) + len(writes),
            **(
                dict(
                    write_kernels=len(writes),
                    write_ns=sum(k["duration_ns"] for k in writes),
                )
                if schedule
                else {}
            ),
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
    trace_plan = TRACE_PLAN
    if not ctx["trial"]:
        plan = (plan[0], plan[1] * plan[2], 0)
        trace_plan = (*TRACE_PLAN[:2], 0)
    base = dict(
        repos=arm["repos"],
        framework={
            "name": "ember",
            "version": arm["revision"]["version"],
            "mode": mode,
        },
        compiler=arm["compiler"],
        hardware=shared["hardware"],
        dataset=None,
        seed=None,
    )
    config = dict(
        shared["config"],
        **({"schedule": ctx["schedule"]} if "schedule" in ctx else {}),
        arm=ctx["arm"],
        pair=ctx["trial"],
        position=ctx["position"],
        preflight=not ctx["trial"],
        cache_dir=arm["env"]["MODULAR_CACHE_DIR"],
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
                warmup=trace_plan[0],
                updates_per_repetition=trace_plan[1],
                repetitions=trace_plan[2],
                binary_sha256=arm["trace_sha256"],
                build="traced: -D EMBER_SPARK=1 with Spark's collector",
            ),
        ),
    )
    cases = shared["cases"]
    with target:
        with tempfile.TemporaryDirectory() as staging:
            gpu = Path(staging) / "gpu.jsonl"
            with telemetry(gpu, shared["spark"], TELEMETRY_S):
                timing = execute(
                    command(arm["timing"], plan, mode, cases, ctx.get("schedule")),
                    arm["env"],
                )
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
        traced = None
        if timing.status != "completed":
            target.end(
                "failed",
                reason="The untraced control failed, so the traced window did not run",
            )
        else:
            env = dict(arm["env"], SPARK_TRACE=str(target.path("trace.jsonl")))
            if "schedule" in ctx:
                env["SPARK_MEMCPY"] = "1"
            with telemetry(target.path("gpu.jsonl"), shared["spark"], TELEMETRY_S):
                traced = execute(
                    command(arm["trace"], trace_plan, mode, cases, ctx.get("schedule")),
                    env,
                )
            target.path("trace.log").write_bytes(traced.stdout)
            if traced.status == "completed":
                record_trace(target, traced, cases, ctx, verified)
            target.end(traced.status, **traced.end_fields())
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
        if events[0]["config"].get("preflight"):
            continue
        ends = [e for e in events if e["kind"] == "end"]
        if len(ends) == 1 and ends[0]["status"] == "completed":
            runs[events[0]["run_id"]] = events
    targets = {i: e for i, e in runs.items() if e[0]["role"] != "control"}
    controls = {
        e[0]["control_for"]: e for e in runs.values() if e[0]["role"] == "control"
    }
    return targets, controls


def scheduler_budget(table, config):
    """Gate each workload on paired untraced time, never kernel time."""
    trials = config["trials"]
    pairs = set(range(1, trials + 1))
    result = 0
    for case, mode in itertools.product(config["cases"], MODES):
        key = (case["case"], mode)
        arms = table.get(key, {})
        label = f"{key[0]} {mode}"
        if trials % 6 or any(
            set(arms.get(a, {})) != pairs for a in ("baseline", "candidate", "repeat")
        ):
            print(f"{label}: rerun, incomplete rotation")
            result = 2
            continue
        base = arms["baseline"]
        # Opposite-signed repeat deviations must not cancel each other.
        noise = statistics.median(
            abs(arms["repeat"][p][0] / base[p][0] - 1) for p in pairs
        )
        ratio = statistics.median(arms["candidate"][p][0] / base[p][0] for p in pairs)
        if noise >= 0.05:
            verdict = "rerun, repeat noise masks 5% budget"
            result = 2
        elif ratio > 1.05:
            verdict = "over 5% budget"
            result = max(result, 1)
        else:
            verdict = "within 5% budget"
        print(
            f"{label}: {verdict} (paired wall {ratio - 1:+.2%}, repeat noise {noise:.2%})"
        )
    return result


def summarize(group_dir):
    """Per case and mode: medians per build and paired ratios to the baseline."""
    targets, controls = load_group(group_dir)
    if not targets:
        raise RuntimeError("no completed trials")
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
    config = next(iter(targets.values()))[0]["config"]
    if config["preset"] == "scheduler":
        return scheduler_budget(table, config)


def check_pair(baseline, candidate):
    """A port changes only the revision. A compiler pair changes only the SDK."""
    old, new = baseline["compiler"], candidate["compiler"]
    a, b = baseline["revision"], candidate["revision"]
    if a["state"]["dirty"] or b["state"]["dirty"]:
        raise ValueError("Use frozen revisions for stock comparisons")
    if a["state"]["commit"] == b["state"]["commit"]:
        if old["version"] != "1.2.0":
            raise ValueError("Use stock Mojo 1.2.0 as the baseline")
        if a["ember_source_sha256"] != b["ember_source_sha256"]:
            raise ValueError("Same commit but different Ember sources")
        if new["version"] != "1.3.0" or old["binary_sha256"] == new["binary_sha256"]:
            raise ValueError(
                "Compare the same revision on distinct 1.2 and 1.3 drivers"
            )
    elif (
        old["binary_sha256"] != new["binary_sha256"] or new["version"] != old["version"]
    ):
        raise ValueError(
            "Changing revisions requires the same 1.2 driver or the same 1.3 driver"
        )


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
    parser.add_argument(
        "--mojo",
        type=Path,
        action="append",
        metavar="VENV/bin/mojo",
        help="Stock launcher for one source; repeat in source order",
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
    preset = PRESETS[args.preset]
    interval = preset.get("interval")
    if interval:
        if len(args.sources) != 1 or not args.mojo:
            parser.error("Give one stable revision and its stock 1.3 --mojo launcher")
    elif len(args.sources) < 2:
        parser.error("Give a baseline and at least one candidate")
    if group_dir.exists():
        parser.error(f"{group_dir} exists; use a fresh group")
    if args.trials < 1:
        parser.error("Use at least one trial")
    import shutil

    if args.mojo:
        if len(args.mojo) != len(args.sources):
            parser.error("Give one --mojo launcher per source")
        launchers = args.mojo
    else:
        launcher = shutil.which("mojo")
        if not launcher:
            parser.error("mojo is not on PATH; run through uv run")
        launchers = [launcher] * len(args.sources)
    bench = preset.get("source", "bench.mojo")
    args.spark = args.spark.resolve()
    spark_repo = {spark_run.repo_name(args.spark): spark_run.repo_state(args.spark)}
    builds = ROOT / "build" / "optim" / args.group
    cache = Path(os.environ.get("MODULAR_CACHE_DIR", builds.parent / "cache")).resolve()
    arms = {}
    candidates = args.sources[1:]
    labels = (
        ["candidate"]
        if len(candidates) == 1
        else [f"candidate{i + 1}" for i in range(len(candidates))]
    )
    names = ["baseline", *labels]
    for name, source, launcher in zip(names, args.sources, launchers):
        tree = builds / name
        compiler, env = spark_run.mojo_compiler(
            launcher, stock=bool(args.mojo), cache_dir=cache / args.group / name
        )
        revision = checkout(source, tree)
        if interval and (compiler["version"] != "1.3.0" or revision["state"]["dirty"]):
            raise ValueError("Use a frozen scheduler revision with stock Mojo 1.3.0")
        arms[name] = dict(
            role="baseline" if name == "baseline" else "candidate",
            revision=revision,
            repos={revision["name"]: revision["state"], **spark_repo},
            compiler=compiler,
            env=env,
        )
        if args.mojo and name != "baseline":
            check_pair(arms["baseline"], arms[name])
    for name, arm in arms.items():
        compiler = arm["compiler"]
        driver = compiler["path"]
        timing, trace = build(driver, arm["env"], builds / name, args.spark, bench)
        if sha256(driver) != compiler["binary_sha256"]:
            raise RuntimeError(f"The {name} Mojo compiler changed during the builds")
        arm.update(
            timing=timing,
            trace=trace,
            timing_sha256=sha256(timing),
            trace_sha256=sha256(trace),
        )
        print(name, arm["revision"]["state"]["commit"], compiler, flush=True)
    if interval:
        names.append("candidate")
        arms["candidate"] = dict(arms["baseline"], role="candidate")
    if preset["repeat"] or args.mojo:
        arms["repeat"] = arms["baseline"]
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
        hardware=hardware,
        config=dict(
            workload="tensor-core" if args.preset == "kernels" else "optimizer-step",
            preset=args.preset,
            trials=args.trials,
            cases=[
                dict(
                    case=case_name(o, n),
                    precision=PRECISION[o],
                    n=n,
                    **(
                        dict(shape=KERNELS[o])
                        if o in KERNELS
                        else dict(optimizer=o.removesuffix("_bf16"))
                    ),
                )
                for o, n in preset["cases"]
            ],
            **({} if args.preset == "kernels" else dict(lr=LR, gradient=1.0)),
            synchronization="device synchronize after each repetition",
            telemetry_interval_s=TELEMETRY_S,
            power_limit_w=[float(p) for p in power],
            cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
            workload_source=dict(
                repo=spark_run.repo_name(ROOT),
                path="benchmarks/optim",
                **harness,
                bench=bench,
                bench_sha256=sha256(HERE / bench),
                steps_sha256=sha256(HERE / "bench.mojo"),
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
    order = list(arms)
    orders = itertools.cycle(
        [seq[i:] + seq[:i] for seq in (order, order[::-1]) for i in range(len(seq))]
    )
    for trial in range(args.trials + 1):
        order = names if trial == 0 else next(orders)
        for position, name in enumerate(order):
            for mode in MODES:
                ctx = dict(arm=name, trial=trial, position=position, mode=mode)
                if interval:
                    ctx["schedule"] = dict(
                        strategy="step" if name == "candidate" else "manual",
                        interval=interval,
                        gamma=GAMMA,
                    )
                measure(
                    args.runs,
                    args.group,
                    arms[name],
                    ctx,
                    shared,
                    verified,
                    args.dashboard,
                )
    return summarize(group_dir)


if __name__ == "__main__":
    sys.exit(main())
