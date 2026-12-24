"""Validate the GPU training matrix and compare end-to-end throughput."""

import argparse
import csv
import itertools
import json
import math
import re
import shutil
import statistics
from datetime import datetime
from pathlib import Path

import gpu_submission
from benchmark_suite import (
    COMPILE_MODES,
    DATASETS,
    MODELS,
    MODES,
    NETWORKS,
    PRECISIONS,
    check_version,
)


def summarize(folder, workload, backend, mode, epochs):
    name = f"{workload}-{backend}-{mode}"
    rows = [
        json.loads(line) for line in (folder / f"{name}.jsonl").read_text().splitlines()
    ]
    warm = validate_epochs(name, mode, rows, epochs)
    return timing_summary(folder, workload, backend, mode, rows, warm)


def validate_epochs(name, mode, rows, epochs):
    if [r["epoch"] for r in rows] != list(range(1, epochs + 1)):
        raise ValueError(f"{name}: expected {epochs} complete epochs")
    for r in rows:
        key = "-".join(
            r[k] for k in ("dataset", "model", "precision", "backend", "mode")
        )
        if (
            key != name
            or r["version"] != rows[0]["version"]
            or (r["batch"], r["steps"]) != (rows[0]["batch"], rows[0]["steps"])
            or r["smoke"]
            or r["epochs"] != epochs
            or r["compile_mode"] != COMPILE_MODES.get(mode)
        ):
            raise ValueError(f"{name}: inconsistent or smoke data")
        if not (
            math.isfinite(r["loss"])
            and 0 <= r["accuracy_pct"] <= 100
            and 0 < r["images_per_second"] < math.inf
        ):
            raise ValueError(f"{name}: invalid training metrics")
        batch = MODELS[r["dataset"], r["model"]][1]
        if not (
            r["batch"] == batch
            and r["steps"] == 60000 // batch
            and 0 < r["seconds"] < math.inf
            and math.isclose(r["images_per_second"], batch * r["steps"] / r["seconds"])
            and math.isclose(r["ms_per_step"], 1000 * r["seconds"] / r["steps"])
        ):
            raise ValueError(f"{name}: inconsistent timing or reference workload")
    last = rows[-1]
    if mode in COMPILE_MODES and not last["compile_events"]:
        raise ValueError(f"{name}: no compiler events recorded")
    warm = [
        r
        for prev, r in itertools.pairwise(rows)
        if r["compile_events"] == prev["compile_events"]
    ]
    if not warm:
        raise ValueError(f"{name}: no steady epochs, run more epochs")
    return warm


def timing_summary(folder, workload, backend, mode, rows, warm):
    name = f"{workload}-{backend}-{mode}"
    stderr = folder / f"{name}.stderr"
    warning = "Not enough SMs to use max_autotune_gemm mode"
    last = rows[-1]
    with (folder / f"{name}.memory.csv").open() as f:
        samples = [int(row[2]) for row in csv.reader(f) if row[1].strip() == "0"]
    if not samples or min(samples) < 0:
        raise ValueError(f"{name}: missing GPU 0 memory samples")
    return {
        "workload": workload,
        "backend": backend,
        "version": last["version"],
        "mode": mode,
        "batch": last["batch"],
        "steps": last["steps"],
        "steady_epochs": len(warm),
        "images_per_second": statistics.median(r["images_per_second"] for r in warm),
        "min_images_per_second": min(r["images_per_second"] for r in warm),
        "max_images_per_second": max(r["images_per_second"] for r in warm),
        "ms_per_step": statistics.median(r["ms_per_step"] for r in warm),
        "setup_seconds": last["setup_seconds"],
        "first_step_seconds": last["first_step_seconds"],
        "compile_seconds": last["compile_seconds"],
        "compile_events": last["compile_events"],
        "compiler_warning": warning
        if stderr.exists() and warning in stderr.read_text()
        else "",
        "first_epoch_seconds": rows[0]["seconds"],
        "loss": last["loss"],
        "accuracy_pct": last["accuracy_pct"],
        "sampled_peak_mib": max(samples),
    }


def rank(rows, tolerance):
    if len({(r["batch"], r["steps"]) for r in rows}) != 1:
        raise ValueError("Mismatched batch sizes or step counts")
    by_mode = {(r["backend"], r["mode"]): r for r in rows}
    reference = by_mode["torch", "eager"]["accuracy_pct"]
    for row in rows:
        row["eligible"] = row["accuracy_pct"] >= reference - tolerance

    def fastest(backend, modes):
        valid = [by_mode[backend, m] for m in modes if by_mode[backend, m]["eligible"]]
        return max(valid, key=lambda r: r["images_per_second"], default=None)

    def ratio(a, b):
        if not a or not b or not a["eligible"] or not b["eligible"]:
            return None
        return a["images_per_second"] / b["images_per_second"]

    ember = fastest("ember", MODES["ember"])
    torch = fastest("torch", MODES["torch"])
    compiled = fastest("torch", COMPILE_MODES)
    graph = by_mode["ember", "graph"]
    return {
        "workload": torch["workload"],
        "best_ember": ember["mode"] if ember else None,
        "best_torch": torch["mode"],
        "best_compiled": compiled["mode"] if compiled else None,
        "ember_vs_best_torch": ratio(ember, torch),
        "eager_vs_eager": ratio(by_mode["ember", "eager"], by_mode["torch", "eager"]),
        "graph_vs_graph": ratio(graph, by_mode["torch", "graph"]),
        "graph_vs_best_compiled": ratio(graph, compiled),
        "max_accuracy_drop_pp": tolerance,
    }


def publish(folder, root, meta, summary, comparisons, epochs, build, failures):
    """Create a dated report and rank only complete workloads."""
    date = datetime.fromisoformat(meta["started_utc"]).date()
    title = f"{meta['gpu']} / Ember {meta['ember']} / PyTorch {meta['torch']}"
    evidence = meta["build"]
    kind = evidence["kind"]
    commit = evidence["source_commit"]
    label = {
        "official": "Official release",
        "development": "Development build",
        "community": "Community patch",
    }[kind]
    if kind != "official":
        title += f" / {label} {commit[:12]}"
    if failures:
        title += " / Incomplete"
    slug = re.sub(r"[^a-z0-9.]+", "-", title.lower()).strip("-")
    target = root / f"{date}-{slug}"
    lines = [
        f"# {title}",
        "",
        (
            f"**{label}** based on v{meta['base_version']} at `{commit}`. "
            f"{meta['gpu_tests']['passed']} GPU tests passed. "
            f"The GPU used the {evidence['profile']} profile."
        ),
        "",
        *(
            [
                f"Community submission for [PR #{meta['pull_request']}](https://github.com/embergrad/ember/pull/{meta['pull_request']}).",
                "",
            ]
            if kind == "community"
            else []
        ),
        f"Benchmark suite {meta.get('suite_version', '1.0')}. Started {date} UTC. {build}",
        "",
        (
            f"Compute capability {meta['sm']}, {meta['sms']} SMs, driver {meta['driver']}, "
            f"PyTorch CUDA {meta['cuda']}, cuDNN {meta['cudnn']}, Mojo {meta['mojo']}, "
            f"Python {meta['python']} and NumPy {meta['numpy']}."
        ),
        "",
        "## Steady training throughput",
        "",
        (
            f"One completed run per measured mode, {epochs} epochs each. Values are median images per second "
            "after excluding the first epoch and epochs with additional compiler events. "
            "Parentheses give the observed range across those epochs. "
            "Each side uses its fastest mode within one percentage point of eager PyTorch "
            "final accuracy or better. Accuracy is shown as Ember / PyTorch. "
            "Ratios above 1 favor Ember. A dash means no eligible Ember mode."
        ),
        "",
        "| Workload | Batch | Ember images/s | PyTorch images/s | Ember / PyTorch | Accuracy (%) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]

    def throughput(row):
        if not row:
            return "-"
        rate = f"{row['mode']} **{row['images_per_second']:,.0f}**"
        if row["steady_epochs"] > 1:
            rate += f" ({row['min_images_per_second']:,.0f}–{row['max_images_per_second']:,.0f})"
        return rate

    index = {(r["workload"], r["backend"], r["mode"]): r for r in summary}
    for pair in comparisons:
        key = pair["workload"]
        a = index.get((key, "ember", pair["best_ember"]))
        b = index[key, "torch", pair["best_torch"]]
        ratio = f"{pair['ember_vs_best_torch']:.2f}x" if a else "-"
        acc = f"{a['accuracy_pct']:.2f}" if a else "-"
        lines.append(
            f"| {key.upper().replace('-', ' ')} | {b['batch']} | {throughput(a)} | "
            f"{throughput(b)} | {ratio} | {acc} / {b['accuracy_pct']:.2f} |"
        )
    lines.extend(
        [
            "",
            "## Matched modes and compiled PyTorch",
            "",
            (
                "Each ratio divides Ember throughput by PyTorch throughput. The last column "
                "compares Ember graph replay with the fastest eligible compiled PyTorch model. "
                "A dash indicates an accuracy exclusion."
            ),
            "",
            "| Workload | Eager / eager | Graph / graph | Best torch.compile mode | Graph / compiled |",
            "| --- | ---: | ---: | --- | ---: |",
        ]
    )

    def display(value):
        return f"{value:.2f}x" if value is not None else "-"

    for pair in comparisons:
        compiled = pair["best_compiled"]
        lines.append(
            f"| {pair['workload'].upper().replace('-', ' ')} | {display(pair['eager_vs_eager'])} "
            f"| {display(pair['graph_vs_graph'])} | {COMPILE_MODES.get(compiled, '-')} "
            f"| {display(pair['graph_vs_best_compiled'])} |"
        )
    if failures:
        lines.extend(
            [
                "",
                "## Incomplete workloads",
                "",
                "These workloads are excluded from all rankings. The mode table retains completed runs.",
                "",
            ]
        )
        lines.extend(f"- `{case}` {reason}" for case, reason in failures.items())
    lines.extend(
        [
            "",
            "## How to read this run",
            "",
            (
                "The timer includes CPU batch preparation, copies, forward and backward passes, "
                "SGD and reading the loss. Evaluation and initial setup are separate. "
                "PyTorch compile modes compile the model with eager SGD. "
                "Small differences need a repeat in reverse order. Mode selection is specific to each row."
            ),
            "",
            (
                "- [Mode table](summary.csv) includes step time, setup, first step, compilation, "
                "loss, accuracy and device-wide memory sampled every 200 ms. Sampling can miss peaks "
                "and includes other GPU activity."
            ),
            "- [Paired comparisons](comparisons.csv) include eager, graphs and compiled baselines.",
            "- [Epoch records](epochs.jsonl) give the individual measurements.",
            (
                "- [Environment](metadata.json) identifies the platform, checkout, installed Ember "
                "source and training script hashes. The checkout identifies the base of the harness."
            ),
            "- [Run protocol](../../gpu-playbook.md) and [results index](../../results.md).",
        ]
    )
    if any(r["compiler_warning"] for r in summary):
        lines.extend(
            [
                "",
                (
                    "PyTorch reported insufficient SMs for GEMM autotuning. "
                    "The requested modes ran with that limitation. See the warning column in the mode table."
                ),
            ]
        )
    target.mkdir(parents=True, exist_ok=False)
    for name in ("summary.csv", "comparisons.csv", "metadata.json"):
        shutil.copyfile(folder / name, target / name)
    if failures:
        (target / "failures.json").write_text(json.dumps(failures, indent=2) + "\n")
    with (target / "epochs.jsonl").open("w") as out:
        for r in summary:
            path = folder / f"{r['workload']}-{r['backend']}-{r['mode']}.jsonl"
            for line in path.read_text().splitlines():
                print(line, file=out)
    (target / "index.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Validate a complete raw submission without writing files",
    )
    parser.add_argument(
        "--max-accuracy-drop",
        type=float,
        default=1.0,
        help="Percentage points below eager PyTorch",
    )
    parser.add_argument("--dataset", choices=DATASETS)
    parser.add_argument("--model", choices=NETWORKS)
    parser.add_argument("--precision", choices=PRECISIONS)
    parser.add_argument(
        "--failures",
        type=Path,
        help="JSON mapping of failed case names to explanations",
    )
    parser.add_argument(
        "--publish", type=Path, help="Parent directory for a new report"
    )
    parser.add_argument(
        "--build", help="Describe the measured Ember artifact and any patches"
    )
    args = parser.parse_args()
    if (args.publish or args.verify) and (
        args.dataset or args.model or args.precision or args.max_accuracy_drop != 1
    ):
        parser.error(
            "Submissions require all workloads and the standard accuracy threshold"
        )
    path = args.folder / "metadata.json"
    meta = json.loads(path.read_text()) if path.exists() else None
    if meta:
        check_version(meta)
    if args.publish or args.verify:
        if not meta or not meta["torch"].startswith("2.15.") or args.epochs < 3:
            parser.error(
                "Submissions require a manifest, PyTorch 2.15.x and at least three epochs"
            )
        if args.verify and (args.publish or args.failures):
            parser.error("Verify a complete unfiltered run separately")
        kind = gpu_submission.validate(
            args.folder, meta, allow_failures=bool(args.failures)
        )
        if args.publish:
            gpu_submission.check_destination(args.publish, kind, bool(args.failures))
    if args.epochs < 2 or not 0 <= args.max_accuracy_drop <= 100:
        parser.error("Use at least two epochs and an accuracy threshold from 0 to 100")
    summary = []
    comparisons = []
    failures = json.loads(args.failures.read_text()) if args.failures else {}
    if not isinstance(failures, dict) or any(
        not isinstance(reason, str) or not reason.strip()
        for reason in failures.values()
    ):
        parser.error("Each failed case requires an explanation")
    remaining = set(failures)
    for dataset, model in MODELS:
        if (
            args.dataset
            and args.dataset != dataset
            or args.model
            and args.model != model
        ):
            continue
        for precision in [args.precision] if args.precision else PRECISIONS:
            workload = f"{dataset}-{model}-{precision}"
            rows = []
            incomplete = False
            for backend, modes in MODES.items():
                for mode in modes:
                    case = f"{workload}-{backend}-{mode}"
                    if case in failures:
                        path = args.folder / f"{case}.jsonl"
                        if (
                            path.exists()
                            and len(path.read_text().splitlines()) >= args.epochs
                        ):
                            raise ValueError(f"{case}: cannot exclude a full run")
                        remaining.remove(case)
                        incomplete = True
                        continue
                    rows.append(
                        summarize(args.folder, workload, backend, mode, args.epochs)
                    )
            for row in rows:
                row["eligible"] = None
                row["gpu"] = meta["gpu"] if meta else "unknown"
                row["epochs"] = args.epochs
            summary.extend(rows)
            result = {} if incomplete else rank(rows, args.max_accuracy_drop)
            for backend in MODES:
                versions = {r["version"] for r in rows if r["backend"] == backend}
                if not versions:
                    continue
                if len(versions) != 1 or (meta and versions != {meta[backend]}):
                    raise ValueError(f"{workload}: inconsistent {backend} builds")
                result[backend + "_version"] = versions.pop()
            if incomplete:
                print(workload, "incomplete, excluded")
                continue
            result["gpu"] = meta["gpu"] if meta else "unknown"
            result["epochs"] = args.epochs
            comparisons.append(result)
            print(
                workload,
                result["best_ember"],
                "vs",
                result["best_torch"],
                result["ember_vs_best_torch"],
            )
    if remaining or not comparisons:
        parser.error(
            "Check failed case names and include at least one complete workload"
        )
    if args.verify:
        print(
            f"Verified {kind} submission with {len(summary)} cases and {len(comparisons)} comparisons"
        )
        return
    for filename, records in [
        ("summary.csv", summary),
        ("comparisons.csv", comparisons),
    ]:
        with (args.folder / filename).open("w", newline="") as output:
            writer = csv.DictWriter(
                output, fieldnames=list(records[0]), lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(records)
    if args.publish:
        publish(
            args.folder,
            args.publish,
            meta,
            summary,
            comparisons,
            args.epochs,
            args.build or "",
            failures,
        )


if __name__ == "__main__":
    main()
