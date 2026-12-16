"""List GPU suite cases and check coverage without running a benchmark."""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

from benchmark_suite import (
    MODES,
    SUITE_VERSION,
    check_version,
    fused_cases,
    fused_columns,
    inventory,
    training_cases,
    tuning_groups,
)
from summarize_gpu_training import summarize, validate_epochs


def training(folder, epochs):
    meta = json.loads((folder / "metadata.json").read_text())
    check_version(meta)
    archive = folder / "epochs.jsonl"
    records = defaultdict(list)
    if archive.exists():
        for line in archive.read_text().splitlines():
            row = json.loads(line)
            key = tuple(
                row[k] for k in ("dataset", "model", "precision", "backend", "mode")
            )
            records[key].append(row)
    failed = folder / "failed.txt"
    failures = (
        {line.split()[0] for line in failed.read_text().splitlines() if line.strip()}
        if failed.exists()
        else set()
    )
    for case in training_cases():
        name = "-".join(case)
        backend, mode = case[-2:]
        if name in failures:
            continue
        try:
            if archive.exists():
                validate_epochs(name, mode, records[case], epochs)
                actual = records[case][0]["version"]
            else:
                row = summarize(folder, "-".join(case[:3]), backend, mode, epochs)
                actual = row["version"]
            if actual == meta[backend]:
                yield "training." + name
        except (ValueError, KeyError, TypeError, IndexError, OSError):
            continue


def positive(values):
    return bool(values) and all(0 < float(v) < math.inf for v in values)


def fused(folder, *, published=False):
    for backend in MODES:
        path = folder / (f"fused-{backend}.csv" if published else f"{backend}.log")
        if not path.exists():
            continue
        rows = defaultdict(list)
        lines = path.read_text().splitlines()
        if published:
            records = csv.reader(lines)
            timings = (
                ["map_us", "speedup"]
                if backend == "ember"
                else ["builtin_us", "compiled_us"]
            )
            if next(records, []) != [
                "formula",
                "reads",
                "device",
                "elements",
                "operators_us",
                *timings,
                "largest_error_1e-7",
            ]:
                continue
        else:
            records = (line.strip().strip("|").split("|") for line in lines)
        for record in records:
            cells = [cell.strip() for cell in record]
            if len(cells) == 8 and cells[2] == (
                "gpu:0" if backend == "ember" else "cuda"
            ):
                rows[cells[0], cells[3]].append(cells)
        for key, label, size in fused_cases(backend):
            matches = rows[label, str(size)]
            if len(matches) != 1:
                continue
            row = matches[0]
            columns = fused_columns(backend, label)
            try:
                if (
                    positive([row[i] for i in columns])
                    and 0 <= float(row[7]) < math.inf
                ):
                    yield key
            except ValueError:
                continue


def kernel_cases(path, tuning=False):
    return _kernel_cases(json.loads(path.read_text()), tuning)


def _kernel_cases(data, tuning):
    check_version(data)
    groups = defaultdict(set)
    for row in data["comparisons"]:
        samples = row["samples"]
        if len(samples) != 2 or not all(positive(batch) for batch in samples):
            continue
        if tuning:
            if row["unit"] == "us":
                groups[row["group"]].add(row["shape"])
        elif positive([row["before"], row["after"]]):
            yield "kernel." + row["shape"].replace(" ", "-")
    if tuning and not data["quick"]:
        for group, shapes in tuning_groups(data.get("suite_version", "1.0")).items():
            # The last shape only runs if a candidate reaches validation.
            if set(shapes[:-1]) <= groups[group]:
                yield "tuning." + group


def verify(root, sections, run="baseline", epochs=3):
    plan = inventory()
    checks = {
        "training": lambda: training(
            root / run if (root / run).is_dir() else root, epochs
        ),
        "fused": lambda: (
            fused(root, published=True)
            if run == "baseline" and (root / "epochs.jsonl").is_file()
            else fused(root / f"fused-{run}")
        ),
        "kernels": lambda: kernel_cases(root / "comparison.json"),
    }
    complete = True
    for section in sections:
        expected = set(plan[section])
        try:
            if section == "tuning":
                report = json.loads((root / "card.report.json").read_text())
                if not isinstance(report, dict):
                    raise ValueError("Expected a tuning report object")
                version = report.get("suite_version", "1.0")
                expected = set(inventory(version)[section])
                if version != SUITE_VERSION:
                    print(f"Checking archived tuning suite {version}")
                found = set(_kernel_cases(report, True))
            else:
                found = set(checks[section]())
        except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
            print(f"{section} could not be read ({error})")
            found = set()
        missing = expected - found
        print(f"{section} {len(expected) - len(missing)}/{len(expected)}")
        for case in sorted(missing):
            print(f"  missing or invalid  {case}")
        complete &= not missing
    return complete


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("list", "verify"))
    parser.add_argument("--section", choices=inventory(), action="append")
    parser.add_argument("--results", type=Path, default=Path("build/results"))
    parser.add_argument("--run", choices=("baseline", "candidate"), default="baseline")
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()
    if args.epochs < 3:
        parser.error("Use at least three epochs")
    print(f"Ember GPU benchmark suite {SUITE_VERSION}")
    if args.command == "list":
        plan = inventory()
        for section in args.section or plan:
            print(
                f"{section} ({len(plan[section])})"
                + (" optional" if section == "tuning" else "")
            )
            for case in plan[section]:
                print(" ", case)
    elif not verify(
        args.results,
        args.section or ("training", "fused", "kernels"),
        args.run,
        args.epochs,
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
