"""Verify numerical parity and report wall timers for double-buffered detector runs."""

import argparse
import json
from pathlib import Path
import re

from compare import records, require
from quality_compare import MODES, compare
from quality_report import inspect, weights


def check_loader(info, backend):
    require(
        isinstance(info, dict) and info.get("backend") == backend, "Unexpected loader"
    )
    workers = info.get("workers")
    require(
        type(workers) is int and 1 <= workers <= (16 if backend == "native" else 1),
        "Invalid workers",
    )
    if backend == "native":
        for field in ("source_sha256", "binary_sha256"):
            require(
                bool(re.fullmatch(r"[a-f0-9]{64}", str(info.get(field, "")))),
                "Missing native hash",
            )


def read(folder):
    shared, summary, train, val, final = inspect(folder)
    start = records(folder / "metrics.jsonl")[0]
    cfg = start["config"]
    require(
        (cfg["count"], cfg["batch"], start["epochs"], start["interval"])
        == (8192, 64, 6, 2)
        and cfg["size"] in (128, 160)
        and cfg["stage"] == "iou"
        and cfg["seed"] == 42
        and cfg["optimizer"] == "Adam"
        and cfg["lr"] == 0.001
        and cfg["precision"] == "bfloat16"
        and not cfg["schedule"]
        and not cfg["low_epochs"]
        and all(
            cfg[k]
            for k in (
                "geometry",
                "pyramid",
                "augment",
                "multiscale",
                "deeper",
                "assignment",
                "overlap",
            )
        )
        and all(
            t["lr"] == cfg["lr"] and 0 < t["stage_s"] <= t["elapsed_s"] for t in train
        ),
        "Unexpected loader benchmark protocol",
    )
    initial = weights(folder / "initial.npz")
    require(
        initial["sha256"] == cfg["initial_sha256"]
        and initial["config"] == cfg
        and initial["epoch"] == initial["step"] == 0,
        "Wrong initialization",
    )
    warm = train[1:]
    summary.update(
        train_s=sum(t["elapsed_s"] for t in train),
        stage_ms=1000 * sum(t["stage_s"] for t in warm) / sum(t["steps"] for t in warm),
        stage_pct=100
        * sum(t["stage_s"] for t in warm)
        / sum(t["elapsed_s"] for t in warm),
        final_sha256=final["sha256"],
    )
    metrics = dict(
        losses=[t["loss"] for t in train],
        validation=[
            {
                k: v[k]
                for k in (
                    "map50",
                    "ap50",
                    "precision",
                    "recall",
                    "detections",
                    "true_positives",
                )
            }
            for v in val
        ],
        best=weights(folder / "best.npz")["sha256"],
        final=final["sha256"],
    )
    return (shared, cfg), start.get("loader"), summary, metrics


def check_parity(before, after):
    ref, _, _, a = before
    experiment, _, _, b = after
    require(ref == experiment, "Device, build or training settings changed")
    for metric in a:
        require(a[metric] == b[metric], f"Different {metric} for the same workload")


def report(prefix, previous=None):
    def path(name):
        return prefix.parent / f"{prefix.name}-{name}"

    trials = {}
    native = None
    pairs = {}
    for size in (160, 128):
        labels = ["numpy-1", "native-1"]
        if size == 160:
            labels += ["native-2", "numpy-2"]
        ref = None
        for label in labels:
            folder = path(f"{size}-{label}")
            run = read(folder)
            (_, cfg), loader, summary, _ = run
            require(
                cfg["size"] == size and cfg["mode"] == "ember", "Wrong Ember control"
            )
            backend = label.split("-")[0]
            check_loader(loader, backend)
            if backend == "native":
                native = native or loader
                require(
                    loader == native and native["workers"] == 4,
                    "Inconsistent native backend",
                )
            if ref is None:
                ref = run
            else:
                check_parity(ref, run)
            trials[folder.name] = summary

        if size == 160:
            for workers in (1, 8):
                folder = path(f"160-workers-{workers}")
                run = read(folder)
                check_parity(ref, run)
                require(run[1] == dict(native, workers=workers), "Wrong worker control")
                trials[folder.name] = run[2]

        def speed(backend):
            rates = [
                trials[path(f"{size}-{label}").name]["warm_images_s"]
                for label in labels
                if label.startswith(backend)
            ]
            return len(rates) / sum(1 / r for r in rates)

        baseline = speed("numpy")
        optimized = speed("native")
        pairs[size] = dict(
            numpy=baseline, native=optimized, speedup=optimized / baseline
        )
    matched = [
        path(name) for name in ("160-native-2", "torch-eager", "torch-compiled-cl")
    ]
    for folder in matched[1:]:
        require(read(folder)[1] == native, "PyTorch used different loader settings")
    result = dict(
        loader=native, controls=trials, pooled=pairs, frameworks=compare(matched)
    )
    if previous is not None:
        controls = [previous.parent / f"{previous.name}-{mode}" for mode in MODES]
        for before, after in zip(controls, matched, strict=True):
            check_parity(read(before), read(after))
        result["previous"] = compare(controls)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix", type=Path)
    parser.add_argument(
        "--previous",
        type=Path,
        help="Run prefix for the three historical NumPy controls",
    )
    args = parser.parse_args()
    print(json.dumps(report(args.prefix, args.previous), allow_nan=False, indent=2))
