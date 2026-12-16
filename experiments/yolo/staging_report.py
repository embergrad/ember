"""Audit CPU staging controls and export timeline diagnostics to Spark."""

import argparse
import json
from pathlib import Path

from compare import records, require
from quality_compare import activities
from train import event


def cpu_report(folders):
    results = {}
    ref = None
    for folder in folders:
        rows = records(folder / "metrics.jsonl")
        run, end = rows[0], rows[-1]
        cfg = run["config"]
        samples = [row for row in rows if row["kind"] == "metric"]
        require(
            cfg["mode"] == "cpu-loader"
            and end["kind"] == "end"
            and records(folder / "gpu.jsonl"),
            "Incomplete CPU benchmark",
        )
        require(
            [r["epoch"] for r in samples] == [1, 2, 3]
            and all(
                r["samples"] == cfg["count"] and r["elapsed_s"] > 0 for r in samples
            ),
            "Missing CPU epoch",
        )
        signature = (
            {k: v for k, v in cfg.items() if k not in ("workers", "native")},
            [r["last_two_sha256"] for r in samples],
        )
        if ref is None:
            ref = signature
        require(signature == ref, "Workload or sampled output differs")
        results[folder.name] = dict(
            loader=run.get("loader", dict(backend="numpy", workers=1)),
            images_s=sum(s["samples"] for s in samples)
            / sum(s["elapsed_s"] for s in samples),
            mean_batch_ms=end["mean_batch_ms"],
            epochs_ms_per_batch=[
                s["elapsed_s"] * 1000 * cfg["batch"] / s["samples"] for s in samples
            ],
        )
    return results


def profile_report(folders, publish=False):
    results = {}
    pending = {}
    ref = None
    for folder in folders:
        rows = records(folder / "metrics.jsonl")
        run = rows[0]
        cfg = run["config"]
        device = records(folder / "gpu.jsonl")[0]["uuid"]
        signature = (dict(cfg, mode="matched"), device)
        if ref is None:
            ref = signature
        require(ref == signature, "Profile workload or device changed")
        stats = activities(folder, cfg, device)
        results[folder.name] = stats
        if publish:
            path = folder / "diagnostics.jsonl"
            require(not path.exists(), "Diagnostics file already exists")
            pending[path] = (rows[-1]["step"], stats)
    for path, (step, stats) in pending.items():
        with path.open("x") as log:
            event(log, "staging", step=step, **stats)
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cpu", type=Path, nargs="+", default=[])
    p.add_argument("--profiles", type=Path, nargs="+", default=[])
    p.add_argument(
        "--export-diagnostics",
        action="store_true",
        help="Create diagnostics.jsonl in each profile directory once",
    )
    a = p.parse_args()
    print(
        json.dumps(
            dict(
                cpu=cpu_report(a.cpu),
                profiles=profile_report(a.profiles, a.export_diagnostics),
            ),
            indent=2,
            allow_nan=False,
        )
    )
