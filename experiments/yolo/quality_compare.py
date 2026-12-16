"""Validate and summarize matched single-resolution training and Spark profiles."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from compare import records, require
from quality_report import inspect, weights
from quality_train import learning_rate


MODES = ("ember", "torch-eager", "torch-compiled-cl")


def union_ms(events):
    busy = end = 0
    for row in sorted(events, key=lambda e: e["start_ns"]):
        a, b = row["start_ns"], row["end_ns"]
        require(b - a == row["duration_ns"] > 0, "Invalid activity duration")
        busy += max(0, b - max(a, end))
        end = max(b, end)
    return busy / 1e6


def gap_stats(metrics, kernels, copies):
    """Uncovered intervals within the first-to-last GPU activity window."""
    events = kernels + copies
    lo = min(r["start_ns"] for r in events)
    hi = max(r["end_ns"] for r in events)
    span = (hi - lo) / 1e6
    n = len(metrics)
    calls = [r["call_ns"] for r in metrics]
    fills = [p for r in metrics for p in r["fill_ns"]]
    require(
        len(fills) == n and calls[0][0] <= lo and hi <= calls[-1][1],
        "Missing host windows",
    )
    require(
        all(
            r["call_ns"][0] <= a < b <= r["call_ns"][1]
            for r in metrics
            for a, b in r["fill_ns"]
        ),
        "Invalid staging interval",
    )

    def clipped(pairs):
        boxes = []
        for a, b in pairs:
            a, b = max(a, lo), min(b, hi)
            if a < b:
                boxes.append(dict(start_ns=a, end_ns=b, duration_ns=b - a))
        return boxes

    cpu = clipped(fills)
    between = clipped([(a[1], b[0]) for a, b in zip(calls, calls[1:])])
    activity = union_ms(events)
    return dict(
        span_ms_per_step=span / n,
        uncovered_ms_per_step=(span - activity) / n,
        staging_ms_per_step=union_ms(cpu) / n,
        staging_uncovered_ms_per_step=(union_ms(events + cpu) - activity) / n,
        between_calls_uncovered_ms_per_step=(union_ms(events + between) - activity) / n,
    )


def transitions(metrics, kernels, copies, cfg):
    """Measure handoffs when the installed optimizer symbols can be identified."""
    updates = {}
    for row in kernels:
        if (
            row["name"].startswith("ember_kernels_gpu_train__ada")
            or "multi_tensor_apply_kernel" in row["name"]
        ):
            key = row["step_id"]
            updates[key] = max(updates.get(key, 0), row["end_ns"])
    if not all(r["step"] in updates for r in metrics):
        return None
    up = sorted(
        r["start_ns"]
        for r in copies
        if r["direction"] == "H2D"
        and r["bytes"] == cfg["batch"] * 3 * cfg["size"] ** 2 * 4
    )
    fill = [end for r in metrics for _, end in r["fill_ns"]]
    require(
        len(up) == len(fill) == len(metrics)
        and all(t >= s for t, s in zip(up, fill, strict=True)),
        "Unmatched input transfers",
    )
    # The first upload starts the pipeline. Pair each subsequent upload with
    # the previous step's update and the fill that produced the uploaded image.
    update = np.array([updates[r["step"]] for r in metrics[:-1]])
    return dict(
        transitions=len(update),
        fills_after_update=int(np.sum(fill[1:] > update)),
        median_update_to_upload_ms=float(np.median(up[1:] - update)) / 1e6,
        median_fill_to_upload_ms=float(np.median(np.subtract(up[1:], fill[1:]))) / 1e6,
    )


def activities(folder, cfg, device):
    events = records(folder / "metrics.jsonl")
    trace = events[0]["config"]
    require(
        all(trace[k] == v for k, v in cfg.items())
        and trace["profile"]
        and events[-1]["kind"] == "end",
        "Profile mismatch",
    )
    steps = set(range(trace["warmup"] + 1, trace["warmup"] + trace["steps"] + 1))
    count = (trace["warmup"] + trace["steps"]) * cfg["batch"]
    order = np.random.default_rng([cfg["seed"], 1]).permutation(cfg["count"])[:count]
    require(
        len(order) == count
        and trace["order_sha256"] == hashlib.sha256(order.tobytes()).hexdigest(),
        "Profile batch order changed",
    )
    require(
        {r["step"] for r in events if r.get("traced")} == steps,
        "Missing profile metrics",
    )
    require(
        {row["uuid"] for row in records(folder / "gpu.jsonl")} == {device},
        "Profile device mismatch",
    )
    streams = []
    for name, key in (("trace", "kernels"), ("memcpy", "copies")):
        rows = records(folder / f"{name}.jsonl")
        summary = rows.pop()
        require(
            summary["kind"] == "summary"
            and summary[key] == len(rows)
            and summary["dropped"] == 0
            and not summary["failed"]
            and {r["step_id"] for r in rows} == steps,
            f"Invalid {name} counts or scopes",
        )
        streams.append(rows)
    kernels, copies = streams
    metrics = [r for r in events if r.get("traced")]
    top = Counter()
    for k in kernels:
        top[k["name"]] += k["duration_ns"] / 1e6 / len(steps)
    launch_ids = {
        (k["step_id"], k["correlation_id"], k["graph_id"])
        for k in kernels
        if k["graph_id"]
    }
    return dict(
        steps=len(steps),
        **gap_stats(metrics, kernels, copies),
        handoff=transitions(metrics, kernels, copies, cfg),
        kernels_per_step=len(kernels) / len(steps),
        graph_launches_per_step=len(launch_ids) / len(steps),
        graph_kernels_per_step=sum(bool(k["graph_id"]) for k in kernels) / len(steps),
        kernel_union_ms_per_step=union_ms(kernels) / len(steps),
        copy_union_ms_per_step=union_ms(copies) / len(steps),
        overlap_ms_per_step=(
            union_ms(kernels) + union_ms(copies) - union_ms(kernels + copies)
        )
        / len(steps),
        kernel_sum_ms_per_step=sum(top.values()),
        top_kernel_ms_per_step=top.most_common(5),
    )


def compare(folders, profiles=None):
    results = {}
    signatures = []
    for index, (mode, folder) in enumerate(zip(MODES, folders, strict=True)):
        shared, summary, train, val, _ = inspect(folder)
        rows = records(folder / "metrics.jsonl")
        start, end = rows[0], rows[-1]
        cfg = start["config"]
        init = weights(folder / "initial.npz")
        require(
            cfg["mode"] == mode
            and cfg["overlap"]
            and not cfg.get("low_epochs")
            and init["config"] == cfg
            and init["sha256"] == cfg["initial_sha256"],
            "Unexpected backend or initialization",
        )
        require(
            all(row["lr"] == learning_rate(cfg, row["epoch"]) for row in train),
            "Learning rate mismatch",
        )
        signatures.append(
            (
                dict(cfg, mode="matched"),
                start["epochs"],
                start["interval"],
                shared[1],
                [
                    start["sources"][name]
                    for name in (
                        "quality_data.py",
                        "quality_loss.py",
                        "quality_train.py",
                        "quality_evaluate.py",
                    )
                ],
            )
        )
        require(
            signatures[-1] == signatures[0],
            "Detector, device, timing or workload mismatch",
        )
        callbacks = Counter()
        for row in train + val:
            for cb in row.get("compile_events", []):
                callbacks[cb["trigger"]] += cb["elapsed_s"]
        steady = [
            r for r in train[1:] if not r.get("compile_events") and not r["recapture_s"]
        ]
        warm_val = [r for r in val[1:] if not r.get("compile_events")]
        require(steady and warm_val, "No steady epochs or validation calls")
        if mode == "torch-compiled-cl":
            require(
                end["graph_breaks"] == 0 and end["unique_graphs"] >= 2 and callbacks,
                "Missing full-graph compile evidence",
            )
        summary.update(
            startup_s=start["startup_s"],
            first_inference_s=val[0]["inference_s"][0],
            first_epoch_s=train[0]["elapsed_s"],
            first_step_s=train[0].get("first_step_s"),
            train_s=sum(r["elapsed_s"] for r in train),
            steady_epochs=[r["epoch"] for r in steady],
            steady_stage_pct=100
            * sum(r["stage_s"] for r in steady)
            / sum(r["elapsed_s"] for r in steady),
            steady_images_s=sum(r["samples"] for r in steady)
            / sum(r["elapsed_s"] for r in steady),
            steady_inference_images_s=sum(r["samples"] for r in warm_val)
            / sum(sum(r["inference_s"]) for r in warm_val),
            validation_other_s=sum(r["elapsed_s"] - sum(r["inference_s"]) for r in val),
            compile_callback_s=dict(callbacks),
            unique_graphs=end.get("unique_graphs"),
            cudagraph_skips=end.get("cudagraph_skips"),
        )
        if profiles:
            summary["trace"] = activities(profiles[index], cfg, shared[1])
        results[mode] = summary
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "folders", nargs=3, type=Path, help="Ember, PyTorch eager, PyTorch compiled CL"
    )
    p.add_argument(
        "--profiles", nargs=3, type=Path, help="Spark profiles in the same order"
    )
    args = p.parse_args()
    print(json.dumps(compare(args.folders, args.profiles), allow_nan=False, indent=2))
