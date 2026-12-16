"""Verify and aggregate complete ReLU + max-pool regions in Spark traces."""

import argparse
import json
from pathlib import Path

import numpy as np


def read(path):
    config = json.loads((path / "config.json").read_text())
    windows = list(map(json.loads, (path / "steps.jsonl").read_text().splitlines()))
    records = list(map(json.loads, (path / "trace.jsonl").read_text().splitlines()))
    summary = records.pop()
    if summary["failed"] or summary["dropped"] or summary["kernels"] != len(records):
        raise ValueError(f"Incomplete trace {path}")
    # Eager CUDA autograd runs on another thread. Accept a missing thread-local
    # ID only when the kernel is wholly inside one synchronized CUPTI window.
    groups = {w["step"]: [] for w in windows}
    for r in records:
        (step,) = [
            w["step"]
            for w in windows
            if w["cupti_start_ns"] <= r["start_ns"] <= r["end_ns"] <= w["cupti_end_ns"]
        ]
        if r["step_id"] != step and not (
            config["mode"] == "eager"
            and config["backend"] == "torch"
            and not r["step_id"]
        ):
            raise ValueError("Step attribution mismatch")
        groups[step].append(r)
    if list(groups) != list(range(49, 81)):
        raise ValueError("Expected 32 steps after 48 warmups")
    return config, list(groups.values())


def region(rows, backend, compiled):
    names = [r["name"] for r in rows]
    if backend == "ember":
        forward = "pool__forw"
        backward = "pool__back"
        before = "elementwise"
        after = "elementwise"
    elif compiled:
        forward = "max_pool2d_with_indices_relu_"
        backward = "max_pool2d_with_indices_backward_threshold_backward_"
        before = "relu_threshold_backward"
        after = "max_pool2d_with_indices_backward"
    else:
        forward = "max_pool_forward_nhwc"
        backward = "max_pool_backward_nhwc"
        before = "launch_clamp_scalar"
        after = "ActivationThreshold"
    f = [i for i, n in enumerate(names) if forward in n]
    b = [i for i, n in enumerate(names) if backward in n][::-1]
    if len(f) != 3 or len(b) != 3:
        raise ValueError("Expected three pool blocks")
    blocks = []
    for i, j in zip(f, b):
        reverse = [j - 2, j - 1, j] if compiled else [j, j + 1]
        if before not in names[i - 1] or not all(
            after in names[k] for k in (reverse[:2] if compiled else reverse[1:])
        ):
            raise ValueError("Unexpected activation or pool gradient")
        ids = [i - 1, i, *reverse]
        if backend == "ember" and rows[i]["operation"] != "graph_replay":
            if [rows[k]["operation"] for k in ids] != [
                "relu_",
                "max_pool2d",
                "max_pool2d_backward",
                "backward",
            ]:
                raise ValueError("Unexpected Ember eager labels")
        blocks.append(ids)
    return blocks


def report(path):
    cfg, groups = read(path)
    samples = []
    signatures = set()
    for rows in groups:
        ids = region(rows, cfg["backend"], cfg["mode"] == "reduce-overhead")
        signatures.add(tuple(rows[i]["name"] for block in ids for i in block))
        samples.append([[rows[i]["duration_ns"] / 1e6 for i in block] for block in ids])
    (signature,) = signatures
    times = np.array(samples)
    back = times[:, :, 2:].sum(axis=(1, 2))
    print(path.name, "mean milliseconds per step")
    print(times.mean(axis=0).round(5))
    print(
        "forward, backward, combined",
        times[:, :, :2].sum(axis=(1, 2)).mean(),
        back.mean(),
        times.sum(axis=(1, 2)).mean(),
    )
    print("backward p10/50/90", np.percentile(back, [10, 50, 90]))
    return cfg, signature


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("ember_graph", "torch_cl", "ember_eager", "ember_tail", "torch_tail"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    results = [report(path) for path in vars(args).values()]
    for key in ["initial_sha256", "manifest_sha256"]:
        if len({c[key] for c, _ in results}) != 1:
            raise ValueError(f"Mismatched {key}")
    if (
        results[0][1] != results[2][1]
        or results[0][0]["final_sha256"] != results[2][0]["final_sha256"]
    ):
        raise ValueError("Ember eager and graph mapping mismatch")


if __name__ == "__main__":
    main()
