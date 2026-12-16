"""Verify fixed OI-20 graph controls, then report paired timing and coverage."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from pool_report import read

MODES = ("single", "split", "eager_sgd")


def blocks(rows):
    return [list(g) for _, g in itertools.groupby(rows, key=lambda k: k["graph_id"])]


def gaps(rows, begin=None, end=None):
    """Uncovered ns between kernels within one step, merging overlapping intervals."""
    intervals = sorted((k["start_ns"], k["end_ns"]) for k in rows)
    last = begin if begin is not None else intervals[0][0]
    stop = end if end is not None else max(t for _, t in intervals)
    total = 0
    for start, finish in intervals:
        total += max(0, min(stop, start) - last)
        last = max(finish, last)
    return total + max(0, stop - last)


def inspect(name, groups, expected):
    signatures, boundaries, uncovered = set(), [], []
    for rows in groups:
        runs = blocks(rows)
        sizes = [len(g) if g[0]["graph_id"] else -len(g) for g in runs]
        graph_ids = [g[0]["graph_id"] for g in runs if g[0]["graph_id"]]
        if sizes != expected or len(graph_ids) != len(set(graph_ids)):
            raise ValueError(f"{name} unexpected graph launches {sizes}")
        signatures.add(tuple(k["name"] for k in rows))
        uncovered.append(gaps(rows))
        if len(graph_ids) > 1:
            i = next(i for i, g in enumerate(runs) if g[0]["graph_id"] == graph_ids[0])
            j = next(i for i, g in enumerate(runs) if g[0]["graph_id"] == graph_ids[1])
            boundaries.append(
                gaps(
                    rows,
                    max(k["end_ns"] for k in runs[i]),
                    min(k["start_ns"] for k in runs[j]),
                )
            )
    (signature,) = signatures
    if expected[0] < 0:
        for i in [0, -2]:
            print(
                "after kernel",
                i,
                "us",
                np.mean([gaps(r, r[i]["end_ns"], r[i + 1]["start_ns"]) for r in groups])
                / 1e3,
            )
    print(
        name,
        "mean uncovered us",
        np.mean(uncovered) / 1e3,
        "between graphs us",
        np.mean(boundaries) / 1e3 if boundaries else "n/a",
    )
    return signature


def paired(path, steps):
    rows = list(map(json.loads, (path / "steps.jsonl").read_text().splitlines()))
    orders = list(itertools.permutations(MODES))
    for i in range(steps):
        batch = rows[3 * i : 3 * i + 3]
        if (
            tuple(r["mode"] for r in batch) != orders[i % 6]
            or {r["step"] for r in batch} != {49 + i}
            or len({r["loss"] for r in batch}) != 1
        ):
            raise ValueError(f"Mismatched batch {i}")
    times = (
        np.array(
            [
                [[r["submit_ns"], r["call_ns"]] for r in rows if r["mode"] == m]
                for m in MODES
            ]
        )
        / 1e6
    )
    if times.shape != (3, steps, 2):
        raise ValueError("Unexpected control length")
    print(path.name, "mean ms submit, call", times.mean(axis=1))
    for i in (1, 2):
        delta = times[i, :, 1] - times[0, :, 1]
        print(
            MODES[i],
            "minus single ms mean, p10/50/90",
            delta.mean(),
            np.percentile(delta, [10, 50, 90]),
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("control", "trace", "ember", "torch"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    _, ember = read(args.ember)
    actual, torch = read(args.torch)
    inspect("Ember", ember, [82])
    target = inspect("PyTorch CL", torch, [-1, 25, -1, 43, -2])
    for path in [args.control, args.trace]:
        cfg = json.loads((path / "config.json").read_text())
        keys = ["initial_sha256", "manifest_sha256", "prefix_sha256", "warm_sha256"]
        if path == args.trace:
            keys.append("final_sha256")
        for key in keys:
            if cfg[key] != actual[key]:
                raise ValueError(f"Mismatched {key}")
    paired(args.control, 240)
    windows = paired(args.trace, 32)
    records = list(
        map(json.loads, (args.trace / "trace.jsonl").read_text().splitlines())
    )
    summary = records.pop()
    if summary["failed"] or summary["dropped"] or summary["kernels"] != len(records):
        raise ValueError("Incomplete Spark capture")
    groups = {w["trace_id"]: [] for w in windows}
    for k in records:
        groups[k["step_id"]].append(k)
    for w in windows:
        if any(
            not (
                w["cupti_start_ns"] <= k["start_ns"] <= k["end_ns"] <= w["cupti_end_ns"]
            )
            for k in groups[w["trace_id"]]
        ):
            raise ValueError("Kernel outside capture window")
    for i, (mode, expected) in enumerate(
        zip(MODES, ([-1, 71, -1], [-1, 25, 46, -1], [-1, 25, 45, -2]))
    ):
        signature = inspect(
            mode, [groups[step * 10 + i + 1] for step in range(49, 81)], expected
        )
        if signature[27] != "memset32" or signature[:27] + signature[28:] != target:
            raise ValueError("Unexpected change from compiled CL kernel sequence")


if __name__ == "__main__":
    main()
