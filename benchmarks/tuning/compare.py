"""Compare two production builds of bench.mojo on one visible GPU."""

import argparse
import json
import math
import os
import statistics
import subprocess
from pathlib import Path

from cases import CASES, SUITE_VERSION
from tune import measure

WGRAD_CASES = [s for s in CASES if s.startswith("conv ") and s.endswith(" 2")]


def graph_samples(binary, env, case):
    """Measure 100 overwrites per replay, after one untimed sample."""
    if case not in WGRAD_CASES:
        raise ValueError("Graph timing requires a convolution weight gradient")
    lines = subprocess.check_output(
        [binary, "wgrad-graph", "30", "10", *case.split()[1:]],
        env=env,
        text=True,
        timeout=180,
    ).splitlines()
    # Older binaries treat unknown operations as FP32 matrix multiplication.
    if len(lines) != 31 or lines[0] != "wgrad-graph 100":
        raise ValueError("Rebuild both binaries with the current bench.mojo")
    values = [float(line) for line in lines[1:]]
    if not all(math.isfinite(x) and x > 0 for x in values):
        raise ValueError("Invalid graph benchmark samples")
    return values


def compare(case, rounds, run):
    samples = [[], []]
    paired = []
    for _ in range(rounds):
        for order in ((0, 1), (1, 0)):
            medians = [0.0, 0.0]
            for i in order:
                batch = run(i, case)
                samples[i].extend(batch)
                medians[i] = statistics.median(batch)
            paired.append(medians[1] / medians[0])
    before, after = map(statistics.median, samples)
    return {
        "shape": case,
        "samples": samples,
        "before": before,
        "after": after,
        "ratio": after / before,
        "paired_ratios": paired,
        "paired_geomean": statistics.geometric_mean(paired),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument(
        "--mode",
        choices=("time", "cold", "warm", "wgrad-graph"),
        default="time",
        help="Synchronized time, ncu cycles, or captured weight-gradient time",
    )
    parser.add_argument("--rounds", type=int, default=1, help="Pairs in both orders")
    parser.add_argument(
        "--case",
        choices=CASES,
        action="append",
        help="Repeat to select specific shapes",
    )
    parser.add_argument("--export", required=True, type=Path)
    args = parser.parse_args()
    if args.rounds < 1 or args.export.exists():
        parser.error("Use positive rounds and a fresh output path")
    graph = args.mode == "wgrad-graph"
    cases = args.case or (WGRAD_CASES if graph else CASES)
    if graph and any(case not in WGRAD_CASES for case in cases):
        parser.error("wgrad-graph supports convolution weight gradients only")
    bins = [args.baseline.resolve(), args.candidate.resolve()]
    env = os.environ.copy()
    env.pop("EMBER_BENCH_POLICY", None)
    devices = [
        subprocess.check_output([b, "device"], env=env, text=True).strip() for b in bins
    ]
    if devices[0] != devices[1]:
        parser.error("Device mismatch")

    def run(i, case):
        if graph:
            return graph_samples(bins[i], env, case)
        return measure(
            bins[i],
            env,
            case,
            None,
            False,
            args.mode == "cold",
            profile_warm=args.mode == "warm",
        )

    rows = []
    for case in cases:
        row = compare(case, args.rounds, run)
        rows.append(row)
        print(
            f"{case}  {row['before']:.2f} -> {row['after']:.2f}  {row['ratio']:.3f}x"
            f"  paired {row['paired_geomean']:.3f}x",
            flush=True,
        )
    args.export.parent.mkdir(parents=True, exist_ok=True)
    with args.export.open("x") as f:
        json.dump(
            {
                "suite_version": SUITE_VERSION,
                "device": devices[0],
                "mode": args.mode,
                "rounds": args.rounds,
                "comparisons": rows,
            },
            f,
            indent=2,
        )
        f.write("\n")
    if any(row["ratio"] > 1.05 for row in rows):
        raise SystemExit("Over 5% slower on at least one case. Repeat on an idle GPU.")


if __name__ == "__main__":
    main()
