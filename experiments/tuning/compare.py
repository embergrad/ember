"""Compare two production builds of bench.mojo on one visible GPU."""

import argparse
import json
import os
import statistics
import subprocess
from pathlib import Path

from tune import measure

CASES = (
    "fp32 512 2048 512 0",
    "tf32 64 3136 128 1",
    "tf32 896 896 896 0",
    "bf16 256 4096 4096 1",
    "bf16 64 784 128 1",
    *(f"conv 64 32 14 64 {k} 1 {k // 2} {op}" for k in (3, 5) for op in range(3)),
    *(f"conv 64 32 14 64 1 1 0 {op}" for op in (0, 2)),
    *(f"conv 64 32 14 64 3 2 1 {op}" for op in range(3)),
    "conv 16 64 28 128 5 1 2 1",
    "conv 8 9 11 17 5 1 1 2",
)


def compare(case, rounds, run):
    samples = [[], []]
    for _ in range(rounds):
        for i in (0, 1, 1, 0):
            samples[i].extend(run(i, case))
    before, after = map(statistics.median, samples)
    return {
        "shape": case,
        "samples": samples,
        "before": before,
        "after": after,
        "ratio": after / before,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument(
        "--mode",
        choices=("time", "cold", "warm"),
        default="time",
        help="Synchronized time, or ncu cycles with cache control all or none",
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
    bins = [args.baseline.resolve(), args.candidate.resolve()]
    env = os.environ.copy()
    env.pop("EMBER_BENCH_POLICY", None)
    devices = [
        subprocess.check_output([b, "device"], env=env, text=True).strip() for b in bins
    ]
    if devices[0] != devices[1]:
        parser.error("Device mismatch")

    def run(i, case):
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
    for case in args.case or CASES:
        row = compare(case, args.rounds, run)
        rows.append(row)
        print(
            f"{case}  {row['before']:.2f} -> {row['after']:.2f}  {row['ratio']:.3f}x",
            flush=True,
        )
    args.export.parent.mkdir(parents=True, exist_ok=True)
    with args.export.open("x") as f:
        json.dump(
            {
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
