"""Offline tuning of Ember's compiled dispatch choices on one NVIDIA GPU."""

import argparse
import csv
import json
import math
import os
import platform
import shutil
import statistics
import subprocess
import tempfile
from pathlib import Path

from profiles import CHOICES, ROOT, TARGET, generate, profiles, resolve, validate

# Train on the first cases. Reserve the last shape in each group for validation.
# Matrix dimensions are M K N transpose_B. Convolutions use N C H O K stride pad pass.
GROUPS = {
    "pointwise_forward": [
        "conv 64 32 14 64 1 1 0 0",
        "conv 16 64 28 128 1 1 0 0",
        "conv 8 9 11 17 1 1 0 0",
    ],
    "pointwise_wgrad": [
        "conv 64 32 14 64 1 1 0 2",
        "conv 16 64 28 128 1 1 0 2",
        "conv 8 9 11 17 1 1 0 2",
    ],
    "stride2_forward": [
        "conv 64 32 14 64 3 2 1 0",
        "conv 16 64 28 128 3 2 1 0",
        "conv 8 9 11 17 3 2 0 0",
    ],
    "stride2_wgrad": [
        "conv 64 32 14 64 3 2 1 2",
        "conv 16 64 28 128 3 2 1 2",
        "conv 8 9 11 17 3 2 0 2",
    ],
    "fp32_ordered_min_k": [
        "fp32 512 2048 512 0",
        "fp32 384 3072 384 0",
        "fp32 512 2560 384 1",
    ],
    "tf32_wave_eighths": [
        "tf32 896 896 896 0",
        "tf32 832 832 832 0",
        "tf32 900 900 900 0",
    ],
    "tf32_projection_splits": [
        "tf32 64 3136 128 1",
        "tf32 128 2048 64 1",
        "tf32 64 3072 128 1",
    ],
    "bf16_fill_percent": [
        "bf16 256 784 512 1",
        "bf16 192 1024 768 1",
        "bf16 256 2048 640 1",
    ],
    "conv3_wide_blocks": [
        "conv 64 16 24 32 3 1 1 0",
        "conv 32 16 32 32 3 1 1 0",
        "conv 64 16 20 32 3 1 1 0",
    ],
    "conv5_rows": [
        "conv 64 32 14 64 5 1 2 0",
        "conv 16 64 28 128 5 1 2 1",
        # A wider tile underfills the grid on small input gradients.
        "conv 64 32 14 64 5 1 2 1",
        "conv 8 9 11 17 5 1 2 0",
        "conv 16 32 16 64 5 1 1 0",
    ],
    "wgrad_blocks_per_sm": [
        "conv 64 32 14 64 5 1 2 2",
        "conv 64 32 14 64 3 1 1 2",
        "conv 32 32 16 64 3 1 1 2",
    ],
    "wgrad_min_tiles": [
        "conv 8 16 14 32 3 1 1 2",
        "conv 8 16 16 32 5 1 2 2",
        # Extra splits for small batches can slow a larger reduction.
        "conv 64 32 14 64 3 1 1 2",
        "conv 8 16 15 32 5 1 2 2",
    ],
}


def build(tmp, env):
    # Instrument an isolated copy. The production library has no override
    # variables, benchmark branches or writable profile store.
    shutil.copytree(ROOT / "ember", tmp / "ember")
    source = tmp / TARGET.relative_to(ROOT)
    source.write_text(generate(profiles(), benchmark=True))
    path = tmp / "bench"
    shutil.copyfile(Path(__file__).with_name("bench.mojo"), tmp / "bench.mojo")
    subprocess.run(
        ["mojo", "build", "-I", ".", "bench.mojo", "-o", path],
        cwd=tmp,
        env=env,
        check=True,
    )
    return path


def profile_cycles(text):
    rows = [r for r in csv.reader(text.splitlines()) if len(r) > 10]
    if not rows:
        raise ValueError("No Nsight Compute results")
    idx = rows[0].index("Metric Value")
    return sum(float(row[idx].replace(",", "")) for row in rows[1:]) / 3


def measure(binary, env, shape, policy, quick, cold, *, profile_warm=False):
    op, *dims = shape.split()
    if policy is not None:
        env = dict(env, EMBER_BENCH_POLICY=",".join(str(policy[k]) for k in CHOICES))
    cmd = [binary, op, "5" if quick else "9", "40" if quick else "100", *dims]
    if cold or profile_warm:
        # One checked call and two more in the untimed warmup.
        cmd[2:4] = ["0", "2"]
        cmd = [
            "ncu",
            "--cache-control",
            "all" if cold else "none",
            "--metrics",
            "sm__cycles_elapsed.max",
            "--csv",
            *cmd,
        ]
    text = subprocess.check_output(cmd, env=env, text=True, timeout=180)
    samples = (
        [profile_cycles(text)]
        if cold or profile_warm
        else [float(x) for x in text.splitlines()]
    )
    if not samples or not all(math.isfinite(x) and x > 0 for x in samples):
        raise ValueError("Invalid benchmark samples")
    return samples


def qualifies(ratios):
    # Reject wins confined to one run or purchased with a slower neighbour.
    return max(ratios) <= 1.0 and statistics.geometric_mean(ratios) < 0.95


def search(args, base, info, time_case):
    current = base.copy()
    records = []
    groups = {
        k: v
        for k, v in GROUPS.items()
        if args.operation == "all"
        or (args.operation == "conv") == v[0].startswith("conv")
    }

    def compare(key, shapes, original, candidate):
        ratios = []
        for shape in shapes:
            for cold in [False, True] if args.cold else [False]:
                samples = [[], []]
                for order in [(0, 1), (1, 0)]:
                    pair = {}
                    for i in order:
                        batch = time_case(shape, (original, candidate)[i], cold)
                        samples[i].extend(batch)
                        pair[i] = statistics.median(batch)
                    ratios.append(pair[1] / pair[0])
                records.append(
                    {
                        "group": key,
                        "shape": shape,
                        "unit": "cycles" if cold else "us",
                        "before": original,
                        "after": candidate,
                        "samples": samples,
                    }
                )
        return ratios

    for key, shapes in groups.items():
        best, score = current, 1.0
        for value in CHOICES[key]:
            if value == current[key] or (
                key == "conv5_rows" and value == 64 and info["block_bytes"] < 53248
            ):
                continue
            candidate = {**current, key: value}
            ratios = compare(
                key, shapes[:1] if args.quick else shapes[:-1], current, candidate
            )
            change = statistics.geometric_mean(ratios)
            print(f"{key}={value}  {change:.3f}x baseline time", flush=True)
            if qualifies(ratios) and change < score:
                best, score = candidate, change
        if best != current:
            held = compare(key + "_holdout", shapes[-1:], current, best)
            if statistics.geometric_mean(held) <= 1.0 and max(held) <= 1.05:
                current = best

    if current != base:
        cases = list(
            dict.fromkeys(shape for shapes in groups.values() for shape in shapes)
        )
        ratios = compare("validation", cases, base, current)
        if max(ratios) > 1.05 or statistics.geometric_mean(ratios) >= 1:
            print("Combined settings failed the regression check. Keeping baseline.")
            current = base
    return current, records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--device", type=int, default=0, help="index among visible CUDA devices"
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--quick", action="store_true", help="Short screening pass")
    modes.add_argument("--full", action="store_true", help="Sweep all cases (default)")
    parser.add_argument(
        "--cold", action="store_true", help="Also measure cold cycles with ncu"
    )
    parser.add_argument("--operation", choices=["all", "matmul", "conv"], default="all")
    parser.add_argument(
        "--export", type=Path, required=True, help="Output JSON outside the source tree"
    )
    args = parser.parse_args()
    output = args.export.resolve()
    report = output.with_suffix(".report.json")
    if (
        output.suffix != ".json"
        or output.exists()
        or report.exists()
        or ROOT / "experiments/tuning/profiles" in output.parents
    ):
        parser.error("Choose a new .json path outside the checked-in profiles")
    if args.cold and not shutil.which("ncu"):
        parser.error("--cold requires ncu on PATH and permission to profile the GPU")
    items = profiles()
    if TARGET.read_text() != generate(items):
        parser.error("Run profiles.py to update the generated profiles")
    env = os.environ.copy()
    visible = env.get("CUDA_VISIBLE_DEVICES")
    devices = visible.split(",") if visible is not None else None
    if args.device < 0 or (devices is not None and args.device >= len(devices)):
        parser.error("Invalid visible GPU index")
    env["CUDA_VISIBLE_DEVICES"] = devices[args.device] if devices else str(args.device)
    env.pop("EMBER_BENCH_POLICY", None)
    with tempfile.TemporaryDirectory() as work:
        binary = build(Path(work), env)
        name, attrs = subprocess.check_output(
            [binary, "device"], env=env, text=True
        ).splitlines()
        major, minor, sms, block, shared, regs = map(int, attrs.split())
        device = {"name": name, "sm": major * 10 + minor, "sms": sms}
        info = {
            "block_bytes": block,
            "sm_bytes": shared,
            "registers": regs,
            "system": platform.platform(),
            "driver": subprocess.check_output(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                text=True,
            ).splitlines()[0]
            if shutil.which("nvidia-smi")
            else None,
            "dirty": bool(
                subprocess.check_output(
                    [
                        "git",
                        "status",
                        "--porcelain",
                        "--",
                        "ember",
                        "experiments/tuning",
                    ],
                    cwd=ROOT,
                )
            ),
            "mojo": subprocess.check_output(["mojo", "--version"], text=True).strip(),
            "revision": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
            ).strip(),
        }
        print(device, info, flush=True)
        base = resolve(items, device)
        validate({"version": 1, "device": device, "settings": base})
        settings, records = search(
            args,
            base,
            info,
            lambda case, p, cold: measure(binary, env, case, p, args.quick, cold),
        )
    output.parent.mkdir(exist_ok=True, parents=True)
    profile = validate({"version": 1, "device": device, "settings": settings})
    report.write_text(
        json.dumps(
            {
                "profile": profile,
                "hardware": info,
                "quick": args.quick,
                "cold": args.cold,
                "operation": args.operation,
                "comparisons": records,
            },
            indent=2,
        )
        + "\n"
    )
    output.write_text(json.dumps(profile, indent=2) + "\n")
    print("Wrote", output, "and", report)


if __name__ == "__main__":
    main()
