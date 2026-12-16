"""Alternate prebuilt stock/candidate Ember packages on the same OI-20 workload.

Use the same Python environment for both. Supply package roots containing
ember/_ext.so (prebuilt, instrumentation disabled). Each fresh process runs
profile_steps.py for the full training prefix or train.py on the nested
pilot for end-to-end training, validation and checkpoint controls.
"""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import mean, median
import subprocess
import sys

HERE = Path(__file__).resolve().parent
PILOTS = {"pilot": (128, 128), "small_batch": (64, 128), "small_image": (128, 64)}


def binary_hash(root):
    with (root / "ember" / "_ext.so").open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def profile(folder):
    cfg = json.loads((folder / "config.json").read_text())
    rows = read(folder / "steps.jsonl")
    if (
        cfg["backend"] != "ember"
        or cfg["mode"] != "graph"
        or cfg["traced"]
        or cfg["extension"] != "_ext.so"
        or cfg["steps"] != len(rows)
        or [r["step"] for r in rows]
        != list(range(cfg["warmup"] + 1, cfg["warmup"] + 1 + len(rows)))
        or any(
            not math.isfinite(r["loss"])
            or not 0 <= r["correct"] <= cfg["batch_size"]
            or r["call_ns"] <= 0
            or r["load_ns"] < 0
            for r in rows
        )
    ):
        raise ValueError(f"{folder}: invalid untraced control")
    timings = [r["call_ns"] / 1e6 for r in rows]
    loads = [r["load_ns"] / 1e6 for r in rows]
    result = dict(
        call_median_ms=median(timings),
        call_mean_ms=mean(timings),
        load_mean_ms=mean(loads),
        loaded_mean_ms=mean(timings) + mean(loads),
        loss=mean(r["loss"] for r in rows),
        accuracy=mean(r["correct"] for r in rows) / cfg["batch_size"],
    )
    for k in ("warm_sha256", "predictions_first32_sha256", "final_sha256"):
        result[k] = cfg.pop(k)
    return cfg, result


def pilot(folder, extension):
    events = read(folder / "metrics.jsonl")
    run, end = events[0], events[-1]
    cfg = run["config"]
    n = run["epochs"]
    if (
        run["kind"] != "run"
        or end["kind"] != "end"
        or end["epoch"] != n
        or n < 2
        or run["extension_sha256"] != extension
        or run["trace_steps"]
        or run.get("upload_protocol", "sync") != "sync"
        or run["resumed_epoch"]
        or cfg["mode"] != "graph"
        or cfg["dataset"] != "OI-Small"
        or end["step"] != n * math.ceil(cfg["train_samples"] / cfg["batch_size"])
    ):
        raise ValueError(f"{folder}: incomplete or mismatched pilot")
    rows = [r for r in events if r["kind"] in ("metric", "checkpoint")]
    if [(r["epoch"], r.get("split", "save")) for r in rows] != [
        (e, s) for e in range(1, n + 1) for s in ("train", "val", "save")
    ]:
        raise ValueError("Missing pilot split")
    if any(
        not math.isfinite(r["elapsed_s"])
        or r["elapsed_s"] <= 0
        or (
            r["kind"] == "metric"
            and (not math.isfinite(r["loss"]) or not 0 <= r["accuracy"] <= 1)
        )
        for r in rows
    ):
        raise ValueError("Invalid pilot measurement")
    val = rows[-2]
    import numpy as np

    digest = hashlib.sha256()
    with np.load(folder / "last.npz", allow_pickle=False) as archive:
        for name in sorted(set(archive.files) - {"metadata"}):
            digest.update(name.encode())
            digest.update(archive[name].tobytes())
    return cfg | dict(epochs=n, trainer=run["trainer_sha256"]), dict(
        steady_train_s=mean(r["elapsed_s"] for r in rows[3::3]),
        steady_epoch_s=sum(r["elapsed_s"] for r in rows[3:]) / (n - 1),
        total_s=end["elapsed_s"],
        loss=val["loss"],
        accuracy=val["accuracy"],
        final_sha256=digest.hexdigest(),
    )


def summarize(pairs):
    a = pairs[0]["A"][0]
    if any(cfg != a for pair in pairs for cfg, _ in pair.values()):
        raise ValueError("Unmatched configurations or input order")
    results = {}
    for k in pairs[0]["A"][1]:
        left = [p["A"][1][k] for p in pairs]
        right = [p["B"][1][k] for p in pairs]
        if k.endswith("sha256"):
            results[k] = dict(
                matched=left == right,
                repeatable_a=len(set(left)) == 1,
                repeatable_b=len(set(right)) == 1,
            )
        elif k.endswith(("_s", "_ms")):
            results[k] = dict(
                a=median(left),
                b=median(right),
                paired_change_pct=[
                    100 * (y / x - 1) if x else None for x, y in zip(left, right)
                ],
            )
        else:
            results[k] = dict(a=median(left), b=median(right))
    return dict(config=a, results=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--root", type=Path, default=Path.home() / "dev/data/openimages"
    )
    parser.add_argument(
        "--init", type=Path, help="Initial weights for profile_steps.py"
    )
    parser.add_argument("--pairs", type=int, default=2)
    parser.add_argument("--pilot-epochs", type=int, default=3)
    parser.add_argument(
        "--cases", nargs="+", choices=["profile", *PILOTS], default=["profile"]
    )
    args = parser.parse_args()
    if (
        args.pilot_epochs < 2
        or args.pairs < 1
        or ("profile" in args.cases and not args.init)
    ):
        parser.error(
            "Use >=2 pilot epochs, positive --pairs and supply --init for profile"
        )
    roots = {"A": args.baseline.resolve(), "B": args.candidate.resolve()}
    hashes = {side: binary_hash(root) for side, root in roots.items()}
    if hashes["A"] == hashes["B"]:
        parser.error("Expected different baseline and candidate binaries")
    args.out.mkdir(parents=True)
    for case in args.cases:
        pairs = []
        for i in range(args.pairs):
            pair = {}
            for side in "AB" if i % 2 == 0 else "BA":
                folder = args.out / f"{case}-{i + 1}-{side}"
                env = os.environ | dict(
                    PYTHONPATH=str(roots[side]),
                    PYTHONDONTWRITEBYTECODE="1",
                    PYTHONNOUSERSITE="1",
                )
                if binary_hash(roots[side]) != hashes[side]:
                    raise RuntimeError("Package changed during comparison")
                cmd = [sys.executable]
                if case == "profile":
                    cmd.extend(
                        [
                            HERE / "profile_steps.py",
                            "--backend",
                            "ember",
                            "--init",
                            args.init,
                        ]
                    )
                else:
                    batch, size = PILOTS[case]
                    cmd.extend(
                        [
                            HERE / "train.py",
                            "--batch-size",
                            str(batch),
                            "--size",
                            str(size),
                            "--epochs",
                            str(args.pilot_epochs),
                        ]
                    )
                cmd.extend(["--root", args.root, "--run-dir", folder])
                with folder.with_suffix(".log").open("x") as log:
                    subprocess.run(
                        cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True
                    )
                pair[side] = (
                    profile(folder)
                    if case == "profile"
                    else pilot(folder, hashes[side])
                )
                print(folder, pair[side][1], flush=True)
            pairs.append(pair)
        summary = summarize(pairs) | dict(extensions=hashes, pairs=pairs)
        (args.out / f"{case}.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n"
        )
        print(case, summary["results"], flush=True)


if __name__ == "__main__":
    main()
