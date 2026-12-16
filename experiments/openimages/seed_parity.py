"""Verify OI-20 checkpoint and metric parity across explicitly named seeds."""

import argparse
import json
import re
from pathlib import Path
from statistics import mean

import numpy as np

from compare import EPOCHS, STEPS, device, read, require
from compare_full_builds import compare_builds

BUILDS = ("stock", "default", "pipeline")
SHAPES = (
    (16, 3, 3, 3),
    (16,),
    (32, 16, 3, 3),
    (32,),
    (64, 32, 3, 3),
    (64,),
    (128, 16384),
    (1, 128),
    (20, 128),
    (1, 20),
)


def checkpoint(path, config):
    """Compare array payloads, including signed zeros, independently of ZIP headers."""
    with np.load(path, allow_pickle=False) as archive:
        keys = ["metadata", *(f"p{i}" for i in range(len(SHAPES)))]
        require(sorted(archive.files) == sorted(keys), f"Unexpected arrays in {path}")
        meta = archive["metadata"]
        require(
            meta.shape == ()
            and meta.dtype.kind == "U"
            and json.loads(meta.item())
            == dict(schema=1, config=config, epoch=EPOCHS, step=EPOCHS * STEPS),
            f"Checkpoint metadata mismatch in {path}",
        )
        values = [meta.tobytes()]
        for i, shape in enumerate(SHAPES):
            param = archive[f"p{i}"]
            require(
                param.dtype == np.float32
                and param.shape == shape
                and np.isfinite(param).all(),
                f"Invalid parameter p{i} in {path}",
            )
            values.append(param.tobytes())
        return values


def quality(event, classes):
    """Validate class supports and per-class accuracies alongside aggregate scores."""
    matrix = event["confusion"]
    require(
        all(type(n) is int and n >= 0 for row in matrix for n in row),
        "Invalid confusion counts",
    )
    expected = {
        name: row[i] / sum(row) if sum(row) else None
        for i, (name, row) in enumerate(zip(classes, matrix, strict=True))
    }
    require(event["class_accuracy"] == expected, "Class accuracy mismatch")
    return event["loss"], event["accuracy"], matrix, expected


def group(root, seed, suffix):
    """Reuse the single-seed validator for execution, settings and telemetry."""
    paths = {
        build: tuple(
            root / f"oi20-rgb-{build}-{split}-{suffix}" for split in ("train", "test")
        )
        for build in BUILDS
    }
    summaries = compare_builds(**paths)
    identity = {}
    for build, (train, test) in paths.items():
        rows = read(train / "metrics.jsonl")
        heldout = read(test / "metrics.jsonl")
        first = rows[0]
        config = first["config"]
        require(
            type(config["seed"]) is int
            and config["seed"] == seed
            and config["lr"] == 0.01,
            f"Wrong seed or learning rate in {train}",
        )
        require(
            first["run_id"] == train.name and heldout[0]["run_id"] == test.name,
            f"Run IDs disagree with directories for {build}, seed {seed}",
        )
        for digest in (
            config["manifest_sha256"],
            config["validation_sha256"],
            heldout[1]["manifest_sha256"],
            first["trainer_sha256"],
            first["extension_sha256"],
        ):
            require(re.fullmatch("[0-9a-f]{64}", digest), "Invalid SHA-256")
        events = [r for r in rows if r["kind"] == "metric"] + [heldout[1]]
        scores = [quality(event, config["classes"]) for event in events]
        arrays = checkpoint(train / "last.npz", config)
        gpu, _ = device(train, first["timestamp"], rows[-1]["timestamp"])
        identity[build] = (
            {k: v for k, v in config.items() if k != "seed"},
            heldout[1]["manifest_sha256"],
            gpu,
            first["trainer_sha256"],
            first["mojo"],
            first["extension_sha256"],
        )
        if build == "default":
            reference = scores, arrays
        if build == "pipeline":
            for event, previous, current in zip(
                events, reference[0], scores, strict=True
            ):
                require(
                    previous == current,
                    f"Seed {seed}: {event['split']} metrics differ at epoch {event['epoch']}",
                )
            require(reference[1] == arrays, f"Seed {seed}: checkpoint bytes differ")
    return identity, summaries


def compare_seeds(root, runs):
    require(len(runs) >= 2, "Specify at least two seed groups")
    summary = {}
    reference = None
    for seed, suffix in runs:
        require(
            type(seed) is int and seed >= 0 and seed not in summary,
            "Invalid or duplicate seed",
        )
        require(re.fullmatch(r"[a-zA-Z0-9_-]+", suffix), "Invalid run suffix")
        identity, rows = group(root, seed, suffix)
        if reference is None:
            reference = identity
        require(
            identity == reference, f"Seed {seed}: settings, data, GPU or binary changed"
        )
        summary[seed] = rows
    return summary


def report(summary):
    """Paired differences are candidate minus stock. Average seeds equally."""
    print(
        "| Seed | Build | Wall s | Δ wall s | Warm train s | Warm val s | Final val % | Test % | Δ test pp | Test loss |"
    )
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    means = {build: [] for build in BUILDS}
    for seed, rows in summary.items():
        for build in BUILDS:
            result = rows[build]
            row = (
                result["wall_s"],
                result["wall_s"] - rows["stock"]["wall_s"],
                result["warm_train_s"],
                result["warm_val_s"],
                100 * result["final_val"],
                100 * result["test"],
                100 * (result["test"] - rows["stock"]["test"]),
                result["test_loss"],
            )
            means[build].append(row)
            print_row(seed, build, row)
    for build, rows in means.items():
        print_row("Mean", build, map(mean, zip(*rows)))


def print_row(label, build, row):
    formats = (".3f", "+.3f", ".3f", ".3f", ".2f", ".2f", "+.2f", ".4f")
    values = " | ".join(format(n, fmt) for n, fmt in zip(row, formats, strict=True))
    print(f"| {label} | {build} | {values} |")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--run", nargs=2, action="append", required=True, metavar=("SEED", "SUFFIX")
    )
    args = parser.parse_args()
    report(compare_seeds(args.root, [(int(seed), suffix) for seed, suffix in args.run]))
