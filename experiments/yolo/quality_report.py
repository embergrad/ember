"""Verify validation-only detector trials and select by best validation mAP50."""

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

from compare import records, require
from train import digest, SEED


def weights(path):
    with np.load(path, allow_pickle=False) as archive:
        info = json.loads(archive["metadata"].item())
        state = {k: archive[k] for k in archive.files if k != "metadata"}
    require(digest(state) == info["sha256"], "Checkpoint hash mismatch")
    return info


def inspect(folder):
    rows = records(folder / "metrics.jsonl")
    run, end = rows[0], rows[-1]
    cfg = run["config"]
    require(
        run["kind"] == "run"
        and end["kind"] == "end"
        and not any(r.get("split") == "test" for r in rows),
        "Expected complete validation-only run",
    )
    epochs = run["epochs"]
    count = cfg.get("count", 8192)
    batch = cfg.get("batch", cfg.get("batch_size"))
    steps = math.ceil(count / batch)
    train = [r for r in rows if r.get("split") == "train"]
    val = [r for r in rows if r.get("split") == "val"]
    require(
        epochs >= 2 and len(train) == epochs and end["step"] == epochs * steps,
        "Training step count mismatch",
    )
    for epoch, r in enumerate(train, 1):
        order = np.random.default_rng([SEED, epoch]).permutation(count)
        require(
            r["epoch"] == epoch
            and r["samples"] == count
            and r["step"] == steps * epoch
            and r["elapsed_s"] > 0
            and np.isfinite(r["loss"])
            and r["order_sha256"] == hashlib.sha256(order.tobytes()).hexdigest(),
            "Unexpected sample order or invalid training metrics",
        )
    require(
        [r["epoch"] for r in val]
        == sorted(
            {
                0,
                1,
                epochs,
                *range(run.get("interval", 5), epochs + 1, run.get("interval", 5)),
            }
        )
        and all(
            0 <= r["map50"] <= 1
            and r["samples"] == 1024
            and r["step"] == steps * r["epoch"]
            for r in val
        ),
        "Incomplete validation",
    )
    best = max(val[1:], key=lambda r: r["map50"])
    final = weights(folder / "final.npz")
    if "stage" in cfg:
        saved = weights(folder / "best.npz")
        require(
            final["config"] == saved["config"] == cfg
            and final["sha256"] == end["sha256"]
            and final["epoch"] == epochs
            and final["step"] == end["step"]
            and saved["epoch"] == best["epoch"]
            and saved["step"] == best["step"]
            and saved["sha256"]
            == [r["sha256"] for r in rows if r["kind"] == "checkpoint"][-1]
            and saved["map50"] == best["map50"],
            "Wrong checkpoint or best epoch",
        )
    else:
        require(
            final["sha256"]
            == next(r["sha256"] for r in rows if r["kind"] == "checkpoint"),
            "Baseline checkpoint mismatch",
        )
    gpu = records(folder / "gpu.jsonl")
    devices = {r["uuid"] for r in gpu}
    require(len(devices) == 1 and None not in devices, "Missing or ambiguous GPU")
    warm = sum(r["elapsed_s"] for r in train[1:])
    shared = (
        run["torch"]
        if cfg.get("mode", "").startswith("torch-")
        else run["extension_sha256"],
        devices.pop(),
        cfg["classes"],
        cfg["seed"],
        cfg["optimizer"],
        cfg["lr"],
        cfg["precision"],
        cfg.get("base_sha256", cfg["initial_sha256"]),
    )
    summary = dict(
        name=folder.name,
        size=cfg["size"],
        count=count,
        batch=batch,
        multiscale=cfg.get("multiscale", False),
        epochs=epochs,
        best_epoch=best["epoch"],
        best_map50=best["map50"],
        final_map50=val[-1]["map50"],
        wall_s=end["elapsed_s"],
        warm_images_s=(epochs - 1) * count / warm,
        warm_epoch_s=warm / (epochs - 1),
        inference_images_s=1024
        * (len(val) - 1)
        / sum(sum(r["inference_s"]) for r in val[1:]),
        peak_mib=max(
            (r["vram_used_mib"] for r in gpu if r.get("vram_used_mib") is not None),
            default=None,
        ),
    )
    return shared, summary, train, val, final


def report(root, trial_names):
    runs = {name: inspect(root / name) for name in trial_names}
    require(len(runs) == len(trial_names), "Duplicate trial")
    first = next(iter(runs.values()))
    require(
        all(run[0] == first[0] for run in runs.values()),
        "Mismatched device, initialization or optimizer",
    )
    train_sets, val_sets = {}, {}
    for name, run in runs.items():
        cfg = records(root / name / "metrics.jsonl")[0]["config"]
        key = (run[1]["size"], cfg.get("dataset", "original"))
        tr = (key, run[1]["count"])
        require(
            val_sets.setdefault(key, cfg["val_sha256"]) == cfg["val_sha256"]
            and train_sets.setdefault(tr, cfg["train_sha256"]) == cfg["train_sha256"],
            "Dataset mismatch",
        )
    if "sync" in runs and "base" in runs:
        a, b = runs["sync"], runs["base"]
        require(
            a[4]["sha256"] == b[4]["sha256"]
            and [r["loss"] for r in a[2]] == [r["loss"] for r in b[2]]
            and [r["ap50"] for r in a[3]] == [r["ap50"] for r in b[3]],
            "Pipeline parity failure",
        )
    return [run[1] for run in runs.values()]


def select(summaries):
    """Prefer a faster 128px run within 0.25 AP points of the top full run."""
    full = [r for r in summaries if r["count"] == 50000]
    best = max(full, key=lambda r: r["best_map50"])
    near = [
        r
        for r in full
        if r["size"] == 128
        and best["best_map50"] - r["best_map50"] <= 0.0025
        and r["warm_images_s"] > best["warm_images_s"]
    ]
    return max(near, key=lambda r: r["best_map50"], default=best)


if __name__ == "__main__":
    results = report(Path(sys.argv[1]), sys.argv[2:])
    winner = (
        select(results)["name"] if any(r["count"] == 50000 for r in results) else None
    )
    print(json.dumps(dict(trials=results, winner=winner), indent=2, allow_nan=False))
