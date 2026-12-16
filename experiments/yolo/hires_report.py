"""Verify fixed and progressive Ember detector trials on validation data only."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from compare import records, require
from quality_diagnostics import validation
from quality_report import weights
from quality_train import learning_rate, milestones, validation_epochs


def select_phase(phases):
    """Apply the depth comparison rule to each phase's best validation checkpoint."""
    best = max(p["best_map50"] for p in phases)
    return min(
        (p for p in phases if best - p["best_map50"] <= 0.0025),
        key=lambda p: (
            p["fp_at_15"] if p["fp_at_15"] is not None else math.inf,
            -p["small_recall"],
            -p["best_map50"],
        ),
    )


def verify(folder, spark=False):
    log = records(folder / "metrics.jsonl")
    run, end = log[0], log[-1]
    cfg = run["config"]
    epochs = run["epochs"]
    low = cfg.get("low_epochs", 0)
    drops = cfg["drops"] if cfg["schedule"] else []
    initial = weights(folder / "initial.npz")
    require(
        run["kind"] == "run"
        and end["kind"] == "end"
        and not any(r.get("split") == "test" for r in log)
        and initial["config"] == cfg
        and cfg["initial_sha256"] == initial["sha256"]
        and initial["epochs"] == epochs
        and initial["interval"] == run["interval"]
        and (not cfg["schedule"] or cfg["drops"] == milestones(epochs))
        and cfg["mode"] == "ember"
        and cfg["stage"] == "iou"
        and cfg["seed"] == 42
        and cfg["optimizer"] == "Adam"
        and cfg["lr"] == 0.001
        and cfg["precision"] == "bfloat16"
        and all(
            cfg[k] for k in ("deeper", "multiscale", "assignment", "augment", "overlap")
        ),
        "Expected a complete validation-only Ember run",
    )
    train = [r for r in log if r.get("split") == "train"]
    val = [r for r in log if r.get("split") == "val"]
    timeline = validation_epochs(
        epochs, run["interval"], low, drops if epochs == 135 else ()
    )
    require(
        len(train) == epochs and [r["epoch"] for r in val] == sorted(timeline),
        "Incomplete trial",
    )
    count = cfg["count"]
    steps = [0]
    for i, t in enumerate(train, 1):
        size, batch = (
            (128, cfg["low_batch"]) if i <= low else (cfg["size"], cfg["batch"])
        )
        order = np.random.default_rng([cfg["seed"], i]).permutation(count)
        steps.append(steps[-1] + math.ceil(count / batch))
        require(
            t["epoch"] == i
            and t["samples"] == count
            and t["step"] == steps[-1]
            and t["steps"] == steps[-1] - steps[-2]
            and t.get("size", size) == size
            and t.get("batch", batch) == batch
            and t["lr"] == learning_rate(cfg, i)
            and t["order_sha256"] == hashlib.sha256(order.tobytes()).hexdigest()
            and t["elapsed_s"] > 0
            and np.isfinite(t["loss"]),
            "Invalid training metrics",
        )
    require(
        [t["epoch"] for t in train if t["recapture_s"] > 0]
        == sorted({*drops, *([low + 1] if low else [])}),
        "Unexpected graph changes",
    )
    require(
        all(
            v["samples"] == 1024
            and v["step"] == steps[v["epoch"]]
            and v.get("size", 128 if v["epoch"] <= low and low else cfg["size"])
            == (128 if v["epoch"] <= low and low else cfg["size"])
            and 0 <= v["map50"] <= 1
            for v in val
        ),
        "Invalid validation",
    )
    final = weights(folder / "final.npz")
    require(
        final["step"] == steps[-1] == end["step"]
        and final["epoch"] == end["epoch"] == epochs
        and final["map50"] == val[-1]["map50"]
        and final["config"] == cfg
        and final["sha256"] == end["sha256"],
        "Invalid final checkpoint",
    )
    if low:
        require(weights(folder / "latest.npz") == final, "Stale progressive snapshot")
    phases = []
    events = []
    for start, stop, key in ([(0, low, "low_best")] if low else []) + [
        (low, epochs, "best")
    ]:
        scores = [v for v in val if start < v["epoch"] <= stop]
        best = max(scores, key=lambda v: v["map50"])
        saved = weights(folder / f"{key}.npz")
        expected = cfg.copy()
        if key == "low_best":
            expected.update(
                size=128,
                batch=cfg["low_batch"],
                val_sha256=cfg["low_val_sha256"],
                train_sha256=cfg["low_train_sha256"],
            )
            del expected["low_val_sha256"], expected["low_train_sha256"]
        matching = [
            r for r in log if r["kind"] == "checkpoint" and r["epoch"] == best["epoch"]
        ]
        require(
            saved["epoch"] == best["epoch"]
            and saved["step"] == best["step"]
            and saved["map50"] == best["map50"]
            and saved["config"] == expected
            and len(matching) == 1
            and matching[0]["sha256"] == saved["sha256"],
            "Wrong best checkpoint",
        )
        warm = train[start + 1 : stop]
        metrics = validation(folder, low=key == "low_best")
        events.append(dict(kind="validation", epoch=best["epoch"], **metrics))
        phases.append(
            dict(
                size=saved["config"]["size"],
                checkpoint=f"{key}.npz",
                batch=saved["config"]["batch"],
                best_epoch=best["epoch"],
                best_map50=best["map50"],
                final_map50=scores[-1]["map50"],
                small_map50=metrics["small_map50"],
                small_recall=metrics["at_one_fp"]["small_recall"],
                fp_at_15=metrics["at_recall15"]["fp_per_image"]
                if metrics["at_recall15"]
                else None,
                threshold=metrics["f1"]["threshold"],
                val_f1=metrics["f1"]["f1"],
                inference_images_s=sum(v["samples"] for v in scores)
                / sum(sum(v["inference_s"]) for v in scores),
                train_s=sum(t["elapsed_s"] for t in train[start:stop]),
                warm_images_s=sum(t["samples"] for t in warm)
                / sum(t["elapsed_s"] for t in warm)
                if warm
                else None,
            )
        )
    gpu = records(folder / "gpu.jsonl")
    require(len({g["uuid"] for g in gpu}) == 1, "Expected one device")
    if spark:
        path = folder / "diagnostics.jsonl"
        contents = "".join(json.dumps(row, allow_nan=False) + "\n" for row in events)
        if path.exists():
            prior = path.read_text()
            require(
                contents.startswith(prior) and prior.endswith("\n"),
                "Refusing to overwrite different diagnostics",
            )
            if contents != prior:
                with path.open("a") as stream:
                    stream.write(contents[len(prior) :])
        else:
            with path.open("x") as stream:
                stream.write(contents)
    return dict(
        name=folder.name,
        phases=phases,
        winner=select_phase(phases)["checkpoint"],
        peak_mib=max(g["vram_used_mib"] for g in gpu),
        wall_s=end["elapsed_s"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--spark", action="store_true", help="Write per-run validation diagnostics"
    )
    parser.add_argument("folders", nargs="+", type=Path)
    args = parser.parse_args()
    for path in args.folders:
        print(json.dumps(verify(path, args.spark), allow_nan=False), flush=True)
