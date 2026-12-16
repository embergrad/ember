"""Verify matched training controls and select a checkpoint on validation only."""

import json
import sys
from pathlib import Path

from compare import require
from quality_diagnostics import validation
from quality_report import inspect
from quality_train import learning_rate


def select(rows):
    """Prefer fewer false positives within 0.25 AP points of the top validation row."""
    best = max(row["best_map50"] for row in rows)
    return min(
        (row for row in rows if best - row["best_map50"] <= 0.0025),
        key=lambda row: (
            row["validation"]["at_recall15"]["fp_per_image"],
            -row["validation"]["at_one_fp"]["small_recall"],
            -row["best_map50"],
        ),
    )


def report(folders):
    require(len({folder.name for folder in folders}) == len(folders), "Duplicate trial")
    trials = [inspect(folder) for folder in folders]
    controls = {}
    rows = []
    same = {}
    for folder, (identity, row, train, val, final) in zip(folders, trials, strict=True):
        cfg = final["config"]
        require(
            (row["size"], row["batch"], row["count"]) == (128, 64, 50000)
            and row["epochs"] in (20, 50)
            and cfg["stage"] == "iou"
            and cfg["augment"]
            and cfg["overlap"]
            and cfg["lr"] == 0.001
            and cfg["optimizer"] == "Adam"
            and [r["epoch"] for r in val] == [0, 1, *range(2, row["epochs"] + 1, 2)],
            "Expected the full depth protocol",
        )
        # The scheduled run can use the new native Adam setter build.
        key = (identity[1:], cfg["train_sha256"], cfg["val_sha256"])
        require(same.setdefault("protocol", key) == key, "Mismatched controls")
        architecture = (cfg.get("deeper", False), cfg["multiscale"])
        initial = cfg["initial_sha256"]
        require(
            same.setdefault(architecture, initial) == initial, "Initialization mismatch"
        )
        policy = (*architecture, cfg.get("assignment", False))
        scheduled = cfg.get("schedule", False)
        if scheduled:
            require(policy in controls, "Supply the constant-rate control first")
            prior, prior_val = controls[policy]
            drops = [31, 44] if row["epochs"] == 50 else [13, 18]
            matched = min(drops[0] - 1, len(prior))
            require(
                cfg["drops"] == drops
                and all(t.get("lr") == learning_rate(cfg, t["epoch"]) for t in train)
                and [t["epoch"] for t in train if t["recapture_s"] > 0] == drops,
                "Learning-rate schedule mismatch",
            )
            require(
                [t["loss"] for t in train[:matched]]
                == [t["loss"] for t in prior[:matched]]
                and [t["ap50"] for t in val if t["epoch"] <= matched]
                == [t["ap50"] for t in prior_val if t["epoch"] <= matched],
                "Scheduled run differs before first LR drop",
            )
        else:
            require(
                row["epochs"] == 20
                and all(t.get("lr", cfg["lr"]) == cfg["lr"] for t in train),
                "Invalid constant-rate control",
            )
            controls[policy] = train, val
        diagnostics = validation(folder)
        require(diagnostics["at_recall15"] is not None, "15% recall unattainable")
        rows.append(
            dict(
                **row,
                extension=identity[0],
                validation=diagnostics,
                recapture_s=sum(t.get("recapture_s", 0) for t in train),
            )
        )
    chosen = select(rows)
    return dict(
        trials=rows,
        winner=chosen["name"],
        threshold=chosen["validation"]["f1"]["threshold"],
    )


if __name__ == "__main__":
    print(json.dumps(report(list(map(Path, sys.argv[1:]))), indent=2, allow_nan=False))
