"""Reconcile OI-20 training wall times from two metrics logs, without a GPU.

The signed delta is PyTorch minus Ember. Each steady component represents
25 epochs at the mean rate of epochs 2–25. The first-epoch adjustment is
the observed first epoch less one such mean epoch, including loading,
validation and checkpointing. Per-update estimates include partial batches.
"""

import argparse
import json
from math import fsum, isclose
from pathlib import Path
from statistics import mean, stdev

from compare import (
    EPOCHS,
    FIXED,
    MATCH,
    STEPS,
    device,
    elapsed,
    metric,
    read_run,
    require,
    validate_execution,
)


def spread(values):
    return dict(mean=mean(values), sd=stdev(values), min=min(values), max=max(values))


def components(train, val, save):
    return dict(
        train_load=train["load_s"],
        train_other=elapsed(train) - train["load_s"],
        val_load=val["load_s"],
        val_other=elapsed(val) - val["load_s"],
        checkpoint=elapsed(save),
    )


def budget(startup, wall, epochs, first_call=None):
    """Split measured time into disjoint terms and report nested diagnostics."""
    warm = epochs[1:]
    rates = {k: mean(e[k] for e in warm) for k in epochs[0]}
    excess = {k: v - rates[k] for k, v in epochs[0].items()}
    totals = [fsum(e.values()) for e in epochs]
    rest = wall - startup - fsum(totals)
    require(rest >= -1e-5, "Split times exceed wall time")
    terms = dict(startup=startup, first_excess=fsum(excess.values()))
    terms.update({k: len(epochs) * v for k, v in rates.items()})
    terms["remainder"] = rest
    require(isclose(fsum(terms.values()), wall), "Accounting mismatch")
    report = dict(
        wall_s=wall,
        terms_s=terms,
        first_excess_detail_s=excess,
        warm_total_s=fsum(totals[1:]),
        warm_epoch_s=spread(totals[1:]),
        warm_train_ms_per_step={
            k: spread([e[k] * 1000 / STEPS for e in warm])
            for k in ("train_load", "train_other")
        },
    )
    if first_call is not None:
        require(0 < first_call <= epochs[0]["train_other"], "Invalid first call time")
        # Batch.__call__ excludes the loader and the outer confusion update.
        # The reference includes the latter, so this is an approximation.
        report["first_call_s"] = first_call
        report["first_call_minus_warm_step_s"] = (
            first_call - rates["train_other"] / STEPS
        )
    return report


def analyze(path):
    rows = read_run(path)
    first, end = rows[0], rows[-1]
    config = first["config"]
    for key, value in FIXED.items():
        require(config[key] == value, f"Unexpected {key}")
    validate_execution(config, first["startup_s"], end)
    epochs = []
    for i, (t, v, c) in enumerate(zip(rows[1:-1:3], rows[2:-1:3], rows[3:-1:3]), 1):
        metric(t, i, "train")
        metric(v, i, "val")
        require(
            (c["kind"], c["epoch"], c["step"]) == ("checkpoint", i, i * STEPS),
            "Unexpected checkpoint",
        )
        epochs.append(components(t, v, c))
    report = budget(
        first["startup_s"], elapsed(end), epochs, rows[1].get("first_step_s")
    )
    report["run_id"] = first["run_id"]
    report["callback_s"] = end.get("compile_s")
    gpu, _ = device(path, first["timestamp"], end["timestamp"])
    return config, gpu, report


def compare_runs(ember, torch):
    a, ga, left = analyze(ember)
    b, gb, right = analyze(torch)
    require(a["mode"] == "graph" and "ember" in a, "Expected Ember graph")
    require(
        b["framework"] == "pytorch"
        and b["mode"] in ("reduce-overhead", "reduce-overhead-cl"),
        "Expected PyTorch reduce-overhead",
    )
    require(b["source_ember"] == a["ember"], "Mismatched initialization source")
    require(not ga or not gb or ga == gb, "Different GPUs")
    for key in MATCH:
        require(a[key] == b[key], f"Mismatched {key}")
    delta = {k: right["terms_s"][k] - v for k, v in left["terms_s"].items()}
    gap = right["wall_s"] - left["wall_s"]
    require(isclose(fsum(delta.values()), gap, abs_tol=1e-9), "Unreconciled wall gap")
    return dict(
        ember=left,
        torch=right,
        delta_s=delta,
        wall_delta_s=gap,
        warm_delta_s=right["warm_total_s"] - left["warm_total_s"],
        train_other_delta_ms_per_step=1000 * delta["train_other"] / (EPOCHS * STEPS),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ember_train_dir", type=Path)
    parser.add_argument("torch_train_dir", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(compare_runs(args.ember_train_dir, args.torch_train_dir), indent=2)
    )
