"""Compare saved validation predictions at matched recall and FP budgets."""

import argparse
import json
from pathlib import Path

import numpy as np

from evaluate import average_precision, iou
from quality_data import SMALL
from quality_evaluate import decode


def diagnostics(classes, truth, predictions, cutoff=None):
    """Keep global score ties intact and classify matches by ground-truth area."""
    totals = np.zeros(len(classes), dtype=int)
    small = np.zeros_like(totals)
    hits = []
    for gt, rows in zip(truth, predictions, strict=True):
        labels = gt[:, 0].astype(int)
        areas = (gt[:, 3] - gt[:, 1]) * (gt[:, 4] - gt[:, 2])
        np.add.at(totals, labels, 1)
        np.add.at(small, labels[areas < SMALL], 1)
        # 0 = FP, 1 = small TP, 2 = larger TP. Match once over all sizes.
        match = np.zeros(len(rows), dtype=int)
        if len(rows) and len(gt):
            overlap = iou(rows[:, 2:], gt[:, 1:])
            overlap[rows[:, 0, None] != labels] = 0
            for i in np.flatnonzero(np.any(overlap >= 0.5, axis=1)):
                j = np.argmax(overlap[i])
                if overlap[i, j] >= 0.5:
                    match[i] = 1 if areas[j] < SMALL else 2
                    overlap[:, j] = 0
        hits.append(np.column_stack((rows[:, :2], match)))
    if not small.sum():
        raise ValueError("No small annotations")
    all_rows = np.concatenate(hits)
    cls, score, status = all_rows[np.argsort(-all_rows[:, 1], kind="stable")].T
    tp = np.cumsum(status > 0)
    fp = np.cumsum(status == 0)
    stp = np.cumsum(status == 1)
    ends = np.flatnonzero(np.diff(score, append=-1))

    def point(index):
        pos = int(tp[index]) if index >= 0 else 0
        neg = int(fp[index]) if index >= 0 else 0
        s = int(stp[index]) if index >= 0 else 0
        return dict(
            threshold=float(score[index]) if index >= 0 else None,
            tp=pos,
            fp=neg,
            fp_per_image=neg / len(truth),
            recall=pos / int(totals.sum()),
            small_recall=s / int(small.sum()),
            precision=pos / max(1, pos + neg),
        )

    def ap(is_small):
        counts = small if is_small else totals
        keep = status != 2 if is_small else np.ones(len(cls), bool)
        values = [
            average_precision(status[(cls == i) & keep] > 0, n)
            for i, n in enumerate(counts)
            if n
        ]
        return float(np.mean(values))

    reach = ends[tp[ends] >= 0.15 * totals.sum()]
    budget = ends[fp[ends] <= len(truth)]
    result = dict(
        ground_truths=int(totals.sum()),
        small=int(small.sum()),
        map50=ap(False),
        small_map50=ap(True),
        at_recall15=point(reach[0]) if len(reach) else None,
        at_one_fp=point(budget[-1] if len(budget) else -1),
    )
    if cutoff is None:
        # Match quality_threshold's descending hundredth grid, including all
        # score ties. The first maximum retains the larger cutoff.
        grid = np.arange(100, -1, -1) / 100
        lengths = np.searchsorted(-score, -grid, side="right")
        f1 = 2 * np.r_[0, tp][lengths] / (totals.sum() + lengths)
        best = int(np.argmax(f1))
        result["f1"] = dict(
            point(lengths[best] - 1), threshold=float(grid[best]), f1=float(f1[best])
        )
    else:
        if not 0 <= cutoff <= 1:
            raise ValueError("Invalid threshold")
        result["fixed"] = dict(
            point(int((score >= cutoff).sum()) - 1), threshold=cutoff
        )
        hit = result["fixed"]
        hit["f1"] = 2 * hit["tp"] / (int(totals.sum()) + hit["tp"] + hit["fp"])
    return result


def validation(folder, *, low=False):
    from quality_report import weights
    from quality_train import dataset

    key = "low_best" if low else "best"
    info = weights(folder / f"{key}.npz")
    cfg = info["config"]
    ds = dataset(cfg, "validation")
    logits = np.load(folder / f"{key}_logits.npy", allow_pickle=False)
    if (
        ds.manifest_sha256 != cfg["val_sha256"]
        or ds.classes != cfg["classes"]
        or logits.shape != (len(ds), *ds.shape)
    ):
        raise ValueError("Inconsistent validation data")
    report = diagnostics(ds.classes, ds.boxes, decode(logits))
    if report["map50"] != info["map50"]:
        raise ValueError("Validation mAP50 mismatch")
    return report


def held_out(folder, test_folder, *, low=False):
    """Audit the already scored frozen checkpoint at its validation F1 cutoff."""
    from quality_report import weights
    from quality_train import dataset

    cutoff = validation(folder, low=low)["f1"]["threshold"]
    info = weights(folder / ("low_best.npz" if low else "best.npz"))
    cfg = info["config"]
    run, metric = [
        json.loads(row)
        for row in (test_folder / "metrics.jsonl").read_text().splitlines()
    ]
    ds = dataset(cfg, "test")
    logits = np.load(test_folder / "logits.npy", allow_pickle=False)
    if (
        run["config"] != cfg
        or run["checkpoint_sha256"] != info["sha256"]
        or metric["split"] != "test"
        or metric["test_sha256"] != ds.manifest_sha256
        or ds.classes != cfg["classes"]
        or logits.shape != (len(ds), *ds.shape)
    ):
        raise ValueError("Held-out evaluation differs from selected checkpoint")
    report = diagnostics(ds.classes, ds.boxes, decode(logits), cutoff)
    if report["map50"] != metric["map50"]:
        raise ValueError("Held-out mAP50 mismatch")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--held-out", type=Path)
    parser.add_argument(
        "--low", action="store_true", help="Use a progressive run's 128 px checkpoint"
    )
    args = parser.parse_args()
    if args.held_out and len(args.folders) != 1:
        parser.error("Use a single checkpoint folder for a held-out audit")
    for folder in args.folders:
        report = (
            held_out(folder, args.held_out, low=args.low)
            if args.held_out
            else validation(folder, low=args.low)
        )
        print(json.dumps(dict(run=str(folder), **report), allow_nan=False))
