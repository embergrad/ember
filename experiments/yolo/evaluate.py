"""Evaluate the OI-20 single-scale detector on every retained box."""

import argparse
import json
from pathlib import Path

import numpy as np

from data import Dataset, GRID, ROOT


def iou(a, b):
    """Pairwise IoUs of normalized xyxy boxes."""
    low = np.maximum(a[:, None, :2], b[None, :, :2])
    high = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.maximum(high - low, 0).prod(axis=2)
    area_a = (a[:, 2:] - a[:, :2]).prod(axis=1)
    area_b = (b[:, 2:] - b[:, :2]).prod(axis=1)
    union = area_a[:, None] + area_b[None, :] - inter
    return np.divide(
        inter, union, out=np.zeros_like(inter, dtype=np.float32), where=union > 0
    )


def nms(rows, threshold):
    """Greedy per-class suppression. Preserve grid order for tied scores."""
    if len(rows) < 2:
        return rows
    rows = rows[np.argsort(-rows[:, 1], kind="stable")]
    coords = rows[:, 2:]
    suppress = (iou(coords, coords) > threshold) & (
        rows[:, 0, None] == rows[None, :, 0]
    )
    keep = np.ones(len(rows), dtype=bool)
    for i in np.flatnonzero(np.triu(suppress, 1).any(axis=1)):
        if keep[i]:
            keep[i + 1 :] &= ~suppress[i, i + 1 :]
    return rows[keep]


def decode(logits, score_threshold=0.0, nms_iou=0.5):
    """Decode raw NCHW logits to [class, score, x0, y0, x1, y1] per image."""
    z = np.asarray(logits, dtype=np.float32)
    if (
        z.ndim != 4
        or z.shape[1] < 6
        or z.shape[2:] != (GRID, GRID)
        or not np.isfinite(z).all()
    ):
        raise ValueError("Expected finite detector logits")
    if not (0 <= score_threshold <= 1 and 0 <= nms_iou <= 1):
        raise ValueError("Thresholds must be between zero and one")
    p = 1 / (1 + np.exp(-np.clip(z, -80, 80)))
    rows, cols = np.indices((GRID, GRID), dtype=np.float32)
    center = (p[:, 1:3] + np.stack([cols, rows])) / GRID
    half = p[:, 3:5] ** 2 / 2
    boxes = np.clip(np.concatenate([center - half, center + half], axis=1), 0, 1)
    candidates = np.empty((len(z), 6, GRID, GRID), dtype=np.float32)
    candidates[:, 0] = np.argmax(z[:, 5:], axis=1)
    candidates[:, 1] = p[:, 0] * np.max(p[:, 5:], axis=1)
    candidates[:, 2:] = boxes
    out = []
    for image in candidates.reshape(len(z), 6, GRID * GRID).transpose(0, 2, 1):
        valid = (
            (image[:, 1] >= score_threshold)
            & (image[:, 4] > image[:, 2])
            & (image[:, 5] > image[:, 3])
        )
        out.append(nms(image[valid], nms_iou))
    return out


def average_precision(tp, total):
    """All-points interpolated AP for a single class sorted by descending score."""
    if not total:
        return None
    precision = np.cumsum(tp) / np.arange(1, len(tp) + 1)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    return float(envelope[tp].sum() / total)


def metrics(classes, truth, predictions, score_threshold=0.1):
    if not 0 <= score_threshold <= 1:
        raise ValueError("Invalid confidence threshold")
    hits = []
    totals = np.zeros(len(classes), dtype=np.int64)
    for gt, rows in zip(truth, predictions, strict=True):
        np.add.at(totals, gt[:, 0].astype(int), 1)
        matched = np.zeros(len(rows), dtype=bool)
        if len(gt) and len(rows):
            overlaps = iou(rows[:, 2:], gt[:, 1:])
            overlaps[rows[:, 0, None] != gt[None, :, 0]] = 0
            for i in np.flatnonzero(np.any(overlaps >= 0.5, axis=1)):
                j = np.argmax(overlaps[i])
                if overlaps[i, j] >= 0.5:
                    matched[i] = True
                    overlaps[:, j] = 0
        hits.append(np.column_stack((rows[:, :2], matched)))
    if not totals.sum():
        raise ValueError("Evaluation requires ground truth")
    entries = np.concatenate(hits)
    ordered = entries[np.argsort(-entries[:, 1], kind="stable")]
    tp = ordered[:, 2].astype(bool)
    ap = {
        name: average_precision(tp[ordered[:, 0] == i], totals[i])
        for i, name in enumerate(classes)
    }
    keep = ordered[:, 1] >= score_threshold
    count = int(keep.sum())
    true = int(tp[keep].sum())
    return dict(
        map50=float(np.mean([v for v in ap.values() if v is not None])),
        ap50=ap,
        score_threshold=score_threshold,
        precision=true / max(1, count),
        recall=true / int(totals.sum()),
        ground_truths=int(totals.sum()),
        detections=count,
        true_positives=true,
    )


def evaluate(dataset, logits, score_threshold=0.1):
    if np.shape(logits) != (len(dataset), 5 + len(dataset.classes), GRID, GRID):
        raise ValueError("Logits do not match split")
    return metrics(dataset.classes, dataset.boxes, decode(logits), score_threshold)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logits", type=Path)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--score-threshold", type=float, default=0.1)
    args = parser.parse_args()
    dataset = Dataset(args.split, args.root)
    print(
        json.dumps(
            evaluate(dataset, np.load(args.logits), args.score_threshold),
            indent=2,
            allow_nan=False,
        )
    )
