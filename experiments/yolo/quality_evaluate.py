"""Evaluate the single- or two-head detector with the same AP50 protocol as v1."""

import argparse
import ctypes
from functools import lru_cache
import json
import os
from pathlib import Path
import numpy as np

from evaluate import metrics
from quality_data import Dataset, ROOT, SIZES, grids, layout


@lru_cache(maxsize=1)
def host_nms(path):
    func = ctypes.CDLL(path).oi20_nms
    func.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_float, ctypes.c_void_p]
    func.restype = ctypes.c_int
    return func


def nms(rows, threshold):
    """Sort once, suppress per class across both heads, keep original tie order."""
    rows = rows[np.argsort(-rows[:, 1], kind="stable")]
    keep = np.ones(len(rows), dtype=bool)
    if (path := os.getenv("OI_NMS_LIB")) and rows.dtype == np.float32:
        rows = np.ascontiguousarray(rows)
        if rows.shape[1] != 6 or host_nms(path)(
            rows.ctypes.data, len(rows), threshold, keep.ctypes.data
        ):
            raise RuntimeError("Host NMS failed")
        return rows[keep]
    for label in np.unique(rows[:, 0]):
        ids = np.flatnonzero(rows[:, 0] == label)
        if len(ids) < 2:
            continue
        x, y, r, b = rows[ids, 2:].T
        area = (r - x) * (b - y)
        # Bound temporary allocations even if every cell predicts one class.
        for start in range(0, len(ids), 256):
            block = slice(start, start + 256)
            tail = slice(start, None)
            w = np.maximum(
                0,
                np.minimum(r[block, None], r[tail])
                - np.maximum(x[block, None], x[tail]),
            )
            h = np.maximum(
                0,
                np.minimum(b[block, None], b[tail])
                - np.maximum(y[block, None], y[tail]),
            )
            inter = w * h
            suppress = np.triu(
                inter > threshold * (area[block, None] + area[tail] - inter), 1
            )
            for i in np.flatnonzero(np.any(suppress, axis=1)):
                if keep[ids[start + i]]:
                    keep[ids[tail][suppress[i]]] = False
    return rows[keep]


def decode(logits, score_threshold=0.0, nms_iou=0.5):
    """Infer layout from logits. Keep all scores for AP and apply one NMS per image."""
    z = np.asarray(logits, dtype=np.float32)
    if z.ndim != 4 or z.shape[1] != 25 or not np.isfinite(z).all():
        raise ValueError("Expected finite NCHW detector logits")
    if not (0 <= score_threshold <= 1 and 0 <= nms_iou <= 1):
        raise ValueError("Invalid thresholds")
    multi = z.shape[-2] == 1
    size = next((s for s in SIZES if z.shape[1:] == layout(s, multi)), None)
    if size is None:
        raise ValueError("Unsupported head layout")
    if size >= 256 and len(z) > 32:
        return [
            rows
            for i in range(0, len(z), 32)
            for rows in decode(z[i : i + 32], score_threshold, nms_iou)
        ]
    heads = []
    start = 0
    for g in grids(size, multi):
        end = start + g * g
        head = z.reshape(len(z), 25, -1)[:, :, start:end]
        p = 1 / (1 + np.exp(-np.clip(head, -80, 80)))
        cells = np.indices((g, g), dtype=np.float32)[::-1].reshape(2, -1)
        center = (p[:, 1:3] + cells) / g
        half = p[:, 3:5] ** 2 / 2
        boxes = np.clip(np.concatenate([center - half, center + half], axis=1), 0, 1)
        pred = np.empty((len(z), 6, g * g), dtype=np.float32)
        pred[:, 0] = np.argmax(head[:, 5:], axis=1)
        pred[:, 1] = p[:, 0] * np.max(p[:, 5:], axis=1)
        pred[:, 2:] = boxes
        heads.append(pred)
        start = end
    result = []
    for image in np.concatenate(heads, axis=2).transpose(0, 2, 1):
        valid = (
            (image[:, 1] >= score_threshold)
            & (image[:, 4] > image[:, 2])
            & (image[:, 5] > image[:, 3])
        )
        result.append(nms(image[valid], nms_iou))
    return result


def evaluate(dataset, logits, score_threshold=0.1):
    if np.shape(logits) != (len(dataset), *dataset.shape):
        raise ValueError("Logits do not match the dataset")
    return metrics(dataset.classes, dataset.boxes, decode(logits), score_threshold)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("logits", type=Path)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--split", choices=("validation", "test"), default="validation")
    p.add_argument("--size", type=int, choices=SIZES, default=160)
    p.add_argument("--multiscale", action="store_true")
    args = p.parse_args()
    ds = Dataset(args.split, args.root, args.size, multiscale=args.multiscale)
    print(json.dumps(evaluate(ds, np.load(args.logits)), indent=2, allow_nan=False))
