"""Choose an operating point on the selected checkpoint's validation split."""

import json
import sys
from pathlib import Path

import numpy as np

from evaluate import metrics
from quality_evaluate import decode
from quality_report import weights
from quality_train import dataset


def sweep(folder):
    info = weights(folder / "best.npz")
    cfg = info["config"]
    val = dataset(cfg, "validation")
    if val.manifest_sha256 != cfg["val_sha256"] or val.classes != cfg["classes"]:
        raise ValueError("Inconsistent validation data")
    predictions = decode(np.load(folder / "best_logits.npy", allow_pickle=False))
    best = None
    for i in range(100, -1, -1):
        score = metrics(val.classes, val.boxes, predictions, i / 100)
        if score["map50"] != info["map50"]:
            raise ValueError("Scores do not match validation checkpoint")
        f1 = (
            2 * score["true_positives"] / (score["ground_truths"] + score["detections"])
        )
        if best is None or f1 > best["f1"]:
            best = dict(score, f1=f1)
    return best


if __name__ == "__main__":
    print(json.dumps(sweep(Path(sys.argv[1])), allow_nan=False))
