"""Compare the original and selected 128px detector on identical B128 inputs."""

import json
import sys
import time
from pathlib import Path

import numpy as np

import ember_model
import quality_model
from data import Dataset
from train import digest


def prepare(path, classes, baseline):
    with np.load(path, allow_pickle=False) as archive:
        info = json.loads(archive["metadata"].item())
        state = {k: archive[k] for k in archive.files if k != "metadata"}
    cfg = info if baseline else info["config"]
    if (
        cfg["size"] != 128
        or cfg["classes"] != classes
        or info["sha256"] != digest(state)
    ):
        raise ValueError("Expected matched 128px checkpoint")
    backend = ember_model if baseline else quality_model
    model = backend.build_model(
        len(classes), **({} if baseline else {"deeper": cfg.get("deeper", False)})
    )
    model.load_state_dict(state)
    # Preserve the measured ReLU-before-pool control for both checkpoints.
    options = {} if baseline else {"pool_first": False}
    return model, backend.Inference(
        model, 128, 128, len(classes), graph=True, **options
    )


def compare(original, improved):
    ds = Dataset("validation")
    batches = [ds.batch(np.arange(i, i + 128))[0] for i in range(0, len(ds), 128)]
    runners = [
        prepare(original, ds.classes, True),
        prepare(improved, ds.classes, False),
    ]
    timing = [[], []]
    for r in range(14):
        for i in (r % 2, 1 - r % 2):
            elapsed = 0.0
            for x in batches:
                before = time.perf_counter()
                y = runners[i][1](x)
                elapsed += time.perf_counter() - before
                if y.shape != (128, 25, 8, 8) or not np.isfinite(y).all():
                    raise ValueError("Invalid host scores")
            if r >= 2:
                timing[i].append(elapsed)
    return [
        dict(name=name, images_s=len(ds) * len(samples) / sum(samples), seconds=samples)
        for name, samples in zip(("original", "improved"), timing, strict=True)
    ]


if __name__ == "__main__":
    print(json.dumps(compare(Path(sys.argv[1]), Path(sys.argv[2]))))
