"""Measure CPU batch preparation independently, with Spark telemetry."""

import argparse
from collections import Counter
from contextlib import ExitStack
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch

import numpy as np

import quality_data
from quality_torch_train import read_initial
from quality_train import dataset
from train import event, SEED


def timed(fn, name, timers):
    def call(*args, **kw):
        start = time.perf_counter()
        out = fn(*args, **kw)
        timers[name] += time.perf_counter() - start
        return out

    return call


def breakdown(ds, indices, slots):
    timers = Counter()

    class TimedNumpy:
        def __getattr__(self, key):
            fn = getattr(np, key)
            return (
                timed(fn, key, timers) if key in ("take", "multiply", "minimum") else fn
            )

    with ExitStack() as stack:
        stack.enter_context(patch.object(quality_data, "np", TimedNumpy()))
        for name in ("transform", "sparse"):
            stack.enter_context(
                patch.object(
                    quality_data, name, timed(getattr(quality_data, name), name, timers)
                )
            )
        start = time.perf_counter()
        for i, batch in enumerate(indices):
            ds.fill(batch, *slots[i % 2], epoch=1)
        total = time.perf_counter() - start
    # np.take runs inside the geometric transformation.
    timers["transform"] -= timers["take"]
    timers["other"] = total - sum(timers.values())
    return {f"{k}_ms": 1e3 * v / len(indices) for k, v in timers.items()}


def measure(folder, path):
    info, _ = read_initial(path)
    cfg = dict(
        info["config"],
        mode="cpu-loader",
        workers=os.environ.get("OI_LOADER_WORKERS"),
        native=bool(os.environ.get("OI_LOADER_LIB")),
    )
    b = cfg["batch"]
    with (folder / "metrics.jsonl").open("x") as log:
        ds = dataset(cfg, "train")
        event(
            log, "run", run_id=folder.name, config=cfg, epochs=3, loader=ds.loader_info
        )
        if ds.manifest_sha256 != cfg["train_sha256"] or len(ds) % b:
            raise ValueError("Expected matched full batches")
        specs = [(3, cfg["size"], cfg["size"]), ds.shape, ds.shape]
        slots = [[np.empty((b, *s), np.float32) for s in specs] for _ in range(2)]
        order = np.random.default_rng([SEED, 1]).permutation(len(ds)).reshape(-1, b)
        for i, items in enumerate(order[:8]):
            ds.fill(items, *slots[i % 2], epoch=1)
        if not cfg["native"]:
            parts = breakdown(ds, order[:32], slots)
            print(parts, flush=True)
            event(log, "breakdown", step=0, **parts)
        durations = []
        for epoch in range(1, 4):
            order = (
                np.random.default_rng([SEED, epoch]).permutation(len(ds)).reshape(-1, b)
            )
            start = time.perf_counter()
            for i, items in enumerate(order):
                ds.fill(items, *slots[i % 2], epoch=epoch)
            elapsed = time.perf_counter() - start
            durations.append(elapsed)
            checksum = hashlib.sha256()
            for slot in slots:
                for a in slot:
                    checksum.update(a)
            event(
                log,
                "metric",
                split="train",
                epoch=epoch,
                step=epoch * len(order),
                samples=len(ds),
                elapsed_s=elapsed,
                last_two_sha256=checksum.hexdigest(),
                stage_s=elapsed,
                images_s=len(ds) / elapsed,
            )
        mean_ms = 1e3 * sum(durations) / (3 * len(order))
        print("mean ms/batch", mean_ms)
        event(
            log,
            "end",
            epoch=3,
            step=3 * len(order),
            elapsed_s=sum(durations),
            mean_batch_ms=mean_ms,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--init", type=Path, required=True)
    p.add_argument("--run-dir", type=Path, required=True)
    a = p.parse_args()
    sample = Path(os.environ["SPARK_ROOT"]) / "telemetry/sample.py"
    a.run_dir.mkdir(parents=True)
    with (a.run_dir / "gpu.jsonl").open("x") as output:
        proc = subprocess.Popen(
            [sys.executable, str(sample), "--count", "0", "--interval", "0.25"],
            stdout=output,
        )
        try:
            measure(a.run_dir, a.init)
        finally:
            proc.terminate()
            proc.wait()
