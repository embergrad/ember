"""Verify an entire shuffled OI-20 epoch, comparing every output bit."""

import argparse
from copy import copy
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from quality_data import Dataset
from train import event, SEED


def verify(folder):
    start = time.perf_counter()
    ds = Dataset(
        "train",
        size=160,
        seed=SEED,
        augment=True,
        geometric=True,
        multiscale=True,
        assignment=True,
    )
    if ds.loader_info["backend"] != "native":
        raise ValueError("Set OI_LOADER_LIB to a local build of loader.cpp")
    reference = copy(ds)
    reference._loader = None
    order = np.random.default_rng([SEED, 1]).permutation(len(ds))
    batch = 64
    shapes = [(3, ds.size, ds.size), ds.shape, ds.shape]
    buffers = [
        [np.empty((batch, *shape), np.float32) for shape in shapes] for _ in range(2)
    ]
    elapsed = [0.0, 0.0]
    digests = [hashlib.sha256() for _ in shapes]
    byte_count = 0
    with (folder / "metrics.jsonl").open("x") as log:
        event(
            log,
            "run",
            run_id=folder.name,
            epochs=1,
            loader=ds.loader_info,
            config=dict(
                model="CPU loader parity",
                dataset="OI-20",
                batch=batch,
                size=ds.size,
                seed=SEED,
                train_sha256=ds.manifest_sha256,
                order_sha256=hashlib.sha256(order).hexdigest(),
                augment=True,
                geometry=True,
                multiscale=True,
                assignment=True,
            ),
        )
        for step, i in enumerate(range(0, len(order), batch), 1):
            ids = order[i : i + batch]
            n = len(ids)
            slots = [[v[:n] for v in group] for group in buffers]
            times = [0.0, 0.0]
            for mode in [0, 1] if step % 2 else [1, 0]:
                t = time.perf_counter()
                (reference, ds)[mode].fill(ids, *slots[mode], epoch=1)
                times[mode] = time.perf_counter() - t
                elapsed[mode] += times[mode]
            for key, ref, got, digest in zip(
                ("pixels", "targets", "weights"), *slots, digests, strict=True
            ):
                if not np.array_equal(ref.view(np.uint32), got.view(np.uint32)):
                    event(log, "mismatch", step=step, output=key)
                    raise AssertionError(f"{key} mismatch in batch {step}")
                digest.update(got)
                byte_count += got.nbytes
            event(
                log,
                "parity",
                step=step,
                epoch=1,
                samples=n,
                verified=n,
                samples_per_s=n / times[1],
                reference_per_s=n / times[0],
                native_s=times[1],
                reference_s=times[0],
            )
        summary = dict(
            epoch=1,
            step=step,
            samples=len(ds),
            verified=len(ds),
            tail=n,
            verified_bytes=byte_count,
            samples_per_s=len(ds) / elapsed[1],
            reference_per_s=len(ds) / elapsed[0],
            native_s=elapsed[1],
            reference_s=elapsed[0],
            output_sha256=[d.hexdigest() for d in digests],
        )
        event(log, "metric", split="train", elapsed_s=elapsed[1], **summary)
        ds.close()
        event(log, "end", elapsed_s=time.perf_counter() - start, **summary)
        print(summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, required=True)
    args = p.parse_args()
    sampler = Path(os.environ["SPARK_ROOT"]) / "telemetry/sample.py"
    args.run_dir.mkdir(parents=True)
    with (args.run_dir / "gpu.jsonl").open("x") as out:
        proc = subprocess.Popen(
            [sys.executable, str(sampler), "--count", "0", "--interval", "0.25"],
            stdout=out,
        )
        try:
            verify(args.run_dir)
        finally:
            proc.terminate()
            proc.wait()
