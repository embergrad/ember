"""Validate and time eight fixed-checkpoint inference variants on validation only."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import time

import ember
import numpy as np

from data import Dataset
from quality_inference import prepare
from quality_model import Inference, build_model
from train import digest


def pipeline(model, batch, size=128, classes=20, *, pool_first=True):
    """Two pinned slots sharing frozen parameters. Use as a context manager."""

    def factory(x):
        runner = Inference(
            model, x.shape[0], size, classes, inputs=x, pool_first=pool_first
        )
        return runner.run, runner.scores.numpy

    return ember.data.BatchPipeline(
        batch,
        [((3, size, size), "float32")],
        factory,
        device=model.parameters()[0].device,
    )


def stage(images, destination):
    np.copyto(destination, images)


def runner(stack, model, images, batch, overlap, pool_first):
    if overlap:
        pipe = stack.enter_context(pipeline(model, batch, pool_first=pool_first))
        pipe.prepare(len(images))
        return lambda: [scores for _, scores in pipe.run(images, stage)]
    infer = Inference(model, batch, 128, 20, pool_first=pool_first)
    return lambda: [infer(images[i : i + batch]) for i in range(0, len(images), batch)]


def compare(original, improved, batch):
    ds = Dataset("validation")
    images = np.empty((len(ds), 3, 128, 128), np.float32)
    for i in range(0, len(ds), batch):
        images[i : i + batch] = ds.batch(np.arange(i, i + batch))[0]
    original_model, _ = prepare(original, ds.classes, True)
    selected, _ = prepare(improved, ds.classes, False)
    # Reuse the quality runner without normalization for the original weights.
    control = build_model(bn=False)
    control.load_state_dict(original_model.state_dict())
    models = {"original": control, "improved": selected}
    snapshots = {k: digest(m.state_dict()) for k, m in models.items()}
    from ember_model import Inference as Original

    original_runner = Original(original_model, batch, 128, 20)
    selected_runner = Inference(selected, batch, 128, 20, pool_first=False)
    expected = {
        key: [
            infer(images[i : i + batch]).tobytes() for i in range(0, len(images), batch)
        ]
        for key, infer in (("original", original_runner), ("improved", selected_runner))
    }
    with ExitStack() as stack:
        cases = [
            (key, first, overlap, runner(stack, m, images, batch, overlap, first))
            for key, m in models.items()
            for first in (False, True)
            for overlap in (False, True)
        ]
        times = [[] for _ in cases]
        for r in range(14):
            for i in np.random.default_rng(r).permutation(len(cases)):
                key, _, _, run = cases[i]
                start = time.perf_counter()
                scores = run()
                elapsed = time.perf_counter() - start
                # Check every score after the timed host transfers and drain.
                for actual, ref in zip(scores, expected[key], strict=True):
                    if (
                        actual.shape != (batch, 25, 8, 8)
                        or not np.isfinite(actual).all()
                        or actual.tobytes() != ref
                    ):
                        raise ValueError(f"{key} inference parity failure in case {i}")
                if r >= 2:
                    times[i].append(elapsed)
    if snapshots != {k: digest(m.state_dict()) for k, m in models.items()}:
        raise ValueError("Inference changed the checkpoint")
    return [
        dict(
            model=key,
            sha256=snapshots[key],
            pool_first=first,
            pipeline=overlap,
            batch=batch,
            images_s=len(ds) * len(samples) / sum(samples),
            seconds=samples,
        )
        for (key, first, overlap, _), samples in zip(cases, times, strict=True)
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("improved", type=Path)
    parser.add_argument("--batch", type=int, choices=(64, 128), default=128)
    args = parser.parse_args()
    print(json.dumps(compare(args.original, args.improved, args.batch)))
