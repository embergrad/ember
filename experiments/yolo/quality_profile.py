"""Trace an isolated, matched prefix of the quality detector's first epoch."""

import argparse
from contextlib import ExitStack, contextmanager
import ctypes
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np

from quality_torch_train import read_initial
from quality_train import build, dataset
from train import digest, event, SEED

WARMUP, STEPS = 16, 32


def check(status):
    if status:
        raise RuntimeError(f"Spark collector failed with status {status}")


def timestamp(lib):
    value = ctypes.c_uint64()
    check(lib.cuptiGetTimestamp(ctypes.byref(value)))
    return value.value


@contextmanager
def collector(path, folder):
    lib = ctypes.CDLL(str(path.resolve(strict=True)))
    for name in ("spark_start", "spark_stop", "spark_step_pop", "spark_step_push"):
        fn = getattr(lib, name)
        fn.argtypes = [ctypes.c_uint64] if name == "spark_step_push" else []
        fn.restype = ctypes.c_int32
    os.environ["SPARK_TRACE"] = str((folder / "trace.jsonl").resolve())
    os.environ["SPARK_MEMCPY"] = "1"
    check(lib.spark_start())
    try:
        yield lib
    finally:
        check(lib.spark_stop())


def backend(cfg, initial, shape, stack):
    if cfg["mode"] == "ember":
        import ember
        from quality_model import Batch

        model = build(cfg)
        model.load_state_dict(initial)
        opt = ember.optim.Adam(model.parameters(), lr=cfg["lr"])

        def factory(x, y, w):
            runner = Batch(
                model,
                cfg["batch"],
                cfg["size"],
                20,
                graph=True,
                inputs=(x, y, w),
                optimizer_instance=opt,
                objective=cfg["stage"],
            )
            return runner.run, runner.read

        specs = [(s, "float32") for s in ((3, cfg["size"], cfg["size"]), shape, shape)]
        return ember.data.BatchPipeline(
            cfg["batch"], specs, factory, device="gpu"
        ), model.state_dict

    import torch
    import quality_torch

    # Spark scopes are thread-local. Submit backward on the calling thread
    # only in this diagnostic process, leaving the timing runs unmodified.
    stack.enter_context(torch.autograd.grad_mode.set_multithreading_enabled(False))
    torch.manual_seed(SEED)
    torch.backends.cudnn.allow_tf32 = False
    compiled = cfg["mode"] == "torch-compiled-cl"
    model = quality_torch.build_model(cfg, initial, channels_last=compiled)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    return quality_torch.Pipeline(model, opt, cfg, shape, compiled), model.snapshot


def profile(args):
    folder = args.run_dir
    if set(folder.iterdir()) != {folder / "gpu.jsonl"}:
        raise ValueError("Use quality_profile.sh to attach telemetry")
    info, initial = read_initial(args.init)
    cfg = dict(info["config"], mode=args.mode, profile=True)
    b = cfg["batch"]
    ds = dataset(cfg, "train")
    if (
        cfg["dataset"] != "expanded"
        or cfg["stage"] != "iou"
        or ds.manifest_sha256 != cfg["train_sha256"]
        or len(ds) < b * (WARMUP + STEPS)
    ):
        raise ValueError("Expected matched quality IoU pilot with enough full batches")
    order = np.random.default_rng([SEED, 1]).permutation(len(ds))[
        : b * (WARMUP + STEPS)
    ]
    cfg.update(
        warmup=WARMUP,
        steps=STEPS,
        order_sha256=hashlib.sha256(order.tobytes()).hexdigest(),
    )

    start = time.perf_counter()
    with ExitStack() as stack:
        log = stack.enter_context((folder / "metrics.jsonl").open("x"))
        event(
            log, "run", run_id=folder.name, config=cfg, epochs=1, loader=ds.loader_info
        )
        pipeline, snapshot = backend(cfg, initial, ds.shape, stack)
        pipe = stack.enter_context(pipeline)
        pipe.prepare(len(order))
        if digest(snapshot()) != cfg["initial_sha256"]:
            raise RuntimeError("Checkpoint mapping changed parameters")

        def consume(source, offset, lib=None):
            # One scope comprises the update plus the next upload (if any).
            fills = []

            def fill(items, x, y, w):
                if lib:
                    begin = timestamp(lib)
                ds.fill(items, x, y, w, epoch=1)
                if lib:
                    fills.append((begin, timestamp(lib)))

            it = pipe.run(source, fill)
            try:
                for i in range(len(source) // b):
                    step = offset + i + 1
                    fills.clear()
                    t = time.perf_counter()
                    if lib:
                        begin = timestamp(lib)
                        check(lib.spark_step_push(step))
                    try:
                        items, (loss, logits) = next(it)
                    finally:
                        if lib:
                            check(lib.spark_step_pop())
                            end = timestamp(lib)
                    elapsed = time.perf_counter() - t
                    if not np.isfinite(loss) or not np.isfinite(logits).all():
                        raise FloatingPointError("Nonfinite traced step")
                    if not np.array_equal(items, source[i * b : (i + 1) * b]):
                        raise RuntimeError("Unexpected batch order")
                    event(
                        log,
                        "metric",
                        split="train",
                        epoch=1,
                        step=step,
                        samples=b,
                        elapsed_s=elapsed,
                        loss=loss,
                        traced=lib is not None,
                        call_ns=(begin, end) if lib else None,
                        fill_ns=fills,
                    )
                if next(it, None) is not None:
                    raise RuntimeError("Unexpected additional batches")
            finally:
                it.close()

        consume(order[: WARMUP * b], 0)
        warm = digest(snapshot())
        with collector(args.spark_lib, folder) as lib:
            consume(order[WARMUP * b :], WARMUP, lib)
        if digest(snapshot()) == warm:
            raise RuntimeError("No updates in the measured window")
        summaries = {}
        for name, count in (("trace", "kernels"), ("memcpy", "copies")):
            rows = [
                json.loads(line)
                for line in (folder / f"{name}.jsonl").read_text().splitlines()
            ]
            summary = rows.pop()
            if summary["failed"] or summary["dropped"] or summary[count] != len(rows):
                raise ValueError(f"Incomplete {name}")
            if {r["step_id"] for r in rows} != set(
                range(WARMUP + 1, WARMUP + STEPS + 1)
            ):
                raise ValueError(f"Incomplete {name} step scopes")
            summaries[name] = summary
        event(
            log,
            "end",
            epoch=1,
            step=WARMUP + STEPS,
            elapsed_s=time.perf_counter() - start,
            **summaries,
        )
        print(summaries)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--init", type=Path, required=True)
    p.add_argument(
        "--mode", choices=("ember", "torch-eager", "torch-compiled-cl"), required=True
    )
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--spark-lib", type=Path, required=True)
    profile(p.parse_args())
