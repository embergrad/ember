"""Time a fixed prefix of OI-20 epoch 1 in a fresh process, optionally tracing."""

import argparse
import ctypes
import hashlib
import json
import os
import sys
import threading
from pathlib import Path
from time import perf_counter_ns

import numpy as np

import torch_train
import train
from loader import Dataset
from torch_train import BATCH, LR, SEED, SIZE, digest


def build(backend, initial, config):
    if backend == "ember":
        import ember

        model = train.build_model(SIZE, SEED)
        if digest(model.state_dict()) != digest(initial):
            raise RuntimeError("Exported weights differ from Ember initialization")
        opt = ember.optim.SGD(model.parameters(), lr=LR)
        config.update(
            version=ember.__version__,
            mode="graph",
            extension=Path(ember._ext.__file__).name,
        )
        return train.Batch(model, SIZE, BATCH, opt, graph=True), model

    import torch

    torch.manual_seed(SEED)
    torch.backends.cudnn.allow_tf32 = False
    model, params = torch_train.make_model(initial)
    cl = config["layout"] != "nchw"
    if cl:
        model.to(memory_format=torch.channels_last)
        if digest(params.state_dict()) != digest(initial):
            raise RuntimeError("Layout conversion changed weights")
    batch = torch_train.Batch(model, BATCH, True, "reduce-overhead", channels_last=cl)
    if cl and (
        batch.input_stride != (SIZE * SIZE * 3, 1, SIZE * 3, 3)
        or any(
            not p.is_contiguous(memory_format=torch.channels_last)
            for p in model.parameters()
            if p.ndim == 4
        )
    ):
        raise RuntimeError("Expected channels-last GPU strides")
    config.update(input_stride=batch.input_stride, conv_stride=model[0].weight.stride())
    config.update(version=str(torch.__version__), mode="reduce-overhead")
    return batch, params


def collector(path, backend, destination):
    lib = ctypes.CDLL(str(path.resolve(strict=True)))
    if backend == "ember":
        import ember

        extension = ctypes.CDLL(ember._ext.__file__)
        if (
            ctypes.cast(getattr(extension, "spark_push", None), ctypes.c_void_p).value
            != ctypes.cast(lib.spark_push, ctypes.c_void_p).value
        ):
            raise RuntimeError("Expected Ember linked with this libspark.so")
    for name in ("spark_start", "spark_stop", "spark_step_pop", "spark_step_push"):
        func = getattr(lib, name)
        func.restype = ctypes.c_int32
        func.argtypes = [ctypes.c_uint64] if name == "spark_step_push" else []
    os.environ.pop("SPARK_NAMES", None)
    os.environ["SPARK_TRACE"] = str(destination)
    return lib


def check(status):
    if status:
        raise RuntimeError(f"Spark collector failed with status {status}")


def timestamp(lib):
    value = ctypes.c_uint64()
    check(lib.cuptiGetTimestamp(ctypes.byref(value)))
    return value.value


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=("ember", "torch"), required=True)
    p.add_argument("--init", type=Path, required=True)
    p.add_argument("--root", type=Path, default=train.ROOT)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--spark-lib", type=Path, help="Enable tracing with this library")
    p.add_argument("--warmup", type=int, default=48)
    p.add_argument("--steps", type=int)
    p.add_argument("--layout", choices=("nchw", "cl", "packed"), default="nchw")
    args = p.parse_args()
    if args.backend == "ember" and args.layout != "nchw":
        p.error("Alternate layouts apply to PyTorch only")
    steps = args.steps if args.steps is not None else (32 if args.spark_lib else 256)
    data = Dataset(args.root, "train", SIZE, pilot=False)
    if min(args.warmup, steps) < 1 or (args.warmup + steps) * BATCH > len(data):
        p.error("Use positive warmup and step counts fitting one epoch of full batches")
    folder = args.run_dir
    folder.mkdir(parents=True)
    info, initial = torch_train.read_initial(args.init)
    order = train.order_for_epoch(len(data), SEED, 1)[
        : (args.warmup + steps) * BATCH
    ].reshape(-1, BATCH)
    config = dict(
        backend=args.backend,
        layout=args.layout,
        seed=SEED,
        epoch=1,
        batch_size=BATCH,
        lr=LR,
        image_size=SIZE,
        precision="bfloat16",
        manifest_sha256=data.manifest_sha256,
        initial_sha256=info["sha256"],
        warmup=args.warmup,
        steps=steps,
        traced=bool(args.spark_lib),
        order_sha256=hashlib.sha256(order.tobytes()).hexdigest(),
        prefix_sha256=hashlib.sha256(order[: args.warmup + 32].tobytes()).hexdigest(),
    )
    batch, params = build(args.backend, initial, config)
    lib = (
        collector(args.spark_lib, args.backend, folder / "trace.jsonl")
        if args.spark_lib
        else None
    )

    def load(idx):
        x, y = data.batch(idx)
        if args.layout == "packed":
            # Keep logical NCHW indexing but transfer channels-last storage.
            x = np.ascontiguousarray(x.transpose(0, 2, 3, 1)).transpose(0, 3, 1, 2)
        return x, y

    for idx in order[: args.warmup]:
        batch(*load(idx))
    config["warm_sha256"] = digest(params.state_dict())
    records = []
    predictions = hashlib.sha256()
    worker_replays = []
    if lib:
        check(lib.spark_start())
        if args.backend == "torch":
            # CUPTI step scopes are thread-local. PyTorch submits the compiled
            # backward graph on an autograd worker. Only one batch is in flight.
            import torch

            caller = threading.get_ident()
            replay = torch.cuda.CUDAGraph.replay

            def scoped_replay(graph):
                if threading.get_ident() == caller:
                    return replay(graph)
                check(lib.spark_step_push(step))
                try:
                    worker_replays.append(step)
                    return replay(graph)
                finally:
                    check(lib.spark_step_pop())

            torch.cuda.CUDAGraph.replay = scoped_replay
    try:
        for step in range(args.warmup + 1, len(order) + 1):
            t = perf_counter_ns()
            x, y = load(order[step - 1])
            load_ns = perf_counter_ns() - t
            if lib:
                check(lib.spark_step_push(step))
                begin = timestamp(lib)
            try:
                start = perf_counter_ns()
                loss, pred = batch(x, y)
                call_ns = perf_counter_ns() - start
            finally:
                if lib:
                    end = timestamp(lib)
                    check(lib.spark_step_pop())
            if step <= args.warmup + 32:
                predictions.update(pred.tobytes())
            records.append(
                dict(
                    step=step,
                    load_ns=load_ns,
                    call_ns=call_ns,
                    loss=loss,
                    correct=int((pred == y).sum()),
                )
            )
            if lib:
                records[-1].update(cupti_start_ns=begin, cupti_end_ns=end)
    finally:
        if lib:
            if args.backend == "torch":
                torch.cuda.CUDAGraph.replay = replay
            check(lib.spark_stop())
    config["worker_replays"] = worker_replays
    config["host_stride"] = tuple(s // x.itemsize for s in x.strides)
    config["predictions_first32_sha256"] = predictions.hexdigest()
    config["final_sha256"] = digest(params.state_dict())
    if config["final_sha256"] == config["warm_sha256"]:
        raise RuntimeError("No parameter changes")
    if args.backend == "torch":
        from torch._dynamo.utils import counters

        if "ember" in sys.modules:
            raise RuntimeError("Unexpected Ember import")
        config.update(
            unique_graphs=counters["stats"]["unique_graphs"],
            graph_breaks=sum(counters["graph_break"].values()),
            cudagraph_skips=counters["inductor"]["cudagraph_skips"],
        )
    (folder / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    with (folder / "steps.jsonl").open("x") as out:
        for row in records:
            print(json.dumps(row, allow_nan=False), file=out)
    print(
        folder,
        {
            k: float(np.median([r[k] for r in records])) / 1e6
            for k in ("load_ns", "call_ns")
        },
    )
    if lib:
        rows = list(map(json.loads, (folder / "trace.jsonl").read_text().splitlines()))
        summary = rows.pop()
        print(summary)
        windows = {r["step"]: r for r in records}
        if (
            summary["failed"]
            or summary["dropped"]
            or summary["kernels"] != len(rows)
            or {r["step_id"] for r in rows} != {r["step"] for r in records}
            or any(
                not windows[r["step_id"]]["cupti_start_ns"]
                <= r["start_ns"]
                <= r["end_ns"]
                <= windows[r["step_id"]]["cupti_end_ns"]
                for r in rows
            )
        ):
            raise RuntimeError("Incomplete Spark trace")


if __name__ == "__main__":
    main()
