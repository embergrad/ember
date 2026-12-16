"""Trace OI-20 image uploads against preceding graph execution, or time a control."""

import argparse
import ctypes
import hashlib
import json
import os
from contextlib import ExitStack
from pathlib import Path

import torch_train
import train
from compare import read, require
from loader import Dataset
from profile_steps import check, timestamp
from torch_train import BATCH, LR, SEED, SIZE, digest

WARMUP, STEPS = 48, 32
IMAGE = BATCH * 3 * SIZE * SIZE * 4
SCORE = BATCH * train.CLASSES * 4


def union(records):
    """Merge even same-stream CUPTI intervals before counting elapsed coverage."""
    spans = []
    for r in sorted(records, key=lambda x: x["start_ns"]):
        start, end = r["start_ns"], r["end_ns"]
        if spans and start <= spans[-1][1]:
            spans[-1][1] = max(spans[-1][1], end)
        else:
            spans.append([start, end])
    return spans


def duration(records):
    return sum(b - a for a, b in union(records))


def intersection(left, right):
    a, b = union(left), union(right)
    return sum(max(0, min(y, t) - max(x, s)) for x, y in a for s, t in b)


def activities(path, key, start, end):
    records = read(path)
    stats = records.pop()
    require(
        stats["kind"] == "summary"
        and not stats["failed"]
        and not stats["dropped"]
        and stats[key] == len(records) > 0,
        f"Incomplete {key} in {path}",
    )
    require(
        all(
            start <= r["start_ns"] < r["end_ns"] <= end and r["device"] == 0
            for r in records
        ),
        "Unexpected activity outside window or device",
    )
    return sorted(records, key=lambda r: r["start_ns"])


def analyze(kernels, copies, pipeline):
    uploads = [c for c in copies if c["direction"] == "H2D"]
    images = [c for c in uploads if c["bytes"] == IMAGE]
    reads = [c for c in copies if c["direction"] == "D2H"]
    scores = [c for c in reads if c["bytes"] == SCORE]
    require(
        len(images) == len(scores) == STEPS,
        "Expected one image and score copy per step",
    )
    streams = {c["stream"] for c in images} if pipeline else set()
    graphs = [k for k in kernels if k["graph_id"] and k["stream"] not in streams]
    require(
        graphs and not any(k["graph_id"] and k["stream"] in streams for k in kernels),
        "Expected graph work outside the upload stream",
    )
    spans = union(graphs)
    labels = [r for r in uploads if r["bytes"] in (BATCH * 4, BATCH * 8)]
    input_kernels = []
    if len(labels) == STEPS:
        for image, label in zip(images, labels):
            input_kernels.extend(
                k
                for k in kernels
                if k["stream"] == image["stream"]
                and not k["graph_id"]
                and image["end_ns"] <= k["start_ns"] < label["start_ns"]
            )
    overlap = []
    for i, image in enumerate(images):
        start, end = image["start_ns"], image["end_ns"]
        # Every step ends with a blocking scores read. Work for batch i cannot
        # run before that read of i-1, and its own upload must finish first.
        left = scores[i - 2]["end_ns"] if i >= 2 else 0
        right = scores[i - 1]["start_ns"] if i else 0
        require(
            start >= left and end <= scores[i]["start_ns"], "Unexpected upload order"
        )
        previous = sum(
            max(0, min(b, end, right) - max(a, start, left)) for a, b in spans
        )
        total = sum(max(0, min(b, end) - max(a, start)) for a, b in spans)
        require(previous == total, "Image overlaps work outside the preceding step")
        overlap.append(previous)

    def ms(rows):
        return duration(rows) / STEPS / 1e6

    return dict(
        kernels=len(kernels),
        copies=len(copies),
        dropped=0,
        kernel_ms=ms(kernels),
        graph_ms=ms(graphs),
        between_inputs_ms=ms(input_kernels),
        between_inputs_count=len(input_kernels),
        layout_graph_overlap_ms=intersection(input_kernels, graphs) / STEPS / 1e6,
        image_readback_overlap_ms=intersection(images, reads) / STEPS / 1e6,
        label_bytes=sorted({c["bytes"] for c in labels}),
        upload_stream_kernel_ms=ms([k for k in kernels if k["stream"] in streams]),
        image_ms=ms(images),
        h2d_ms=ms(uploads),
        d2h_ms=ms(reads),
        d2d_ms=ms([c for c in copies if c["direction"] == "D2D"]),
        overlap_ms=sum(overlap) / STEPS / 1e6,
        overlapped=sum(v > 0 for v in overlap),
        eligible_pct=100 * sum(overlap) / duration(images[1:]),
        image_memory_kinds=sorted({c["src_kind"] for c in images}),
    )


def setup(args, stack, config):
    info, initial = torch_train.read_initial(args.init)
    config["initial_sha256"] = info["sha256"]
    pipe = None
    if args.mode == "ember":
        import ember
        from pipeline import Pipeline, pinned_inputs

        model = train.build_model(SIZE, SEED)
        require(digest(model.state_dict()) == info["sha256"], "Wrong Ember weights")
        config.update(
            version=ember.__version__,
            extension_sha256=hashlib.sha256(
                Path(ember._ext.__file__).read_bytes()
            ).hexdigest(),
        )

        def capture():
            return train.Batch(
                model,
                SIZE,
                BATCH,
                ember.optim.SGD(model.parameters(), lr=LR),
                graph=True,
            )

        batches = {BATCH: capture()}
        if args.pipeline:
            alternate = capture()
            alternate.loss.item()
            buffers = stack.enter_context(pinned_inputs(BATCH, SIZE))
            pipe = Pipeline(buffers, alternate, ember._ext._oi20_upload)
        return model, batches, pipe

    import torch

    torch.manual_seed(SEED)
    torch.backends.cudnn.allow_tf32 = False
    model, params = torch_train.make_model(initial)
    cl = args.mode == "reduce-overhead-cl"
    if cl:
        model.to(memory_format=torch.channels_last)
    batches = {
        BATCH: torch_train.Batch(model, BATCH, True, args.mode, channels_last=cl)
    }
    if args.pipeline:
        pipe = stack.enter_context(
            torch_train.training_pipeline(model, batches, args.mode)
        )
    require(
        digest(params.state_dict()) == info["sha256"], "Setup changed Torch parameters"
    )
    config.update(
        version=str(torch.__version__), input_stride=batches[BATCH].input_stride
    )
    return params, batches, pipe


def main(args):
    folder = args.run_dir
    folder.mkdir(parents=True)
    data = Dataset(args.root, "train", SIZE, pilot=False)
    order = train.order_for_epoch(len(data), SEED, 1)[: (WARMUP + STEPS) * BATCH]
    config = dict(
        seed=SEED,
        epoch=1,
        mode=args.mode,
        pipeline=args.pipeline,
        batch_size=BATCH,
        lr=LR,
        image_size=SIZE,
        precision="bfloat16",
        manifest_sha256=data.manifest_sha256,
        order_sha256=hashlib.sha256(order.tobytes()).hexdigest(),
        warmup=WARMUP,
        steps=STEPS,
        traced=bool(args.spark_lib),
    )
    with ExitStack() as stack:
        params, batches, pipe = setup(args, stack, config)

        def split(indices):
            return train.run_split(data, indices, batches, BATCH, pipeline=pipe)

        split(order[: WARMUP * BATCH])
        config["warm_sha256"] = digest(params.state_dict())
        if args.spark_lib:
            lib = ctypes.CDLL(str(args.spark_lib.resolve(strict=True)))
            os.environ["SPARK_TRACE"] = str(folder / "trace.jsonl")
            os.environ["SPARK_MEMCPY"] = "1"
            check(lib.spark_start())
        try:
            if args.spark_lib:
                start = timestamp(lib)
            metrics = split(order[WARMUP * BATCH :])
            if args.spark_lib:
                end = timestamp(lib)
        finally:
            if args.spark_lib:
                check(lib.spark_stop())
        config["final_sha256"] = digest(params.state_dict())
        if args.mode == "reduce-overhead-cl":
            from torch._dynamo.utils import counters

            config.update(
                unique_graphs=counters["stats"]["unique_graphs"],
                graph_breaks=sum(counters["graph_break"].values()),
                cudagraph_skips=counters["inductor"]["cudagraph_skips"],
            )
        require(config["final_sha256"] != config["warm_sha256"], "No optimizer updates")
        config.update(
            loss=metrics["loss"],
            accuracy=metrics["accuracy"],
            confusion=metrics["confusion"],
        )
        if args.spark_lib:
            config["activities"] = analyze(
                activities(folder / "trace.jsonl", "kernels", start, end),
                activities(folder / "memcpy.jsonl", "copies", start, end),
                args.pipeline,
            )
        else:
            config["control_ms"] = metrics["elapsed_s"] * 1e3 / STEPS
    (folder / "config.json").write_text(
        json.dumps(config, indent=2, allow_nan=False) + "\n"
    )
    print(folder, config.get("activities", config.get("control_ms")))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=train.ROOT)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--init", type=Path, required=True)
    p.add_argument(
        "--mode", choices=("ember", "cuda-graph", "reduce-overhead-cl"), required=True
    )
    p.add_argument("--pipeline", action="store_true")
    p.add_argument("--spark-lib", type=Path, help="Omit for an untraced control")
    main(p.parse_args())
