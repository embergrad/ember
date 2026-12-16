"""Validate and compare completed 25-epoch OI-20 runs without importing either framework."""

import argparse
from datetime import datetime
import json
import math
from pathlib import Path
from statistics import median

COMPILED = ("compiled", "reduce-overhead", "max-autotune", "reduce-overhead-cl")
TORCH_MODES = ("eager", *COMPILED, "cuda-graph")
EPOCHS = 25
STEPS = math.ceil(50000 / 128)
FIXED = {
    "dataset": "OI-20",
    "model": "rgb-cnn-16-32-64-128",
    "image_size": 128,
    "batch_size": 128,
    "train_samples": 50000,
    "val_samples": 5000,
    "optimizer": "SGD",
    "precision": "bfloat16",
    "partial_batch_lr": "proportional",
}
MATCH = (
    *FIXED,
    "classes",
    "lr",
    "seed",
    "manifest_sha256",
    "validation_sha256",
    "numpy",
)


def require(ok, text):
    if not ok:
        raise ValueError(text)


def read(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def elapsed(record):
    seconds = record["elapsed_s"]
    require(math.isfinite(seconds) and seconds > 0, "Invalid elapsed time")
    return seconds


def metric(event, epoch, split):
    count = 50000 if split == "train" else 5000
    require(
        (event["kind"], event["epoch"], event["step"], event["split"], event["samples"])
        == ("metric", epoch, epoch * STEPS, split, count),
        f"Unexpected {split} record at epoch {epoch}",
    )
    require(
        math.isfinite(event["loss"]) and 0 <= event["accuracy"] <= 1,
        "Invalid quality metric",
    )
    require(
        math.isclose(count / elapsed(event), event["samples_per_s"], rel_tol=1e-6),
        "Invalid throughput",
    )
    require(0 <= event["load_s"] <= event["elapsed_s"], "Invalid data-loading time")
    matrix = event["confusion"]
    require(
        len(matrix) == 20
        and all(len(row) == 20 for row in matrix)
        and sum(map(sum, matrix)) == count
        and math.isclose(
            sum(row[i] for i, row in enumerate(matrix)) / count, event["accuracy"]
        ),
        f"Confusion matrix disagrees with {split} accuracy",
    )


def check_ember_upload(sync_binary, pipeline_run):
    """Current uploads share a binary. Archived runs used a private bridge."""
    same = pipeline_run["extension_sha256"] == sync_binary
    if "upload_api" in pipeline_run:
        require(
            pipeline_run["upload_api"] == "ember.data.BatchPipeline",
            "Unknown upload API",
        )
        require(same, "Expected the same Ember extension for batch pipeline and sync")
    else:
        require(not same, "Expected separate extension binaries for the legacy bridge")


def read_run(path, test=False, *, pipeline=False):
    events = read(path / "metrics.jsonl")
    require(
        not events
        or events[0].get("upload_protocol", "sync")
        == ("pinned-double-buffer" if pipeline else "sync"),
        "Expected pinned-double-buffer training"
        if pipeline
        else "Overlapped staging is incompatible with synchronous time accounting",
    )
    require(
        len(events) == (3 if test else 2 + 3 * EPOCHS),
        f"Incomplete or unexpected event count in {path}",
    )
    first, end = events[0], events[-1]
    require(
        pipeline or "upload_api" not in first, "Upload API marker on synchronous run"
    )
    require(
        first["kind"] == "run" and first["schema"] == 1 and end["kind"] == "end",
        "Missing run boundaries",
    )
    require(
        first["epochs"] == end["epoch"] == EPOCHS and end["step"] == EPOCHS * STEPS,
        "Incomplete run",
    )
    start = EPOCHS if test else 0
    require(
        first["step"] == start * STEPS and first["resumed_epoch"] == start,
        "Unexpected resume point",
    )
    require(
        not first.get("trace_steps") and not (path / "trace.jsonl").exists(),
        "Traced runs cannot be compared",
    )
    require(0 <= first["startup_s"] <= elapsed(end), "Invalid startup")
    return events


def device(path, start, end):
    file = path / "gpu.jsonl"
    if not file.exists():
        return None, None
    rows = [
        r
        for r in read(file)
        if datetime.fromisoformat(start)
        <= datetime.fromisoformat(r["timestamp"])
        <= datetime.fromisoformat(end)
    ]
    ids = {r["uuid"] for r in rows if r.get("uuid")}
    require(len(ids) <= 1, "Cannot attribute multi-GPU telemetry")
    return next(iter(ids), None), len(rows)


def validate_execution(config, startup, end, *, pipeline=False):
    """Check execution evidence without counting setup a second time."""
    mode = config["mode"]
    if pipeline and mode in TORCH_MODES:
        batches, tail = divmod(FIXED["train_samples"], FIXED["batch_size"])
        require(
            end.get("slot_steps")
            == [EPOCHS * ((batches + 1) // 2), EPOCHS * (batches // 2)]
            and end.get("tail_steps") == EPOCHS * bool(tail),
            "Missing double-buffered Torch steps or eager tails",
        )
    if mode == "reduce-overhead-cl":
        require(
            config.get("host_layout") == "NCHW"
            and config.get("gpu_layout") == "channels_last"
            and config.get("input_stride") == [49152, 1, 384, 3],
            "Expected NCHW host and channels-last GPU input strides",
        )
    if mode in COMPILED:
        require(
            end.get("unique_graphs", 0) > 0 and end.get("graph_breaks") == 0,
            "Missing compiled graph or Dynamo breaks",
        )
        require(
            end.get("compile_events", 0) > 0
            and 0 < end.get("compile_s", 0) <= end["elapsed_s"],
            "Invalid Dynamo callback measurements",
        )
        # The original default-mode run predates logging this field.
        if mode != "compiled" or "cudagraph_skips" in end:
            skips = end.get("cudagraph_skips")
            require(
                type(skips) is int and skips >= 0,
                "Missing or invalid Inductor CUDA graph skip count",
            )
    elif mode == "cuda-graph":
        expected = EPOCHS * (FIXED["train_samples"] // FIXED["batch_size"])
        require(
            end.get("graph_replays") == expected,
            f"Expected {expected} manual CUDA graph replays",
        )
        require(
            end.get("warmup_steps") == (6 if pipeline else 3)
            and 0 < end.get("capture_s", 0) <= startup,
            "Invalid GPU capture setup",
        )
        require(
            end.get("restored_initial_sha256") == config["initial_sha256"],
            "GPU capture changed the initial weights",
        )


def summarize(train_dir, test_dir, *, pipeline=False):
    rows = read_run(train_dir, pipeline=pipeline)
    test_rows = read_run(test_dir, True)
    first, end = rows[0], rows[-1]
    config = first["config"]
    validate_execution(config, first["startup_s"], end, pipeline=pipeline)
    require(
        config == test_rows[0]["config"], "Test configuration differs from training"
    )
    for key, value in FIXED.items():
        require(config[key] == value, f"Unexpected {key}")
    require(len(set(config["classes"])) == 20, "Expected 20 classes")
    train, val, saves = rows[1:-1:3], rows[2:-1:3], rows[3:-1:3]
    for i, (t, v, c) in enumerate(zip(train, val, saves), 1):
        metric(t, i, "train")
        metric(v, i, "val")
        require(
            (c["kind"], c["step"], c["epoch"]) == ("checkpoint", i * STEPS, i),
            "Unexpected checkpoint",
        )
    test = test_rows[1]
    metric(test, EPOCHS, "test")
    epoch_s = [
        elapsed(t) + elapsed(v) + elapsed(c) for t, v, c in zip(train, val, saves)
    ]
    require(
        sum(epoch_s) + first["startup_s"] <= elapsed(end) + 1e-5,
        "Logged phases exceed total time",
    )
    best = max(val, key=lambda v: v["accuracy"])
    warm_train = sum(elapsed(t) for t in train[1:])
    gpu, samples = device(train_dir, first["timestamp"], end["timestamp"])
    summary = dict(
        graph_replays=end.get("graph_replays"),
        cudagraph_skips=end.get("cudagraph_skips"),
        capture_s=end.get("capture_s"),
        warmup_steps=end.get("warmup_steps"),
        compile_s=end.get("compile_s"),
        compile_events=end.get("compile_events"),
        first_step_s=train[0].get("first_step_s"),
        unique_graphs=end.get("unique_graphs"),
        graph_breaks=end.get("graph_breaks"),
        train_id=first["run_id"],
        test_id=test_rows[0]["run_id"],
        startup_s=first["startup_s"],
        wall_s=elapsed(end),
        first_epoch_s=epoch_s[0],
        first_train_load_s=None if pipeline else train[0]["load_s"],
        warm_train_load_s=None if pipeline else sum(t["load_s"] for t in train[1:]),
        warm_total_s=sum(epoch_s[1:]),
        warm_median_s=median(epoch_s[1:]),
        warm_train_s=warm_train,
        warm_val_s=sum(map(elapsed, val[1:])),
        warm_checkpoint_s=sum(map(elapsed, saves[1:])),
        warm_train_images_s=50000 * (EPOCHS - 1) / warm_train,
        final_train=train[-1]["accuracy"],
        best_val=best["accuracy"],
        best_epoch=best["epoch"],
        final_val=val[-1]["accuracy"],
        test=test["accuracy"],
        test_loss=test["loss"],
        gpu_samples=samples,
    )
    return config, test["manifest_sha256"], gpu, summary


def compare(pairs):
    results = {}
    baseline = None
    gpu_ids = set()
    torch_keys = set()
    for i, paths in enumerate(pairs):
        config, test_hash, gpu, summary = summarize(*paths)
        if gpu:
            gpu_ids.add(gpu)
        if i == 0:
            require(config["mode"] == "graph", "Expected Ember graph mode")
            baseline = config, test_hash
            framework = "Ember " + config["ember"]
        else:
            require(config["framework"] == "pytorch", "Expected PyTorch run")
            for key in MATCH:
                require(config[key] == baseline[0][key], f"Mismatch in {key}")
            require(test_hash == baseline[1], "Different test manifest")
            require(
                config["source_ember"] == baseline[0]["ember"],
                "Initialization source differs",
            )
            require(config["mode"] in TORCH_MODES, "Unexpected PyTorch mode")
            torch_keys.add((config["torch"], config["initial_sha256"]))
            framework = "PyTorch " + config["torch"]
        label = f"{framework} {config['mode']}"
        require(label not in results, f"Duplicate {label}")
        results[label] = summary
    for result in results.values():
        reference = next(iter(results.values()))
        result["wall_relative_to_ember"] = result["wall_s"] / reference["wall_s"]
        result["warm_relative_to_ember"] = (
            result["warm_total_s"] / reference["warm_total_s"]
        )
    require(len(gpu_ids) <= 1, "Different GPU identities")
    require(len(torch_keys) <= 1, "Different PyTorch builds or initializations")
    return results


def markdown(results):
    print("| Measure | " + " | ".join(results) + " |")
    print("| --- |" + " ---: |" * len(results))
    for label, key, style in [
        ("End-to-end training (s)", "wall_s", ".3f"),
        ("Startup (s)", "startup_s", ".3f"),
        ("CUDA graph setup within startup (s)", "capture_s", ".3f"),
        ("Warmup updates before restoration", "warmup_steps", "d"),
        ("First epoch (s)", "first_epoch_s", ".3f"),
        ("Epoch 1 train loading (s)", "first_train_load_s", ".3f"),
        ("Warm train loading (s)", "warm_train_load_s", ".3f"),
        ("Epochs 2–25 (s)", "warm_total_s", ".3f"),
        ("Median warm epoch (s)", "warm_median_s", ".3f"),
        ("Warm training (s)", "warm_train_s", ".3f"),
        ("Warm validation (s)", "warm_val_s", ".3f"),
        ("Warm checkpoints (s)", "warm_checkpoint_s", ".3f"),
        ("Warm training crops/s", "warm_train_images_s", ",.0f"),
        ("First full training step (s)", "first_step_s", ".4f"),
        ("Dynamo callback time (s)", "compile_s", ".3f"),
        ("Dynamo compile events", "compile_events", "d"),
        ("Dynamo unique graphs", "unique_graphs", "d"),
        ("Manual graph replays", "graph_replays", "d"),
        ("Inductor CUDA graph skips", "cudagraph_skips", "d"),
        ("Dynamo graph breaks", "graph_breaks", "d"),
        ("End-to-end time / Ember", "wall_relative_to_ember", ".3f"),
        ("Warm time / Ember", "warm_relative_to_ember", ".3f"),
        ("Final train accuracy", "final_train", ".2%"),
        ("Best validation accuracy", "best_val", ".2%"),
        ("Best epoch", "best_epoch", "d"),
        ("Final validation accuracy", "final_val", ".2%"),
        ("Final test accuracy", "test", ".2%"),
        ("Final test cross-entropy", "test_loss", ".4f"),
    ]:
        if any(result[key] is not None for result in results.values()):
            print(
                f"| {label} | "
                + " | ".join(
                    format(result[key], style) if result[key] is not None else "—"
                    for result in results.values()
                )
                + " |"
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ember_train", type=Path)
    parser.add_argument("ember_test", type=Path)
    parser.add_argument(
        "--torch",
        action="append",
        type=Path,
        nargs=2,
        metavar=("TRAIN", "TEST"),
        default=[],
    )
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    try:
        results = compare([(args.ember_train, args.ember_test), *args.torch])
    except (ValueError, TypeError, KeyError, OSError) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(results, indent=2, allow_nan=False))
    else:
        markdown(results)


if __name__ == "__main__":
    main()
