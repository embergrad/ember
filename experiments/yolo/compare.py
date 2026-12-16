"""Validate matched detector runs and summarize synchronized timings."""

import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

from train import BATCH, MODES, SEED, load


def records(path):
    return [json.loads(row) for row in path.read_text().splitlines()]


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def summarize(folder, mode):
    rows = records(folder / "metrics.jsonl")
    start, end = rows[0], rows[-1]
    require(start["kind"] == "run" and end["kind"] == "end", "Incomplete run")
    cfg = start["config"]
    epochs = start["epochs"]
    require(
        epochs > 1
        and cfg["mode"] == mode
        and cfg["optimizer"] in ("SGD", "Adam")
        and np.isfinite(cfg["lr"])
        and cfg["lr"] > 0
        and cfg["precision"] == "bfloat16"
        and all(
            len(cfg["sources"][name]) == 64
            for name in (
                "train.py",
                "ember_model.py",
                "torch_model.py",
                "data.py",
                "evaluate.py",
            )
        )
        and len(cfg["train_sha256"]) == len(cfg["val_sha256"]) == 64
        and cfg["batch_size"] == BATCH
        and cfg["seed"] == SEED,
        "Invalid configuration",
    )
    require(
        end["step"] == epochs * 64 and end["epoch"] == epochs, "Incomplete training"
    )
    checkpoint, _ = load(folder / "final.npz", cfg["classes"])
    hashes = [r["sha256"] for r in rows if r["kind"] == "checkpoint"]
    require(
        checkpoint == dict(**cfg, epochs=epochs, sha256=checkpoint["sha256"])
        and hashes == [checkpoint["sha256"]]
        and checkpoint["sha256"] != cfg["initial_sha256"],
        "Checkpoint mismatch",
    )
    train, val, test = (
        [r for r in rows if r.get("split") == split]
        for split in ("train", "val", "test")
    )
    require(
        [r["epoch"] for r in train] == list(range(1, epochs + 1)),
        "Missing training epochs",
    )
    require(
        [r["epoch"] for r in val] == sorted({0, 1, epochs, *range(5, epochs + 1, 5)}),
        "Validation cadence mismatch",
    )
    require(
        len(test) == 1
        and test[0]["epoch"] == epochs
        and len(test[0]["test_sha256"]) == 64,
        "Expected one held-out evaluation",
    )
    for r in train + val + test:
        training = r["split"] == "train"
        times = r["step_s" if training else "inference_s"]
        require(
            r["step"] == 64 * r["epoch"]
            and r["samples"] == (8192 if training else 1024)
            and len(times) == r["samples"] // BATCH,
            "Missing steps",
        )
        require(
            np.isfinite(times).all()
            and min(times) > 0
            and sum(times) <= r["elapsed_s"],
            "Invalid timing",
        )
        if training:
            order = np.random.default_rng([SEED, r["epoch"]]).permutation(8192)
            require(
                r["order_sha256"] == hashlib.sha256(order.tobytes()).hexdigest()
                and np.isfinite(r["loss"]),
                "Invalid training order or loss",
            )
        else:
            require(
                0 <= r["map50"] <= 1 and r["ground_truths"] > 0,
                "Invalid detector metric",
            )
    if mode == "torch-compiled-cl":
        require(
            end["unique_graphs"] >= 2
            and not end["graph_breaks"]
            and start["input_stride"] == [49152, 1, 384, 3]
            and train[0]["compile_s"]
            and val[0]["compile_s"],
            "Expected compiled train and inference",
        )
    elif mode == "torch-eager":
        require(start["input_stride"] == [49152, 16384, 128, 1], "Expected NCHW")
    for file in ("logits.npy", "val_logits.npy"):
        scores = np.load(folder / file, allow_pickle=False)
        require(
            scores.shape == (1024, 25, 8, 8)
            and scores.dtype == np.float32
            and np.isfinite(scores).all(),
            "Bad saved logits",
        )
    warm = sum(r["elapsed_s"] for r in train[1:])
    calls = [x for r in train[1:] for x in r["step_s"]]
    forward = [x for r in val[1:] for x in r["inference_s"]]
    gpu = records(folder / "gpu.jsonl")
    ids = {r["uuid"] for r in gpu}
    require(len(ids) == 1 and None not in ids, "Missing or ambiguous telemetry device")
    first, last = (datetime.fromisoformat(r["timestamp"]) for r in (start, end))
    require(
        any(
            first <= datetime.fromisoformat(r["timestamp"]) <= last
            and r.get("gpu_util_pct") is not None
            for r in gpu
        ),
        "Missing GPU samples during training",
    )
    shared = {k: v for k, v in cfg.items() if k != "mode"}
    shared.update(epochs=epochs, device=ids.pop(), test_sha256=test[0]["test_sha256"])
    result = dict(
        mode=mode,
        optimizer=cfg["optimizer"],
        lr=cfg["lr"],
        unique_graphs=end.get("unique_graphs"),
        graph_breaks=end.get("graph_breaks"),
        cudagraph_skips=end.get("cudagraph_skips"),
        wall_s=end["elapsed_s"],
        startup_s=start["startup_s"],
        train_s=warm + train[0]["elapsed_s"],
        first_epoch_s=train[0]["elapsed_s"],
        first_step_s=train[0]["step_s"][0],
        first_inference_s=val[0]["inference_s"][0],
        warm_images_s=(epochs - 1) * 8192 / warm,
        step_ms=np.mean(calls) * 1000,
        inference_ms=np.mean(forward) * 1000,
        inference_images_s=BATCH / np.mean(forward),
        train_compile_s=sum(sum(r["compile_s"]) for r in train),
        inference_compile_s=sum(sum(r["compile_s"]) for r in val),
        loss=[train[0]["loss"], train[-1]["loss"]],
        validation_map50={r["epoch"]: r["map50"] for r in val},
        test_map50=test[0]["map50"],
        precision=test[0]["precision"],
        recall=test[0]["recall"],
        gpu=gpu[0]["name"],
        telemetry_samples=len(gpu),
        sampled_vram_mib=max(
            (r["vram_used_mib"] for r in gpu if r.get("vram_used_mib") is not None),
            default=None,
        ),
    )
    return shared, result


def compare(root):
    runs = [summarize(root / mode, mode) for mode in MODES]
    cfg = runs[0][0]
    info, _ = load(root / "initial.npz", cfg["classes"])
    require(
        info["sha256"] == cfg["initial_sha256"] and info["epochs"] == 0,
        "Invalid initialization",
    )
    require(
        all(shared == cfg for shared, _ in runs), "Run inputs or settings do not match"
    )
    versions = [records(root / mode / "metrics.jsonl")[0] for mode in MODES[1:]]
    require(
        all(versions[0][key] == versions[1][key] for key in ("torch", "cuda", "cudnn")),
        "PyTorch environment mismatch",
    )
    return [result for _, result in runs]


if __name__ == "__main__":
    print(json.dumps(compare(Path(sys.argv[1])), indent=2, allow_nan=False))
