"""Run one side of the README GPU comparison with the published settings."""

import argparse
import hashlib
import json
import os
import time
from contextlib import nullcontext
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import train_gpu as bench
from optim import spark_run as spark

SEED = 42
MODELS = {"mnist": "mlp", "sd19": "cnn"}


def measure(run, args, mode):
    side, batch, channels, hidden, lr = bench.MODELS[args.dataset, MODELS[args.dataset]]
    shape = (batch, 1, side, side) if channels else (batch, side * side)
    folder = bench.DATA / args.dataset
    mean, std = np.load(folder / "stats.npy") if channels else (0.1307, 0.3081)
    scale, shift = np.float32(1 / (255 * std)), np.float32(-mean / std)
    is_ember = args.backend == "ember"

    def load(split, count):
        x = np.load(folder / f"{split}_images.npy").reshape(count, *shape[1:])
        y = np.load(folder / f"{split}_labels.npy").astype(
            np.int32 if is_ember else np.int64
        )
        if (
            x.dtype != np.uint8
            or y.shape != (count,)
            or not 0 <= y.min() <= y.max() <= 9
        ):
            raise ValueError(
                f"Expected {count} uint8 images and digit labels for {split}"
            )
        return x, y

    images, labels = load("train", 60000)
    test, targets = load("test", 10000)
    steps = len(labels) // batch
    samples = steps * batch

    def setup():
        fn = bench.ember_steps if is_ember else bench.torch_steps
        return fn(
            SimpleNamespace(precision="fp32", mode=mode),
            shape,
            (side, channels, hidden, lr),
        )

    # Discard warmup updates, including any optimizer and graph state.
    train, predict, _, compilation = setup()
    for i in range(3):
        rows = slice(i * batch, (i + 1) * batch)
        train(images[rows] * scale + shift, labels[rows])
    if compilation:
        run.log("warmup", **compilation)
    del train, predict
    train, predict, _, compilation = setup()
    # Reading predictions back waits for setup before the first timed batch.
    predict(test[:batch] * scale + shift)
    rng = np.random.default_rng(SEED)
    training = 0.0
    for epoch in range(1, args.epochs + 1):
        order = rng.permutation(len(labels))[:samples].reshape(steps, batch)
        total = 0.0
        start = time.perf_counter()
        for i, idx in enumerate(order):
            total += train(images[idx] * scale + shift, labels[idx])
            if not i:
                first = total
        seconds = time.perf_counter() - start
        training += seconds
        run.progress = dict(epoch=epoch, step=epoch * steps)
        run.log(
            "metric",
            **run.progress,
            split="train",
            samples=samples,
            samples_per_s=samples / seconds,
            elapsed_s=seconds,
            loss=total / steps,
            lr=lr,
            first_loss=first,
            compile_seconds=compilation["seconds"] if compilation else 0,
            order_sha256=hashlib.sha256(order.tobytes()).hexdigest(),
        )
        start = time.perf_counter()
        correct = 0
        for offset in range(0, len(targets), batch):
            rows = slice(offset, offset + batch)
            correct += int((predict(test[rows] * scale + shift) == targets[rows]).sum())
        elapsed = time.perf_counter() - start
        accuracy = correct / len(targets)
        run.log(
            "metric",
            **run.progress,
            split="test",
            samples=len(targets),
            samples_per_s=len(targets) / elapsed,
            elapsed_s=elapsed,
            accuracy=accuracy,
        )
        print(
            f"Epoch {epoch}: {seconds:.3f} s, training loss {total / steps:.6f}, "
            f"test accuracy {accuracy:.2%}",
            flush=True,
        )
    print(f"Training: {training / args.epochs:.3f} s/epoch, {training:.2f} s total")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=MODELS)
    parser.add_argument("backend", choices=["ember", "torch"])
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--runs", type=Path, default=Path("build/runs"))
    parser.add_argument("--spark", type=Path, help="Spark checkout for GPU telemetry")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("Use a positive epoch count")
    folder = bench.DATA / args.dataset
    if not (folder / "train_images.npy").is_file():
        parser.error(f"Run make {args.dataset}-data first")

    model = MODELS[args.dataset]
    side, batch, channels, hidden, lr = bench.MODELS[args.dataset, model]
    files = {p.name: spark.sha256(p) for p in sorted(folder.glob("*.npy"))}
    config = dict(
        model=model,
        device="gpu",
        precision="fp32",
        warmup=3,
        synchronization="per-step loss item",
        batch_size=batch,
        image_size=side,
        channels=list(channels),
        hidden=hidden,
        lr=lr,
        optimizer="SGD",
        epochs=args.epochs,
        drop_last=True,
        files=files,
    )
    hardware = spark.hardware(os.getenv("CUDA_HOME", ""))
    compiler = None
    mode = "graph"
    if args.backend == "torch":
        os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")
        import torch

        if not torch.cuda.is_available():
            parser.error("PyTorch cannot see a GPU")
        torch.manual_seed(SEED)
        torch.backends.cudnn.benchmark = args.dataset == "sd19"
        config["cudnn_benchmark"] = torch.backends.cudnn.benchmark
        hardware["cuda_runtime"] = torch.version.cuda
        framework = dict(
            name="pytorch", version=str(torch.__version__), mode="cuda-graph"
        )
        if args.dataset == "sd19":
            mode = "reduce-overhead"
            framework.update(mode="compiled", backend="inductor", compile_mode=mode)
    else:
        compiler, _ = spark.mojo_compiler(
            ".venv/bin/mojo", stock=True, cache_dir=os.getenv("MODULAR_CACHE_DIR")
        )
        framework = dict(name="ember", version=version("ember-mojo"), mode=mode)

    repos = {"nico-byte/ember": spark.repo_state(".")}
    if args.spark:
        repos["nico-byte/spark"] = spark.repo_state(args.spark)
    header = dict(
        repos=repos,
        hardware=hardware,
        compiler=compiler,
        config=config,
        epochs=args.epochs,
        seed=SEED,
        role="experiment",
        framework=framework,
        dataset=dict(
            name=args.dataset,
            manifest_sha256=hashlib.sha256(json.dumps(files).encode()).hexdigest(),
            split_counts=dict(train=60000, test=10000),
        ),
    )
    label = f"{args.dataset}-{args.backend}-{mode}"
    with spark.Run(args.runs, "readme", label, header) as run:
        print(f"{run.folder}: {framework}", flush=True)
        if args.backend == "torch":
            print(f"cuDNN autotuning: {config['cudnn_benchmark']}")
        with (
            spark.telemetry(run.path("gpu.jsonl"), args.spark, 1)
            if args.spark
            else nullcontext()
        ):
            measure(run, args, mode)


if __name__ == "__main__":
    main()
