"""Measure one FP32 grouped-transfer configuration in a fresh process.

Run each dataset/backend with --group-size 1 and 16. Compare the two Spark
folders with compare() before interpreting the times. No trace in this run.
"""

import argparse
import hashlib
import json
import math
import os
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np

import train_gpu as bench
from optim import spark_run as spark
from readme import MODELS, SEED


def digest(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def state_digest(state):
    h = hashlib.sha256()
    for name, array in sorted(state.items()):
        h.update(str((name, array.shape, array.dtype.str)).encode())
        h.update(array.tobytes())
    return h.hexdigest()


def ember_step(shape, spec, size):
    import ember

    ember.set_float32_matmul_precision("highest")
    model = bench.network(ember.nn, "gpu", *spec[:-1])
    opt = ember.optim.SGD(model.parameters(), lr=spec[-1])
    tape = ember.autograd.Tape()

    def factory(x, y, out):
        def update():
            opt.zero_grad()
            loss = ember.nn.functional.cross_entropy(model(tape.input(x)), y)
            tape.backward(loss)
            opt.step()
            out.copy_from(loss)
            tape.reset()

        return update

    def reset():
        rng = np.random.default_rng(SEED)
        for p in model.parameters():
            p.assign(bench.initial(p.shape, rng))

    def predict(images):
        logits = model(tape.input(ember.Tensor(images, device="gpu"))).numpy()
        tape.reset()
        return logits.argmax(1)

    def snapshot():
        return state_digest(model.state_dict()), state_digest(opt.state_dict())

    reset()
    inputs = [(shape[1:], "float32"), ((), "int32")]
    step = ember.data.GroupedStep(shape[0], inputs, factory, group_size=size)
    step.prepare()
    return step.run, predict, reset, snapshot


def torch_step(shape, spec, size):
    import torch

    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    model = bench.network(torch.nn, "cuda", *spec[:-1])
    opt = torch.optim.SGD(model.parameters(), lr=spec[-1])
    x = torch.zeros(shape, device="cuda")
    y = torch.zeros(shape[0], dtype=torch.long, device="cuda")

    @torch.no_grad()
    def reset():
        rng = np.random.default_rng(SEED)
        for p in model.parameters():
            p.copy_(torch.from_numpy(bench.initial(p.shape, rng)))

    def update():
        opt.zero_grad(set_to_none=True)
        loss = torch.nn.functional.cross_entropy(model(x), y)
        loss.backward()
        opt.step()
        return loss.detach()

    @torch.no_grad()
    def predict(images):
        return model(torch.from_numpy(images).cuda()).argmax(1).cpu().numpy()

    def snapshot():
        state = {k: v.cpu().numpy() for k, v in model.state_dict().items()}
        # Plain SGD has settings and parameter indices, no tensor state.
        settings = json.dumps(opt.state_dict(), sort_keys=True).encode()
        return state_digest(state), hashlib.sha256(settings).hexdigest()

    reset()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            update()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = update()
    reset()
    if size > 1:
        xs = x.new_empty((size, *x.shape))
        ys = y.new_empty((size, *y.shape))
        losses = out.new_empty((size,))
        slots = [(xs[i], ys[i], losses[i]) for i in range(size)]

    def train(images, labels):
        if size == 1:
            x.copy_(torch.from_numpy(images[0]))
            y.copy_(torch.from_numpy(labels[0]))
            graph.replay()
            return np.array([out.item()], np.float32)
        count = len(images)
        xs[:count].copy_(torch.from_numpy(images))
        ys[:count].copy_(torch.from_numpy(labels))
        for i in range(count):
            a, b, dst = slots[i]
            x.copy_(a)
            y.copy_(b)
            graph.replay()
            dst.copy_(out)
        return losses[:count].cpu().numpy()

    return train, predict, reset, snapshot


def train_epoch(train, images, labels, order, size, scale, shift):
    """Time gathering through each synchronous read. Never retry a failed group."""
    groups, delays = [], []
    start = time.perf_counter()
    for i in range(0, len(order), size):
        before = time.perf_counter()
        rows = order[i : i + size]
        losses = train(images[rows] * scale + shift, labels[rows])
        delays.append(time.perf_counter() - before)
        if losses.shape != (len(rows),) or losses.dtype != np.float32:
            raise ValueError("expected one FP32 loss per update")
        groups.append(losses)
    seconds = time.perf_counter() - start
    values = np.concatenate(groups)
    if not np.isfinite(values).all():
        raise ValueError("non-finite training loss")
    return dict(
        samples=order.size,
        elapsed_s=seconds,
        samples_per_s=order.size / seconds,
        loss=float(values.mean(dtype=np.float64)),
        losses_sha256=digest(values),
        order_sha256=digest(order),
        updates=len(values),
        loss_reads=len(groups),
        median_feedback_ms=float(np.median(delays)) * 1000,
        max_feedback_ms=max(delays) * 1000,
    )


def measure(run, folder, config, backend):
    size, batch = config["group_size"], config["batch_size"]
    side, channels = config["image_size"], config["channels"]
    shape = (batch, 1, side, side) if channels else (batch, side * side)
    mean, std = np.load(folder / "stats.npy") if channels else (0.1307, 0.3081)
    scale, shift = np.float32(1 / (255 * std)), np.float32(-mean / std)

    def load(split, count):
        x = np.load(folder / f"{split}_images.npy").reshape(count, *shape[1:])
        y = np.load(folder / f"{split}_labels.npy")
        if (
            x.dtype != np.uint8
            or y.shape != (count,)
            or not 0 <= y.min() <= y.max() < 10
        ):
            raise ValueError(f"unexpected {split} data")
        return x, y.astype(np.int32 if backend == "ember" else np.int64)

    images, labels = load("train", 60000)
    test, targets = load("test", 10000)
    setup = ember_step if backend == "ember" else torch_step
    spec = (side, channels, config["hidden"], config["lr"])
    train, predict, reset, snapshot = setup(shape, spec, size)
    warm = np.arange(config["warmup"] * batch).reshape(-1, batch)
    train_epoch(train, images, labels, warm, size, scale, shift)
    # Plain SGD has no momentum or per-step state. Restore the initial weights
    # in place, then read predictions to wait for all setup work.
    reset()
    predict(test[:batch] * scale + shift)
    weights, optimizer = snapshot()
    run.log("initial", weights_sha256=weights, optimizer_sha256=optimizer)
    rng = np.random.default_rng(SEED)
    steps = len(labels) // batch
    for epoch in range(1, config["epochs"] + 1):
        order = rng.permutation(len(labels))[: steps * batch].reshape(steps, batch)
        metrics = train_epoch(train, images, labels, order, size, scale, shift)
        run.progress = dict(epoch=epoch, step=epoch * steps)
        run.log("metric", **run.progress, split="train", lr=config["lr"], **metrics)
        start = time.perf_counter()
        pred = np.concatenate(
            [
                predict(test[i : i + batch] * scale + shift)
                for i in range(0, len(test), batch)
            ]
        )
        elapsed = time.perf_counter() - start
        accuracy = float((pred == targets).mean())
        run.log(
            "metric",
            **run.progress,
            split="test",
            samples=len(test),
            elapsed_s=elapsed,
            samples_per_s=len(test) / elapsed,
            predictions_sha256=digest(pred),
            accuracy=accuracy,
        )
        print(epoch, metrics, accuracy, flush=True)
    weights, optimizer = snapshot()
    run.log("final", weights_sha256=weights, optimizer_sha256=optimizer)


def compare(direct, grouped):
    """Return train seconds only for complete, matching size 1 and 16 runs."""
    signatures, times = [], []
    for folder, size in ((direct, 1), (grouped, 16)):
        records = spark.read_events(folder)
        header = records[0]
        config = header["config"].copy()
        if config.pop("group_size") != size or records[-1].get("status") != "completed":
            raise ValueError("wrong size or incomplete run")
        config.pop("staging_bytes")
        signature = [
            config,
            header["dataset"],
            header["framework"],
            header["seed"],
            header["repos"],
            header["hardware"],
            [r["extension_sha256"] for r in records if r["kind"] == "build"],
        ]
        steps = header["dataset"]["split_counts"]["train"] // config["batch_size"]
        epochs = config["epochs"]
        for kind in ("initial", "final"):
            (state,) = [r for r in records if r["kind"] == kind]
            signature.extend([state["weights_sha256"], state["optimizer_sha256"]])
        train = [r for r in records if r.get("split") == "train"]
        test = [r for r in records if r.get("split") == "test"]
        if len(train) != epochs or len(test) != epochs:
            raise ValueError("missing epoch")
        for epoch, (a, b) in enumerate(zip(train, test), 1):
            if (a["updates"], a["loss_reads"], a["epoch"], b["epoch"]) != (
                steps,
                math.ceil(steps / size),
                epoch,
                epoch,
            ):
                raise ValueError("unexpected updates, reads or epoch")
            signature.extend(
                [a["order_sha256"], a["losses_sha256"], b["predictions_sha256"]]
            )
        signatures.append(signature)
        times.append(sum(r["elapsed_s"] for r in train))
    if signatures[0] != signatures[1]:
        raise ValueError("configuration, trajectory or final state differs")
    return tuple(times)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=MODELS)
    parser.add_argument("backend", choices=["ember", "torch"])
    parser.add_argument("--group-size", type=int, choices=(1, 16), default=1)
    parser.add_argument("--data", type=Path, default=bench.DATA)
    parser.add_argument("--spark", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    args = parser.parse_args()
    size = args.group_size
    folder = args.data / args.dataset
    files = {p.name: spark.sha256(p) for p in sorted(folder.glob("*.npy"))}
    model = MODELS[args.dataset]
    side, batch, channels, hidden, lr = bench.MODELS[args.dataset, model]
    is_ember = args.backend == "ember"
    per_slot = batch * (side * side * 4 + (4 if is_ember else 8)) + 4
    config = dict(
        model=model,
        batch_size=batch,
        image_size=side,
        channels=channels,
        hidden=hidden,
        device="gpu",
        optimizer="SGD",
        lr=lr,
        precision="fp32",
        drop_last=True,
        epochs=3,
        warmup=32,
        group_size=size,
        files=files,
        staging_bytes=size * per_slot if size > 1 else 0,
    )
    hardware = spark.hardware(os.getenv("CUDA_HOME", "/usr/local/cuda"))
    compiler = None
    if is_ember:
        compiler, _ = spark.mojo_compiler(
            Path(sys.executable).with_name("mojo"),
            stock=True,
            cache_dir=os.getenv("MODULAR_CACHE_DIR"),
        )
        framework = dict(name="ember", mode="graph", version=version("ember-mojo"))
    else:
        import torch

        framework = dict(
            name="pytorch", mode="cuda-graph", version=str(torch.__version__)
        )
        hardware["cuda_runtime"] = torch.version.cuda
        config.update(cudnn_benchmark=False, cudnn_deterministic=True)
    job = os.getenv("EMBER_QUEUE_JOB", "local")
    header = dict(
        repos={
            "nico-byte/ember": spark.repo_state("."),
            "nico-byte/spark": spark.repo_state(args.spark),
        },
        hardware=hardware,
        compiler=compiler,
        config=config,
        epochs=config["epochs"],
        seed=SEED,
        role="experiment",
        framework=framework,
        job=job,
        dataset=dict(
            name=args.dataset,
            split_counts=dict(train=60000, test=10000),
            manifest_sha256=hashlib.sha256(json.dumps(files).encode()).hexdigest(),
        ),
    )
    label = f"{job}-{args.dataset}-{args.backend}-g{size}"
    with spark.Run(args.runs, "grouped", label, header) as run:
        print(run.id, flush=True)
        with spark.telemetry(run.path("gpu.jsonl"), args.spark, 0.25):
            if is_ember:
                import ember

                print(
                    ember.__file__, ember._ext.__file__, ember.gpu_count(), flush=True
                )
                run.log("build", extension_sha256=spark.sha256(ember._ext.__file__))
            measure(run, folder, config, args.backend)
        samples = [
            json.loads(line) for line in run.path("gpu.jsonl").read_text().splitlines()
        ]
        if not samples:
            raise RuntimeError("no GPU telemetry recorded")
        peak = max(
            (s["vram_used_mib"] for s in samples if s["vram_used_mib"] is not None),
            default=None,
        )
        run.log("telemetry", sampled_device_peak_mib=peak, samples=len(samples))


if __name__ == "__main__":
    main()
