"""Train the OI-20 RGB classifier on the GPU. Defaults to one OI-Small epoch."""

import argparse
import hashlib
import json
import math
import statistics
import time
from collections import deque
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
from importlib.metadata import metadata, version
from pathlib import Path

import numpy as np

from loader import Dataset

ROOT = Path.home() / "dev/data/openimages"
CLASSES = 20


def compiler_metadata(ember):
    """Keep the original event layout for packages predating SDK selection."""
    selection = getattr(ember, "_selection", None)
    if selection is None:
        return {"mojo": version("mojo")}
    selection.check_driver()
    return {
        "mojo": selection.version,
        "map_backend": "generic" if selection.generic else "generated",
    }


def build_model(size, seed):
    import ember
    from ember import nn

    ember.seed(seed)
    layers = []
    channels = 3
    for width in (16, 32, 64):
        layers.extend(
            [
                nn.Conv2d(channels, width, 3, padding=1, device="gpu"),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ]
        )
        channels = width
    return nn.Sequential(
        *layers,
        nn.Flatten(),
        nn.Linear(64 * (size // 8) ** 2, 128, device="gpu"),
        nn.ReLU(inplace=True),
        nn.Linear(128, CLASSES, device="gpu"),
    )


class Batch:
    """Fixed GPU buffers for one shape. Capture only full training batches."""

    def __init__(self, model, size, count, optimizer=None, graph=False, inputs=None):
        import ember

        self.x, self.y = inputs or (
            ember.Tensor.zeros((count, 3, size, size), device="gpu"),
            ember.Tensor.zeros((count,), device="gpu", dtype="int32"),
        )
        self.loss = ember.Tensor.zeros((), device="gpu")
        self.scores = ember.Tensor.zeros((count, CLASSES), device="gpu")
        tape = ember.autograd.Tape("bfloat16")

        def forward():
            logits = model(tape.input(self.x))
            self.scores.copy_from(logits)
            loss = ember.nn.functional.cross_entropy(logits, self.y)
            self.loss.copy_from(loss)
            return loss

        def step():
            if optimizer is None:
                with ember.no_grad():
                    forward()
            else:
                optimizer.zero_grad()
                tape.backward(forward())
                optimizer.step()
            tape.reset()

        self.run = ember.capture(step).replay if graph else step

    def __call__(self, images, labels):
        self.x.copy_from(images)
        self.y.copy_from(labels)
        self.run()
        return self.read()

    def read(self):
        # Both reads wait for the GPU, including the queued optimizer update.
        loss, scores = self.loss.item(), self.scores.numpy()
        if not math.isfinite(loss) or not np.isfinite(scores).all():
            raise FloatingPointError("Non-finite loss or logits")
        return loss, scores.argmax(axis=1)


def order_for_epoch(count, seed, epoch):
    return np.random.default_rng([seed, epoch]).permutation(count)


def batch_lr(lr, count, batch_size):
    """Keep the per-example SGD weight fixed when cross-entropy takes a mean."""
    return lr * (count / batch_size)


class _TrainingInputs:
    def __init__(self, pipeline):
        self.pipeline = pipeline

    def steps(self, dataset, indices, batches, batch_size):
        prepared = deque()

        def fill(order, x, y):
            start = time.perf_counter()
            np.multiply(dataset.images[order], np.float32(1 / 255), out=x)
            np.take(dataset.labels, order, out=y)
            # Keep only an owned copy of the labels for CPU accuracy accounting.
            prepared.append((y.copy(), time.perf_counter() - start))

        for _, (loss, predicted) in self.pipeline.run(indices, fill):
            labels, staging = prepared.popleft()
            yield labels, loss, predicted, staging


@contextmanager
def training_pipeline(model, size, batch_size, lr, count):
    """Share one stateless SGD update across the two captured full batches."""
    import ember

    optimizer = ember.optim.SGD(model.parameters(), lr=lr)

    def make_step(x, y):
        n = x.shape[0]
        opt = optimizer
        if n != batch_size:
            opt = ember.optim.SGD(model.parameters(), lr=batch_lr(lr, n, batch_size))
        batch = Batch(model, size, n, opt, graph=n == batch_size, inputs=(x, y))
        return batch.run, batch.read

    inputs = [((3, size, size), "float32"), ((), "int32")]
    with ember.data.BatchPipeline(batch_size, inputs, make_step, device="gpu") as pipe:
        pipe.prepare(count)
        yield _TrainingInputs(pipe)


def run_split(dataset, indices, batches, batch_size, step=0, trace=None, pipeline=None):
    start = time.perf_counter()
    load_s = loss_sum = 0.0
    confusion = np.zeros((CLASSES, CLASSES), dtype=np.int64)
    steps = (
        pipeline.steps(dataset, indices, batches, batch_size)
        if pipeline is not None
        else range(0, len(indices), batch_size)
    )
    for item in steps:
        if pipeline is not None:
            y, loss, predicted, staging = item
            load_s += staging
        else:
            offset = item
            begin = time.perf_counter()
            x, y = dataset.batch(indices[offset : offset + batch_size])
            load_s += time.perf_counter() - begin
            step += 1
            if trace is None:
                loss, predicted = batches[len(y)](x, y)
            else:
                with trace.step(step):
                    loss, predicted = batches[len(y)](x, y)
        loss_sum += loss * len(y)
        np.add.at(confusion, (y, predicted), 1)
    elapsed = time.perf_counter() - start
    support = confusion.sum(axis=1)
    return dict(
        samples=len(indices),
        elapsed_s=elapsed,
        load_s=load_s,
        samples_per_s=len(indices) / elapsed,
        loss=loss_sum / len(indices),
        accuracy=float(confusion.trace() / len(indices)),
        class_accuracy={
            name: (float(confusion[i, i] / n) if n else None)
            for i, (name, n) in enumerate(zip(dataset.classes, support))
        },
        confusion=confusion.tolist(),
    )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--size", type=int, choices=(64, 128))
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--mode", choices=("graph", "eager"), default="graph")
    parser.add_argument(
        "--pipeline",
        action="store_true",
        help="overlap pinned training uploads with graph execution",
    )
    parser.add_argument(
        "--limit", type=int, help="first N examples per split for smoke checks"
    )
    parser.add_argument(
        "--resume",
        type=Path,
        help="resume an epoch checkpoint into a new run directory",
    )
    parser.add_argument(
        "--evaluate-test",
        type=Path,
        metavar="CHECKPOINT",
        help="evaluate a completed OI-20 checkpoint instead of training",
    )
    parser.add_argument(
        "--spark-lib",
        type=Path,
        help="libspark.so linked by the optional traced Ember extension",
    )
    parser.add_argument(
        "--trace-start", type=int, help="first global SGD step to trace (1-based)"
    )
    parser.add_argument(
        "--trace-steps", type=int, help="trace this many steps in one epoch (max 32)"
    )
    parser.add_argument(
        "--estimate-full",
        action="store_true",
        help="estimate 25 OI-20 epochs from 128px OI-Small",
    )
    parser.add_argument("--full", action="store_true", help="use OI-20 at 128px")
    parser.add_argument(
        "--confirm-full",
        action="store_true",
        help="confirm runtime estimate was reviewed",
    )
    args = parser.parse_args(argv)
    if args.pipeline and (args.mode != "graph" or args.spark_lib or args.evaluate_test):
        parser.error("--pipeline requires graph training without --spark-lib")
    if args.full != args.confirm_full:
        parser.error(
            "OI-20 requires --full --confirm-full after reviewing the runtime estimate"
        )
    if args.full and (args.size == 64 or args.limit is not None):
        parser.error("full training requires 128px crops and no sample limit")
    args.size = args.size or (128 if args.full else 64)
    if args.epochs is None:
        args.epochs = 25 if args.full else 1
    if (
        min(args.batch_size, args.epochs) <= 0
        or args.seed < 0
        or not 0 < args.lr < math.inf
    ):
        parser.error(
            "use positive batch size, epochs, finite learning rate and nonnegative seed"
        )
    if args.limit is not None and args.limit < 1:
        parser.error("limit must be positive")
    if args.evaluate_test and (not args.full or args.resume or args.spark_lib):
        parser.error("--evaluate-test requires full mode without --resume or tracing")
    if args.spark_lib is not None:
        if (
            not args.trace_start
            or args.trace_start < 1
            or not 1 <= (args.trace_steps or 0) <= 32
        ):
            parser.error(
                "--spark-lib needs a positive --trace-start and --trace-steps 1..32"
            )
    elif args.trace_start is not None or args.trace_steps is not None:
        parser.error("tracing requires --spark-lib")
    if args.estimate_full and (
        args.full
        or args.limit
        or args.size != 128
        or args.batch_size != 128
        or args.epochs < 3
        or args.resume
        or args.spark_lib
    ):
        parser.error(
            "estimate needs a fresh unrestricted pilot with --size 128 --batch-size 128 --epochs 3 or more"
        )
    return args


def event(log, kind, **fields):
    record = dict(timestamp=datetime.now(timezone.utc).isoformat(), kind=kind, **fields)
    print(json.dumps(record, allow_nan=False), file=log, flush=True)


def save_checkpoint(path, model, config, epoch, step):
    # Plain SGD has no momentum buffers. The seed and next epoch determine order.
    state = model.state_dict()
    if not all(np.isfinite(p).all() for p in state.values()):
        raise FloatingPointError("Refusing to checkpoint non-finite parameters")
    metadata = dict(schema=1, config=config, epoch=epoch, step=step)
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as file:
        np.savez(file, metadata=json.dumps(metadata, allow_nan=False), **state)
    temp.replace(path)


def restore(path, model, config):
    with np.load(path, allow_pickle=False) as archive:
        meta = json.loads(archive["metadata"].item())
        if meta["schema"] != 1 or meta["config"] != config:
            raise ValueError("Checkpoint configuration or dataset mismatch")
        epoch, step = meta["epoch"], meta["step"]
        if epoch < 1 or step != epoch * math.ceil(
            config["train_samples"] / config["batch_size"]
        ):
            raise ValueError("Checkpoint is not at an epoch boundary")
        state = {k: archive[k] for k in archive.files if k != "metadata"}
    expected = model.state_dict()
    if state.keys() != expected.keys() or any(
        p.shape != expected[k].shape
        or p.dtype != expected[k].dtype
        or not np.isfinite(p).all()
        for k, p in state.items()
    ):
        raise ValueError("Invalid parameter data in checkpoint")
    model.load_state_dict(state)
    return epoch, step


def estimate(startup_s, times):
    # First epoch includes cold kernel launches. Scale only the steady passes.
    train, val, save = [statistics.median(column) for column in zip(*times[1:])]
    cold = max(0.0, sum(times[0]) - train - val - save)
    total = startup_s + cold + 25 * (10 * train + 10 * val + save)
    projections = [startup_s + cold + 25 * (10 * (t + v) + c) for t, v, c in times[1:]]
    with_test = [p + 10 * v for p, (_, v, _) in zip(projections, times[1:])]
    return dict(
        startup_s=startup_s,
        first_epoch_s=sum(times[0]),
        cold_extra_s=cold,
        pilot_train_s=train,
        pilot_val_s=val,
        checkpoint_s=save,
        full_s=total,
        full_with_optional_test_s=total + 10 * val,
        steady_epochs=len(projections),
        full_range_s=[min(projections), max(projections)],
        full_with_optional_test_range_s=[min(with_test), max(with_test)],
    )


def main(args):
    started = time.perf_counter()
    import ember

    with Path(ember._ext.__file__).open("rb") as binary:
        extension_sha256 = hashlib.file_digest(binary, "sha256").hexdigest()

    train, val = [
        Dataset(args.root, split, args.size, pilot=not args.full)
        for split in ("train", "validation")
    ]
    if train.classes != val.classes:
        raise ValueError("Train and validation classes disagree")
    count = min(len(train), args.limit or len(train))
    vcount = min(len(val), args.limit or len(val))
    model = build_model(args.size, args.seed)
    config = dict(
        model="rgb-cnn-16-32-64-128",
        seed=args.seed,
        batch_size=args.batch_size,
        image_size=args.size,
        precision="bfloat16",
        optimizer="SGD",
        lr=args.lr,
        partial_batch_lr="proportional",
        dataset="OI-20" if args.full else "OI-Small",
        classes=train.classes,
        manifest_sha256=train.manifest_sha256,
        validation_sha256=val.manifest_sha256,
        train_samples=count,
        val_samples=vcount,
        mode=args.mode,
        ember=ember.__version__,
        numpy=np.__version__,
    )

    def batches(n, training=False):
        lengths = {min(n, args.batch_size), n % args.batch_size} - {0}
        prepared = {}
        for k in sorted(lengths):
            # Plain SGD shares the model's parameters without momentum state.
            # The captured full batch keeps its original learning rate.
            opt = None
            if training:
                opt = ember.optim.SGD(
                    model.parameters(), lr=batch_lr(args.lr, k, args.batch_size)
                )
            prepared[k] = Batch(
                model,
                args.size,
                k,
                opt,
                graph=training and args.mode == "graph" and k == args.batch_size,
            )
        return prepared

    checkpoint = args.resume or args.evaluate_test
    completed, step = restore(checkpoint, model, config) if checkpoint else (0, 0)
    if args.evaluate_test and completed != 25:
        raise ValueError(
            "Test evaluation requires a completed 25-epoch OI-20 checkpoint"
        )
    if not args.evaluate_test and args.epochs <= completed:
        raise ValueError("--epochs must exceed the completed epoch in --resume")
    train_batches = (
        {} if args.evaluate_test or args.pipeline else batches(count, training=True)
    )
    val_batches = batches(vcount)
    run_dir = args.run_dir or args.root / "runs" / datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S.%fZ"
    )
    if (run_dir / "last.npz").exists():
        raise FileExistsError("Choose a fresh run directory to preserve the checkpoint")
    # Drain allocations and initialization before the first timed batch.
    next(iter(val_batches.values())).loss.item()
    times = []
    trace = None
    with ExitStack() as stack:
        pipeline = None
        if args.pipeline:
            pipeline = stack.enter_context(
                training_pipeline(model, args.size, args.batch_size, args.lr, count)
            )
        run_dir.mkdir(parents=True, exist_ok=True)
        print("Run directory", run_dir, flush=True)
        startup = time.perf_counter() - started
        if args.spark_lib:
            from trace_window import TraceWindow

            per_epoch = math.ceil(count / args.batch_size)
            start = args.trace_start
            end = start + args.trace_steps - 1
            if (
                start <= step
                or end > args.epochs * per_epoch
                or (start - 1) // per_epoch != (end - 1) // per_epoch
            ):
                raise ValueError(
                    "Select a trace window within one remaining training epoch"
                )
            trace = TraceWindow(
                args.spark_lib, run_dir / "trace.jsonl", start, args.trace_steps
            )
            stack.callback(trace.close)
        log = stack.enter_context(
            (run_dir / "metrics.jsonl").open("x", encoding="utf-8")
        )
        event(
            log,
            "run",
            schema=1,
            run_id=run_dir.name,
            step=step,
            config=config,
            **compiler_metadata(ember),
            ember_revision=metadata("ember-mojo").get("X-Ember-Revision"),
            extension_sha256=extension_sha256,
            trainer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            extension=Path(ember._ext.__file__).name,
            startup_s=startup,
            resumed_epoch=completed,
            epochs=args.epochs,
            trace_start=args.trace_start,
            trace_steps=args.trace_steps,
            **(
                dict(
                    upload_protocol="pinned-double-buffer",
                    upload_api="ember.data.BatchPipeline",
                )
                if pipeline
                else {}
            ),
        )
        if args.evaluate_test:
            test = Dataset(args.root, "test", args.size, pilot=False)
            if test.classes != train.classes:
                raise ValueError("Test classes disagree")
            metrics = run_split(
                test, np.arange(len(test)), batches(len(test)), args.batch_size
            )
            event(
                log,
                "metric",
                split="test",
                epoch=completed,
                step=step,
                manifest_sha256=test.manifest_sha256,
                **metrics,
            )
            print("Test accuracy", metrics["accuracy"])
            event(
                log,
                "end",
                epoch=completed,
                step=step,
                elapsed_s=time.perf_counter() - started,
            )
            return
        for epoch in range(completed + 1, args.epochs + 1):
            durations = []
            indices = order_for_epoch(count, args.seed, epoch)
            for split, data, order, prepared in (
                ("train", train, indices, train_batches),
                ("val", val, np.arange(vcount), val_batches),
            ):
                metrics = run_split(
                    data,
                    order,
                    prepared,
                    args.batch_size,
                    step,
                    trace if split == "train" else None,
                    pipeline if split == "train" else None,
                )
                durations.append(metrics["elapsed_s"])
                if split == "train":
                    step += math.ceil(count / args.batch_size)
                event(log, "metric", split=split, epoch=epoch, step=step, **metrics)
                print(
                    f"{epoch} {split} n={metrics['samples']} loss={metrics['loss']:.5f} "
                    f"accuracy={metrics['accuracy']:.2%} wall={metrics['elapsed_s']:.3f}s",
                    flush=True,
                )
            before = time.perf_counter()
            save_checkpoint(run_dir / "last.npz", model, config, epoch, step)
            checkpoint_s = time.perf_counter() - before
            durations.append(checkpoint_s)
            times.append(durations)
            event(log, "checkpoint", epoch=epoch, step=step, elapsed_s=checkpoint_s)
        if args.estimate_full:
            review = estimate(startup, times)
            event(log, "estimate", **review)
            print(
                "Estimated OI-20 wall times (seconds), review before full training",
                review,
            )
        event(
            log, "end", epoch=epoch, step=step, elapsed_s=time.perf_counter() - started
        )


if __name__ == "__main__":
    main(parse_args())
