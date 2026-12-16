"""Ember-only validation ablations for the OI-20 detector."""

import argparse
import hashlib
import json
import math
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np

import data
from train import SEED, digest, event, save


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--with-telemetry", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--stage", choices=("base", "bn", "bce", "iou"), default="base")
    p.add_argument("--size", type=int, choices=(128, 160), default=128)
    p.add_argument("--batch", type=int, choices=(64, 128), default=128)
    p.add_argument("--count", type=int, choices=(8192, 50000), default=8192)
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--interval", type=int, default=5)
    p.add_argument("--augment", action="store_true")
    p.add_argument("--multiscale", action="store_true")
    p.add_argument("--deeper", action="store_true")
    p.add_argument("--assignment", action="store_true")
    p.add_argument(
        "--schedule",
        action="store_true",
        help="Drop Adam LR at epochs 13 and 18 (31 and 44 in a 50-epoch run)",
    )
    p.add_argument("--sync", action="store_true")
    p.add_argument(
        "--original-inference",
        action="store_true",
        help="Reproduce the original ReLU-before-pooling validation timings",
    )
    p.add_argument(
        "--test-checkpoint",
        type=Path,
        help="Evaluate a selected checkpoint once instead of training",
    )
    a = p.parse_args(argv)
    if a.epochs < 1 or a.interval < 1:
        p.error("Expected positive epochs and interval")
    if (a.multiscale or a.deeper) and a.stage == "base":
        p.error("Multi-scale and deeper models require the normalized detector")
    if a.assignment and not a.multiscale:
        p.error("Assignment rescue requires --multiscale")
    if a.schedule and a.epochs < 13:
        p.error("Schedule requires at least 13 epochs")
    return a


def dataset(cfg, split):
    if cfg["dataset"] == "original":
        return data.Dataset(split)
    from quality_data import Dataset

    return Dataset(
        split,
        size=cfg["size"],
        count=cfg["count"] if split == "train" else 1024,
        augment=cfg["augment"] and split == "train",
        seed=SEED,
        multiscale=cfg["multiscale"],
        assignment=cfg.get("assignment", False) and split == "train",
    )


def validate(ds, infer, cfg):
    if cfg["dataset"] == "original":
        from evaluate import evaluate
    else:
        from quality_evaluate import evaluate
    start = time.perf_counter()
    out = []
    times = []
    for i in range(0, len(ds), cfg["batch"]):
        x = ds.batch(np.arange(i, i + cfg["batch"]))[0]
        before = time.perf_counter()
        scores = infer(x)
        times.append(time.perf_counter() - before)
        if not np.isfinite(scores).all():
            raise FloatingPointError("Nonfinite inference")
        out.append(scores)
    logits = np.concatenate(out)
    result = evaluate(ds, logits)
    return logits, dict(
        **result,
        samples=len(ds),
        elapsed_s=time.perf_counter() - start,
        inference_s=times,
    )


def epoch_train(pipe, ds, cfg, epoch):
    order = np.random.default_rng([SEED, epoch]).permutation(len(ds))
    stage_s = 0.0
    total = 0.0
    samples = steps = 0

    def fill(items, x, y, w):
        nonlocal stage_s
        start = time.perf_counter()
        if cfg["dataset"] == "original":
            np.multiply(ds.images[items], np.float32(1 / 255), out=x)
            np.take(ds.targets, items, axis=0, out=y)
            np.divide(ds.weights[items], np.float32(len(items)), out=w)
        else:
            ds.fill(items, x, y, w, epoch=epoch)
        stage_s += time.perf_counter() - start

    start = time.perf_counter()
    for items, (loss, logits) in pipe.run(order, fill):
        if not np.isfinite(loss) or not np.isfinite(logits).all():
            raise FloatingPointError(
                f"Nonfinite training output in epoch {epoch} step {steps + 1}"
            )
        total += len(items) * loss
        samples += len(items)
        steps += 1
    elapsed = time.perf_counter() - start
    if samples != len(ds) or steps != math.ceil(len(ds) / cfg["batch"]):
        raise RuntimeError("Incomplete epoch")
    return dict(
        loss=total / samples,
        samples=samples,
        steps=steps,
        elapsed_s=elapsed,
        stage_s=stage_s,
        order_sha256=hashlib.sha256(order.tobytes()).hexdigest(),
    )


def learning_rate(cfg, epoch):
    first, second = cfg.get("drops", (13, 18))
    if not cfg.get("schedule", False) or epoch < first:
        return cfg["lr"]
    return cfg["lr"] * (0.3 if epoch < second else 0.1)


def build(cfg):
    from quality_model import build_model

    return build_model(
        20,
        seed=SEED,
        device="gpu",
        bn=cfg["stage"] != "base",
        multiscale=cfg["multiscale"],
        deeper=cfg.get("deeper", False),
    )


def held_out(checkpoint, folder, with_telemetry=False):
    from quality_model import Inference

    with np.load(checkpoint, allow_pickle=False) as archive:
        info = json.loads(archive["metadata"].item())
        state = {k: archive[k] for k in archive.files if k != "metadata"}
    cfg = info["config"]
    if info["sha256"] != digest(state):
        raise ValueError("Checkpoint hash mismatch")
    model = build(cfg)
    model.load_state_dict(state)
    infer = Inference(
        model, cfg["batch"], cfg["size"], 20, pool_first=cfg.get("pool_first", False)
    )
    if digest(model.state_dict()) != info["sha256"]:
        raise RuntimeError("Reload or inference capture changed weights")
    val = dataset(cfg, "validation")
    if cfg["val_sha256"] != val.manifest_sha256:
        raise ValueError("Validation split changed since checkpoint selection")
    _, restored = validate(val, infer, cfg)
    if restored["map50"] != info["map50"]:
        raise RuntimeError("Restored checkpoint failed validation parity")
    ds = dataset(cfg, "test")
    if ds.classes != cfg["classes"] or len(ds) != 1024:
        raise ValueError("Test split mismatch")
    folder.mkdir(parents=True, exist_ok=with_telemetry)
    logits, metrics = validate(ds, infer, cfg)
    np.save(folder / "logits.npy", logits)
    with (folder / "metrics.jsonl").open("x") as log:
        event(
            log,
            "run",
            run_id=folder.name,
            config=cfg,
            checkpoint_sha256=info["sha256"],
            restored_map50=restored["map50"],
        )
        event(
            log,
            "metric",
            split="test",
            epoch=info["epoch"],
            step=info["step"],
            test_sha256=ds.manifest_sha256,
            **metrics,
        )
    print(metrics)


def main(a):
    if a.with_telemetry and set(a.run_dir.iterdir()) != {a.run_dir / "gpu.jsonl"}:
        raise ValueError("Expected a fresh telemetry-only directory")
    if a.test_checkpoint:
        return held_out(a.test_checkpoint, a.run_dir, a.with_telemetry)
    start = time.perf_counter()
    import ember
    from quality_model import Batch, Inference

    original = a.count == 8192 and a.size == 128 and not a.augment and not a.multiscale
    cfg = dict(
        stage=a.stage,
        model="quality-grid",
        mode="ember",
        optimizer="Adam",
        lr=0.001,
        precision="bfloat16",
        seed=SEED,
        batch=a.batch,
        size=a.size,
        count=a.count,
        augment=a.augment,
        multiscale=a.multiscale,
        deeper=a.deeper,
        assignment=a.assignment,
        schedule=a.schedule,
        drops=[31, 44] if a.epochs == 50 else [13, 18],
        overlap=not a.sync,
        pool_first=not a.original_inference,
        dataset="original" if original else "expanded",
    )
    train = dataset(cfg, "train")
    val = dataset(cfg, "validation")
    if train.classes != val.classes or len(train) != a.count or len(val) != 1024:
        raise ValueError("Invalid train or validation split")
    model = build(cfg)
    state = model.state_dict()
    initial = digest(state)
    base = digest({f"p{i}": state[f"p{i}"] for i in range(12)})
    opt = ember.optim.Adam(model.parameters(), lr=cfg["lr"])
    if a.schedule and not isinstance(getattr(type(opt), "lr", None), property):
        raise RuntimeError("Scheduled training requires Ember with mutable Adam.lr")

    def factory(x, y, w):
        batch = Batch(
            model,
            x.shape[0],
            a.size,
            20,
            graph=True,
            inputs=(x, y, w),
            optimizer_instance=opt,
            objective="mse" if a.stage in ("base", "bn") else a.stage,
        )
        return batch.run, batch.read

    grid = a.size // 16
    shape = (25, grid, grid) if original else train.shape
    inputs = [((3, a.size, a.size), "float32"), (shape, "float32"), (shape, "float32")]
    cfg.update(
        classes=train.classes,
        initial_sha256=initial,
        base_sha256=base,
        train_sha256=train.manifest_sha256,
        val_sha256=val.manifest_sha256,
    )

    def prepare(stack):
        pipe = stack.enter_context(
            ember.data.BatchPipeline(
                a.batch, inputs, factory, device="gpu", overlap=not a.sync
            )
        )
        pipe.prepare(len(train))
        return pipe

    with ExitStack() as stack:
        pipe = prepare(stack)
        lr = cfg["lr"]
        infer = Inference(model, a.batch, a.size, 20, pool_first=cfg["pool_first"])
        if digest(model.state_dict()) != initial:
            raise RuntimeError("Capture changed initial state")
        folder = a.run_dir
        folder.mkdir(parents=True, exist_ok=a.with_telemetry)
        with (folder / "metrics.jsonl").open("x") as log:
            event(
                log,
                "run",
                run_id=folder.name,
                config=cfg,
                epochs=a.epochs,
                interval=a.interval,
                startup_s=time.perf_counter() - start,
                ember=ember.__version__,
                extension_sha256=hashlib.sha256(
                    Path(ember._ext.__file__).read_bytes()
                ).hexdigest(),
                sources={
                    p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in Path(__file__).parent.glob("quality_*.py")
                },
            )
            step = 0
            best = -1
            for epoch in range(a.epochs + 1):
                if epoch:
                    new_lr = learning_rate(cfg, epoch)
                    recapture_s = 0.0
                    if new_lr != lr:
                        # The graph captured a scalar LR. Keep parameters and
                        # Adam moments, replace both full slots and the tail.
                        before = time.perf_counter()
                        stack.close()
                        del pipe
                        snapshot = digest(model.state_dict())
                        opt.lr = lr = new_lr
                        pipe = prepare(stack)
                        if digest(model.state_dict()) != snapshot:
                            raise RuntimeError("Recapture changed model state")
                        recapture_s = time.perf_counter() - before
                    stats = epoch_train(pipe, train, cfg, epoch)
                    stats.update(lr=lr, recapture_s=recapture_s)
                    step += stats["steps"]
                    event(log, "metric", epoch=epoch, step=step, split="train", **stats)
                    print(epoch, "train", stats["loss"], stats["elapsed_s"], flush=True)
                if epoch not in (0, 1, a.epochs) and epoch % a.interval:
                    continue
                logits, metrics = validate(val, infer, cfg)
                event(log, "metric", epoch=epoch, step=step, split="val", **metrics)
                print(epoch, "val", metrics["map50"], metrics["elapsed_s"], flush=True)
                if epoch and metrics["map50"] > best:
                    best = metrics["map50"]
                    temp = folder / "best.tmp"
                    sha = save(
                        temp,
                        model.state_dict(),
                        config=cfg,
                        epoch=epoch,
                        step=step,
                        map50=best,
                    )
                    temp.replace(folder / "best.npz")
                    np.save(folder / "best_logits.npy", logits)
                    event(
                        log,
                        "checkpoint",
                        epoch=epoch,
                        step=step,
                        sha256=sha,
                        map50=best,
                    )
            sha = save(
                folder / "final.npz",
                model.state_dict(),
                config=cfg,
                epoch=epoch,
                step=step,
                map50=metrics["map50"],
            )
            event(
                log,
                "end",
                epoch=epoch,
                step=step,
                sha256=sha,
                best_map50=best,
                elapsed_s=time.perf_counter() - start,
            )


if __name__ == "__main__":
    main(parse())
