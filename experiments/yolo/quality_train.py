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
    p.add_argument("--size", type=int, choices=(128, 160, 256, 320, 448), default=128)
    p.add_argument("--batch", type=int, choices=(8, 16, 32, 64, 128), default=128)
    p.add_argument("--count", type=int, choices=(8192, 50000), default=8192)
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--interval", type=int, default=5)
    p.add_argument("--augment", action="store_true")
    p.add_argument("--multiscale", action="store_true")
    p.add_argument("--deeper", action="store_true")
    p.add_argument("--assignment", action="store_true")
    p.add_argument("--pyramid", action="store_true")
    p.add_argument("--geometry", action="store_true")
    p.add_argument(
        "--low-epochs",
        type=int,
        default=0,
        help="Train this many epochs at 128 px before the requested size",
    )
    p.add_argument("--low-batch", type=int, choices=(8, 16, 32, 64, 128), default=64)
    p.add_argument(
        "--schedule",
        action="store_true",
        help="Drop Adam LR at epochs 13/18, 31/44 for 50 epochs, 108/125 for 135",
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
    if a.pyramid and not a.multiscale:
        p.error("Pyramid requires --multiscale")
    if a.geometry and not a.augment:
        p.error("Geometry requires --augment")
    if a.schedule and a.epochs < 13:
        p.error("Schedule requires at least 13 epochs")
    if not 0 <= a.low_epochs < a.epochs or (a.low_epochs and a.size == 128):
        p.error("Low-resolution phase must precede higher-resolution training")
    if a.low_epochs and a.schedule and a.low_epochs >= milestones(a.epochs)[0]:
        p.error("Switch to the requested resolution before the first LR drop")
    return a


def milestones(epochs):
    return {50: [31, 44], 135: [108, 125]}.get(epochs, [13, 18])


def validation_epochs(epochs, interval, low_epochs=0, drops=()):
    return {0, 1, epochs, *range(interval, epochs + 1, interval), *drops} | (
        {low_epochs, low_epochs + 1} if low_epochs else set()
    )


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
        **({"geometric": True} if cfg.get("geometry") and split == "train" else {}),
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
        **({"pyramid": True} if cfg.get("pyramid") else {}),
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
            loader=loader_info(ds),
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


def loader_info(ds):
    return getattr(ds, "loader_info", dict(backend="numpy", workers=1))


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
        pyramid=a.pyramid,
        geometry=a.geometry,
        schedule=a.schedule,
        drops=milestones(a.epochs),
        low_epochs=a.low_epochs,
        low_batch=a.low_batch,
        overlap=not a.sync,
        pool_first=not a.original_inference,
        dataset="original" if original else "expanded",
    )
    final_cfg = cfg
    if a.low_epochs:
        cfg = dict(cfg, size=128, batch=a.low_batch)

    def load(phase):
        train = dataset(phase, "train")
        val = dataset(phase, "validation")
        if train.classes != val.classes or len(train) != a.count or len(val) != 1024:
            raise ValueError("Invalid train or validation split")
        phase.update(
            classes=train.classes,
            train_sha256=train.manifest_sha256,
            val_sha256=val.manifest_sha256,
        )
        return train, val

    train, val = load(cfg)
    if a.low_epochs:
        high_train, high_val = load(final_cfg)
        if (
            train.ids != high_train.ids
            or val.ids != high_val.ids
            or cfg["classes"] != final_cfg["classes"]
        ):
            raise ValueError(
                "Progressive training requires identical images and labels"
            )
        final_cfg["low_train_sha256"] = cfg["train_sha256"]
        final_cfg["low_val_sha256"] = cfg["val_sha256"]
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
            cfg["size"],
            20,
            graph=True,
            inputs=(x, y, w),
            optimizer_instance=opt,
            objective="mse" if a.stage in ("base", "bn") else a.stage,
        )
        return batch.run, batch.read

    for phase in (cfg, final_cfg):
        phase.update(initial_sha256=initial, base_sha256=base)

    def prepare(stack):
        size = cfg["size"]
        grid = size // 16
        shape = (25, grid, grid) if original else train.shape
        inputs = [((3, size, size), "float32"), (shape, "float32"), (shape, "float32")]
        pipe = stack.enter_context(
            ember.data.BatchPipeline(
                cfg["batch"], inputs, factory, device="gpu", overlap=not a.sync
            )
        )
        pipe.prepare(len(train))
        return pipe

    with ExitStack() as stack:
        pipe = prepare(stack)
        lr = cfg["lr"]
        infer = Inference(
            model, cfg["batch"], cfg["size"], 20, pool_first=cfg["pool_first"]
        )
        if digest(model.state_dict()) != initial:
            raise RuntimeError("Capture changed initial state")
        folder = a.run_dir
        folder.mkdir(parents=True, exist_ok=a.with_telemetry)
        save(
            folder / "initial.npz",
            state,
            config=final_cfg,
            epoch=0,
            step=0,
            epochs=a.epochs,
            interval=a.interval,
        )
        with (folder / "metrics.jsonl").open("x") as log:
            event(
                log,
                "run",
                run_id=folder.name,
                config=final_cfg,
                loader=loader_info(train),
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
            checks = validation_epochs(
                a.epochs,
                a.interval,
                a.low_epochs,
                cfg["drops"] if a.schedule and a.epochs == 135 else (),
            )
            for epoch in range(a.epochs + 1):
                if epoch:
                    switch = a.low_epochs and epoch == a.low_epochs + 1
                    new_lr = learning_rate(cfg, epoch)
                    recapture_s = 0.0
                    if new_lr != lr or switch:
                        # The graph captured a scalar LR. Keep parameters and
                        # Adam moments, replace both full slots and the tail.
                        before = time.perf_counter()
                        stack.close()
                        del pipe
                        snapshot = digest(model.state_dict())
                        if switch:
                            cfg = final_cfg
                            train, val = high_train, high_val
                            best = -1
                            del infer
                            infer = Inference(
                                model, a.batch, a.size, 20, pool_first=cfg["pool_first"]
                            )
                        if new_lr != lr:
                            opt.lr = lr = new_lr
                        pipe = prepare(stack)
                        if digest(model.state_dict()) != snapshot:
                            raise RuntimeError("Recapture changed model state")
                        recapture_s = time.perf_counter() - before
                    stats = epoch_train(pipe, train, cfg, epoch)
                    stats.update(
                        lr=lr,
                        recapture_s=recapture_s,
                        size=cfg["size"],
                        batch=cfg["batch"],
                    )
                    step += stats["steps"]
                    event(log, "metric", epoch=epoch, step=step, split="train", **stats)
                    print(epoch, "train", stats["loss"], stats["elapsed_s"], flush=True)
                if epoch not in checks:
                    continue
                logits, metrics = validate(val, infer, cfg)
                event(
                    log,
                    "metric",
                    epoch=epoch,
                    step=step,
                    split="val",
                    size=cfg["size"],
                    batch=cfg["batch"],
                    **metrics,
                )
                print(epoch, "val", metrics["map50"], metrics["elapsed_s"], flush=True)
                if epoch and a.low_epochs:
                    tmp = folder / "latest.tmp"
                    save(
                        tmp,
                        model.state_dict(),
                        config=cfg,
                        epoch=epoch,
                        step=step,
                        map50=metrics["map50"],
                    )
                    tmp.replace(folder / "latest.npz")
                if epoch and metrics["map50"] > best:
                    name = "low_best" if epoch <= a.low_epochs else "best"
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
                    temp.replace(folder / f"{name}.npz")
                    np.save(folder / f"{name}_logits.npy", logits)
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
