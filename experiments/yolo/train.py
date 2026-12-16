"""Matched single-scale detector runs, one backend per process."""

import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from data import Dataset, ROOT

MODES = ("ember", "torch-eager", "torch-compiled-cl")
BATCH, SIZE, SEED = 128, 128, 42


def digest(state):
    h = hashlib.sha256()
    for i in range(len(state)):
        a = state[f"p{i}"]
        if a.dtype != np.float32 or not np.isfinite(a).all():
            raise ValueError(f"Bad parameter p{i}")
        h.update(str((a.shape, a.dtype.str)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def save(path, state, **info):
    info["sha256"] = digest(state)
    with path.open("xb") as f:
        np.savez(f, metadata=json.dumps(info, allow_nan=False), **state)
    return info["sha256"]


def load(path, classes):
    with np.load(path, allow_pickle=False) as archive:
        info = json.loads(archive["metadata"].item())
        state = {k: archive[k] for k in archive.files if k != "metadata"}
    if (info["classes"], info["seed"], info["size"], info["sha256"]) != (
        list(classes),
        SEED,
        SIZE,
        digest(state),
    ):
        raise ValueError("Detector metadata or weights disagree")
    return info, state


def event(log, kind, **values):
    row = dict(timestamp=datetime.now(timezone.utc).isoformat(), kind=kind, **values)
    print(json.dumps(row, allow_nan=False), file=log, flush=True)


def prepare(mode, initial, classes, lr, optimizer="SGD"):
    if mode == "ember":
        import ember
        import ember_model as backend

        model = backend.build_model(classes, seed=SEED, device="gpu")
        model.load_state_dict(initial)
        batch = backend.Batch(
            model, BATCH, SIZE, classes, lr=lr, graph=True, optimizer=optimizer
        )
        infer = backend.Inference(model, BATCH, SIZE, classes, graph=True)
        env = dict(
            ember=ember.__version__,
            extension_sha256=hashlib.sha256(
                Path(ember._ext.__file__).read_bytes()
            ).hexdigest(),
        )
        return batch, infer, model.state_dict, env

    import torch
    import torch_model as backend

    torch.manual_seed(SEED)
    torch.backends.cudnn.allow_tf32 = False
    compiled = mode == "torch-compiled-cl"
    model = backend.build_model(classes, initial, channels_last=compiled)
    options = dict(compiled=compiled, channels_last=compiled)
    batch = backend.Batch(
        model, BATCH, SIZE, classes, lr=lr, optimizer=optimizer, **options
    )
    infer = backend.Inference(model, BATCH, SIZE, **options)

    def state():
        return {
            f"p{i}": p.detach().cpu().numpy() for i, p in enumerate(model.parameters())
        }

    env = dict(
        torch=torch.__version__,
        cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(),
        input_stride=batch.x.stride(),
    )
    return batch, infer, state, env


def train_epoch(dataset, batch, count, epoch):
    order = np.random.default_rng([SEED, epoch]).permutation(count)
    times, losses = [], []
    start = time.perf_counter()
    for i in range(0, count, BATCH):
        data = dataset.batch(order[i : i + BATCH])
        before = time.perf_counter()
        loss, logits = batch(*data)
        times.append(time.perf_counter() - before)
        if not np.isfinite(loss) or not np.isfinite(logits).all():
            raise FloatingPointError(
                f"Nonfinite training output in epoch {epoch}, offset {i}"
            )
        losses.append(loss)
    elapsed = time.perf_counter() - start
    return dict(
        samples=count,
        elapsed_s=elapsed,
        step_s=times,
        loss=float(np.mean(losses)),
        order_sha256=hashlib.sha256(order.tobytes()).hexdigest(),
    )


def validate(dataset, infer):
    from evaluate import evaluate

    # Keep data preparation and detector postprocessing outside inference timing.
    start = time.perf_counter()
    times, out = [], []
    for i in range(0, len(dataset.images), BATCH):
        x = dataset.batch(np.arange(i, i + BATCH))[0]
        before = time.perf_counter()
        scores = infer(x)
        times.append(time.perf_counter() - before)
        if not np.isfinite(scores).all():
            raise FloatingPointError("Nonfinite validation output")
        out.append(scores)
    logits = np.concatenate(out)
    before = time.perf_counter()
    metrics = evaluate(dataset, logits)
    return logits, dict(
        samples=len(logits),
        inference_s=times,
        postprocess_s=time.perf_counter() - before,
        elapsed_s=time.perf_counter() - start,
        **metrics,
    )


def main(args):
    start = time.perf_counter()
    train = Dataset("train", root=args.root)
    init_info = dict(classes=list(train.classes), seed=SEED, size=SIZE)
    if args.export_init:
        from ember_model import build_model

        model = build_model(len(train.classes), seed=SEED, device="cpu")
        print(save(args.export_init, model.state_dict(), **init_info, epochs=0))
        return
    val = Dataset("validation", root=args.root)
    if (
        train.classes != val.classes
        or len(train.images) != 8192
        or len(val.images) != 1024
    ):
        raise ValueError("Unexpected validation or training split")
    info, initial = load(args.init, train.classes)
    if info["epochs"] != 0:
        raise ValueError("Expected initial weights")
    callbacks = []
    if args.mode == "torch-compiled-cl":
        from torch import _dynamo

        starts = []

        def finish(*_, **kwargs):
            callbacks.append(time.perf_counter() - starts.pop())

        _dynamo.on_compile_start(lambda *a, **kw: starts.append(time.perf_counter()))
        _dynamo.on_compile_end(finish)
    batch, infer, state, env = prepare(
        args.mode, initial, len(train.classes), args.lr, args.optimizer
    )
    if digest(state()) != info["sha256"]:
        raise RuntimeError("Graph setup or model mapping changed parameters")
    startup = time.perf_counter() - start
    config = dict(
        **init_info,
        model="yolo-grid8",
        mode=args.mode,
        batch_size=BATCH,
        lr=args.lr,
        optimizer=args.optimizer,
        precision="bfloat16",
        initial_sha256=info["sha256"],
        train_sha256=train.manifest_sha256,
        val_sha256=val.manifest_sha256,
        sources={
            name: hashlib.sha256(
                Path(__file__).with_name(name).read_bytes()
            ).hexdigest()
            for name in (
                "data.py",
                "train.py",
                "ember_model.py",
                "torch_model.py",
                "evaluate.py",
            )
        },
    )
    folder = args.run_dir
    folder.mkdir(parents=True, exist_ok=False)
    steps = 0
    with (folder / "metrics.jsonl").open("x") as log:
        event(
            log,
            "run",
            run_id=folder.name,
            config=config,
            startup_s=startup,
            epochs=args.epochs,
            **env,
        )
        for epoch in range(args.epochs + 1):
            if epoch:
                marker = len(callbacks)
                stats = train_epoch(train, batch, len(train.images), epoch)
                steps += len(stats["step_s"])
                event(
                    log,
                    "metric",
                    split="train",
                    epoch=epoch,
                    step=steps,
                    compile_s=callbacks[marker:],
                    **stats,
                )
                print(epoch, "train", stats["loss"], stats["elapsed_s"], flush=True)
            if epoch not in (0, 1, args.epochs) and epoch % 5:
                continue
            marker = len(callbacks)
            logits, result = validate(val, infer)
            event(
                log,
                "metric",
                split="val",
                epoch=epoch,
                step=steps,
                compile_s=callbacks[marker:],
                **result,
            )
            print(epoch, "val", result["map50"], result["elapsed_s"], flush=True)
        np.save(folder / "val_logits.npy", logits)
        final = save(folder / "final.npz", state(), **config, epochs=args.epochs)
        elapsed = time.perf_counter() - start
        event(log, "checkpoint", sha256=final, epoch=args.epochs, step=steps)
        if args.held_out:
            test = Dataset("test", root=args.root)
            if test.classes != train.classes or len(test.images) != 1024:
                raise ValueError("Unexpected held-out split")
            logits, result = validate(test, infer)
            np.save(folder / "logits.npy", logits)
            event(
                log,
                "metric",
                split="test",
                epoch=args.epochs,
                step=steps,
                test_sha256=test.manifest_sha256,
                **result,
            )
        counters = {}
        if args.mode == "torch-compiled-cl":
            from torch._dynamo.utils import counters as dynamo

            counters = dict(
                unique_graphs=dynamo["stats"]["unique_graphs"],
                graph_breaks=sum(dynamo["graph_break"].values()),
                cudagraph_skips=dynamo["inductor"]["cudagraph_skips"],
            )
        event(log, "end", epoch=args.epochs, step=steps, elapsed_s=elapsed, **counters)


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--export-init", type=Path)
    src.add_argument("--init", type=Path)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--mode", choices=MODES, default="ember")
    p.add_argument("--run-dir", type=Path)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--optimizer", choices=("SGD", "Adam"), default="SGD")
    p.add_argument("--lr", type=float)
    p.add_argument("--held-out", action="store_true")
    args = p.parse_args(argv)
    if args.lr is None:
        args.lr = 0.001 if args.optimizer == "Adam" else 0.03
    if args.init and args.run_dir is None:
        p.error("--init requires --run-dir")
    if args.epochs < 1 or not np.isfinite(args.lr) or args.lr <= 0:
        p.error("Expected positive epochs and learning rate")
    return args


if __name__ == "__main__":
    main(parse())
