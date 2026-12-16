"""Matched PyTorch run from an Ember initial checkpoint, via quality_run.sh."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from quality_train import dataset, epoch_train, learning_rate, validate
from train import digest, event, save, SEED


def read_initial(path):
    with np.load(path, allow_pickle=False) as archive:
        info = json.loads(archive["metadata"].item())
        state = {k: archive[k] for k in archive.files if k != "metadata"}
    cfg = info["config"]
    if not (
        info["step"] == info["epoch"] == 0
        and info["epochs"] > 0
        and info["interval"] > 0
        and info["sha256"] == digest(state) == cfg["initial_sha256"]
        and cfg["mode"] == "ember"
        and cfg["model"] == "quality-grid"
        and cfg["seed"] == SEED
        and cfg["optimizer"] == "Adam"
        and cfg["precision"] == "bfloat16"
        and cfg["overlap"]
        and not cfg.get("low_epochs")
        and len(cfg["classes"]) == 20
    ):
        raise ValueError(
            "Expected an initial single-resolution Ember Adam checkpoint with overlapping uploads"
        )
    return info, state


def main(args):
    folder = args.run_dir
    if not args.with_telemetry or set(folder.iterdir()) != {folder / "gpu.jsonl"}:
        raise ValueError("Use quality_run.sh with a fresh Spark telemetry directory")
    start = time.perf_counter()
    import torch
    from quality_torch import build_model, Pipeline, Inference

    info, initial = read_initial(args.init)
    cfg = dict(info["config"], mode=args.mode)
    train = dataset(cfg, "train")
    val = dataset(cfg, "validation")
    for ds, count, split in [(train, cfg["count"], "train"), (val, 1024, "val")]:
        if (
            ds.manifest_sha256 != cfg[split + "_sha256"]
            or ds.classes != cfg["classes"]
            or len(ds) != count
        ):
            raise ValueError(f"{split} split differs from reference")
    torch.manual_seed(SEED)
    torch.backends.cudnn.allow_tf32 = False
    compiled = args.mode == "torch-compiled-cl"
    callbacks = []
    if compiled:
        from torch import _dynamo

        starts = []

        def finish(ctx):
            callbacks.append(
                dict(
                    trigger=ctx.callback_trigger.name,
                    elapsed_s=time.perf_counter() - starts.pop(),
                )
            )

        _dynamo.on_compile_start(lambda *_: starts.append(time.perf_counter()))
        _dynamo.on_compile_end(finish)
    model = build_model(cfg, initial, channels_last=compiled)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    infer = Inference(model, cfg, compiled)
    shape = (25, 8, 8) if cfg["dataset"] == "original" else train.shape
    with (
        Pipeline(model, opt, cfg, shape, compiled) as pipe,
        (folder / "metrics.jsonl").open("x") as log,
    ):
        pipe.prepare(len(train))
        if digest(model.snapshot()) != info["sha256"]:
            raise RuntimeError("Checkpoint mapping changed initial state")
        epoch_count, interval = info["epochs"], info["interval"]
        save(
            folder / "initial.npz",
            model.snapshot(),
            config=cfg,
            epoch=0,
            step=0,
            epochs=epoch_count,
            interval=interval,
        )
        event(
            log,
            "run",
            run_id=folder.name,
            config=cfg,
            loader=train.loader_info,
            epochs=epoch_count,
            interval=interval,
            startup_s=time.perf_counter() - start,
            torch=str(torch.__version__),
            cuda=torch.version.cuda,
            cudnn=torch.backends.cudnn.version(),
            input_stride=infer.x.stride(),
            sources={
                p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in Path(__file__).parent.glob("quality_*.py")
            },
        )
        step = 0
        best = -1
        for epoch in range(epoch_count + 1):
            if epoch:
                lr = learning_rate(cfg, epoch)
                for group in opt.param_groups:
                    group["lr"] = lr
                mark = len(callbacks)
                stats = epoch_train(pipe, train, cfg, epoch)
                step += stats["steps"]
                event(
                    log,
                    "metric",
                    epoch=epoch,
                    step=step,
                    split="train",
                    lr=lr,
                    recapture_s=0.0,
                    size=cfg["size"],
                    batch=cfg["batch"],
                    first_step_s=pipe.first_step_s if epoch == 1 else None,
                    compile_events=callbacks[mark:],
                    **stats,
                )
                print(epoch, "train", stats["loss"], stats["elapsed_s"], flush=True)
            if epoch not in (0, 1, epoch_count) and epoch % interval:
                continue
            mark = len(callbacks)
            logits, metrics = validate(val, infer, cfg)
            event(
                log,
                "metric",
                epoch=epoch,
                step=step,
                split="val",
                size=cfg["size"],
                batch=cfg["batch"],
                compile_events=callbacks[mark:],
                **metrics,
            )
            print(epoch, "val", metrics["map50"], metrics["elapsed_s"], flush=True)
            if epoch and metrics["map50"] > best:
                best = metrics["map50"]
                temp = folder / "best.tmp"
                sha = save(
                    temp,
                    model.snapshot(),
                    config=cfg,
                    epoch=epoch,
                    step=step,
                    map50=best,
                )
                temp.replace(folder / "best.npz")
                np.save(folder / "best_logits.npy", logits)
                event(log, "checkpoint", epoch=epoch, step=step, sha256=sha, map50=best)
        sha = save(
            folder / "final.npz",
            model.snapshot(),
            config=cfg,
            epoch=epoch,
            step=step,
            map50=metrics["map50"],
        )
        counters = {}
        if compiled:
            from torch._dynamo.utils import counters as counts

            counters = dict(
                unique_graphs=counts["stats"]["unique_graphs"],
                graph_breaks=sum(counts["graph_break"].values()),
                cudagraph_skips=counts["inductor"]["cudagraph_skips"],
            )
        event(
            log,
            "end",
            epoch=epoch,
            step=step,
            sha256=sha,
            best_map50=best,
            elapsed_s=time.perf_counter() - start,
            **counters,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init", type=Path, required=True)
    parser.add_argument(
        "--mode", choices=("torch-eager", "torch-compiled-cl"), required=True
    )
    parser.add_argument("--with-telemetry", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--run-dir", type=Path, required=True)
    main(parser.parse_args())
