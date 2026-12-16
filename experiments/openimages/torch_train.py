"""Matched PyTorch OI-20 run. Defaults to a 336-example OI-Small smoke check."""

import argparse
import hashlib
import json
import math
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from loader import Dataset
from train import (
    ROOT,
    batch_lr,
    build_model,
    event,
    order_for_epoch,
    restore,
    run_split,
    save_checkpoint,
)

SIZE, BATCH, SEED, LR = 128, 128, 42, 0.01
MODEL = "rgb-cnn-16-32-64-128"
COMPILE_MODES = {
    "compiled": "default",
    "reduce-overhead": "reduce-overhead",
    "reduce-overhead-cl": "reduce-overhead",
    "max-autotune": "max-autotune",
}


def digest(state):
    """Hash the ordered Ember parameter arrays independently of ZIP metadata."""
    h = hashlib.sha256()
    for i in range(len(state)):
        p = state[f"p{i}"]
        h.update(str((p.shape, p.dtype.str)).encode())
        h.update(p.tobytes())
    return h.hexdigest()


def export_initial(path):
    """Use a separate process so Ember never initializes in a PyTorch run."""
    import ember

    state = build_model(SIZE, SEED).state_dict()
    info = dict(
        model=MODEL,
        seed=SEED,
        image_size=SIZE,
        ember=ember.__version__,
        sha256=digest(state),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        np.savez(f, metadata=json.dumps(info), **state)
    print("Initial parameters", info)


def read_initial(path):
    with np.load(path, allow_pickle=False) as archive:
        info = json.loads(archive["metadata"].item())
        state = {k: archive[k] for k in archive.files if k != "metadata"}
    if (info["model"], info["seed"], info["image_size"], info["sha256"]) != (
        MODEL,
        SEED,
        SIZE,
        digest(state),
    ):
        raise ValueError("Wrong Ember initialization or array hash mismatch")
    return info, state


class Parameters:
    """Store parameters in Ember's order and shapes for the shared NPZ writer."""

    def __init__(self, model):
        self.params = list(model.parameters())

    def state_dict(self):
        return {
            f"p{i}": p.detach().cpu().numpy().reshape(1, -1)
            if i in (7, 9)
            else p.detach().cpu().numpy()
            for i, p in enumerate(self.params)
        }

    def load_state_dict(self, state):
        import torch

        if len(state) != len(self.params):
            raise ValueError("Expected five weights and five biases")
        with torch.no_grad():
            for i, p in enumerate(self.params):
                a = state[f"p{i}"]
                shape = (1, p.numel()) if i in (7, 9) else tuple(p.shape)
                if (
                    a.shape != shape
                    or a.dtype != np.float32
                    or not np.isfinite(a).all()
                ):
                    raise ValueError(f"Invalid parameter p{i}")
                p.copy_(torch.from_numpy(a).view_as(p))


def make_model(initial):
    import torch
    from torch import nn

    layers = []
    channels = 3
    for width in (16, 32, 64):
        layers.extend(
            [
                nn.Conv2d(channels, width, 3, padding=1),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ]
        )
        channels = width
    layers.extend(
        [
            nn.Flatten(),
            nn.Linear(64 * (SIZE // 8) ** 2, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 20),
        ]
    )
    net = nn.Sequential(*layers).to("cuda", memory_format=torch.contiguous_format)
    params = Parameters(net)
    params.load_state_dict(initial)
    if digest(params.state_dict()) != digest(initial):
        raise RuntimeError("Initial PyTorch parameters differ from Ember")
    return net, params


class Batch:
    """Static NCHW buffers, BF16 autocast and synchronized host metrics."""

    def __init__(self, model, n, training, mode, *, channels_last=False, shared=None):
        import torch

        self.first_step_s = None
        self.replays = 0
        x = torch.empty((n, 3, SIZE, SIZE), device="cuda")
        if channels_last:
            x = x.contiguous(memory_format=torch.channels_last)
        self.input_stride = x.stride()
        y = torch.empty(n, device="cuda", dtype=torch.long)
        # Match the two opaque buffer handles used by Pipeline.steps.
        self.x, self.y = SimpleNamespace(_t=x), SimpleNamespace(_t=y)
        self.slot_steps = 0
        opt = (
            torch.optim.SGD(model.parameters(), lr=batch_lr(LR, n, BATCH))
            if training
            else None
        )

        def forward(images, labels):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                scores = model(images)
                loss = torch.nn.functional.cross_entropy(scores, labels)
            return loss, scores

        # AOTAutograd generates the backward for this full forward/loss graph.
        # Keep the SGD step, host transfers and partial batches outside Dynamo.
        self.predict = predict = (
            shared
            if shared is not None
            else (
                torch.compile(
                    forward,
                    backend="inductor",
                    fullgraph=True,
                    dynamic=False,
                    mode=COMPILE_MODES[mode],
                )
                if mode in COMPILE_MODES
                else forward
            )
        )

        def update():
            opt.zero_grad(set_to_none=True)
            loss, logits = predict(x, y)
            loss.backward()
            opt.step()
            return loss, logits

        graph = None
        if mode == "cuda-graph":
            before = time.perf_counter()
            params = Parameters(model)
            initial = params.state_dict()
            if list(model.buffers()) or any(p.grad is not None for p in params.params):
                raise RuntimeError("Capture expects a fresh model without buffers")
            # Warm the allocator and libraries on a side stream. No dropout,
            # running statistics or optimizer momentum in this workload.
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    x.zero_()
                    y.zero_()
                    for _ in range(3):
                        update()
                torch.cuda.current_stream().wait_stream(stream)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    captured = tuple(t.detach() for t in update())
                # The eager tail uses the same parameters and may replace .grad.
                self._capture_grads = tuple(p.grad for p in params.params)
                opt.zero_grad(set_to_none=True)
                params.load_state_dict(initial)
            self.restored = digest(params.state_dict())
            if opt.state or self.restored != digest(initial):
                raise RuntimeError("Capture failed to restore fresh SGD state")
            torch.cuda.synchronize()
            self.capture_s = time.perf_counter() - before

        def launch():
            if graph is not None:
                graph.replay()
                self.replays += 1
                return captured
            if training:
                return update()
            with torch.no_grad():
                return predict(x, y)

        def sync(images, labels):
            x.copy_(torch.from_numpy(images))
            y.copy_(torch.from_numpy(labels))
            return self.metrics(*launch())

        self._sync = sync
        self._launch = launch

    @staticmethod
    def metrics(loss, logits):
        value, scores = loss.item(), logits.detach().float().cpu().numpy()
        if not math.isfinite(value) or not np.isfinite(scores).all():
            raise FloatingPointError("Non-finite loss or logits")
        return value, scores.argmax(axis=1)

    def run(self):
        if self.first_step_s is None:
            self._start = time.perf_counter()
        self._pending = self._launch()
        self.slot_steps += 1

    def read(self):
        pending, self._pending = self._pending, None
        result = self.metrics(*pending)
        if self.first_step_s is None:
            self.first_step_s = time.perf_counter() - self._start
        return result

    def __call__(self, images, labels):
        if self.first_step_s is not None:
            return self._sync(images, labels)
        start = time.perf_counter()
        result = self._sync(images, labels)
        self.first_step_s = time.perf_counter() - start
        return result


@contextmanager
def training_pipeline(net, batches, mode):
    """Share one SGD model and compiled callable between two static input slots."""
    import torch
    from pipeline import Pipeline

    alternate = Batch(
        net,
        BATCH,
        True,
        mode,
        channels_last=mode == "reduce-overhead-cl",
        shared=batches[BATCH].predict,
    )
    images = torch.empty(
        (2, BATCH, 3, SIZE, SIZE), dtype=torch.float32, pin_memory=True
    )
    labels = torch.empty((2, BATCH), dtype=torch.int32, pin_memory=True)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())

    def upload(x, y, host_x, host_y):
        # Retain NCHW host inputs and the same long-label cast and layout copy.
        with torch.cuda.stream(stream):
            x.copy_(torch.from_numpy(host_x), non_blocking=True)
            y.copy_(torch.from_numpy(host_y), non_blocking=True)
        stream.synchronize()

    try:
        yield Pipeline((images.numpy(), labels.numpy()), alternate, upload)
    finally:
        stream.synchronize()


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    init = p.add_mutually_exclusive_group(required=True)
    init.add_argument("--export-init", type=Path)
    init.add_argument("--init", type=Path)
    p.add_argument(
        "--mode", choices=("eager", *COMPILE_MODES, "cuda-graph"), default="eager"
    )
    p.add_argument("--run-dir", type=Path)
    p.add_argument("--full", action="store_true")
    p.add_argument("--confirm-full", action="store_true")
    p.add_argument("--evaluate-test", type=Path)
    p.add_argument(
        "--pipeline", action="store_true", help="Double-buffer training uploads"
    )
    args = p.parse_args(argv)
    if args.pipeline and (
        args.export_init
        or args.evaluate_test
        or args.mode
        not in ("eager", "cuda-graph", "reduce-overhead", "reduce-overhead-cl")
    ):
        p.error("--pipeline requires eager, cuda-graph or reduce-overhead training")
    if args.full != args.confirm_full or (args.evaluate_test and not args.full):
        p.error("full training and held-out evaluation require --full --confirm-full")
    if args.export_init:
        if args.run_dir or args.full:
            p.error("--export-init runs alone")
    elif not args.run_dir:
        p.error("supply a fresh --run-dir")
    return args


def main(args):
    with ExitStack() as stack:
        _main(args, stack)


def _main(args, stack):
    if args.export_init:
        export_initial(args.export_init)
        return
    started = time.perf_counter()
    import torch

    torch.manual_seed(SEED)
    torch.backends.cudnn.allow_tf32 = False
    compile_times = []
    if args.mode in COMPILE_MODES and not args.evaluate_test:
        from torch import _dynamo

        starts = []

        def begin(*_args, **_kwargs):
            starts.append(time.perf_counter())

        def finish(*_args, **_kwargs):
            compile_times.append(time.perf_counter() - starts.pop())

        _dynamo.on_compile_start(begin)
        _dynamo.on_compile_end(finish)
    info, initial = read_initial(args.init)
    train, val = [
        Dataset(args.root, split, SIZE, pilot=not args.full)
        for split in ("train", "validation")
    ]
    if train.classes != val.classes:
        raise ValueError("Inconsistent class order")
    count, vcount, epochs = (len(train), len(val), 25) if args.full else (336, 336, 1)
    net, params = make_model(initial)
    channels_last = args.mode == "reduce-overhead-cl"
    if channels_last:
        net.to(memory_format=torch.channels_last)
        if digest(params.state_dict()) != info["sha256"] or any(
            not p.is_contiguous(memory_format=torch.channels_last)
            for p in net.parameters()
            if p.ndim == 4
        ):
            raise RuntimeError("Channels-last conversion changed weights or layout")
    config = dict(
        model=MODEL,
        seed=SEED,
        batch_size=BATCH,
        image_size=SIZE,
        precision="bfloat16",
        optimizer="SGD",
        lr=LR,
        partial_batch_lr="proportional",
        dataset="OI-20" if args.full else "OI-Small",
        classes=train.classes,
        manifest_sha256=train.manifest_sha256,
        validation_sha256=val.manifest_sha256,
        train_samples=count,
        val_samples=vcount,
        mode=args.mode,
        framework="pytorch",
        torch=str(torch.__version__),
        numpy=np.__version__,
        source_ember=info["ember"],
        initial_sha256=info["sha256"],
    )

    def batches(n, training=False):
        return {
            k: Batch(
                net,
                k,
                training,
                args.mode if training and k == BATCH else "eager",
                channels_last=channels_last,
            )
            for k in sorted({BATCH, n % BATCH} - {0})
        }

    if channels_last:
        config.update(
            host_layout="NCHW",
            gpu_layout="channels_last",
            input_stride=[SIZE * SIZE * 3, 1, SIZE * 3, 3],
        )
    step = 0
    pipe = None
    if args.evaluate_test:
        epoch, step = restore(args.evaluate_test, params, config)
        if epoch != 25:
            raise ValueError("Expected epoch 25 checkpoint")
    else:
        train_batches = batches(count, True)
        if args.pipeline:
            pipe = stack.enter_context(training_pipeline(net, train_batches, args.mode))
    val_batches = batches(vcount)
    if channels_last:
        stride = val_batches[BATCH].input_stride
        if list(stride) != config["input_stride"]:
            raise RuntimeError("Expected channels-last GPU input")
    folder = args.run_dir
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "last.npz").exists():
        raise FileExistsError("Use a fresh run directory")
    torch.cuda.synchronize()
    startup = time.perf_counter() - started
    with (folder / "metrics.jsonl").open("x", encoding="utf-8") as log:
        event(
            log,
            "run",
            schema=1,
            run_id=folder.name,
            step=step,
            resumed_epoch=epoch if args.evaluate_test else 0,
            epochs=epochs,
            config=config,
            cuda=torch.version.cuda,
            cudnn=torch.backends.cudnn.version(),
            device=torch.cuda.get_device_name(),
            startup_s=startup,
            trainer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            **({"upload_protocol": "pinned-double-buffer"} if pipe else {}),
        )
        if args.evaluate_test:
            test = Dataset(args.root, "test", SIZE, pilot=False)
            if test.classes != train.classes:
                raise ValueError("Test classes disagree")
            net.eval()
            metrics = run_split(test, np.arange(len(test)), batches(len(test)), BATCH)
            event(
                log,
                "metric",
                split="test",
                epoch=epoch,
                step=step,
                manifest_sha256=test.manifest_sha256,
                **metrics,
            )
            print("Test accuracy", metrics["accuracy"])
        else:
            for epoch in range(1, epochs + 1):
                order = order_for_epoch(count, SEED, epoch)
                for split, data, indices, prepared in (
                    ("train", train, order, train_batches),
                    ("val", val, np.arange(vcount), val_batches),
                ):
                    net.train(split == "train")
                    metrics = run_split(
                        data,
                        indices,
                        prepared,
                        BATCH,
                        pipeline=pipe if split == "train" else None,
                    )
                    if split == "train":
                        step += math.ceil(count / BATCH)
                        if epoch == 1:
                            metrics["first_step_s"] = prepared[BATCH].first_step_s
                    event(log, "metric", split=split, epoch=epoch, step=step, **metrics)
                    print(
                        f"{epoch} {split} loss={metrics['loss']:.5f} accuracy={metrics['accuracy']:.2%} wall={metrics['elapsed_s']:.3f}s",
                        flush=True,
                    )
                before = time.perf_counter()
                save_checkpoint(folder / "last.npz", params, config, epoch, step)
                event(
                    log,
                    "checkpoint",
                    epoch=epoch,
                    step=step,
                    elapsed_s=time.perf_counter() - before,
                )
        elapsed = time.perf_counter() - started
        counters = {}
        if args.mode == "cuda-graph" and not args.evaluate_test:
            batch = train_batches[BATCH]
            slots = [batch, pipe.alternate] if pipe else [batch]
            if any(b.restored != info["sha256"] for b in slots):
                raise RuntimeError("Graph setup changed initialization")
            counters = dict(
                capture_s=sum(b.capture_s for b in slots),
                warmup_steps=3 * len(slots),
                graph_replays=sum(b.replays for b in slots),
                restored_initial_sha256=batch.restored,
            )
        if args.mode in COMPILE_MODES and not args.evaluate_test:
            from torch._dynamo.utils import counters as dynamo

            counters = dict(
                compile_s=sum(compile_times),
                compile_events=len(compile_times),
                cudagraph_skips=dynamo["inductor"]["cudagraph_skips"],
                unique_graphs=dynamo["stats"]["unique_graphs"],
                graph_breaks=sum(dynamo["graph_break"].values()),
            )
        if pipe:
            counters["slot_steps"] = [
                train_batches[BATCH].slot_steps,
                pipe.alternate.slot_steps,
            ]
            counters["tail_steps"] = sum(
                b.slot_steps for n, b in train_batches.items() if n != BATCH
            )
        event(log, "end", epoch=epoch, step=step, elapsed_s=elapsed, **counters)


if __name__ == "__main__":
    main(parse_args())
