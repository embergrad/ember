"""One reproducible GPU training run. See docs/performance/gpu-playbook.md."""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

COMPILE_MODES = {
    "compile": "default",
    "reduce-overhead": "reduce-overhead",
    "max-autotune": "max-autotune",
}

DATA = Path(__file__).resolve().parents[1] / "data"
# Dataset and model -> image side, batch, convolution widths, hidden size, SGD rate.
MODELS = {
    ("mnist", "mlp"): (28, 64, (), 128, 0.1),
    ("mnist", "cnn"): (28, 64, (32, 64), 128, 0.05),
    ("sd19", "mlp"): (128, 128, (), 1024, 0.01),
    ("sd19", "cnn"): (128, 128, (16, 32, 64), 128, 0.02),
}


def network(nn, device, side, channels, hidden):
    layers = []
    inputs = 1
    for outputs in channels:
        layers.extend(
            [
                nn.Conv2d(inputs, outputs, 3, padding=1, device=device),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ]
        )
        side //= 2
        inputs = outputs
    if channels:
        layers.append(nn.Flatten())
    layers.extend(
        [
            nn.Linear(inputs * side * side, hidden, device=device),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, 10, device=device),
        ]
    )
    return nn.Sequential(*layers)


def initial(shape, rng):
    # Both frameworks receive exactly the same weights and zero biases.
    # Ember stores linear biases as row vectors. All weights here have
    # at least ten output features.
    if len(shape) == 1 or shape[0] == 1:
        return np.zeros(shape, np.float32)
    fan = sum(shape) if len(shape) == 2 else math.prod(shape[1:])
    limit = math.sqrt(6.0 / fan)
    return rng.uniform(-limit, limit, shape).astype(np.float32)


def ember_steps(args, shape, spec):
    import ember

    if not ember.gpu_count():
        raise RuntimeError("Ember cannot see a GPU")
    ember.set_float32_matmul_precision(
        "high" if args.precision == "tf32" else "highest"
    )
    # The playbook compares the current checkout with pre-0.4 wheels too.
    nn = getattr(ember, "nn", ember)
    optim = getattr(ember, "optim", ember)
    autograd = getattr(ember, "autograd", ember)
    functional = getattr(nn, "functional", ember)
    model = network(nn, "gpu", *spec[:-1])
    rng = np.random.default_rng(42)
    for p in model.parameters():
        p.assign(initial(p.shape, rng))
    opt = optim.SGD(model.parameters(), lr=spec[-1])
    tape = autograd.Tape("bfloat16" if args.precision == "bf16" else "float32")
    x = ember.Tensor.zeros(shape, device="gpu")
    y = ember.Tensor.zeros((shape[0],), dtype="int32", device="gpu")
    out = ember.Tensor.zeros((), device="gpu")

    def step():
        opt.zero_grad()
        loss = functional.cross_entropy(model(tape.input(x)), y)
        tape.backward(loss)
        opt.step()
        out.copy_from(loss)
        tape.reset()

    graph = ember.capture(step) if args.mode == "graph" else None

    def train(images, labels):
        x.copy_from(images)
        y.copy_from(labels)
        if graph is None:
            step()
        else:
            graph.replay()
        return out.item()

    def predict(images):
        logits = model(tape.input(ember.Tensor(images, device="gpu"))).numpy()
        tape.reset()
        return logits.argmax(axis=1)

    return train, predict, ember.__version__, None


def torch_steps(args, shape, spec):
    import torch

    torch.backends.cuda.matmul.allow_tf32 = args.precision == "tf32"
    torch.backends.cudnn.allow_tf32 = args.precision == "tf32"
    model = network(torch.nn, "cuda", *spec[:-1])
    opt = torch.optim.SGD(model.parameters(), lr=spec[-1])
    x = torch.zeros(shape, device="cuda")
    y = torch.zeros(shape[0], dtype=torch.long, device="cuda")
    compile_time = None
    forward = model
    if args.mode in COMPILE_MODES:
        # One model per process. Include lazy compilation and later recompiles.
        # The callback signature differs between PyTorch versions.
        from torch import _dynamo

        compile_time = {"seconds": 0.0, "events": 0}
        starts = []

        def begin(*_args, **_kwargs):
            starts.append(time.perf_counter())

        def finish(*_args, **_kwargs):
            compile_time["seconds"] += time.perf_counter() - starts.pop()
            compile_time["events"] += 1

        _dynamo.on_compile_start(begin)
        _dynamo.on_compile_end(finish)
        forward = torch.compile(model, mode=COMPILE_MODES[args.mode])

    @torch.no_grad()
    def reset():
        rng = np.random.default_rng(42)
        for p in model.parameters():
            p.copy_(torch.from_numpy(initial(p.shape, rng)))

    def step():
        opt.zero_grad(set_to_none=True)
        with torch.autocast(
            "cuda", dtype=torch.bfloat16, enabled=args.precision == "bf16"
        ):
            loss = torch.nn.functional.cross_entropy(forward(x), y)
        loss.backward()
        opt.step()
        return loss.detach()

    reset()
    graph = None
    if args.mode == "graph":
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                step()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = step()
        # Warm-up changed weights. Plain SGD has no momentum buffers.
        reset()
    torch.cuda.synchronize()

    def train(images, labels):
        x.copy_(torch.from_numpy(images))
        y.copy_(torch.from_numpy(labels))
        if graph is None:
            return step().item()
        graph.replay()
        return out.item()

    @torch.no_grad()
    def predict(images):
        with torch.autocast(
            "cuda", dtype=torch.bfloat16, enabled=args.precision == "bf16"
        ):
            return model(torch.from_numpy(images).cuda()).argmax(1).cpu().numpy()

    return train, predict, str(torch.__version__), compile_time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["mnist", "sd19"])
    parser.add_argument("model", choices=["mlp", "cnn"])
    parser.add_argument("backend", choices=["ember", "torch"])
    parser.add_argument("--precision", choices=["fp32", "tf32", "bf16"], default="fp32")
    parser.add_argument(
        "--mode", choices=["eager", "graph", *COMPILE_MODES], default="eager"
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Only two training batches and one evaluation batch",
    )
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("Use a positive epoch count")
    if args.backend == "ember" and args.mode in COMPILE_MODES:
        parser.error("Only PyTorch supports compiled model modes")
    side, batch, channels, hidden, lr = MODELS[args.dataset, args.model]
    shape = (batch, 1, side, side) if channels else (batch, side * side)
    folder = DATA / args.dataset
    mean, std = (
        np.load(folder / "stats.npy") if args.dataset == "sd19" else (0.1307, 0.3081)
    )
    scale, shift = np.float32(1 / (255 * std)), np.float32(-mean / std)

    def load(split):
        images = np.load(folder / f"{split}_images.npy", mmap_mode="r")
        labels = np.load(folder / f"{split}_labels.npy").astype(np.int32)
        return images.reshape(-1, *shape[1:]), labels

    images, labels = load("train")
    test, targets = load("test")
    steps = 2 if args.smoke else len(labels) // batch
    count = batch if args.smoke else len(targets)
    setup = ember_steps if args.backend == "ember" else torch_steps
    setup_start = time.perf_counter()
    train, predict, version, compile_time = setup(
        args, shape, (side, channels, hidden, lr)
    )
    setup_seconds = time.perf_counter() - setup_start
    first_step_seconds = None
    rng = np.random.default_rng(42)
    for epoch in range(1, (1 if args.smoke else args.epochs) + 1):
        order = rng.permutation(len(labels))[: steps * batch].reshape(steps, batch)
        total = 0.0
        start = time.perf_counter()
        for idx in order:
            total += train(images[idx] * scale + shift, labels[idx])
            if first_step_seconds is None:
                first_step_seconds = time.perf_counter() - start
        seconds = time.perf_counter() - start
        if not math.isfinite(total):
            raise ValueError("Non-finite training loss")
        correct = 0
        for offset in range(0, count, batch):
            rows = slice(offset, min(offset + batch, count))
            correct += int((predict(test[rows] * scale + shift) == targets[rows]).sum())
        print(
            json.dumps(
                {
                    **vars(args),
                    "version": version,
                    "compile_mode": COMPILE_MODES.get(args.mode),
                    "compile_seconds": compile_time["seconds"]
                    if compile_time
                    else None,
                    "compile_events": compile_time["events"] if compile_time else 0,
                    "setup_seconds": setup_seconds,
                    "first_step_seconds": first_step_seconds,
                    "epoch": epoch,
                    "batch": batch,
                    "steps": steps,
                    "seconds": seconds,
                    "ms_per_step": seconds * 1000 / steps,
                    "images_per_second": steps * batch / seconds,
                    "loss": total / steps,
                    "accuracy_pct": 100 * correct / count,
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
