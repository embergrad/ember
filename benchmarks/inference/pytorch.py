"""PyTorch side of benchmarks/inference/cnn.mojo: the forward time of each layer of
the MNIST and SD19 CNNs, measured the same way (median of many runs).

benchmarks/inference/cnn.mojo imports this module; it can also run on its own:

    uv run python benchmarks/inference/pytorch.py [batch]
"""

import statistics
import sys
import time

import torch

WARMUP = 20
RUNS = 200


def layers(model: str) -> list[tuple[str, torch.nn.Module]]:
    """The layers of a CNN of experiments/, with their names."""
    nn = torch.nn
    if model == "mnist":
        convs = [(1, 32), (32, 64)]
        fc = 64 * 7 * 7
    else:
        convs = [(1, 16), (16, 32), (32, 64)]
        fc = 64 * 16 * 16
    out = []
    for i, (cin, cout) in enumerate(convs, 1):
        out += [
            (f"conv{i}", nn.Conv2d(cin, cout, 3, padding=1)),
            (f"relu{i}", nn.ReLU(inplace=True)),
            (f"pool{i}", nn.MaxPool2d(2)),
        ]
    out += [
        ("flatten", nn.Flatten()),
        ("fc1", nn.Linear(fc, 128)),
        ("relu", nn.ReLU(inplace=True)),
        ("fc2", nn.Linear(128, 10)),
    ]
    return out


def input_shape(model: str, batch: int) -> tuple[int, int, int, int]:
    side = 28 if model == "mnist" else 128
    return (batch, 1, side, side)


def _median_us(fn) -> float:
    for _ in range(WARMUP):
        fn()
    times = []
    for _ in range(RUNS):
        start = time.perf_counter_ns()
        fn()
        times.append(time.perf_counter_ns() - start)
    return statistics.median(times) / 1000


def torch_times(model: str, batch: int) -> list[tuple[str, float]]:
    """(layer, median µs) for each layer, then ("total", µs) for the model."""
    torch.manual_seed(0)
    named = layers(model)
    out = []
    with torch.inference_mode():
        x = torch.randn(input_shape(model, batch))
        for name, layer in named:
            # In-place ReLU would change its input between runs; time a copy-free
            # out-of-place call instead, as Ember's forward does.
            f = torch.relu if isinstance(layer, torch.nn.ReLU) else layer
            out.append((name, _median_us(lambda f=f, x=x: f(x))))
            x = f(x)
        net = torch.nn.Sequential(*(m for _, m in named))
        x0 = torch.randn(input_shape(model, batch))
        out.append(("total", _median_us(lambda: net(x0))))
    return out


def threads() -> int:
    return torch.get_num_threads()


if __name__ == "__main__":
    batch = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    print(f"torch {torch.__version__}, {threads()} threads, batch {batch}")
    for model in ("mnist", "sd19"):
        print(model)
        for name, us in torch_times(model, batch):
            print(f"  {name:8} {us:9.1f} µs")
