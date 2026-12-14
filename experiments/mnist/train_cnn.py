"""The CNN of experiments/mnist/train_cnn.mojo, trained from Python with the
`ember-mojo` package: same model, data and SGD.

    pip install ember-mojo
    python experiments/mnist/train_cnn.py [epochs]

Download the data first with `python experiments/mnist/download.py`.
"""

import pathlib
import sys
import time

import numpy as np

import ember

DATA_DIR = pathlib.Path(__file__).resolve().parents[2] / "data" / "mnist"
BATCH = 64
LR = 0.05
SEED = 42
EVAL_BATCH = 500
# Normalize bytes b to (b / 255 - mean) / std while gathering batches.
SCALE = np.float32(1.0 / (255.0 * 0.3081))
SHIFT = np.float32(-0.1307 / 0.3081)


def load(split: str) -> tuple[np.ndarray, np.ndarray]:
    """The images as [N, 1, 28, 28] bytes, memory-mapped, and the labels."""
    images = np.load(DATA_DIR / f"{split}_images.npy", mmap_mode="r")
    labels = np.load(DATA_DIR / f"{split}_labels.npy").astype(np.int64)
    return images.reshape(len(images), 1, 28, 28), labels


def batch(images: np.ndarray, idx) -> np.ndarray:
    """Gather byte images and normalize them as float32."""
    x = images[idx].astype(np.float32)
    x *= SCALE
    x += SHIFT
    return x


def main() -> None:
    epochs = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    ember.seed(SEED)
    rng = np.random.default_rng(SEED)
    train_x, train_y = load("train")
    test_x, test_y = load("test")

    model = ember.nn.Sequential(
        ember.nn.Conv2d(1, 32, 3, padding=1),
        ember.nn.ReLU(inplace=True),
        ember.nn.MaxPool2d(2),
        ember.nn.Conv2d(32, 64, 3, padding=1),
        ember.nn.ReLU(inplace=True),
        ember.nn.MaxPool2d(2),
        ember.nn.Flatten(),
        ember.nn.Linear(64 * 7 * 7, 128),
        ember.nn.ReLU(inplace=True),
        ember.nn.Linear(128, 10),
    )
    opt = ember.optim.SGD(model.parameters(), lr=LR)
    tape = ember.autograd.Tape()
    n = len(train_y)
    steps = n // BATCH  # drop the last partial batch
    print(f"ember {ember.__version__}")
    for epoch in range(1, epochs + 1):
        order = rng.permutation(n)
        start = time.perf_counter()
        total_loss = 0.0
        for step in range(steps):
            idx = order[step * BATCH : (step + 1) * BATCH]
            loss = ember.nn.functional.cross_entropy(model(tape.input(batch(train_x, idx))), train_y[idx])
            tape.backward(loss)
            opt.step()
            opt.zero_grad()
            total_loss += loss.item()
            tape.reset()
        seconds = time.perf_counter() - start
        correct = 0
        for i in range(0, len(test_y), EVAL_BATCH):
            rows = slice(i, i + EVAL_BATCH)
            pred = model(batch(test_x, rows)).argmax(axis=1)
            correct += int((pred == test_y[rows]).sum())
        print(
            f"epoch {epoch} | loss {total_loss / steps:.4f} | test accuracy "
            f"{100 * correct / len(test_y):.2f} % | {seconds:.2f} s"
        )


if __name__ == "__main__":
    main()
