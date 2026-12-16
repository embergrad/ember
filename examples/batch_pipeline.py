"""Use the same SGD training loop on CPU or with double-buffered GPU inputs."""

import numpy as np

import ember


def train(device="cpu", *, overlap=True):
    rng = np.random.default_rng(42)
    samples = rng.random((259, 16), dtype=np.float32)
    labels = rng.integers(0, 3, size=len(samples), dtype=np.int32)
    ember.seed(42)
    model = ember.nn.Linear(16, 3, device=device)
    optimizer = ember.optim.SGD(model.parameters(), lr=0.01)

    def make_step(x, y):
        tape = ember.autograd.Tape()
        loss = ember.Tensor.zeros((), device=device)

        def step():
            optimizer.zero_grad()
            value = ember.nn.functional.cross_entropy(model(tape.input(x)), y)
            loss.copy_from(value)
            tape.backward(value)
            optimizer.step()
            tape.reset()

        launch = step
        if device == "gpu" and x.shape[0] == 64:
            launch = ember.capture(step).replay
        return launch, loss.item

    def fill(rows, x, y):
        np.take(samples, rows, axis=0, out=x)
        np.take(labels, rows, out=y)

    specs = [((16,), "float32"), ((), "int32")]
    with ember.data.BatchPipeline(
        64, specs, make_step, device=device, overlap=overlap
    ) as batches:
        for epoch in range(2):
            order = rng.permutation(len(samples))
            total = sum(len(rows) * loss for rows, loss in batches.run(order, fill))
            print(epoch, total / len(order))
    return model.state_dict()


if __name__ == "__main__":
    train("gpu" if ember.gpu_count() else "cpu")
