"""Single-scale stride-16 detector using only Ember's public Python API."""

import numpy as np


def build_model(classes, seed=42, device="gpu"):
    import ember
    from ember import nn

    ember.seed(seed)
    layers = []
    channels = 3
    for width in (16, 32, 64, 96):
        layers.extend(
            (
                nn.Conv2d(channels, width, 3, padding=1, device=device),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )
        )
        channels = width
    layers.extend(
        (nn.Conv2d(96, 96, 3, padding=1, device=device), nn.ReLU(inplace=True))
    )
    # Start near the center of each cell, with low object and class scores.
    head = nn.Conv2d(96, 5 + classes, 1, device=device)
    head.weight.assign(head.weight.numpy() * np.float32(0.1))
    bias = np.zeros(head.bias.shape, dtype=np.float32)
    bias[0] = -2
    bias[5:] = -1
    head.bias.assign(bias)
    return nn.Sequential(*layers, head)


def detection_loss(logits, targets, weights):
    """The loader masks background box/classes and normalizes by batch size."""
    delta = logits.sigmoid() - targets
    return ((delta * delta) * weights).sum()


class Batch:
    """Fixed buffers for training (lr supplied) or evaluation with a loss."""

    def __init__(
        self,
        model,
        count,
        size,
        classes,
        *,
        lr=None,
        graph=False,
        inputs=None,
        optimizer="SGD",
    ):
        import ember

        device = model.parameters()[0].device
        shape = (count, 5 + classes, size // 16, size // 16)
        self.x, self.y, self.weights = inputs or (
            ember.Tensor.zeros((count, 3, size, size), device=device),
            ember.Tensor.zeros(shape, device=device),
            ember.Tensor.zeros(shape, device=device),
        )
        self.loss = ember.Tensor.zeros((), device=device)
        self.scores = ember.Tensor.zeros(shape, device=device)
        tape = ember.autograd.Tape("bfloat16")
        factory = {"SGD": ember.optim.SGD, "Adam": ember.optim.Adam}[optimizer]
        opt = factory(model.parameters(), lr=lr) if lr is not None else None

        def forward():
            logits = model(tape.input(self.x))
            self.scores.copy_from(logits)
            loss = detection_loss(logits, tape.input(self.y), tape.input(self.weights))
            self.loss.copy_from(loss)
            return loss

        def step():
            if opt is None:
                with ember.no_grad():
                    forward()
            else:
                opt.zero_grad()
                tape.backward(forward())
                opt.step()
            tape.reset()

        self.run = ember.capture(step, device=device).replay if graph else step

    def __call__(self, images, targets, weights):
        self.x.copy_from(images)
        self.y.copy_from(targets)
        self.weights.copy_from(weights)
        self.run()
        return self.read()

    def read(self):
        return self.loss.item(), self.scores.numpy()


class Inference:
    """Logits only, with neither labels nor objective in the captured graph."""

    def __init__(self, model, count, size, classes, *, graph=True):
        import ember

        device = model.parameters()[0].device
        self.x = ember.Tensor.zeros((count, 3, size, size), device=device)
        self.scores = ember.Tensor.zeros(
            (count, 5 + classes, size // 16, size // 16), device=device
        )
        tape = ember.autograd.Tape("bfloat16")

        def step():
            with ember.no_grad():
                self.scores.copy_from(model(tape.input(self.x)))
            tape.reset()

        self.run = ember.capture(step, device=device).replay if graph else step

    def __call__(self, images):
        self.x.copy_from(images)
        self.run()
        return self.scores.numpy()
