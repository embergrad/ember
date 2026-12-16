"""PyTorch counterpart to the single-scale Ember detector."""

import numpy as np
import torch
from torch import nn


def build_model(classes, initial, *, channels_last=False, device="cuda"):
    layers = []
    channels = 3
    for width in (16, 32, 64, 96):
        layers.extend(
            (nn.Conv2d(channels, width, 3, padding=1), nn.ReLU(True), nn.MaxPool2d(2))
        )
        channels = width
    layers.extend(
        (nn.Conv2d(96, 96, 3, padding=1), nn.ReLU(True), nn.Conv2d(96, 5 + classes, 1))
    )
    layout = torch.channels_last if channels_last else torch.contiguous_format
    model = nn.Sequential(*layers).to(device, memory_format=layout)
    if len(initial) != len(list(model.parameters())):
        raise ValueError("Wrong number of detector parameters")
    with torch.no_grad():
        for i, p in enumerate(model.parameters()):
            a = initial[f"p{i}"]
            if (
                a.shape != tuple(p.shape)
                or a.dtype != np.float32
                or not np.isfinite(a).all()
            ):
                raise ValueError(f"Bad initial parameter p{i}")
            p.copy_(torch.from_numpy(a))
    return model


def predict(model, images, targets, weights):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(images)
    # Keep the entire objective in BF16, including the final scalar.
    delta = logits.sigmoid() - targets.bfloat16()
    loss = ((delta * delta) * weights.bfloat16()).sum()
    return loss, logits


class Batch:
    """Fixed GPU buffers, eager SGD and synchronous host reads."""

    def __init__(
        self,
        model,
        count,
        size,
        classes,
        *,
        lr=None,
        optimizer="SGD",
        compiled=False,
        channels_last=False,
    ):
        layout = torch.channels_last if channels_last else torch.contiguous_format
        self.x = torch.empty(
            (count, 3, size, size), device="cuda", memory_format=layout
        )
        self.y = torch.empty(
            (count, 5 + classes, size // 16, size // 16), device="cuda"
        )
        self.weights = torch.empty_like(self.y)
        self.model = model
        factory = {"SGD": torch.optim.SGD, "Adam": torch.optim.Adam}[optimizer]
        self.optimizer = factory(model.parameters(), lr=lr) if lr is not None else None
        self.forward = (
            torch.compile(
                predict,
                backend="inductor",
                fullgraph=True,
                dynamic=False,
                mode="reduce-overhead",
            )
            if compiled
            else predict
        )

    def __call__(self, images, targets, weights):
        for dst, src in ((self.x, images), (self.y, targets), (self.weights, weights)):
            dst.copy_(torch.from_numpy(src))
        if self.optimizer is not None:
            self.optimizer.zero_grad(set_to_none=True)
            loss, scores = self.forward(self.model, self.x, self.y, self.weights)
            loss.backward()
            self.optimizer.step()
        else:
            with torch.no_grad():
                loss, scores = self.forward(self.model, self.x, self.y, self.weights)
        return loss.item(), scores.detach().float().cpu().numpy()


class Inference:
    """Same input placement and FP32 host scores, with no training objective."""

    def __init__(self, model, count, size, *, compiled=False, channels_last=False):
        layout = torch.channels_last if channels_last else torch.contiguous_format
        self.x = torch.empty(
            (count, 3, size, size), device="cuda", memory_format=layout
        )
        self.model = (
            torch.compile(
                model,
                backend="inductor",
                fullgraph=True,
                dynamic=False,
                mode="reduce-overhead",
            )
            if compiled
            else model
        )

    @torch.no_grad()
    def __call__(self, images):
        self.x.copy_(torch.from_numpy(images))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            scores = self.model(self.x)
        return scores.float().cpu().numpy()
