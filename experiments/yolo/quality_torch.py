"""PyTorch counterpart to quality_model, loaded from an exact Ember checkpoint."""

import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from quality_loss import objective_loss


class Detector(nn.Module):
    """Match Ember's parameter order, including the optional branches."""

    def __init__(self, cfg):
        super().__init__()
        layers = []
        channels = 3
        for width in (16, 32, 64, 96):
            layers.append(nn.Conv2d(channels, width, 3, padding=1))
            channels = width
        layers.extend((nn.Conv2d(96, 96, 3, padding=1), nn.Conv2d(96, 25, 1)))
        self.base = nn.ModuleList(layers)
        deeper = cfg.get("deeper", False)
        widths = [64, 96, 96] if cfg["stage"] != "base" else []
        if deeper:
            widths.append(96)
        self.norms = nn.ModuleList(nn.BatchNorm2d(width) for width in widths)
        self.small = (
            nn.Sequential(
                nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(True), nn.Conv2d(64, 25, 1)
            )
            if cfg["multiscale"]
            else None
        )
        self.residual = nn.Conv2d(96, 96, 3, padding=1, bias=False) if deeper else None
        self.projection = (
            nn.Conv2d(96, 64, 1, bias=False) if cfg.get("pyramid", False) else None
        )
        self.pool_first = cfg["pool_first"]
        self.objective = "mse" if cfg["stage"] in ("base", "bn") else cfg["stage"]
        g = cfg["size"] // 16
        if self.small is not None:
            self.register_buffer(
                "grid",
                torch.cat((torch.full((4 * g * g,), 2 * g), torch.full((g * g,), g)))
                .reshape(1, 1, 1, -1)
                .bfloat16(),
                persistent=False,
            )
        else:
            self.grid = g

    def tensors(self):
        return [
            *self.parameters(),
            *(v for n in self.norms for v in (n.running_mean, n.running_var)),
        ]

    def snapshot(self):
        return {
            f"p{i}": p.detach().cpu().numpy().copy()
            for i, p in enumerate(self.tensors())
        }

    def normalize(self, x, i, training):
        norm = self.norms[i]
        # Fixed 0.1 EMA like Ember. The native operation uses FP32 statistics.
        return F.batch_norm(
            x,
            norm.running_mean,
            norm.running_var,
            norm.weight,
            norm.bias,
            training,
            0.1,
            1e-5,
        )

    def forward(self, x, training):
        for i in range(4):
            x = self.base[i](x)
            x = (
                F.relu_(F.max_pool2d(x, 2))
                if self.pool_first and not training
                else F.max_pool2d(F.relu_(x), 2)
            )
            if self.norms and i >= 2:
                x = self.normalize(x, i - 2, training)
            if i == 2 and self.small is not None:
                if self.projection is None:
                    fine = self.small(x)
                else:
                    lateral = x
        x = self.base[4](x)
        if self.norms:
            x = self.normalize(x, 2, training)
        x = F.relu_(x)
        if self.residual is not None:
            x = F.relu_(x + self.normalize(self.residual(x), 3, training))
        if self.projection is not None:
            fine = self.small(
                lateral
                + F.interpolate(self.projection(x), scale_factor=2, mode="nearest")
            )
        x = self.base[5](x)
        if self.small is not None:
            return torch.cat([a.flatten(2).unsqueeze(2) for a in (fine, x)], dim=3)
        return x

    def train_forward(self, x, y, w):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = self(x, True)
        return objective_loss(
            z, y.bfloat16(), w.bfloat16(), self.objective, self.grid
        ), z

    def predict(self, x):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return self(x, False)


def build_model(config, initial, *, channels_last=False, device="cuda"):
    model = Detector(config).to(device)
    if channels_last:
        model.to(memory_format=torch.channels_last)
        # Keep the broadcast grid in its original dense storage.
        if model.small is not None:
            model.grid = model.grid.contiguous()
    tensors = model.tensors()
    if set(initial) != {f"p{i}" for i in range(len(tensors))}:
        raise ValueError("Unexpected checkpoint layout")
    with torch.no_grad():
        for i, p in enumerate(tensors):
            a = initial[f"p{i}"]
            if (
                a.shape != tuple(p.shape)
                or a.dtype != np.float32
                or not np.isfinite(a).all()
            ):
                raise ValueError(f"Bad checkpoint value p{i}")
            p.copy_(torch.from_numpy(a))
    return model


def compiled(fn, enabled):
    if not enabled:
        return fn
    return torch.compile(
        fn, backend="inductor", fullgraph=True, dynamic=False, mode="reduce-overhead"
    )


class Inference:
    def __init__(self, model, cfg, compile_cl):
        self.x = torch.empty(
            (cfg["batch"], 3, cfg["size"], cfg["size"]),
            device="cuda",
            memory_format=torch.channels_last
            if compile_cl
            else torch.contiguous_format,
        )
        self.forward = compiled(model.predict, compile_cl)

    @torch.no_grad()
    def __call__(self, images):
        self.x.copy_(torch.from_numpy(images))
        return self.forward(self.x).float().cpu().numpy()


class Slot:
    def __init__(self, count, shapes, channels_last):
        self.host = [
            torch.empty((count, *s), dtype=torch.float32, pin_memory=True)
            for s in shapes
        ]
        self.inputs = [
            torch.empty_like(
                t,
                device="cuda",
                memory_format=torch.channels_last
                if i == 0 and channels_last
                else torch.contiguous_format,
            )
            for i, t in enumerate(self.host)
        ]
        self.done = torch.cuda.Event()
        self.uploaded = torch.cuda.Event()
        self.done.record()
        self.pending = False

    def stage(self, stream, fill, items):
        if self.pending:
            self.uploaded.synchronize()
        fill(items, *(h.numpy() for h in self.host))
        with torch.cuda.stream(stream):
            stream.wait_event(self.done)
            for x, h in zip(self.inputs, self.host, strict=True):
                x.copy_(h, non_blocking=True)
            self.uploaded.record()
        self.pending = True


class Pipeline:
    """One model and Adam instance, two full pinned slots and an exact tail."""

    def __init__(self, model, optimizer, cfg, target_shape, compile_cl):
        self.optimizer = optimizer
        self.batch = cfg["batch"]
        self.shapes = ((3, cfg["size"], cfg["size"]), target_shape, target_shape)
        self.stream = torch.cuda.Stream()
        self.forward = compiled(model.train_forward, compile_cl)
        self.eager = model.train_forward
        self.channels_last = compile_cl
        self.slots = {}
        self.first_step_s = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.stream.synchronize()
        torch.cuda.current_stream().synchronize()
        self.slots.clear()

    def prepare(self, count):
        full, tail = divmod(count, self.batch)
        keys = [(self.batch, i) for i in range(min(full, 2))]
        if tail:
            keys.append((tail, 0))
        for key in keys:
            if key not in self.slots:
                self.slots[key] = Slot(key[0], self.shapes, self.channels_last)

    def run(self, order, fill):
        self.prepare(len(order))
        if not len(order):
            return
        compute = torch.cuda.current_stream()

        def stage(offset):
            items = order[offset : offset + self.batch]
            slot = self.slots[
                len(items),
                (offset // self.batch) % 2 if len(items) == self.batch else 0,
            ]
            slot.stage(self.stream, fill, items)
            return items, slot

        if self.first_step_s is None:
            start = time.perf_counter()
        current = stage(0)
        try:
            for offset in range(self.batch, len(order) + self.batch, self.batch):
                items, slot = current
                compute.wait_event(slot.uploaded)
                self.optimizer.zero_grad(set_to_none=True)
                fn = self.forward if len(items) == self.batch else self.eager
                loss, z = fn(*slot.inputs)
                loss.backward()
                self.optimizer.step()
                if offset < len(order):
                    current = stage(offset)
                result = loss.item(), z.detach().float().cpu().numpy()
                del loss, z
                slot.done.record()
                if self.first_step_s is None:
                    self.first_step_s = time.perf_counter() - start
                yield items, result
        finally:
            self.stream.synchronize()
            compute.synchronize()
