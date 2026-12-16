"""Quality ablations for the dense detector, isolated from the v1 benchmark."""

import ember
import numpy as np

import ember_model
from quality_loss import objective_loss


def nearest2x(x):
    """Replicate each stride-16 feature into its four stride-8 cells."""
    n, c, h, w = x.shape
    tiled = x.reshape(n * c, h, 1, w, 1).expand(n * c, h, 2, w, 2)
    return tiled.contiguous().view(n, c, 2 * h, 2 * w)


class BatchNorm:
    """Channel normalization with trainable affine parameters and FP32 EMA."""

    def __init__(self, width, device):
        ones = np.ones(width, np.float32)
        zeros = np.zeros_like(ones)
        self.gamma = ember.nn.Parameter(ones, device=device)
        self.beta = ember.nn.Parameter(zeros, device=device)
        self.mean = ember.Tensor(zeros, device=device)
        self.variance = ember.Tensor(ones, device=device)
        self.scratch = ember.Tensor(zeros, device=device)

    def update(self, dest, value, scale):
        # Capture a device copy to FP32, not a host read or a gradient path.
        self.scratch.copy_from(value)
        dest.copy_from(dest * 0.9 + self.scratch * (0.1 * scale))

    def __call__(self, tape, x, training):
        b, c, h, w = x.shape
        n = b * h * w
        # The contiguous matrix uses Ember's parallel sum_rows for channel
        # sums in both directions. Center before squaring for numerical stability.
        if training:
            rows = x.permute(0, 2, 3, 1).contiguous().view(n, c)
            if n < 2:
                raise ValueError(
                    "Batch normalization needs two or more values per channel"
                )
            mean = rows.sum(0) / n
            centered = rows - mean
            variance = (centered * centered).sum(0) / n
            self.update(self.mean, mean, 1)
            self.update(self.variance, variance, n / (n - 1))
        else:
            # Frozen statistics broadcast directly in NCHW for inference.
            centered = x - tape.input(self.mean).view(1, c, 1, 1)
            variance = tape.input(self.variance)
        scale = tape.param(self.gamma) / (variance + 1e-5).sqrt()
        shift = tape.param(self.beta)
        if not training:
            return centered * scale.view(1, c, 1, 1) + shift.view(1, c, 1, 1)
        out = centered * scale + shift
        return out.view(b, h, w, c).permute(0, 3, 1, 2).contiguous()


class Detector:
    def __init__(
        self, classes, seed, device, bn, multiscale, deeper=False, pyramid=False
    ):
        if deeper and not bn:
            raise ValueError("The deeper backbone requires batch normalization")
        if pyramid and not (bn and multiscale):
            raise ValueError("The pyramid requires normalization and both heads")
        self.base = ember_model.build_model(classes, seed, device)
        self.norms = [BatchNorm(c, device) for c in (64, 96, 96)] if bn else []
        self.multiscale = multiscale
        if multiscale:
            # A sibling branch after pool 3 sees twice the spatial resolution.
            # Construct it last so all original 12 parameters keep their seed.
            head = ember.nn.Conv2d(64, 5 + classes, 1, device=device)
            head.weight.assign(head.weight.numpy() * np.float32(0.1))
            head.bias.assign(self.base[14].bias.numpy())
            self.small = ember.nn.Sequential(
                ember.nn.Conv2d(64, 64, 3, padding=1, device=device),
                ember.nn.ReLU(inplace=True),
                head,
            )
        self.residual = None
        if deeper:
            # Keep the optional block at stride 16 and initialize the new
            # branch near the identity without starving it of gradients.
            self.residual = ember.nn.Conv2d(
                96, 96, 3, padding=1, bias=False, device=device
            )
            norm = BatchNorm(96, device)
            norm.gamma.assign(np.full(96, 0.1, np.float32))
            self.norms.append(norm)
        # Project at the smaller resolution. The lateral features are already
        # 64 channels wide, so no additional convolution is needed there.
        self.projection = None
        if pyramid:
            self.projection = ember.nn.Conv2d(96, 64, 1, bias=False, device=device)

    def parameters(self):
        return (
            self.base.parameters()
            + [p for norm in self.norms for p in (norm.gamma, norm.beta)]
            + (self.small.parameters() if self.multiscale else [])
            + (self.residual.parameters() if self.residual is not None else [])
            + (self.projection.parameters() if self.projection is not None else [])
        )

    def _buffers(self):
        return [v for norm in self.norms for v in (norm.mean, norm.variance)]

    def state_dict(self):
        return {
            f"p{i}": value.numpy()
            for i, value in enumerate(self.parameters() + self._buffers())
        }

    def load_state_dict(self, state):
        params = self.parameters()
        arrays = params + self._buffers()
        if set(state) != {f"p{i}" for i in range(len(arrays))}:
            raise ValueError("Unexpected checkpoint keys")
        for i, value in enumerate(arrays):
            src = state[f"p{i}"]
            if (
                src.shape != value.shape
                or src.dtype != np.float32
                or not np.isfinite(src).all()
            ):
                raise ValueError(f"Bad checkpoint value p{i}")
            if i < len(params):
                value.assign(src)
            else:
                value.copy_from(src)

    def forward(self, tape, x, training, *, pool_first=False):
        for block in range(4):
            i = 3 * block
            x = self.base[i](x)
            relu, pool = self.base[i + 1], self.base[i + 2]
            # ReLU is monotone. Apply it on the smaller pooled tensor only
            # in inference, keeping training ties and fused backward intact.
            x = relu(pool(x)) if pool_first and not training else pool(relu(x))
            if self.norms and block >= 2:
                x = self.norms[block - 2](tape, x, training)
            if self.multiscale and block == 2:
                if self.projection is None:
                    fine = self.small(x)
                else:
                    lateral = x
        x = self.base[12](x)
        if self.norms:
            x = self.norms[2](tape, x, training)
        x = self.base[13](x)
        if self.residual is not None:
            branch = self.norms[3](tape, self.residual(x), training)
            x = (x + branch).relu_()
        if self.projection is not None:
            fine = self.small(lateral + nearest2x(self.projection(x)))
        x = self.base[14](x)
        if self.multiscale:
            batch, channels, _, _ = x.shape
            return ember.cat(
                [a.reshape(batch, channels, 1, -1) for a in (fine, x)], dim=3
            )
        return x


def build_model(
    classes=20,
    seed=42,
    device="gpu",
    *,
    bn=True,
    multiscale=False,
    deeper=False,
    pyramid=False,
):
    return Detector(classes, seed, device, bn, multiscale, deeper, pyramid)


def output_shape(count, size, classes, multiscale):
    grid = size // 16
    return (
        (count, 5 + classes, 1, 5 * grid * grid)
        if multiscale
        else (count, 5 + classes, grid, grid)
    )


def grid_sizes(size):
    """Stride-8 cells precede stride-16 cells along the last axis."""
    g = size // 16
    return np.repeat(np.array([2 * g, g], np.float32), [4 * g * g, g * g]).reshape(
        1, 1, 1, -1
    )


class Batch(ember_model.Batch):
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
        optimizer="Adam",
        optimizer_instance=None,
        objective="mse",
    ):
        device = model.parameters()[0].device
        shape = output_shape(count, size, classes, model.multiscale)
        grids = (
            ember.Tensor(grid_sizes(size), device=device)
            if model.multiscale and objective in ("iou", "mse_iou")
            else None
        )
        self.x, self.y, self.weights = inputs or (
            ember.Tensor.zeros((count, 3, size, size), device=device),
            ember.Tensor.zeros(shape, device=device),
            ember.Tensor.zeros(shape, device=device),
        )
        self.loss = ember.Tensor.zeros((), device=device)
        self.scores = ember.Tensor.zeros(shape, device=device)
        tape = ember.autograd.Tape("bfloat16")
        opt = optimizer_instance
        if opt is None and lr is not None:
            opt = {"Adam": ember.optim.Adam, "SGD": ember.optim.SGD}[optimizer](
                model.parameters(), lr=lr
            )

        def forward():
            logits = model.forward(tape, tape.input(self.x), opt is not None)
            self.scores.copy_from(logits)
            loss = objective_loss(
                logits,
                tape.input(self.y),
                tape.input(self.weights),
                objective,
                tape.input(grids) if grids is not None else size // 16,
            )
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


class Inference(ember_model.Inference):
    def __init__(
        self, model, count, size, classes, *, graph=True, pool_first=True, inputs=None
    ):
        device = model.parameters()[0].device
        self.x = (
            ember.Tensor.zeros((count, 3, size, size), device=device)
            if inputs is None
            else inputs
        )
        self.scores = ember.Tensor.zeros(
            output_shape(count, size, classes, model.multiscale), device=device
        )
        tape = ember.autograd.Tape("bfloat16")

        def step():
            with ember.no_grad():
                self.scores.copy_from(
                    model.forward(
                        tape, tape.input(self.x), False, pool_first=pool_first
                    )
                )
            tape.reset()

        self.run = ember.capture(step, device=device).replay if graph else step
