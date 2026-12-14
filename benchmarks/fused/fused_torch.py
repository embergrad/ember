"""PyTorch reference for benchmarks/fused/fused.mojo: the same formulas.

    uv run python benchmarks/fused/fused_torch.py [elements]

Each formula is timed in up to three forms: as tensor operators (one pass and
one temporary tensor per operator), as PyTorch's built-in function where it
has one, and as the operators through torch.compile, which fuses them into
one loop. Without an argument it runs 65,536, 1,048,576 and 16,777,216
elements, on the CPU and on the GPU if there is one. The last column is the
largest error of the compiled form against the formula in float64.
"""

import math
import sys
import time

import torch
import torch.nn.functional as F

ROUNDS = 8
ROUND_SECONDS = 0.02
WARM_SECONDS = 0.5
SAMPLES = 4096


def uniform(n: int, low: float, high: float, device: torch.device) -> torch.Tensor:
    return torch.rand(n, device=device) * (high - low) + low


# --- The formulas, as operators. They also run on float64 for the check. ---


def gelu(x):
    return 0.5 * x * (1 + torch.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))


def silu(x):
    return x * torch.sigmoid(x)


def mish(x):
    # x tanh(log(1 + e^x)) without the logarithm, as in fused.mojo.
    e = torch.exp(torch.clamp(x, max=20))
    u = e * (e + 2)
    return x * (u / (u + 2))


def squareplus(x, b):
    return 0.5 * (x + torch.sqrt(x * x + b))


def huber(p, t, delta):
    d = torch.abs(p - t)
    return torch.where(d < delta, 0.5 * d * d, delta * (d - 0.5 * delta))


def focal(z, t, alpha):
    p = torch.sigmoid(z)
    ce = torch.clamp(z, min=0) - z * t + torch.log1p(torch.exp(-torch.abs(z)))
    q = 1 - (p * t + (1 - p) * (1 - t))
    return (alpha * t + (1 - alpha) * (1 - t)) * q * q * ce


def normalize(x, mean, variance, gamma, beta, eps):
    return (x - mean) / torch.sqrt(variance + eps) * gamma + beta


def adamw(p, m, v, g, beta1, beta2, shrink, step, eps):
    """One AdamW step as operators; returns the new p, m and v."""
    m = beta1 * m + (1 - beta1) * g
    v = beta2 * v + (1 - beta2) * g * g
    return shrink * p - step * m / (torch.sqrt(v) + eps), m, v


def adamw_(p, m, v, g, beta1, beta2, shrink, step, eps):
    """The step in place, with the calls that torch.optim.AdamW makes."""
    m.lerp_(g, 1 - beta1)
    v.mul_(beta2).addcmul_(g, g, value=1 - beta2)
    p.mul_(shrink).addcdiv_(m, v.sqrt().add_(eps), value=-step)


def gelu_grad(x):
    """The gradient of sum(gelu(x)): a forward and a backward pass."""
    x = x.detach().requires_grad_(True)
    gelu(x).sum().backward()
    return x.grad


def gelu_grad_builtin(x):
    x = x.detach().requires_grad_(True)
    F.gelu(x, approximate="tanh").sum().backward()
    return x.grad


# --- Timing. ---------------------------------------------------------------


def microseconds(fn, args, device: torch.device) -> float:
    """The time of one call: the best of ROUNDS rounds of about ROUND_SECONDS,
    after WARM_SECONDS of rounds that do not count."""
    reps, best, warm, rounds = 1, math.inf, 0.0, 0
    while rounds < ROUNDS:
        start = time.perf_counter()
        for _ in range(reps):
            fn(*args)
        if device.type == "cuda":
            torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        if warm < WARM_SECONDS:
            # These rounds compile, set the count and bring the GPU to its
            # full clock, as in fused.mojo.
            warm += seconds
            reps = max(1, min(5000, int(ROUND_SECONDS * reps / seconds)))
        else:
            best = min(best, seconds / reps * 1e6)
            rounds += 1
    return best


def error(got: torch.Tensor, want: torch.Tensor) -> float:
    """The largest error of float32 results against float64 ones."""
    got = got.detach().double().cpu()
    return float(((got - want).abs() / want.abs().clamp(min=1)).max())


def run(name, reads, device, n, operators, args, builtin=None, compilable=True):
    """Time one formula in its forms and print a table row."""
    cells = [microseconds(operators, args, device)]
    cells.append(microseconds(builtin, args, device) if builtin else None)
    worst = None
    compiled = None
    if compilable:
        try:
            compiled = torch.compile(operators)
            cells.append(microseconds(compiled, args, device))
        except Exception as exc:  # no C++ compiler, or an unsupported platform
            print(
                f"torch.compile failed for {name}: {type(exc).__name__}",
                file=sys.stderr,
            )
            compiled = None
            cells.append(None)
    else:
        cells.append(None)
    stride = max(1, n // SAMPLES)
    sample = [a[::stride] if torch.is_tensor(a) else a for a in args]
    want = operators(*[a.double().cpu() if torch.is_tensor(a) else a for a in sample])
    got = (compiled or operators)(*sample)
    if isinstance(got, tuple):
        got, want = got[0], want[0]
    worst = error(got, want)
    text = [f"{c:.1f}" if c is not None else "" for c in cells]
    print(
        f"| {name} | {reads} | {device.type} | {n} | {' | '.join(text)} | {worst * 1e7:.1f} |"
    )


def main() -> None:
    sizes = [int(sys.argv[1])] if len(sys.argv) > 1 else [65536, 1048576, 16777216]
    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))
    print(
        f"PyTorch {torch.__version__}, {torch.get_num_threads()} CPU threads",
        file=sys.stderr,
    )
    print(
        "| Formula | Reads | Device | Elements | Operators, µs | Built-in, µs |"
        " torch.compile, µs | Largest error, 1e-7 |"
    )
    print("|---|---|---|---:|---:|---:|---:|---:|")
    for device in devices:
        for n in sizes:
            x = uniform(n, -4, 4, device)
            y = uniform(n, -4, 4, device)
            run(
                "GELU (tanh form)",
                "1 tensor",
                device,
                n,
                gelu,
                (x,),
                builtin=lambda x: F.gelu(x, approximate="tanh"),
            )
            run("SiLU", "1 tensor", device, n, silu, (x,), builtin=F.silu)
            run("Mish", "1 tensor", device, n, mish, (x,), builtin=F.mish)
            run("Squareplus", "1 tensor, 1 scalar", device, n, squareplus, (x, 4.0))
            run(
                "Huber loss terms",
                "2 tensors, 1 scalar",
                device,
                n,
                huber,
                (x, y, 1.5),
                builtin=lambda p, t, delta: F.huber_loss(
                    p, t, reduction="none", delta=delta
                ),
            )
            z = uniform(n, -6, 6, device)
            t = uniform(n, 0, 1, device)
            run(
                "Focal loss terms",
                "2 tensors, 1 scalar",
                device,
                n,
                focal,
                (z, t, 0.25),
            )
            mean = uniform(n, -1, 1, device)
            variance = uniform(n, 0.5, 2, device)
            gamma = uniform(n, 0.5, 1.5, device)
            beta = uniform(n, -1, 1, device)
            run(
                "Normalization",
                "5 tensors, 1 scalar",
                device,
                n,
                normalize,
                (x, mean, variance, gamma, beta, 1e-5),
            )
            del mean, variance, gamma, beta, z, t
            # Step 10 with lr 0.001, betas 0.9 and 0.999, eps 1e-8 and weight
            # decay 0.01, with the bias corrections folded into step and eps.
            lr, beta1, beta2 = 0.001, 0.9, 0.999
            root_c2 = math.sqrt(1 - beta2**10)
            scalars = (
                beta1,
                beta2,
                1 - lr * 0.01,
                lr / (1 - beta1**10) * root_c2,
                1e-8 * root_c2,
            )
            p = uniform(n, -1, 1, device)
            m = uniform(n, -0.1, 0.1, device)
            v = uniform(n, 0, 0.01, device)
            g = uniform(n, -0.1, 0.1, device)
            run(
                "AdamW step",
                "4 tensors, 5 scalars",
                device,
                n,
                adamw,
                (p, m, v, g, *scalars),
                builtin=adamw_,
            )
            del p, m, v, g
            # torch.compile does not trace a backward call inside the function.
            run(
                "GELU with gradient",
                "1 tensor",
                device,
                n,
                gelu_grad,
                (x,),
                builtin=gelu_grad_builtin,
                compilable=False,
            )


if __name__ == "__main__":
    main()
