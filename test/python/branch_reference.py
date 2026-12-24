"""Fixed batches and an independent PyTorch trajectory for shared-branch training."""

import numpy as np


# Freeze before running the candidate. Start from 0.5.6's test_training,
# test_optimizer_parity, activation_reference and test_gpu. Allow one BF16
# rounding for the loss and 2% for accumulated gradients near cancellation.
# Scale the absolute budgets for Adam's first and second moment coefficients.
FP32 = dict(rtol=1e-4, atol=1e-5)
UPDATE = dict(rtol=1e-5, atol=2e-6)
BF16 = {
    "loss": dict(rtol=0.008, atol=2e-6),
    "logits": dict(rtol=0.02, atol=0.003),
    "grad": dict(rtol=0.02, atol=0.002),
    "weight": dict(rtol=0, atol=0.003),
    "momentum_buffer": dict(rtol=0.02, atol=0.003),
    "exp_avg": dict(rtol=0.02, atol=0.0003),
    "exp_avg_sq": dict(rtol=0.04, atol=3e-6),
}

WEIGHTS = (
    np.array([[3, -5, 2], [4, 1, -6], [-2, 3, 5], [1, -4, -3]], np.float32) / 8,
    np.array([[1, -1, 2, -2]], np.float32) / 8,
    np.array([[3, 2, -1, -5], [-3, 5, 2, 1], [1, -4, 6, -2]], np.float32) / 8,
    np.array([[2, -1, 1]], np.float32) / 8,
)
LEFT = np.array([[1, -0.5, 1.5, -1], [-1, 0.5, 1, 2]], np.float32)
RIGHT = np.array([[-0.25, 1.5, -1, 0.5], [1.5, -1, -0.5, -1]], np.float32)
BATCHES = [
    (np.array(x, np.float32) / 8, np.array(y, np.int64))
    for x, y in [
        ([[4, -7, 2], [-3, 1, 6]], [1, 0]),
        ([[1, 5, -3], [7, -4, 1]], [2, 1]),
        ([[-4, 3, 7], [5, 1, -5]], [0, 2]),
        ([[3, 6, -1], [-7, 4, 2]], [2, 0]),
    ]
]


def trajectory(torch, kind, dtype, detach, device):
    """Eager Torch, with tape-entry casts rather than op-specific autocast."""
    casts = getattr(torch, dtype)
    params = [torch.nn.Parameter(torch.tensor(w, device=device)) for w in WEIGHTS]
    opt = getattr(torch.optim, kind)(
        [{"params": params[:2], "lr": 0.1}, {"params": params[2:], "lr": 0.02}],
        **({"momentum": 0.9} if kind == "SGD" else {}),
    )
    schedule = torch.optim.lr_scheduler.StepLR(opt, 2, gamma=0.5)
    left, right = (torch.tensor(w, device=device, dtype=casts) for w in (LEFT, RIGHT))

    def linear(x, w, b):
        # Ember stores the product in the tape dtype before adding bias.
        return torch.nn.functional.linear(x, w.to(casts)) + b.to(casts)

    def array(t):
        return t.detach().float().cpu().numpy().copy()

    for k, (x, y) in enumerate(BATCHES, 1):
        opt.zero_grad()
        z = linear(torch.tensor(x, device=device, dtype=casts), *params[:2])
        h = torch.nn.functional.silu(z.float()).to(casts)
        a = h.detach() if detach == "left" else h
        b = h.detach() if detach == "right" else h
        logits = linear(a * left + b * right, *params[2:])
        # The default mean reduces in float64 on CPU and float32 on GPU.
        wide = logits.double() if device == "cpu" else logits.float()
        loss = torch.nn.functional.cross_entropy(wide, torch.tensor(y, device=device))
        loss.to(casts).backward()
        row = {
            "loss": array(loss.to(casts)),
            "logits": array(logits),
            "rates": np.array([g["lr"] for g in opt.param_groups]),
        }
        opt.step()
        for i, p in enumerate(params):
            row[f"grad.{i}"] = array(p.grad)
            row[f"weight.{i}"] = array(p)
            # Torch SGD has no counter. Each parameter received one gradient.
            row[f"step.{i}"] = np.array(int(opt.state[p].get("step", k)), np.int64)
            for name, value in opt.state[p].items():
                if name != "step":
                    row[f"{name}.{i}"] = array(value)
        yield row
        schedule.step()
