"""PyTorch reference for shared-branch training."""

import numpy as np

from branch_training import LEFT, RIGHT, WEIGHTS, batches

# Freeze before running the candidate. Start from 0.5.6's test_training,
# test_optimizer_parity, activation_reference and test_gpu. Allow one BF16
# rounding for the loss and 2% for accumulated gradients near cancellation.
# BF16 Adam checks the update separately with the tighter FP32 budget.
FP32 = dict(rtol=1e-4, atol=1e-5)
UPDATE = dict(rtol=1e-5, atol=2e-6)
BF16 = {
    "loss": dict(rtol=0.008, atol=2e-6),
    "logits": dict(rtol=0.02, atol=0.003),
    "grad": dict(rtol=0.02, atol=0.002),
    "weight": dict(rtol=0, atol=0.003),
    "momentum_buffer": dict(rtol=0.02, atol=0.003),
}


def make_reference(torch, kind, dtype, detach, device):
    """Eager Torch, with tape-entry casts rather than op-specific autocast."""
    casts = getattr(torch, dtype)
    params = [torch.nn.Parameter(torch.tensor(w, device=device)) for w in WEIGHTS]
    opt = getattr(torch.optim, kind)(
        [{"params": params[:2], "lr": 0.1}, {"params": params[2:], "lr": 0.02}],
        **({"momentum": 0.9} if kind == "SGD" else {}),
    )
    schedule = torch.optim.lr_scheduler.StepLR(opt, 2, gamma=0.5)
    left, right = (torch.tensor(w, device=device, dtype=casts) for w in (LEFT, RIGHT))
    xs, ys = batches(6)

    def linear(x, w, b):
        # Ember stores the product in the tape dtype before adding bias.
        return torch.nn.functional.linear(x, w.to(casts)) + b.to(casts)

    def array(t):
        return t.detach().float().cpu().numpy().copy()

    def step(k, observed):
        opt.zero_grad()
        z = linear(torch.tensor(xs[k - 1], device=device, dtype=casts), *params[:2])
        h = torch.nn.functional.silu(z.float()).to(casts)
        a = h.detach() if detach == "left" else h
        b = h.detach() if detach == "right" else h
        logits = linear(a * left + b * right, *params[2:])
        # The default mean reduces in float64 on CPU and float32 on GPU.
        wide = logits.double() if device == "cpu" else logits.float()
        labels = torch.tensor(ys[k - 1], device=device, dtype=torch.long)
        loss = torch.nn.functional.cross_entropy(wide, labels)
        loss.to(casts).backward()
        row = {
            "loss": array(loss.to(casts)),
            "logits": array(logits),
            "rates": np.array([g["lr"] for g in opt.param_groups]),
        }
        for i, p in enumerate(params):
            row[f"grad.{i}"] = array(p.grad)
            # A cancellation rounded to zero vs one BF16 bin can move Adam
            # by a whole learning rate. Keep the independent gradient above,
            # then check the FP32 optimizer on the same inputs as Ember.
            if dtype == "bfloat16" and kind == "Adam":
                p.grad = torch.tensor(observed[f"grad.{i}"], device=device)
        opt.step()
        for i, p in enumerate(params):
            row[f"weight.{i}"] = array(p)
            # Torch SGD has no counter. Each parameter received one gradient.
            row[f"step.{i}"] = np.array(int(opt.state[p].get("step", k)), np.int64)
            for name, value in opt.state[p].items():
                if name != "step":
                    row[f"{name}.{i}"] = array(value)
        if k % 2 == 0:
            schedule.step()
        return row

    return step
