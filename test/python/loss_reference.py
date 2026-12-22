"""Live loss oracles. Run directly without importing Ember to inspect torch masks."""

import os
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class Case:
    name: str
    x: list
    target: list
    seed: list
    weight: list | None = None
    ignore_index: int = -100


def classification():
    y, w, g = [2, -100, 0, -100], [1, 2, 4], [2, -3, -0.5, 7]
    x = [[0.31, -1, 2], [-2, 3, 1], [1, 0.7, -1.2], [4, 1, -1]]
    yield Case("zero", [[0, 0, 0]] * 4, y, g, w)
    yield Case("asymmetric", x, y, g, w)
    yield Case("in_range", x, [2, 1, 0, 1], g, w, 1)
    yield Case("one_zero", x, y, g, [0, 1, 4])
    yield Case("ignored", x, [-100] * 4, g, w)
    yield Case("no_weight", x, [-100] * 4, g)
    two = [[1, -1], [-0.3, 0.7]]
    yield Case("zero_total", two, [0, 0], g[:2], [0, 1])
    yield Case("zero_mixed", two, [0, -100], g[:2], [0, 1])
    yield Case("cancel", two, [0, 1], g[:2], [1, -1])


def reference(fn, case, reduction, device, precision, **kwargs):
    # Native BF16 is diagnostic only: Ember accumulates in FP32 and uses
    # FP32 class weights even on a BF16 tape.
    dtype = torch.bfloat16 if precision == "native" else torch.float32
    x = torch.tensor(case.x, device=device, dtype=dtype)
    if precision == "rounded":
        x = x.bfloat16().float()
    x.requires_grad_()
    y = torch.tensor(case.target, device=device, dtype=torch.long)
    weight = None
    if case.weight is not None:
        weight = torch.tensor(case.weight, device=device, dtype=dtype)
    loss = fn(x, y, weight=weight, ignore_index=case.ignore_index,
              reduction=reduction, **kwargs)
    assert loss.shape == (y.shape if reduction == "none" else ())
    loss.backward(loss.new_tensor(case.seed if reduction == "none" else -1.5))
    result = (loss.detach(), x.grad)
    if precision == "rounded":
        result = tuple(t.bfloat16() for t in result)
    return tuple(t.float().cpu().numpy() for t in result)


if __name__ == "__main__":
    cuda = torch.cuda.is_available()
    print(torch.__version__, torch.__file__, torch.version.cuda, cuda)
    assert torch.__version__.split("+")[0] == "2.15.0"
    assert cuda == (os.environ["EMBER_REQUIRE_GPU"] == "1")
    device = "cuda" if cuda else "cpu"
    if cuda:
        print(torch.cuda.get_device_name())
    for case in classification():
        for s in (0, 0.2, 1):
            for reduction in ("none", "sum", "mean"):
                for precision in ("fp32", "rounded", "native"):
                    values = reference(F.cross_entropy, case, reduction, device,
                                       precision, label_smoothing=s)
                    print(case.name, s, reduction, precision,
                          *(v.tolist() for v in values))
