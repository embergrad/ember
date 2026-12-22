"""Every loss and seeded gradient against eager torch on the same device."""

import pytest

import ember
from ember.nn import functional as F

torch = pytest.importorskip("torch")
from loss_reference import ce64, compare, matrix, reductions, reference


def cases():
    for fn, case, options in matrix():
        for reduction in reductions(fn):
            label = "-".join(map(str, (fn.__name__, case.name, *options.values(), reduction)))
            yield pytest.param(fn, case, options, reduction, id=label)


@pytest.mark.parametrize("device", ["cpu", "gpu", "replay"])
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
@pytest.mark.parametrize("fn,case,options,reduction", list(cases()))
def test_loss_parity(fn, case, options, reduction, dtype, device):
    replay = device == "replay"
    if replay:
        device = "gpu"
    if device == "gpu":
        if not ember.gpu_count():
            pytest.skip("requires GPU")
        assert torch.cuda.is_available(), "torch CUDA parity requires live CUDA"
    bf16 = dtype == "bfloat16"
    expected = reference(fn, case, reduction, "cuda" if device == "gpu" else "cpu",
                         "rounded" if bf16 else "fp32", **options)
    kwargs = dict(options, reduction=reduction)
    params = [ember.nn.Parameter(case.x, device=device)]
    if len(expected) == 2:
        target = ember.Tensor(case.target, device, dtype="int64")
        kwargs["ignore_index"] = case.ignore_index
        if case.weight is not None:
            kwargs["weight"] = ember.Tensor(case.weight, device, dtype="float32")
    else:
        params.append(ember.nn.Parameter(case.target, device=device))
    seed = ember.Tensor(case.seed if reduction == "none" else -1.5, device, dtype="float32")
    out = ember.Tensor.zeros(expected[0].shape, device=device)
    tape = ember.autograd.Tape(dtype)
    opt = ember.optim.SGD(params, lr=0.125)
    loss = getattr(F, fn.__name__)

    def step():
        opt.zero_grad()
        x = tape.param(params[0])
        y = target if len(params) == 1 else tape.param(params[1])
        result = loss(x, y, **kwargs)
        out.copy_from(result)
        (result * tape.input(seed)).sum().backward()
        tape.reset()

    if replay:
        graph = ember.capture(step)
        for _ in range(3):
            graph.replay()
    else:
        step()
    actual = (out.numpy(), *(p.grad for p in params))
    compare(actual, expected, bf16=bf16, bce=fn.__name__ == "binary_cross_entropy_with_logits")
    if fn.__name__ == "cross_entropy" and not bf16:
        analytic = ce64(case, reduction, options["label_smoothing"])
        if analytic is not None:
            compare(actual, analytic)
